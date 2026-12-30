//! Issue #455: the population `LaplaceContinuous` gradient of one hybrid neural ODE by several
//! routes, in turn in one process (`validation/contracted_adjoint/protocol.json`). Compiled tape
//! programs are installed as the `mantra` binary installs them, and every route runs until its
//! programs are compiled before anything is timed. Prints one JSON line.
//!
//! ```text
//! contracted_adjoint_cost --model M --events E --draws D
//!     --routes contracted:tsit45_jet,network_forward:vern7_jet,direct:tsit45_jet,...
//!     [--single] [--memory-limit-gib G] [--rounds N] [--threads T] [--rtol R --atol A] [--walked] [--columns N]
//! ```
//!
//! `hessian_contracted`, `hessian_matrix_free`, `hessian_dense` and `hessian_differences` give the
//! observed Hessian instead (`validation/contracted_curvature/protocol.json`), column after
//! column, or `--columns N` evenly spaced columns of it, with the seconds each spent before its
//! first column. `action_contracted` and `action_matrix_free` are one
//! direction that mixes every coordinate.
//!
//! The observations are the model's own predictions at `draws[subject].eta` plus
//! `draws[subject].residual` times the residual standard deviation `--sigma`. A run of one route
//! gives that route's peak resident set; `--walked` installs no compiled programs.
//!
//! Issue #502 (`validation/contracted_adjoint_width/protocol.json`): `--stack-kib N` runs one
//! subject's contracted pass on a thread of that stack and prints that it ended, and
//! `--observations` prints the observations a run scores, by subject. `--integrator` keeps a linear
//! right-hand side on the stepper.

use std::sync::Arc;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::kernel_program::{higher_order_steps, higher_order_tapes};
use mantra_engine::{telemetry, SubjectModeCache};
use mantra_information::contracted_curvature::PopulationContractedCurvature;
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_adjoint_gradient_contracted,
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_function_theorem_closure_cached, HessianVectorScope,
    MatrixFreeOperator, PopulationLaplaceHessianVectorOperator,
};
use mantra_kernel_jit::Cranelift;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::JointPassRealization;
use serde_json::{json, Value};

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// The process's processor seconds, user and system, and its peak resident set in bytes.
fn usage() -> (f64, u64) {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: getrusage writes a rusage into the pointer it is given.
        let usage = unsafe {
            libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
            usage.assume_init()
        };
        let seconds = |time: libc::timeval| time.tv_sec as f64 + time.tv_usec as f64 * 1e-6;
        // macOS reports bytes, Linux kilobytes.
        (
            seconds(usage.ru_utime) + seconds(usage.ru_stime),
            usage.ru_maxrss as u64 * if cfg!(target_os = "macos") { 1 } else { 1024 },
        )
    }
    #[cfg(not(unix))]
    {
        (0.0, 0)
    }
}

fn argument(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn number<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> Fallible<T>
where
    T::Err: std::error::Error + 'static,
{
    Ok(argument(args, name).map_or(Ok(default), |v| v.parse())?)
}

/// The process's memory on macOS with its compressed and swapped pages, which leave the resident
/// set on a loaded machine and still get the process killed; zero elsewhere.
fn footprint() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: proc_pid_rusage writes the structure its flavor names into the pointer.
        let info = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast::<libc::rusage_info_t>(),
            );
            info.assume_init()
        };
        info.ri_phys_footprint
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// Ends the process, by name, once its peak resident set or its footprint passes `limit` bytes.
fn cap_memory(limit: u64) {
    std::thread::spawn(move || loop {
        if usage().1.max(footprint()) > limit {
            eprintln!("Error: over the memory limit of {limit} bytes");
            std::process::exit(3);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    });
}

struct Study {
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
    policy: RuntimePolicy,
    /// How many evenly spaced columns of a Hessian to take; every one where it is `None`.
    columns: Option<usize>,
    /// Whether [`cap_memory`] watches this process.
    capped: bool,
}

impl Study {
    /// The plan moved by `by` along the free chart's coordinate `at`.
    fn moved(&self, at: usize, by: f64) -> Fallible<ExecutableModelPlan> {
        let mut fixed = self.plan.fixed_log_coordinates();
        let mut residual = self.plan.residual_log_coordinates();
        if at < fixed.len() {
            fixed[at] += by;
            return Ok(self.plan.with_fixed_log_coordinates(&fixed)?);
        }
        let at = at - fixed.len();
        if at < residual.len() {
            residual[at] += by;
            return Ok(self.plan.with_residual_log_coordinates(&residual)?);
        }
        let mut lower = self.plan.omega_lower()?.to_vec();
        let (a, b) = self.plan.omega_free_coordinate_entries()[at - residual.len()];
        lower[a][b] = if a == b {
            lower[a][b] * mantra_types::math::exp(by)
        } else {
            lower[a][b] + by
        };
        Ok(self.plan.with_omega_factor(&lower)?)
    }

    /// The observed Hessian by `kind`, its columns end to end, or `None` for a gradient route.
    fn hessian(
        &self,
        kind: &str,
        policy: &RuntimePolicy,
        cache: Option<&SubjectModeCache>,
    ) -> Fallible<Option<(Vec<f64>, Option<Value>)>> {
        let (plan, population) = (&self.plan, &self.population);
        let dimension = mantra_information::theta_parameter_names(plan).len();
        let count = self.columns.unwrap_or(dimension).min(dimension);
        let columns: Vec<usize> = (0..count).map(|i| i * dimension / count).collect();
        let mixed: Vec<f64> = (0..dimension)
            .map(|i| mantra_types::math::sin(0.3 + 1.7 * i as f64))
            .collect();
        let start = Instant::now();
        let mut setup = 0.0;
        let rows = match kind {
            "hessian_contracted" => {
                let operator = PopulationContractedCurvature::new(plan, population, policy, cache)?;
                setup = start.elapsed().as_secs_f64();
                operator.columns(&columns)?
            }
            "action_contracted" => {
                let operator = PopulationContractedCurvature::new(plan, population, policy, cache)?;
                setup = start.elapsed().as_secs_f64();
                vec![operator.apply(&mixed)?]
            }
            "hessian_matrix_free" | "action_matrix_free" => {
                // Its passes hold jets quadratic in the fixed effects, many at once: at 394 weights
                // one run took all of a machine's memory. Above this size only under a cap.
                const MOST_FIXED_EFFECTS: usize = 60;
                if plan.fixed_parameter_ids.len() > MOST_FIXED_EFFECTS && !self.capped {
                    return Err(format!(
                        "hessian_matrix_free is not run above {MOST_FIXED_EFFECTS} fixed effects \
                         without --memory-limit-gib"
                    )
                    .into());
                }
                let operator = PopulationLaplaceHessianVectorOperator::new_with_scope(
                    plan,
                    population,
                    policy,
                    cache,
                    HessianVectorScope::JointClosureOrder,
                )?;
                setup = start.elapsed().as_secs_f64();
                if kind == "action_matrix_free" {
                    return Ok(Some((
                        operator.apply(&mixed)?,
                        Some(
                            json!({"setup_seconds": setup, "columns": [], "dimension": dimension}),
                        ),
                    )));
                }
                columns
                    .iter()
                    .map(|&column| {
                        let mut unit = vec![0.0; dimension];
                        unit[column] = 1.0;
                        operator.apply(&unit)
                    })
                    .collect::<Result<_, _>>()?
            }
            "hessian_dense" => {
                let (_, hessian) = population_laplace_nll_implicit_function_theorem_closure_cached(
                    plan, population, policy, cache,
                )?;
                let values = hessian.information.values;
                columns
                    .iter()
                    .map(|&column| values.iter().map(|row| row[column]).collect())
                    .collect()
            }
            "hessian_differences" => {
                let step = 1e-4;
                let mut rows = Vec::with_capacity(count);
                for &column in &columns {
                    let at = |by: f64| -> Fallible<Vec<f64>> {
                        Ok(population_laplace_nll_implicit_adjoint_gradient_contracted(
                            &self.moved(column, by)?,
                            population,
                            policy,
                            cache,
                        )?
                        .gradient
                        .gradient
                        .gradient
                        .values)
                    };
                    let (up, down) = (at(step)?, at(-step)?);
                    rows.push(
                        up.iter()
                            .zip(&down)
                            .map(|(u, d)| (u - d) / (2.0 * step))
                            .collect(),
                    );
                }
                rows
            }
            _ => return Ok(None),
        };
        Ok(Some((
            rows.concat(),
            Some(json!({"setup_seconds": setup, "columns": columns, "dimension": dimension})),
        )))
    }

    /// One gradient by `route`, with the contracted pass's own counts.
    fn gradient(
        &self,
        route: &str,
        cache: Option<&SubjectModeCache>,
    ) -> Fallible<(Vec<f64>, Option<Value>)> {
        let (kind, method) = route.split_once(':').ok_or("a route is KIND:METHOD")?;
        let mut policy = self.policy.clone();
        policy.generic_ode_solver.higher_order = serde_json::from_value(json!(method))?;
        let (plan, population) = (&self.plan, &self.population);
        if let Some(hessian) = self.hessian(kind, &policy, cache)? {
            return Ok(hessian);
        }
        let mut counts = None;
        let result = match kind {
            "contracted" => {
                let result = population_laplace_nll_implicit_adjoint_gradient_contracted(
                    plan, population, &policy, cache,
                )?;
                counts = Some(json!({
                    "accepted_steps": result.work.accepted_steps,
                    "forward_walks": result.work.forward_walks,
                    "backward_walks": result.work.backward_walks,
                    "forward_state_equations": result.work.forward_state_equations,
                    "backward_state_equations": result.work.backward_state_equations,
                }));
                result.gradient
            }
            "network_forward" => population_laplace_nll_implicit_adjoint_gradient_network_forward(
                plan, population, &policy, cache,
            )?,
            "direct" | "factored" => {
                if kind == "factored" {
                    policy.execution.joint_pass = JointPassRealization::Factored;
                }
                population_laplace_nll_implicit_adjoint_gradient_cached_shared(
                    plan, population, &policy, cache, None,
                )?
            }
            other => return Err(format!("unknown route `{other}`").into()),
        };
        if !(result.failed_subjects.is_empty()
            && result.unconverged_subjects.is_empty()
            && result.damped_subjects.is_empty())
        {
            return Err(format!("{route}: a subject failed or stopped short").into());
        }
        Ok((result.gradient.gradient.values, counts))
    }
}

fn main() -> Fallible<()> {
    let args: Vec<String> = std::env::args().collect();
    let required = |name: &str| argument(&args, name).ok_or(format!("{name} is required"));
    let routes: Vec<String> = required("--routes")?.split(',').map(Into::into).collect();
    let rounds: usize = number(&args, "--rounds", 1)?;
    let sigma: f64 = number(&args, "--sigma", 0.5)?;
    let walked = args.iter().any(|a| a == "--walked");
    let memory_limit: Option<f64> = argument(&args, "--memory-limit-gib")
        .map(|n| n.parse())
        .transpose()?;
    if let Some(gib) = memory_limit {
        cap_memory((gib * (1u64 << 30) as f64) as u64);
    }
    let document = load_event_document(&std::fs::read(required("--events")?)?)?;
    let mut population = compile_event_document(&document.document)?;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        load_model_package(&std::fs::read(required("--model")?)?)?
            .package
            .compile()?,
        &population.declarations,
    )?;
    let mut policy = RuntimePolicy {
        num_threads: Some(number(&args, "--threads", 1)?),
        ..RuntimePolicy::default()
    };
    // The dense closure takes its second derivatives with this method, so every route that gives a
    // Hessian finds its modes and its derivatives on the one stepper it names.
    if let Some(method) = routes.iter().find_map(|route| {
        let (kind, method) = route.split_once(':')?;
        (kind.starts_with("hessian") || kind.starts_with("action")).then_some(method)
    }) {
        policy.generic_ode_solver.second_order = serde_json::from_value(json!(method))?;
    }
    // A linear right-hand side is otherwise executed by the matrix exponential, which no adjoint
    // route here covers (issue #502's conventional model).
    if args.iter().any(|a| a == "--integrator") {
        policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
    }
    let tolerances = &mut policy.generic_ode_solver.tolerances;
    tolerances.rtol = number(&args, "--rtol", tolerances.rtol)?;
    tolerances.atol = number(&args, "--atol", tolerances.atol)?;

    let draws: Value = serde_json::from_slice(&std::fs::read(required("--draws")?)?)?;
    for subject in &mut population.subjects {
        let own = &draws[&subject.subject.0];
        let eta: Vec<f64> = serde_json::from_value(own["eta"].clone())?;
        let residual: Vec<f64> = serde_json::from_value(own["residual"].clone())?;
        let predicted = mantra_engine::simulate_subject_predictions(
            &plan,
            subject,
            &eta,
            policy.generic_ode_solver,
        )?;
        let mut next = predicted.iter().zip(&residual);
        for record in &mut subject.events {
            if let EventKind::Observation { value } = &mut record.event {
                let (prediction, z) = next.next().ok_or("too few residual draws")?;
                *value = prediction.prediction + sigma * z;
            }
        }
    }
    if !walked {
        higher_order_steps::install(Arc::new(Cranelift));
        higher_order_tapes::install(Arc::new(Cranelift));
    }
    let study = Study {
        plan,
        population,
        policy,
        columns: argument(&args, "--columns")
            .map(|n| n.parse())
            .transpose()?,
        capped: memory_limit.is_some(),
    };
    // Issue #502: the observations this run scores, by subject, for a whole fit of the same data.
    if args.iter().any(|a| a == "--observations") {
        let observations: serde_json::Map<String, Value> = study
            .population
            .subjects
            .iter()
            .map(|subject| {
                let values: Vec<f64> = subject
                    .events
                    .iter()
                    .filter_map(|record| match &record.event {
                        EventKind::Observation { value } => Some(*value),
                        _ => None,
                    })
                    .collect();
                (subject.subject.0.clone(), json!(values))
            })
            .collect();
        println!("{}", json!({"observations": observations}));
        return Ok(());
    }
    // Issue #502: whether one subject's contracted pass ends on a thread of this stack. Where it
    // does not, the process dies of the overflow, which is the answer.
    if let Some(kib) = argument(&args, "--stack-kib") {
        let kib: usize = kib.parse()?;
        let (_, method) = routes[0].split_once(':').ok_or("a route is KIND:METHOD")?;
        let mut solver = study.policy.generic_ode_solver;
        solver.higher_order = serde_json::from_value(json!(method))?;
        let subject = study.population.subjects[0].clone();
        let plan = mantra_engine::covariates::bind_subject_covariates(&study.plan, &subject)?
            .unwrap_or_else(|| study.plan.clone());
        let ended = std::thread::Builder::new()
            .stack_size(kib << 10)
            .spawn(move || -> Result<usize, String> {
                let q = plan.eta_ids.len();
                let pass = mantra_engine::contracted_adjoint::ContractedAdjoint::new(&plan, solver)
                    .map_err(|e| e.to_string())?;
                let mut identity = |_: &[Vec<f64>]| {
                    Ok((0..q)
                        .map(|i| (0..q).map(|j| f64::from(i == j)).collect())
                        .collect())
                };
                let found = pass
                    .pass(&plan, &subject, &vec![0.0; q], solver, &mut identity)
                    .map_err(|e| e.to_string())?;
                Ok(found.direct.len())
            })?
            .join()
            .map_err(|_| "the pass panicked")??;
        println!(
            "{}",
            json!({"stack_kib": kib, "ended": true, "coordinates": ended,
                "random_effects": study.plan.eta_ids.len()})
        );
        return Ok(());
    }
    let single = args.iter().any(|a| a == "--single");
    let evaluation =
        mantra_engine::evaluate_population(&study.plan, &study.population, &study.policy)?;
    let mut cache = SubjectModeCache::new();
    cache.record_from_population(&evaluation);

    let mut seconds = vec![Vec::with_capacity(rounds); routes.len()];
    let mut processor = seconds.clone();
    let mut reference = Vec::with_capacity(routes.len());
    let mut counts = Vec::with_capacity(routes.len());
    for route in &routes {
        // A branch of the right-hand side is handed over once per solve, so a second pass can
        // meet another.
        for _ in 0..if single { 0 } else { 2 } {
            study.gradient(route, Some(&cache))?;
            higher_order_tapes::wait_for_queued();
        }
        let before = higher_order_tapes::statistics().in_program;
        let (clock, start) = (usage().0, Instant::now());
        let (result, recorder) = telemetry::record(|| study.gradient(route, Some(&cache)));
        let (gradient, own) = result?;
        if single {
            // The one pass is the measurement: `--single` is for a route too slow to repeat.
            seconds[reference.len()].push(start.elapsed().as_secs_f64());
            processor[reference.len()].push(usage().0 - clock);
        }
        let snapshot = serde_json::to_value(recorder.snapshot())?;
        let solves: Vec<Value> = snapshot["by_order"]
            .as_array()
            .ok_or("no solve counts")?
            .iter()
            .filter(|row| row["solves"] != json!(0))
            .cloned()
            .collect();
        reference.push(gradient);
        counts.push(json!({
            "contracted": own,
            "mode_search_passes": snapshot["conditional_mode_iterations"],
            "compiled_calls": higher_order_tapes::statistics().in_program - before,
            "solves": solves,
        }));
    }
    for round in 0..rounds {
        for turn in 0..routes.len() {
            let index = (round + turn) % routes.len();
            let (before, _) = usage();
            let start = Instant::now();
            let (gradient, _) = study.gradient(&routes[index], Some(&cache))?;
            seconds[index].push(start.elapsed().as_secs_f64());
            processor[index].push(usage().0 - before);
            if gradient != reference[index] {
                return Err(format!("{}: a repeated gradient moved", routes[index]).into());
            }
        }
    }
    let mut cold = Vec::with_capacity(routes.len());
    if rounds > 0 {
        for route in &routes {
            let start = Instant::now();
            study.gradient(route, None)?;
            cold.push(start.elapsed().as_secs_f64());
        }
    }
    let rows: Vec<Value> = routes
        .iter()
        .enumerate()
        .map(|(i, route)| {
            json!({
                "route": route,
                "seconds": seconds[i],
                "processor_seconds": processor[i],
                "cold_seconds": cold.get(i),
                "gradient": reference[i],
                "counts": counts[i],
            })
        })
        .collect();
    println!(
        "{}",
        json!({
            "fixed_effects": study.plan.fixed_parameter_ids.len(),
            "random_effects": study.plan.eta_ids.len(),
            "compartments": study.plan.kernel.compartment_names().len(),
            "subjects": study.population.subjects.len(),
            "tolerances": study.policy.generic_ode_solver.tolerances,
            "compiled_programs": !walked,
            "peak_rss_bytes": usage().1,
            "routes": rows,
        })
    );
    Ok(())
}
