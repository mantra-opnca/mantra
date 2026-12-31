//! Issue #286: the preregistered equal-budget comparison of `validation/saddle_reset` (full tier).
//!
//! Two exchange-symmetric cases with a known saddle: the flip-flop oral model of S3 on 20 simulated
//! populations of its design, and a nonlinear `generic_ode` (Michaelis-Menten elimination, two
//! peripherals exchangeable as rate pairs) on one. Two strata per population: the constructed start
//! (the full model at the tied model's optimum, a stationary point by symmetry) and natural starts
//! (the symmetric package start with every structural fixed effect's chart coordinate jittered).
//! Six arms at one 200-iteration budget: no reset, audit only, chart jitter restarts, seeded
//! metric-ball exploration restarts, the curvature escape (`--saddle-policy escape`, unit-reference
//! metric, frozen defaults), and a NONMEM-inspired directional baseline (a fixed step of one
//! unit-reference length along the smallest observed eigenvector, then the fit resumed, no
//! acceptance test). A run succeeds when it reaches a reference twin within the preregistered
//! objective, rate and prediction tolerances; every failure stays in the denominator. Each
//! (case, population, arm) runs in its own child process, which reports its peak resident set.
//!
//! ```sh
//! cargo run --release -p mantra-fit --example saddle_reset_comparison
//! ```

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    fit_with_optimizer, FitConfig, FitResult, OptimizerKind, SaddleAuditRequest, SaddleMetric,
    SaddlePolicy,
};
use mantra_model::chart_coordinate::{ChartBlock, CoordinateTarget};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy, SemanticId};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

const BUDGET: usize = 200;
const POPULATIONS: usize = 20;
const NATURAL_STARTS: usize = 20;
const ODE_NATURAL_STARTS: usize = 10;
const POPULATION_SEED: u64 = 20_261_026;
/// The standard deviation of a natural start's and a jitter restart's chart perturbation.
const JITTER_SD: f64 = 0.5;
/// The metric-ball exploration's radius, in unit-reference lengths.
const BALL_RADIUS: f64 = 1.0;
/// The NONMEM-inspired baseline's fixed step, in unit-reference lengths.
const DIRECTIONAL_STEP: f64 = 1.0;
const OBJECTIVE_RELATIVE_TOLERANCE: f64 = 1e-6;
const RATE_RELATIVE_TOLERANCE: f64 = 1e-3;
const PREDICTION_RELATIVE_TOLERANCE: f64 = 1e-3;
const ARMS: [&str; 6] = [
    "no_reset",
    "audit_only",
    "chart_jitter",
    "metric_ball",
    "curvature_escape",
    "directional_baseline",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

/// One exchange-symmetric case.
struct Case {
    name: &'static str,
    truth: &'static str,
    template: &'static str,
    full: &'static str,
    tied: &'static str,
    /// The full model's parameters a tied parameter stands for.
    tied_to_full: &'static [(&'static str, &'static [&'static str])],
    /// The rates the exchange symmetry permutes, and their exchanged order.
    rates: &'static [&'static str],
    /// The truth's values of `rates` (the truth may be written in other parameters).
    truth_rates: fn(&mantra_model::ScientificModel) -> Vec<f64>,
    exchanged: &'static [&'static str],
    /// The structural parameters a natural start jitters.
    structural: &'static [&'static str],
    populations: usize,
    natural_starts: usize,
    optimizers: &'static [OptimizerKind],
}

const S3: Case = Case {
    name: "s3",
    truth: "validation/geometric_uncertainty/fixtures/truth.model.json",
    template: "validation/geometric_uncertainty/fixtures/population.events.json",
    full: "validation/uncertainty_failure/fixtures/symmetric_flip_flop.model.json",
    tied: "validation/uncertainty_failure/fixtures/symmetric_flip_flop_tied.model.json",
    tied_to_full: &[("K", &["KA", "KE"])],
    rates: &["KA", "KE"],
    // The truth is written as CL, V and Ka: KA = Ka and KE = CL / V.
    truth_rates: |truth| vec![value(truth, "Ka"), value(truth, "CL") / value(truth, "V")],
    exchanged: &["KE", "KA"],
    structural: &["KA", "KE", "A"],
    populations: POPULATIONS,
    natural_starts: NATURAL_STARTS,
    optimizers: &[OptimizerKind::Rtr, OptimizerKind::Bfgs],
};

const ODE: Case = Case {
    name: "ode",
    truth: "validation/saddle_reset/fixtures/ode_truth.model.json",
    template: "validation/saddle_reset/fixtures/ode_template.events.json",
    full: "validation/saddle_reset/fixtures/ode_symmetric.model.json",
    tied: "validation/saddle_reset/fixtures/ode_tied.model.json",
    tied_to_full: &[("KP", &["K12", "K13"]), ("KQ", &["K21", "K31"])],
    rates: &["K12", "K21", "K13", "K31"],
    truth_rates: |truth| {
        ["K12", "K21", "K13", "K31"]
            .iter()
            .map(|id| value(truth, id))
            .collect()
    },
    exchanged: &["K13", "K31", "K12", "K21"],
    structural: &["VM", "KM", "K12", "K21", "K13", "K31"],
    populations: 1,
    natural_starts: ODE_NATURAL_STARTS,
    optimizers: &[OptimizerKind::Rtr],
};

fn case_named(name: &str) -> &'static Case {
    match name {
        "s3" => &S3,
        "ode" => &ODE,
        other => panic!("unknown case {other}"),
    }
}

// ----------------------------------------------------------------------------------------------
// A keyed random stream: splitmix64, keyed by the run's identity, never by the order runs ran in.

struct Stream(u64);

impl Stream {
    fn keyed(parts: &[u64]) -> Self {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for part in parts {
            state = Self(state ^ part.wrapping_mul(0xbf58_476d_1ce4_e5b9)).next();
        }
        Self(state)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        f64::sqrt(-2.0 * mantra_types::math::ln(u))
            * mantra_types::math::cos(2.0 * std::f64::consts::PI * v)
    }
}

fn arm_key(arm: &str) -> u64 {
    ARMS.iter().position(|a| *a == arm).unwrap() as u64
}

// ----------------------------------------------------------------------------------------------
// Populations and starts.

fn simulated_population(case: &Case, index: usize) -> SegmentedPopulation {
    let truth = package(case.truth).compile().unwrap();
    let template_bytes = std::fs::read(root().join(case.template)).unwrap();
    let template =
        compile_event_document(&load_event_document(&template_bytes).unwrap().document).unwrap();
    let report = mantra_engine::simulate_population_stochastic(
        &truth,
        &template,
        &mantra_engine::SimulationConfig {
            seed: POPULATION_SEED + index as u64,
            ..Default::default()
        },
        &RuntimePolicy::default(),
        "saddle-reset-comparison",
    )
    .unwrap();
    let observed: std::collections::BTreeMap<usize, f64> = report
        .records
        .iter()
        .filter_map(|record| Some((record.source_row, record.simulated_observation?)))
        .collect();
    let mut document: Value = serde_json::from_slice(&template_bytes).unwrap();
    for record in document["records"].as_array_mut().unwrap() {
        if record["kind"] == "observation" {
            let row = record["source_row"].as_u64().unwrap() as usize;
            record["value"] = json!(observed[&row].max(1e-6));
        }
    }
    let bytes = serde_json::to_vec(&document).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn config(saddle_audit: SaddleAuditRequest, max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        saddle_audit,
        ..FitConfig::default()
    }
}

fn unit_reference(policy: SaddlePolicy) -> SaddleAuditRequest {
    SaddleAuditRequest {
        policy,
        metric: Some(SaddleMetric::UnitReference {
            scales: Default::default(),
        }),
        ..Default::default()
    }
}

fn fit(
    optimizer: OptimizerKind,
    start: &ModelPackage,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> Option<FitResult> {
    fit_with_optimizer(
        optimizer,
        &start.compile().ok()?,
        population,
        &RuntimePolicy::default(),
        config,
    )
    .ok()
}

fn value(model: &mantra_model::ScientificModel, id: &str) -> f64 {
    model
        .parameters
        .iter()
        .find(|parameter| parameter.id.0 == id)
        .unwrap_or_else(|| panic!("no parameter {id}"))
        .value
}

fn with_values(package: &ModelPackage, values: &[(&str, f64)]) -> ModelPackage {
    let mut moved = package.clone();
    for parameter in &mut moved.scientific_model.parameters {
        if let Some((_, value)) = values.iter().find(|(id, _)| *id == parameter.id.0) {
            parameter.value = *value;
        }
    }
    moved
}

fn constructed_start(case: &Case, population: &SegmentedPopulation) -> (ModelPackage, Value) {
    let tied = fit(
        OptimizerKind::Rtr,
        &package(case.tied),
        population,
        &config(SaddleAuditRequest::default(), BUDGET),
    )
    .expect("the tied model fits");
    let mut start = package(case.full);
    for parameter in &mut start.scientific_model.parameters {
        let tied_id = case
            .tied_to_full
            .iter()
            .find(|(_, full)| full.contains(&parameter.id.0.as_str()))
            .map(|(tied, _)| *tied)
            .unwrap_or(parameter.id.0.as_str());
        parameter.value = value(&tied.model, tied_id);
    }
    start.scientific_model.random_effects = tied.model.random_effects.clone();
    (
        start,
        json!({"objective": tied.objective, "converged": tied.converged}),
    )
}

fn natural_start(case: &Case, population_index: usize, start_index: usize) -> ModelPackage {
    let full = package(case.full);
    let mut stream = Stream::keyed(&[1, population_index as u64, start_index as u64]);
    let values: Vec<(&str, f64)> = case
        .structural
        .iter()
        .map(|id| {
            (
                *id,
                value(&full.scientific_model, id)
                    * mantra_types::math::exp(JITTER_SD * stream.normal()),
            )
        })
        .collect();
    with_values(&full, &values)
}

// ----------------------------------------------------------------------------------------------
// Chart steps on a package: each coordinate by what it moves (a positive or nonnegative parameter
// on its log, or an entry of the one random-effect block's log-Cholesky factor), with its unit.

fn chart(package: &ModelPackage) -> Vec<(CoordinateTarget, f64)> {
    let plan = package.compile().unwrap();
    let omega = plan.free_omega_matrix();
    let rows = plan.omega_free_coordinate_entries();
    let mut scales = vec![1.0; plan.chart_coordinates(&[ChartBlock::Fixed]).len()];
    scales.extend(
        rows.iter()
            .map(|&(i, j)| if i == j { 1.0 } else { f64::sqrt(omega[i][i]) }),
    );
    let coordinates =
        plan.chart_coordinates(&[ChartBlock::Fixed, ChartBlock::Omega, ChartBlock::Residual]);
    scales.resize(coordinates.len(), 1.0);
    coordinates
        .into_iter()
        .map(|c| c.target)
        .zip(scales)
        .collect()
}

fn stepped(package: &ModelPackage, step: &[(CoordinateTarget, f64)]) -> ModelPackage {
    let mut moved = package.clone();
    let block = &mut moved.scientific_model.random_effects[0];
    let n = block.covariance.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                f64::sqrt(block.covariance[i][i] - sum)
            } else {
                (block.covariance[i][j] - sum) / lower[j][j]
            };
        }
    }
    let names = block.effects.clone();
    let row = |effect: &SemanticId| names.iter().position(|name| name == effect).unwrap();
    let mut factor = |i: usize, j: usize, delta: f64| {
        if i == j {
            lower[i][i] *= mantra_types::math::exp(delta);
        } else {
            lower[i][j] += delta;
        }
    };
    for (target, delta) in step {
        match target {
            CoordinateTarget::Parameter { id } => {
                let parameter = moved
                    .scientific_model
                    .parameters
                    .iter_mut()
                    .find(|parameter| parameter.id == *id)
                    .unwrap_or_else(|| panic!("no parameter for {target}"));
                parameter.value *= mantra_types::math::exp(*delta);
            }
            CoordinateTarget::Variance { effect } => factor(row(effect), row(effect), *delta),
            CoordinateTarget::CovarianceFactor { effects: [a, b] } => {
                factor(row(a), row(b), *delta)
            }
            other => panic!("no chart step for {other}"),
        }
    }
    let block = &mut moved.scientific_model.random_effects[0];
    for i in 0..n {
        for j in 0..n {
            block.covariance[i][j] = (0..n).map(|k| lower[i][k] * lower[j][k]).sum();
        }
    }
    block.covariance_cholesky = None;
    moved
}

fn package_at(case: &Case, fit: &FitResult) -> ModelPackage {
    let mut package = package(case.full);
    package.scientific_model = fit.model.clone();
    package
}

// ----------------------------------------------------------------------------------------------
// The arms.

#[derive(Default)]
struct Spent {
    iterations: usize,
    objective: u64,
    gradient: u64,
    metric: u64,
    resets_attempted: usize,
    resets_accepted: usize,
    restarts: usize,
}

impl Spent {
    fn add(&mut self, fit: &FitResult) {
        self.iterations += fit.iterations.len();
        for entry in &fit.iterations {
            self.objective += entry.evaluations.objective;
            self.gradient += entry.evaluations.gradient;
            self.metric += entry.evaluations.metric;
        }
        if let Some(report) = &fit.saddle_audit {
            self.resets_attempted += report.resets_attempted;
            self.resets_accepted += report.resets_accepted;
            for audit in &report.audits {
                self.objective += audit.work.objective;
                self.gradient += audit.work.gradient;
                self.metric += audit.work.metric;
            }
        }
    }
}

/// Keeps the better of two fits: the incumbent unless the candidate's objective is lower.
fn better(incumbent: Option<FitResult>, candidate: Option<FitResult>) -> Option<FitResult> {
    match (incumbent, candidate) {
        (Some(a), Some(b)) => Some(if b.objective < a.objective { b } else { a }),
        (a, b) => a.or(b),
    }
}

fn run_arm(
    arm: &str,
    case: &Case,
    optimizer: OptimizerKind,
    start: &ModelPackage,
    population: &SegmentedPopulation,
    key: &[u64],
) -> (Option<FitResult>, Spent, Option<String>) {
    let mut spent = Spent::default();
    let plain = |budget: usize| config(SaddleAuditRequest::default(), budget);
    let result = match arm {
        "no_reset" => fit(optimizer, start, population, &plain(BUDGET)),
        "audit_only" => fit(
            optimizer,
            start,
            population,
            &config(unit_reference(SaddlePolicy::Audit), BUDGET),
        ),
        "curvature_escape" => fit(
            optimizer,
            start,
            population,
            &config(unit_reference(SaddlePolicy::Escape), BUDGET),
        ),
        "chart_jitter" | "metric_ball" => {
            let first = fit(optimizer, start, population, &plain(BUDGET));
            if let Some(first) = &first {
                spent.add(first);
            }
            let mut incumbent = first;
            let mut stream = Stream::keyed(key);
            while spent.iterations < BUDGET {
                let Some(current) = &incumbent else { break };
                let at = package_at(case, current);
                let step: Vec<(CoordinateTarget, f64)> = if arm == "chart_jitter" {
                    case.structural
                        .iter()
                        .map(|id| {
                            (
                                CoordinateTarget::parameter(id.to_string()),
                                JITTER_SD * stream.normal(),
                            )
                        })
                        .collect()
                } else {
                    // Uniform in the unit-reference ball: z ~ N(0, I), r = Delta U^(1/d).
                    let chart = chart(&at);
                    let z: Vec<f64> = chart.iter().map(|_| stream.normal()).collect();
                    let length = f64::sqrt(z.iter().map(|v| v * v).sum::<f64>());
                    let radius = BALL_RADIUS
                        * mantra_types::math::powf(stream.uniform(), 1.0 / chart.len() as f64);
                    chart
                        .iter()
                        .zip(&z)
                        .map(|((target, scale), v)| (target.clone(), scale * radius * v / length))
                        .collect()
                };
                let candidate = fit(
                    optimizer,
                    &stepped(&at, &step),
                    population,
                    &plain(BUDGET - spent.iterations),
                );
                spent.restarts += 1;
                match &candidate {
                    Some(candidate) => spent.add(candidate),
                    // A restart that fails to fit spends one iteration, so the loop ends.
                    None => spent.iterations += 1,
                }
                incumbent = better(incumbent, candidate);
            }
            return (incumbent, spent, None);
        }
        "directional_baseline" => {
            let first = fit(
                optimizer,
                start,
                population,
                &config(unit_reference(SaddlePolicy::Audit), BUDGET),
            );
            let Some(first) = first else {
                return (None, spent, Some("the first fit failed".into()));
            };
            spent.add(&first);
            let audited = package_at(case, &first);
            let coordinates = {
                let plan = audited.compile().unwrap();
                plan.chart_coordinates(&plan.theta_blocks())
            };
            // The report's own coordinate, found in the plan it was read on.
            let target = |label: &str| {
                let found = coordinates.iter().find(|c| c.label == label);
                found.expect("an audited coordinate").target.clone()
            };
            let direction = first
                .saddle_audit
                .as_ref()
                .and_then(|report| report.audits.first())
                .and_then(|audit| audit.curvature.as_ref())
                .map(|curvature| {
                    curvature
                        .direction
                        .iter()
                        .map(|c| (target(&c.coordinate), DIRECTIONAL_STEP * c.value))
                        .collect::<Vec<_>>()
                });
            let Some(step) = direction else {
                return (
                    Some(first),
                    spent,
                    Some("no audit at the first exit: nothing to perturb".into()),
                );
            };
            if spent.iterations >= BUDGET {
                return (Some(first), spent, None);
            }
            spent.restarts += 1;
            let resumed = fit(
                optimizer,
                &stepped(&audited, &step),
                population,
                &plain(BUDGET - spent.iterations),
            );
            if let Some(resumed) = &resumed {
                spent.add(resumed);
            }
            // As the published method does, the estimate is the resumed fit's.
            return (resumed, spent, None);
        }
        other => panic!("unknown arm {other}"),
    };
    if let Some(result) = &result {
        spent.add(result);
    }
    (result, spent, None)
}

fn peak_resident_bytes() -> u64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: getrusage writes a rusage into the pointer it is given.
        let usage = unsafe {
            libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
            usage.assume_init()
        };
        let peak = usage.ru_maxrss as u64;
        // macOS reports bytes, Linux kilobytes.
        if cfg!(target_os = "macos") {
            peak
        } else {
            peak * 1024
        }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// One child: every start of one population of one case under one arm.
fn child(case: &Case, population_index: usize, arm: &str) -> Value {
    let started = Instant::now();
    let population = simulated_population(case, population_index);
    let (constructed, _) = constructed_start(case, &population);
    let mut starts = vec![("constructed", 0usize, constructed)];
    for index in 0..case.natural_starts {
        starts.push((
            "natural",
            index,
            natural_start(case, population_index, index),
        ));
    }
    let mut runs = Vec::new();
    for (stratum, index, start) in &starts {
        for optimizer in case.optimizers {
            let key = [
                2,
                population_index as u64,
                (*stratum == "natural") as u64,
                *index as u64,
                arm_key(arm),
                *optimizer as u64,
            ];
            let clock = Instant::now();
            let (result, spent, note) = run_arm(arm, case, *optimizer, start, &population, &key);
            runs.push(json!({
                "stratum": stratum,
                "start": index,
                "optimizer": optimizer.spec().name,
                "objective": result.as_ref().map(|r| r.objective),
                "converged": result.as_ref().map(|r| r.converged),
                "saddle_outcome": result.as_ref().and_then(|r| r.saddle_audit.as_ref()).map(|a| a.outcome.name()),
                "model": result.as_ref().map(|r| serde_json::to_value(&r.model).unwrap()),
                "iterations": spent.iterations,
                "objective_evaluations": spent.objective,
                "gradient_evaluations": spent.gradient,
                "metric_evaluations": spent.metric,
                "resets_attempted": spent.resets_attempted,
                "resets_accepted": spent.resets_accepted,
                "restarts": spent.restarts,
                "wall_seconds": clock.elapsed().as_secs_f64(),
                "note": note,
            }));
        }
    }
    json!({
        "case": case.name,
        "population": population_index,
        "arm": arm,
        "runs": runs,
        "wall_seconds": started.elapsed().as_secs_f64(),
        "peak_resident_bytes": peak_resident_bytes(),
    })
}

// ----------------------------------------------------------------------------------------------
// The parent: references, children, judgement.

/// Individual predictions at the fit's own conditional modes; `None` where the model cannot be
/// evaluated (a degenerate point a run ended at), which the judgement counts as a failure.
fn individual_predictions(
    package: &ModelPackage,
    population: &SegmentedPopulation,
) -> Option<Vec<f64>> {
    let evaluation = mantra_engine::evaluate_population(
        &package.compile().ok()?,
        population,
        &RuntimePolicy::default(),
    )
    .ok()?;
    Some(
        evaluation
            .subjects
            .iter()
            .flat_map(|subject| subject.predictions.iter().map(|p| p.prediction))
            .collect(),
    )
}

struct Reference {
    name: String,
    objective: f64,
    rates: Vec<f64>,
    predictions: Vec<f64>,
}

fn references(case: &Case, population: &SegmentedPopulation) -> Vec<Reference> {
    let full = package(case.full);
    let truth = (case.truth_rates)(&package(case.truth).scientific_model);
    let truth_values: Vec<(&str, f64)> = case
        .rates
        .iter()
        .copied()
        .zip(truth.iter().copied())
        .collect();
    let exchanged_values: Vec<(&str, f64)> = case
        .rates
        .iter()
        .zip(case.exchanged)
        .map(|(id, other)| {
            let index = case.rates.iter().position(|rate| rate == other).unwrap();
            (*id, truth[index])
        })
        .collect();
    let starts = [
        ("package start".to_string(), full.clone()),
        (
            "truth's rates".to_string(),
            with_values(&full, &truth_values),
        ),
        (
            "truth's rates exchanged".to_string(),
            with_values(&full, &exchanged_values),
        ),
    ];
    starts
        .iter()
        .filter_map(|(name, start)| {
            let result = fit(
                OptimizerKind::Rtr,
                start,
                population,
                &config(SaddleAuditRequest::default(), 1000),
            )?;
            let at = package_at(case, &result);
            Some(Reference {
                name: name.clone(),
                objective: result.objective,
                rates: case
                    .rates
                    .iter()
                    .map(|id| value(&result.model, id))
                    .collect(),
                predictions: individual_predictions(&at, population)?,
            })
        })
        .collect()
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

/// Whether a run reached a reference twin: the best reference objective, the rates of a reference
/// at it (in either order the symmetry allows), and that reference's predictions.
fn judge(case: &Case, run: &Value, refs: &[Reference], population: &SegmentedPopulation) -> Value {
    let best = refs
        .iter()
        .map(|r| r.objective)
        .fold(f64::INFINITY, f64::min);
    let Some(objective) = run["objective"].as_f64() else {
        return json!({"success": false, "reason": "no fit"});
    };
    let model: mantra_model::ScientificModel =
        serde_json::from_value(run["model"].clone()).unwrap();
    let rates: Vec<f64> = case.rates.iter().map(|id| value(&model, id)).collect();
    let objective_gap = relative(objective, best);
    let nearest = refs
        .iter()
        .filter(|r| relative(r.objective, best) <= OBJECTIVE_RELATIVE_TOLERANCE)
        .map(|r| {
            let gap = rates
                .iter()
                .zip(&r.rates)
                .map(|(a, b)| relative(*a, *b))
                .fold(0.0, f64::max);
            (r, gap)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));
    let Some((reference, rate_gap)) = nearest else {
        return json!({"success": false, "objective_gap": objective_gap});
    };
    let mut package = package(case.full);
    package.scientific_model = model;
    let Some(predictions) = individual_predictions(&package, population) else {
        return json!({
            "success": false,
            "objective_gap": objective_gap,
            "rate_gap": rate_gap,
            "reason": "the fitted point's predictions could not be evaluated",
        });
    };
    let prediction_gap = predictions
        .iter()
        .zip(&reference.predictions)
        .map(|(a, b)| relative(*a, *b))
        .fold(0.0, f64::max);
    json!({
        "success": objective_gap <= OBJECTIVE_RELATIVE_TOLERANCE
            && rate_gap <= RATE_RELATIVE_TOLERANCE
            && prediction_gap <= PREDICTION_RELATIVE_TOLERANCE,
        "objective_gap": objective_gap,
        "rate_gap": rate_gap,
        "prediction_gap": prediction_gap,
        "reference": reference.name,
    })
}

fn wilson(successes: usize, n: usize) -> [f64; 2] {
    if n == 0 {
        return [0.0, 1.0];
    }
    let z = 1.959_963_984_540_054_f64;
    let (s, n) = (successes as f64, n as f64);
    let p = s / n;
    let centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
    let half = z * f64::sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / (1.0 + z * z / n);
    [(centre - half).max(0.0), (centre + half).min(1.0)]
}

/// `--dry-run PATH`: one S3 population and two natural starts, written to `PATH` (never to the
/// study's reports), to check the whole pipeline before the hour the full design takes.
fn parent() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dry_run = args
        .iter()
        .position(|arg| arg == "--dry-run")
        .map(|index| PathBuf::from(&args[index + 1]));
    let mut report = json!({
        "schema": "mantra.validation.saddle-reset-comparison/v1",
        "mode": "full",
        "budget": BUDGET,
        "preregistration": {
            "objective_relative": OBJECTIVE_RELATIVE_TOLERANCE,
            "rate_relative": RATE_RELATIVE_TOLERANCE,
            "prediction_relative": PREDICTION_RELATIVE_TOLERANCE,
            "jitter_sd": JITTER_SD,
            "ball_radius": BALL_RADIUS,
            "directional_step": DIRECTIONAL_STEP,
            "population_seed": POPULATION_SEED,
            "arms": ARMS,
        },
    });
    evidence_provenance::stamp(&mut report, &root());
    let executable = std::env::current_exe().unwrap();
    let mut cases = Vec::new();
    let mut child_failures = Vec::new();
    let dry_case = Case {
        populations: 1,
        natural_starts: 2,
        ..S3
    };
    let selected: Vec<&Case> = if dry_run.is_some() {
        vec![&dry_case]
    } else {
        vec![&S3, &ODE]
    };
    for case in selected {
        let mut populations = Vec::new();
        let mut runs = Vec::new();
        let mut children = Vec::new();
        for index in 0..case.populations {
            let population = simulated_population(case, index);
            let refs = references(case, &population);
            let (_, tied) = constructed_start(case, &population);
            eprintln!("{} population {index}: tied {tied}", case.name);
            populations.push(json!({
                "index": index,
                "tied_fit": tied,
                "references": refs.iter().map(|r| json!({
                    "name": r.name, "objective": r.objective, "rates": r.rates,
                })).collect::<Vec<_>>(),
            }));
            for arm in ARMS {
                let mut command = std::process::Command::new(&executable);
                command.args(["--child", case.name, &index.to_string(), arm]);
                if dry_run.is_some() {
                    command.arg("--dry-run");
                }
                let output = command.output().unwrap();
                if !output.status.success() {
                    // Its runs are missing from every denominator: recorded, and the verifier
                    // requires there are none.
                    child_failures.push(json!({
                        "case": case.name,
                        "population": index,
                        "arm": arm,
                        "stderr": String::from_utf8_lossy(&output.stderr),
                    }));
                    eprintln!("  {arm}: child failed");
                    continue;
                }
                let child: Value = serde_json::from_slice(&output.stdout).unwrap();
                for run in child["runs"].as_array().unwrap() {
                    let mut run = run.clone();
                    run["judgement"] = judge(case, &run, &refs, &population);
                    run["arm"] = json!(arm);
                    run["population"] = json!(index);
                    run.as_object_mut().unwrap().remove("model");
                    runs.push(run);
                }
                children.push(json!({
                    "population": index,
                    "arm": arm,
                    "wall_seconds": child["wall_seconds"],
                    "peak_resident_bytes": child["peak_resident_bytes"],
                }));
                eprintln!("  {arm}: {:.1} s", child["wall_seconds"].as_f64().unwrap());
            }
        }
        // The summary per stratum, optimizer and arm.
        let mut summary = Vec::new();
        for stratum in ["constructed", "natural"] {
            for optimizer in case.optimizers {
                for arm in ARMS {
                    let selected: Vec<&Value> = runs
                        .iter()
                        .filter(|r| {
                            r["stratum"] == stratum
                                && r["optimizer"] == optimizer.spec().name
                                && r["arm"] == arm
                        })
                        .collect();
                    let n = selected.len();
                    let successes = selected
                        .iter()
                        .filter(|r| r["judgement"]["success"] == true)
                        .count();
                    let mean = |key: &str| {
                        selected.iter().filter_map(|r| r[key].as_f64()).sum::<f64>()
                            / n.max(1) as f64
                    };
                    let count = |predicate: &dyn Fn(&Value) -> bool| {
                        selected.iter().filter(|r| predicate(r)).count()
                    };
                    let peak = children
                        .iter()
                        .filter(|c| c["arm"] == arm)
                        .filter_map(|c| c["peak_resident_bytes"].as_u64())
                        .max()
                        .unwrap_or(0);
                    summary.push(json!({
                        "stratum": stratum,
                        "optimizer": optimizer.spec().name,
                        "arm": arm,
                        "runs": n,
                        "successes": successes,
                        "success_interval": wilson(successes, n),
                        "converged": count(&|r| r["converged"] == true),
                        "fit_failures": count(&|r| r["objective"].is_null()),
                        "negative_curvature_remains": count(&|r| r["saddle_outcome"] == "negative_curvature_remains"),
                        "resets_accepted": selected.iter().filter_map(|r| r["resets_accepted"].as_u64()).sum::<u64>(),
                        "mean_iterations": mean("iterations"),
                        "mean_objective_evaluations": mean("objective_evaluations"),
                        "mean_gradient_evaluations": mean("gradient_evaluations"),
                        "mean_metric_evaluations": mean("metric_evaluations"),
                        "mean_wall_seconds": mean("wall_seconds"),
                        "peak_resident_bytes": peak,
                    }));
                }
            }
        }
        cases.push(json!({
            "case": case.name,
            "populations": populations,
            "natural_starts": case.natural_starts,
            "optimizers": case.optimizers.iter().map(|o| o.spec().name).collect::<Vec<_>>(),
            "summary": summary,
            "children": children,
            "runs": runs,
        }));
    }
    report["cases"] = Value::Array(cases);
    report["child_failures"] = Value::Array(child_failures);
    if let Some(path) = dry_run {
        report["mode"] = json!("dry-run");
        std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
        println!("wrote {}", path.display());
        return;
    }
    let path = root().join("validation/saddle_reset/reports/comparison.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {}", path.display());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--child") {
        let mut case = case_named(&args[1]);
        let dry_case;
        if args.iter().any(|arg| arg == "--dry-run") {
            dry_case = Case {
                populations: 1,
                natural_starts: 2,
                ..S3
            };
            case = &dry_case;
        }
        let population: usize = args[2].parse().unwrap();
        let result = child(case, population, &args[3]);
        println!("{}", serde_json::to_string(&result).unwrap());
        return;
    }
    parent();
}
