//! SCRATCH, never committed. `rodas4_static_bdf` against `bdf` at the same error, one thread,
//! compiled programs in force for both. Each model is solved at points whose positive parameters
//! are drawn around the package's; the error is against `bdf` at `rtol 1e-12`, as a share of the
//! largest value each endpoint takes at the point.
//!
//! `zz_scratch_static_order_cost [--time] [--points N] [--repeats N] STEM ...`
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_engine::{simulate_subject, telemetry};
use mantra_engine::kernel_program::compiled::{ProgramBackend, RunnableProgram};
use mantra_kernel_jit::Cranelift;
use mantra_model::lanes::recorded::{ScalarOp, ScalarProgram};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GenericOdeTolerances,
};

const STATIC: GenericOdeSolverMethod = GenericOdeSolverMethod::Rodas4StaticBdf;
const BDF: GenericOdeSolverMethod = GenericOdeSolverMethod::Bdf;
const RTOLS: [f64; 7] = [1e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6];

fn policy(method: GenericOdeSolverMethod, rtol: f64) -> GenericOdeSolverPolicy {
    let default = GenericOdeTolerances::default();
    GenericOdeSolverPolicy {
        value_only: method,
        backend: GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            rtol,
            atol: default.atol * (rtol / default.rtol),
            step_budget: 1_000_000,
            ..default
        },
        ..GenericOdeSolverPolicy::default()
    }
}

/// Cranelift, saying the size of each larger program and what compiling it took.
struct Told;

impl ProgramBackend for Told {
    fn name(&self) -> &'static str {
        Cranelift.name()
    }
    fn compile(&self, program: &ScalarProgram) -> Result<Box<dyn RunnableProgram>, String> {
        let begun = Instant::now();
        let made = Cranelift.compile(program);
        if program.inputs > 20 || program.ops.len() > 300 {
            let calls = program.ops.iter().filter(|op| matches!(op, ScalarOp::Exp(_) | ScalarOp::Ln(_) | ScalarOp::Host { .. } | ScalarOp::HostTest { .. })).count();
            println!("  program: {} inputs, {} operations, {calls} calls, {} guards, {} outputs; {:.0} ms; {}", program.inputs, program.ops.len(), program.guards(), program.outputs.len(), 1e3 * begun.elapsed().as_secs_f64(), made.as_ref().err().map_or("made", |e| e.as_str()));
        }
        made
    }
}

fn normal(seed: &mut u64) -> f64 {
    let mut uniform = || {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let (a, b) = (uniform().max(1e-300), uniform());
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

type Rows = Vec<(String, f64)>;

fn solve(plan: &ExecutableModelPlan, subject: &SubjectEvents, s: GenericOdeSolverPolicy) -> Option<Rows> {
    let eta = vec![0.0; plan.eta_dimension()];
    match simulate_subject(plan, subject, &eta, s) {
        Ok(rows) => Some(rows.iter().map(|r| (format!("{:?}", r.endpoint), r.prediction)).collect()),
        Err(error) => {
            eprintln!("    failed: {error}");
            None
        }
    }
}

fn error(rows: &Rows, reference: &Rows) -> f64 {
    let mut scale: BTreeMap<&str, f64> = BTreeMap::new();
    for (endpoint, value) in reference {
        let size = scale.entry(endpoint).or_default();
        *size = size.max(value.abs());
    }
    rows.iter().zip(reference).fold(0.0, |most, ((endpoint, a), (_, b))| {
        most.max((a - b).abs() / scale[endpoint.as_str()].max(1e-300))
    })
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let (mut time, mut points, mut repeats, mut stems) = (false, 32usize, 5usize, Vec::new());
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--time" => time = true,
            "--points" => points = arguments.next().unwrap().parse().unwrap(),
            "--repeats" => repeats = arguments.next().unwrap().parse().unwrap(),
            _ => stems.push(argument),
        }
    }
    for stem in &stems {
        let read = |suffix: &str| std::fs::read(format!("{stem}.{suffix}.json")).unwrap();
        let package: serde_json::Value = serde_json::from_slice(&read("model")).unwrap();
        let events = load_event_document(&read("events")).unwrap();
        let subject = compile_event_document(&events.document).unwrap().subjects.remove(0);
        let mut seed = 483;
        let plans: Vec<ExecutableModelPlan> = (0..points)
            .map(|_| {
                let mut drawn = package.clone();
                let parameters = drawn["scientific_model"]["parameters"].as_array_mut().unwrap();
                for parameter in parameters {
                    let z = normal(&mut seed);
                    let value = parameter["value"].as_f64().unwrap();
                    if value > 0.0 && parameter["role"] == "structural" {
                        parameter["value"] = (value * (0.3 * z).exp()).into();
                    }
                }
                let bytes = serde_json::to_vec(&drawn).unwrap();
                load_model_package(&bytes).unwrap().package.compile().unwrap()
            })
            .collect();
        println!("{stem}: {points} points");
        TapePrograms::new(Arc::new(Told)).run(|| {
            let reference: Vec<Option<Rows>> =
                plans.iter().map(|p| solve(p, &subject, policy(BDF, 1e-12))).collect();
            let judge = |method, rtol| {
                let mut errors = Vec::new();
                let (_, recorder) = telemetry::record(|| {
                    for (plan, reference) in plans.iter().zip(&reference) {
                        let Some(reference) = reference else { continue };
                        errors.push(
                            solve(plan, &subject, policy(method, rtol))
                                .map_or(f64::INFINITY, |rows| error(&rows, reference)),
                        );
                    }
                });
                errors.sort_by(f64::total_cmp);
                let returned = recorder.snapshot().static_order;
                (errors[errors.len() / 2], errors[errors.len() - 1], returned)
            };
            let solved = reference.iter().flatten().count();
            let (median, most, _) = judge(BDF, 1e-8);
            println!("  reference solved {solved}/{points}");
            println!("  bdf               1.0e-8  median {median:.2e}  largest {most:.2e}");
            let mut equal = None;
            for rtol in RTOLS {
                let (m, l, returned) = judge(STATIC, rtol);
                let returned = returned.map(|s| (s.solves, s.returned_to_bdf));
                println!("  rodas4_static_bdf {rtol:.1e}  median {m:.2e}  largest {l:.2e}  {returned:?}");
                if m <= median && l <= most {
                    equal = Some(rtol);
                }
            }
            let mut distinct: Vec<u64> = reference.iter().flatten()
                .map(|rows| rows.last().unwrap().1.to_bits()).collect();
            distinct.sort_unstable();
            distinct.dedup();
            println!("  distinct points {}", distinct.len());
            println!("  loosest rtol tried with both errors no larger than bdf's: {equal:?}");
            if !time {
                return;
            }
            let seconds = |method, rtol| {
                let begun = Instant::now();
                for plan in &plans {
                    black_box(solve(plan, &subject, policy(method, rtol)));
                }
                begun.elapsed().as_secs_f64()
            };
            // The tolerance the probe's processor form was timed at, by its own rule of equal error.
            let probe = [("tmdd-4", 9.349235e-8), ("cascade-25", 4.970574e-8), ("binding-22", 8.276545e-8)];
            let probe = probe.iter().find(|(name, _)| stem.ends_with(name)).map_or(1e-8, |p| p.1);
            let arms = [(BDF, 1e-8), (STATIC, 1e-8), (STATIC, equal.unwrap_or(1e-8)), (STATIC, probe)];
            let mut least = [f64::INFINITY; 4];
            for _ in 0..repeats {
                for (least, (method, rtol)) in least.iter_mut().zip(arms) {
                    *least = least.min(seconds(method, rtol));
                }
            }
            if plans[0].generic_ode_affine_state().is_some_and(|a| a.form().is_some()) {
                let default = GenericOdeSolverPolicy::default();
                let mut least = f64::INFINITY;
                for _ in 0..repeats {
                    let begun = Instant::now();
                    for plan in &plans {
                        black_box(solve(plan, &subject, default));
                    }
                    least = least.min(begun.elapsed().as_secs_f64());
                }
                println!("  affine: the default matrix exponential takes {least:.4} s");
            }
            println!(
                "  seconds: bdf {:.4}, static at 1e-8 {:.4} ({:.2}x), at equal error {:.4} ({:.2}x)",
                least[0], least[1], least[0] / least[1], least[2], least[0] / least[2]
            );
            println!("  at the probe's rtol {probe:.2e}: {:.4} ({:.2}x)", least[3], least[0] / least[3]);
        });
    }
}
