//! Issue #425: what one item of each operation costs through the engine, through the kernel
//! program's back ends, and through the hand-lowered kernel of the #88 spike (the ceiling).
//!
//!     kernel_program_cost ROOT [--draws 16]
//!
//! An item is one subject at one latent vector. Writes one JSON object to stdout.

use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::kernel_program::compiled::{CompiledSteps, StepStatistics};
use mantra_engine::kernel_program::{
    FirstOrderProgram, GradientHessian, Pass, SecondOrderProgram, ValueProgram,
};
use mantra_engine::lane_passes::{observation_nll_joint_gradients, SubjectPass};
use mantra_engine::KeyedRng;
use mantra_exec::Axis;
use mantra_kernel_jit::Cranelift;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::DoseAdministration;
use serde_json::json;

// The spike's kernel, as it was measured: its own formatting and the platform's `exp` and `ln`.
#[rustfmt::skip]
#[allow(clippy::disallowed_methods, dead_code, clippy::all)]
#[path = "../../../validation/accelerator_spike/src/lowered.rs"]
mod lowered;

/// The spike's first-order carrier with the engine's elementary functions (`mantra_types::math`,
/// the pinned `libm`) in place of the platform's: the ceiling a native back end held to the
/// engine's bits could reach.
#[derive(Clone, Copy)]
struct DualPinned(lowered::Dual);

impl lowered::Scalar for DualPinned {
    fn leaf(v: f64, a: Option<usize>, b: Option<usize>, scale: f64) -> Self {
        Self(lowered::Dual::leaf(v, a, b, scale))
    }
    fn add(self, o: Self) -> Self {
        Self(self.0.add(o.0))
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0.sub(o.0))
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0.mul(o.0))
    }
    fn div(self, o: Self) -> Self {
        Self(self.0.div(o.0))
    }
    fn scale(self, s: f64) -> Self {
        Self(self.0.scale(s))
    }
    fn shift(self, s: f64) -> Self {
        Self(self.0.shift(s))
    }
    fn exp(self) -> Self {
        let v = mantra_types::math::exp(self.0.v);
        Self(lowered::Dual {
            v,
            d: std::array::from_fn(|i| v * self.0.d[i]),
        })
    }
    fn ln(self) -> Self {
        Self(lowered::Dual {
            v: mantra_types::math::ln(self.0.v),
            d: std::array::from_fn(|i| self.0.d[i] / self.0.v),
        })
    }
}

/// The value carrier with the engine's elementary functions; see [`DualPinned`].
#[derive(Clone, Copy)]
struct ValuePinned(f64);

impl lowered::Scalar for ValuePinned {
    fn leaf(v: f64, a: Option<usize>, b: Option<usize>, scale: f64) -> Self {
        Self(<f64 as lowered::Scalar>::leaf(v, a, b, scale))
    }
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0)
    }
    fn div(self, o: Self) -> Self {
        Self(self.0 / o.0)
    }
    fn scale(self, s: f64) -> Self {
        Self(self.0 * s)
    }
    fn shift(self, s: f64) -> Self {
        Self(self.0 + s)
    }
    fn exp(self) -> Self {
        Self(mantra_types::math::exp(self.0))
    }
    fn ln(self) -> Self {
        Self(mantra_types::math::ln(self.0))
    }
}

/// The spike's `simulate`, predictions only, with the engine's `exp`: operation for operation
/// `lowered::simulate` without its residual draw.
fn simulate_pinned(time: &[f64], value: &[f64], kind: &[i32], eta: &[f64], par: &[f64]) -> f64 {
    use mantra_types::math::exp;
    let (cl, v, ka) = (
        exp(par[0] + eta[0]),
        exp(par[1] + eta[1]),
        exp(par[2] + eta[2]),
    );
    let k = cl / v;
    let gain = ka / (ka - k);
    let (mut depot, mut central, mut t, mut sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for r in 0..time.len() {
        let dt = time[r] - t;
        if dt > 0.0 {
            let (ed, ek) = (exp(ka * (-dt)), exp(k * (-dt)));
            central = central * ek + depot * gain * (ek - ed);
            depot *= ed;
            t = time[r];
        }
        if kind[r] == 1 {
            depot += value[r];
        } else {
            sum += central / v;
        }
    }
    sum
}

/// One first-order pass's result: the observation term and its joint gradient.
type FirstOrderPass = Pass<(f64, Vec<f64>)>;

const MODEL: &str = "validation/large_scale/fixtures/sparse_multidose_study.model.json";
const EVENTS: &str = "validation/large_scale/fixtures/sparse_multidose_study.events.json";
const Q: usize = 3;

/// The flat columns of the hand-lowered kernel, for the one form it was written for.
struct Packed {
    time: Vec<f64>,
    value: Vec<f64>,
    kind: Vec<i32>,
    offsets: Vec<usize>,
    /// `[ln CL, ln V, ln Ka, sigma_add, sigma_prop]`.
    par: Vec<f64>,
}

fn pack(plan: &ExecutableModelPlan, subjects: &[SubjectEvents]) -> Packed {
    let fixed = plan.fixed_parameter_values();
    let residual = plan.residual_parameter_values();
    assert_eq!((fixed.len(), residual.len()), (3, 2), "the spike's form");
    let mut par: Vec<f64> = fixed
        .iter()
        .map(|(_, value)| mantra_types::math::ln(*value))
        .collect();
    par.extend(residual.iter().map(|(_, value)| *value));
    let (mut time, mut value, mut kind, mut offsets) = (vec![], vec![], vec![], vec![0]);
    for subject in subjects {
        for record in &subject.events {
            match &record.event {
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(amount),
                    ..
                } => {
                    kind.push(1);
                    value.push(*amount);
                }
                EventKind::Observation { value: observed } => {
                    kind.push(0);
                    value.push(*observed);
                }
                other => panic!("record kind outside the spike's form: {other:?}"),
            }
            time.push(record.time);
        }
        offsets.push(time.len());
    }
    Packed {
        time,
        value,
        kind,
        offsets,
        par,
    }
}

/// What the compiled steps cost and did: `compiled` is the statistics after the untimed run
/// that compiled the arms, `after` the statistics after the timed run.
fn jit_report(compiled: &StepStatistics, after: &StepStatistics) -> serde_json::Value {
    json!({
        "arms": after.paths,
        "compile_seconds": after.compile_seconds,
        "refused": after.refused,
        "timed_steps_compiled": after.compiled_steps - compiled.compiled_steps,
        "timed_steps_by_the_engine": after.engine_steps - compiled.engine_steps,
        "timed_steps_on_kept_factors": after.factors_reused - compiled.factors_reused,
    })
}

fn seconds<R>(work: impl FnOnce() -> R) -> (f64, R) {
    let start = Instant::now();
    let result = work();
    (start.elapsed().as_secs_f64(), result)
}

/// Which of the repository's compiling packages have a program for each operation, and why the
/// others have none: the plan-level answer (a subject's stream can still be the per-subject
/// function's).
fn breadth(root: &Path) -> serde_json::Value {
    let solver = RuntimePolicy::default().generic_ode_solver;
    let mut directories: Vec<_> = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"))
        .chain(std::iter::once(root.join("fixtures")))
        .filter(|directory| directory.is_dir())
        .collect();
    directories.sort();
    let mut models = 0;
    let mut kernels = std::collections::BTreeMap::<String, usize>::new();
    let mut operations = [
        (
            "value_and_simulation",
            0usize,
            std::collections::BTreeMap::<String, usize>::new(),
        ),
        ("first_order", 0, Default::default()),
        ("second_order", 0, Default::default()),
    ];
    for directory in directories {
        let mut paths: Vec<_> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.to_string_lossy().ends_with(".model.json"))
            .collect();
        paths.sort();
        for path in paths {
            let Some(plan) = load_model_package(&std::fs::read(&path).unwrap())
                .ok()
                .and_then(|loaded| loaded.package.compile().ok())
            else {
                continue;
            };
            models += 1;
            *kernels
                .entry(plan.kernel.kind_name().to_string())
                .or_default() += 1;
            let q = plan.eta_ids.len();
            let refusals = [
                ValueProgram::new(&plan, solver).err(),
                FirstOrderProgram::new(&plan, q, solver).err(),
                SecondOrderProgram::new(&plan, q, solver).err(),
            ];
            for ((_, covered, refused), refusal) in operations.iter_mut().zip(refusals) {
                match refusal {
                    None => *covered += 1,
                    Some(refusal) => {
                        *refused.entry(refusal.category().to_string()).or_default() += 1
                    }
                }
            }
        }
    }
    json!({
        "models": models,
        "kernels": kernels,
        "operations": operations
            .into_iter()
            .map(|(name, covered, refused)| (name.to_string(), json!({"in_program": covered, "refused": refused})))
            .collect::<serde_json::Map<_, _>>(),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = Path::new(args.get(1).expect("ROOT"));
    let option = |name: &str| {
        args.iter()
            .position(|arg| arg == name)
            .and_then(|at| args.get(at + 1))
    };
    if args.iter().any(|arg| arg == "--breadth") {
        println!("{}", breadth(root));
        return;
    }
    let draws: usize = option("--draws").map_or(16, |d| d.parse().unwrap());
    let threads: usize = option("--threads").map_or(1, |d| d.parse().unwrap());

    let plan = load_model_package(&std::fs::read(root.join(MODEL)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(&std::fs::read(root.join(EVENTS)).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let subjects = &population.subjects;
    let solver = RuntimePolicy::default().generic_ode_solver;
    let packed = pack(&plan, subjects);

    // Items in subject-major order: `draws` latent vectors per subject on its keyed stream.
    let sd = [0.3, 0.2, 0.2];
    let mut eta = Vec::with_capacity(subjects.len() * draws * Q);
    for subject in subjects {
        let mut rng = KeyedRng::new(425, None, 0, &subject.subject.0, "kernel_program_cost");
        for _ in 0..draws {
            eta.extend(sd.iter().map(|scale| scale * rng.sample_standard_normal()));
        }
    }
    let items = subjects.len() * draws;
    let point = |item: usize| &eta[item * Q..(item + 1) * Q];

    let (engine_seconds, engine) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                mantra_engine::observation_nll_joint_gradient(
                    &plan,
                    &subjects[item / draws],
                    point(item),
                    solver,
                )
                .unwrap()
            })
        })
        .unwrap()
    });

    let mut lanes = serde_json::Map::new();
    for width in [2usize, 4, 8] {
        let (lane_seconds, in_lanes) = seconds(|| {
            mantra_engine::prepared::region(subjects, Some(threads), || {
                let mut in_lanes = 0;
                for draw in 0..draws {
                    let passes: Vec<SubjectPass<'_>> = subjects
                        .iter()
                        .enumerate()
                        .map(|(s, subject)| SubjectPass {
                            model: &plan,
                            subject,
                            eta: point(s * draws + draw),
                        })
                        .collect();
                    let batch = observation_nll_joint_gradients(subjects, &passes, width, solver);
                    in_lanes += batch.in_lanes;
                    for (s, result) in batch.results.into_iter().enumerate() {
                        let (value, gradient) = result.unwrap();
                        let reference = &engine[s * draws + draw];
                        assert_eq!(value.to_bits(), reference.0.to_bits());
                        assert!(gradient
                            .iter()
                            .zip(&reference.1)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
                in_lanes
            })
            .unwrap()
        });
        lanes.insert(
            width.to_string(),
            json!({"seconds": lane_seconds, "in_lanes": in_lanes}),
        );
    }

    let program = FirstOrderProgram::new(&plan, Q, solver).expect("the plan has a program");
    let subject_programs: Vec<_> = subjects
        .iter()
        .map(|subject| program.subject(subject).expect("the subject has a program"))
        .collect();
    let first_pass = |program: &FirstOrderProgram| {
        seconds(|| {
            mantra_engine::prepared::region(subjects, Some(threads), || {
                mantra_exec::map_indexed(Axis::Subject, subjects.len(), |s| {
                    let mut subject_program = subject_programs[s].clone();
                    (0..draws)
                        .map(|draw| {
                            program.observation_nll_joint_gradient(
                                &mut subject_program,
                                &subjects[s],
                                point(s * draws + draw),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            })
            .unwrap()
        })
    };
    // Every pass against the engine's, bit for bit; returns how many ran in the program.
    let first_check = |passes: Vec<Vec<FirstOrderPass>>| {
        let mut in_program = 0;
        for (item, pass) in passes.into_iter().flatten().enumerate() {
            in_program += usize::from(pass.in_program);
            let (value, gradient) = pass.result.unwrap();
            assert_eq!(value.to_bits(), engine[item].0.to_bits(), "item {item}");
            assert!(
                gradient
                    .iter()
                    .zip(&engine[item].1)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "item {item}"
            );
        }
        in_program
    };
    let (fused_seconds, fused) = first_pass(&program);
    let fused_in_program = first_check(fused);
    // The same program with its steps compiled. The first run compiles the arms it meets and
    // is not timed; its statistics are the compile cost.
    let first_steps = CompiledSteps::new(&Cranelift);
    let jit_program = FirstOrderProgram::new(&plan, Q, solver)
        .expect("the plan has a program")
        .with_compiled_steps(&first_steps);
    assert_eq!(first_check(first_pass(&jit_program).1), items);
    let first_compile = first_steps.statistics();
    let (jit_seconds, jit) = first_pass(&jit_program);
    assert_eq!(first_check(jit), items);
    let first_jit = jit_report(&first_compile, &first_steps.statistics());

    let (ceiling_seconds, ceiling) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                let (a, b) = (
                    packed.offsets[item / draws],
                    packed.offsets[item / draws + 1],
                );
                let dual: lowered::Dual = lowered::subject_nll(
                    &packed.time[a..b],
                    &packed.value[a..b],
                    &packed.kind[a..b],
                    point(item),
                    &packed.par,
                );
                (dual.v, dual.d)
            })
        })
        .unwrap()
    });
    let (pinned_ceiling_seconds, _) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                let (a, b) = (
                    packed.offsets[item / draws],
                    packed.offsets[item / draws + 1],
                );
                let dual: DualPinned = lowered::subject_nll(
                    &packed.time[a..b],
                    &packed.value[a..b],
                    &packed.kind[a..b],
                    point(item),
                    &packed.par,
                );
                (dual.0.v, dual.0.d)
            })
        })
        .unwrap()
    });
    let ceiling_error = engine
        .iter()
        .zip(&ceiling)
        .map(|(engine, ceiling)| ((engine.0 - ceiling.0) / engine.0).abs())
        .fold(0.0, f64::max);

    // The observation term alone, and the predictions alone.
    let value_program = ValueProgram::new(&plan, solver).expect("the plan has a program");
    let value_programs: Vec<_> = subjects
        .iter()
        .map(|subject| {
            value_program
                .subject(subject)
                .expect("the subject has a program")
        })
        .collect();
    let (value_engine_seconds, value_engine) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                mantra_engine::observation_nll_at_eta(
                    &plan,
                    &subjects[item / draws],
                    point(item),
                    solver,
                )
                .unwrap()
            })
        })
        .unwrap()
    });
    let value_pass = |value_program: &ValueProgram| {
        seconds(|| {
            mantra_engine::prepared::region(subjects, Some(threads), || {
                mantra_exec::map_indexed(Axis::Subject, subjects.len(), |s| {
                    let mut subject_program = value_programs[s].clone();
                    (0..draws)
                        .map(|draw| {
                            value_program.observation_nll(
                                &mut subject_program,
                                &subjects[s],
                                point(s * draws + draw),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            })
            .unwrap()
        })
    };
    let value_check = |passes: Vec<Vec<Pass<f64>>>| {
        let mut in_program = 0;
        for (item, pass) in passes.into_iter().flatten().enumerate() {
            in_program += usize::from(pass.in_program);
            assert_eq!(pass.result.unwrap().to_bits(), value_engine[item].to_bits());
        }
        in_program
    };
    let (value_fused_seconds, value_fused) = value_pass(&value_program);
    let value_in_program = value_check(value_fused);
    let value_steps = CompiledSteps::new(&Cranelift);
    let value_jit_program = ValueProgram::new(&plan, solver)
        .expect("the plan has a program")
        .with_compiled_steps(&value_steps);
    assert_eq!(value_check(value_pass(&value_jit_program).1), items);
    let value_compile = value_steps.statistics();
    let (value_jit_seconds, value_jit) = value_pass(&value_jit_program);
    assert_eq!(value_check(value_jit), items);
    let value_jit_report = jit_report(&value_compile, &value_steps.statistics());
    let (value_ceiling_seconds, _) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                let (a, b) = (
                    packed.offsets[item / draws],
                    packed.offsets[item / draws + 1],
                );
                lowered::subject_nll::<f64>(
                    &packed.time[a..b],
                    &packed.value[a..b],
                    &packed.kind[a..b],
                    point(item),
                    &packed.par,
                )
            })
        })
        .unwrap()
    });

    let (value_pinned_ceiling_seconds, _) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                let (a, b) = (
                    packed.offsets[item / draws],
                    packed.offsets[item / draws + 1],
                );
                lowered::subject_nll::<ValuePinned>(
                    &packed.time[a..b],
                    &packed.value[a..b],
                    &packed.kind[a..b],
                    point(item),
                    &packed.par,
                )
                .0
            })
        })
        .unwrap()
    });

    let (simulation_engine_seconds, simulation_engine) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                mantra_engine::simulate_subject(&plan, &subjects[item / draws], point(item), solver)
                    .unwrap()
                    .iter()
                    .map(|row| row.prediction)
                    .sum::<f64>()
            })
        })
        .unwrap()
    });
    let simulation_pass = |value_program: &ValueProgram| {
        seconds(|| {
            mantra_engine::prepared::region(subjects, Some(threads), || {
                mantra_exec::map_indexed(Axis::Subject, subjects.len(), |s| {
                    let mut subject_program = value_programs[s].clone();
                    let mut predictions = Vec::new();
                    (0..draws)
                        .map(|draw| {
                            let pass = value_program.simulate(
                                &mut subject_program,
                                &subjects[s],
                                point(s * draws + draw),
                                &mut predictions,
                            );
                            pass.result.unwrap();
                            (pass.in_program, predictions.iter().sum::<f64>())
                        })
                        .collect::<Vec<_>>()
                })
            })
            .unwrap()
        })
    };
    let simulation_check = |passes: Vec<Vec<(bool, f64)>>| {
        let mut count = 0;
        for (item, (in_program, sum)) in passes.into_iter().flatten().enumerate() {
            count += usize::from(in_program);
            assert_eq!(sum.to_bits(), simulation_engine[item].to_bits());
        }
        count
    };
    let (simulation_fused_seconds, simulation_fused) = simulation_pass(&value_program);
    let simulation_in_program = simulation_check(simulation_fused);
    // The arms are compiled already: the value program's steps are the simulation's.
    let simulation_before = value_steps.statistics();
    let (simulation_jit_seconds, simulation_jit) = simulation_pass(&value_jit_program);
    assert_eq!(simulation_check(simulation_jit), items);
    let simulation_jit_report = jit_report(&simulation_before, &value_steps.statistics());
    let (simulation_ceiling_seconds, _) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Subject, subjects.len(), |s| {
                let (a, b) = (packed.offsets[s], packed.offsets[s + 1]);
                let eps = vec![0.0; b - a];
                let (mut pred, mut sim) = (vec![0.0; b - a], vec![0.0; b - a]);
                (0..draws)
                    .map(|draw| {
                        lowered::simulate(
                            &packed.time[a..b],
                            &packed.value[a..b],
                            &packed.kind[a..b],
                            point(s * draws + draw),
                            &packed.par,
                            &eps,
                            &mut pred,
                            &mut sim,
                        );
                        pred.iter().sum::<f64>()
                    })
                    .sum::<f64>()
            })
        })
        .unwrap()
    });

    let (simulation_pinned_ceiling_seconds, _) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, items, |item| {
                let (a, b) = (
                    packed.offsets[item / draws],
                    packed.offsets[item / draws + 1],
                );
                simulate_pinned(
                    &packed.time[a..b],
                    &packed.value[a..b],
                    &packed.kind[a..b],
                    point(item),
                    &packed.par,
                )
            })
        })
        .unwrap()
    });

    let second_items = items.min(subjects.len() * 16);
    let (second_engine_seconds, second_engine) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, second_items, |item| {
                let per_subject = second_items / subjects.len();
                let (s, draw) = (item / per_subject, item % per_subject);
                mantra_engine::observation_nll_joint_gradient_hessian(
                    &plan,
                    &subjects[s],
                    point(s * draws + draw),
                    solver,
                )
                .unwrap()
            })
        })
        .unwrap()
    });
    let second_program = SecondOrderProgram::new(&plan, Q, solver).expect("the plan has a program");
    let second_pass = |second_program: &SecondOrderProgram| {
        seconds(|| {
            mantra_engine::prepared::region(subjects, Some(threads), || {
                mantra_exec::map_indexed(Axis::Subject, subjects.len(), |s| {
                    let mut subject_program = subject_programs[s].clone();
                    (0..second_items / subjects.len())
                        .map(|draw| {
                            second_program.observation_nll_joint_gradient_hessian(
                                &mut subject_program,
                                &subjects[s],
                                point(s * draws + draw),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            })
            .unwrap()
        })
    };
    let second_check = |passes: Vec<Vec<Pass<GradientHessian>>>| {
        let mut in_program = 0;
        for (s, passes) in passes.into_iter().enumerate() {
            for (draw, pass) in passes.into_iter().enumerate() {
                in_program += usize::from(pass.in_program);
                let (value, gradient, hessian) = pass.result.unwrap();
                let engine = &second_engine[s * (second_items / subjects.len()) + draw];
                assert_eq!(value.to_bits(), engine.0.to_bits());
                assert!(gradient
                    .iter()
                    .chain(hessian.iter().flatten())
                    .zip(engine.1.iter().chain(engine.2.iter().flatten()))
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        in_program
    };
    let (second_fused_seconds, second_fused) = second_pass(&second_program);
    let second_in_program = second_check(second_fused);
    let second_steps = CompiledSteps::new(&Cranelift);
    let second_jit_program = SecondOrderProgram::new(&plan, Q, solver)
        .expect("the plan has a program")
        .with_compiled_steps(&second_steps);
    assert_eq!(
        second_check(second_pass(&second_jit_program).1),
        second_items
    );
    let second_compile = second_steps.statistics();
    let (second_jit_seconds, second_jit) = second_pass(&second_jit_program);
    assert_eq!(second_check(second_jit), second_items);
    let second_jit_report = jit_report(&second_compile, &second_steps.statistics());
    let (second_ceiling_seconds, _) = seconds(|| {
        mantra_engine::prepared::region(subjects, Some(threads), || {
            mantra_exec::map_indexed(Axis::Draw, second_items, |item| {
                let (a, b) = (
                    packed.offsets[item / draws],
                    packed.offsets[item / draws + 1],
                );
                let dual: lowered::Dual2 = lowered::subject_nll(
                    &packed.time[a..b],
                    &packed.value[a..b],
                    &packed.kind[a..b],
                    point(item),
                    &packed.par,
                );
                dual.v
            })
        })
        .unwrap()
    });

    println!(
        "{}",
        json!({
            "items": items,
            "records": packed.time.len(),
            "threads": threads,
            "first_order": {
                "engine_seconds": engine_seconds,
                "engine_lanes": lanes,
                "fused_seconds": fused_seconds,
                "jit_seconds": jit_seconds,
                "jit": first_jit,
                "fused_in_program": fused_in_program,
                "ceiling_seconds": ceiling_seconds,
                "pinned_ceiling_seconds": pinned_ceiling_seconds,
                "ceiling_largest_relative_value_error": ceiling_error,
            },
            "value": {
                "engine_seconds": value_engine_seconds,
                "fused_seconds": value_fused_seconds,
                "jit_seconds": value_jit_seconds,
                "jit": value_jit_report,
                "fused_in_program": value_in_program,
                "ceiling_seconds": value_ceiling_seconds,
                "pinned_ceiling_seconds": value_pinned_ceiling_seconds,
            },
            "second_order": {
                "items": second_items,
                "engine_seconds": second_engine_seconds,
                "fused_seconds": second_fused_seconds,
                "jit_seconds": second_jit_seconds,
                "jit": second_jit_report,
                "fused_in_program": second_in_program,
                "ceiling_seconds": second_ceiling_seconds,
            },
            "simulation": {
                "engine_seconds": simulation_engine_seconds,
                "fused_seconds": simulation_fused_seconds,
                "jit_seconds": simulation_jit_seconds,
                "jit": simulation_jit_report,
                "fused_in_program": simulation_in_program,
                "ceiling_seconds": simulation_ceiling_seconds,
                "pinned_ceiling_seconds": simulation_pinned_ceiling_seconds,
            },
        })
    );
}
