//! The go/no-go measurement for `generic_ode` in lanes (issue #17, stage 5).
//!
//! Nothing here runs an ODE in lanes. It measures, on the scalar production steppers, the three
//! numbers the plan fixed thresholds for before any of them existed:
//!
//! - **The precondition.** A lane ODE would be the repository's own Rosenbrock stepper (`rodas4`
//!   at value order, `rodas4_jet` above it), because a diffsol stepper cannot be laned. So the
//!   scalar Rosenbrock stepper has to be close to the shipped default first: its wall time at the
//!   tolerance where it is as accurate as the default at the default tolerance, over the default's.
//! - **Utilisation.** Lanes that keep their own step size finish a stretch of records in different
//!   numbers of step attempts, and a lane pass runs until its slowest lane is done. From the step
//!   attempts each lane makes alone (`mantra_engine::step_trace::traced`), `U` is the share of lane
//!   slots that do work, at three places a lane pass could wait for its lanes: every record, every
//!   run between two doses, or only the end of the stream.
//! - **Lockstep waste.** One step size for every lane is the stacked system. With one thread per
//!   lane and every attempt's error norm exchanged for the lanes' combined norm
//!   (`step_trace::under_shared_error`), the production stage code takes that shared sequence; `W`
//!   is its lane slots over the attempts the lanes make alone.
//!
//! - **The lane speedup of a stage.** A stage of the stepper is mostly evaluations of the model's
//!   compiled right-hand side. `sigma(L)` is the time of `L` scalar walks of that tape over the time
//!   of one walk of it on the lane form of the same carrier
//!   (`ExecutableModelPlan::ode_tape_forward_in_lanes`), which returns the scalar walks' bits. It
//!   leaves out the stage's linear solve.
//!
//! Lane groups: the nodes of one subject's adaptive Gauss-Hermite grid at the subject's mode (the
//! random-effect lanes of one subject), and subjects in order of record count at their modes.
//!
//! Writes `validation/execution/reports/ode_gate.json`. Run it on an idle machine.

#[path = "support/agq_models.rs"]
mod agq_models;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use mantra_data::{
    compile_event_document, compile_events, load_event_document, DoseAdministration, EventKind,
    EventRecord, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::covariates::{bind_series_backed_covariates, bind_subject_covariates};
use mantra_engine::step_trace::{self, RunTrace};
use mantra_engine::{
    conditional_nll_gradient_hessian, evaluate_population, simulate_subject,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::lanes::{LaneCarrier, Laned};
use mantra_model::{
    load_model_package, AgqRule, DualNumber, ExecutableModelPlan, FirstOrderFixed,
    GenericOdeSolverMethod, GenericOdeSolverPolicy, GenericOdeTolerances, GradingPolicy,
    HigherOrderDual, QuadratureGrid, RuntimePolicy, SecondOrderFixed,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const LANES: [usize; 3] = [2, 4, 8];
const NODES_PER_DIMENSION: usize = 3;
/// The tolerances the Rosenbrock stepper is timed at, loosest first; `atol = rtol / 100`, the
/// ratio of the defaults.
const LADDER: [f64; 7] = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10];
/// The tolerances a reference is tried at, tightest first: the first at which a stepper reaches the
/// end of every subject within its step budget.
const REFERENCE_RTOLS: [f64; 3] = [1e-12, 1e-11, 1e-10];
const ORDERS: [&str; 4] = ["value", "first", "second", "fourth"];

/// The thresholds of the plan, fixed on 2026-10-06 before any of this was measured.
const PRECONDITION_RATIO: f64 = 1.25;
const UTILISATION_FLOOR: f64 = 0.70;
const PRODUCT_FLOOR: f64 = 1.5;
const FIXTURE_SHARE: f64 = 2.0 / 3.0;
const LOCKSTEP_WASTE_CEILING: f64 = 1.25;

struct Fixture {
    name: &'static str,
    source: &'static str,
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
}

impl Fixture {
    /// Each subject's plan with its covariates bound: the passes above the value pass leave the
    /// binding to their caller.
    fn plans(&self) -> Vec<ExecutableModelPlan> {
        self.population
            .subjects
            .iter()
            .map(|subject| {
                bind_subject_covariates(&self.plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| self.plan.clone())
            })
            .collect()
    }
}

fn from_files(root: &Path, name: &'static str, model: &'static str, events: &str) -> Fixture {
    let plan = load_model_package(&fs::read(root.join(model)).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let document = load_event_document(&fs::read(root.join(events)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    Fixture {
        name,
        source: model,
        plan,
        population,
    }
}

/// Target-mediated disposition with fast binding: the ligand binds its receptor at about 2,000/h
/// at the dose and is eliminated at 0.05/h, so the fast and slow rates are four orders apart.
fn stiff_binding() -> Fixture {
    let (package, population) = stiff_binding_documents();
    Fixture {
        name: "stiff binding",
        source: "built in the example: target-mediated disposition, 16 subjects",
        plan: load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap(),
        population,
    }
}

fn stiff_binding_documents() -> (Value, SegmentedPopulation) {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let mul = |args: Vec<Value>| json!({"op": "multiply", "args": args});
    let sub = |left: Value, right: Value| json!({"op": "subtract", "left": left, "right": right});
    let add = |args: Vec<Value>| json!({"op": "add", "args": args});
    let with_effect = |name: &str, typical: &str, effect: &str| {
        json!({"id": name, "unit": {"symbol": "1"}, "expression": mul(vec![fixed(typical),
            json!({"op": "exp", "arg": {"op": "random_effect", "id": effect}})])})
    };
    let plain = |name: &str, typical: &str| json!({"id": name, "unit": {"symbol": "1"}, "expression": fixed(typical)});
    let parameter = |id: &str, value: f64, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": "1"},
               "domain": if role == "residual" { "nonnegative" } else { "positive" }, "role": role})
    };
    let binding = mul(vec![ind("kon"), state("Ligand"), state("Receptor")]);
    let release = mul(vec![ind("koff"), state("Complex")]);
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "ode-gate-stiff-binding",
            "parameters": [
                parameter("KEL", 0.05, "structural"), parameter("R0", 10.0, "structural"),
                parameter("KON", 20.0, "structural"), parameter("KOFF", 2.0, "structural"),
                parameter("KINT", 0.1, "structural"), parameter("KDEG", 0.2, "structural"),
                parameter("SIG_PROP", 0.15, "residual")
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KEL", "ETA_R0"],
                                "covariance": [[0.09, 0.0], [0.0, 0.09]]}],
            "individual_parameters": [
                with_effect("kel", "KEL", "ETA_KEL"), with_effect("r0", "R0", "ETA_R0"),
                plain("kon", "KON"), plain("koff", "KOFF"), plain("kint", "KINT"), plain("kdeg", "KDEG")
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Ligand", "Receptor", "Complex"],
                "derivatives": [
                    add(vec![sub(release.clone(), binding.clone()),
                             json!({"op": "negate", "arg": mul(vec![ind("kel"), state("Ligand")])})]),
                    add(vec![sub(release.clone(), binding.clone()),
                             mul(vec![ind("kdeg"), sub(ind("r0"), state("Receptor"))])]),
                    sub(binding, mul(vec![add(vec![ind("koff"), ind("kint")]), state("Complex")]))
                ],
                "dosing": {"mode": "direct", "dose_compartment": "Ligand"},
                "initial_state": {"Receptor": {"source": "individual", "id": "r0"}}
            }],
            "endpoints": [{"id": "LIGAND", "component": "PK", "prediction": {"compartment": {"id": "Ligand"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut rng = agq_models::Lcg(0x57_1FF);
    let mut records = Vec::new();
    for index in 0..16 {
        let name = format!("s{index:02}");
        let eta = [0.3 * rng.normal(), 0.3 * rng.normal()];
        let record = |time: f64, row: usize, event: EventKind| EventRecord {
            endpoint: matches!(event, EventKind::Observation { .. })
                .then(|| SemanticId("LIGAND".into())),
            subject: SubjectId(name.clone()),
            time,
            order: None,
            source_row: row,
            event,
        };
        let dose = record(
            0.0,
            0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        );
        // Eight samples from six minutes to three days, evenly on a log scale and jittered.
        let mut skeleton = vec![dose.clone()];
        for k in 0..8 {
            let time = 0.1 * (720.0_f64).powf((k as f64 + rng.uniform()) / 8.0);
            skeleton.push(record(time, k + 1, EventKind::Observation { value: 0.0 }));
        }
        let subject = compile_events(&skeleton).unwrap().subjects.remove(0);
        let predictions =
            simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default()).unwrap();
        records.push(dose);
        for (k, prediction) in predictions.iter().enumerate() {
            let value = prediction.prediction * (1.0 + 0.15 * rng.normal());
            records.push(record(
                prediction.time,
                k + 1,
                EventKind::Observation {
                    value: value.max(1e-6),
                },
            ));
        }
    }
    (package, compile_events(&records).unwrap())
}

fn fixtures(root: &Path) -> Vec<Fixture> {
    let ferx = |name: &'static str, model: &'static str| {
        let events = Path::new(model).with_file_name("events.json");
        from_files(root, name, model, events.to_str().unwrap())
    };
    let cell = agq_models::Config {
        kernel: "generic_ode",
        ..agq_models::BASELINE
    };
    let cell_plan = agq_models::plan(cell);
    vec![
        ferx(
            "ferx mm_oral_ode",
            "validation/ferx/cases/mm_oral_ode/mantra/model.template.json",
        ),
        ferx(
            "ferx warfarin_ode_laplace",
            "validation/ferx/cases/warfarin_ode_laplace/mantra/model.template.json",
        ),
        ferx(
            "ferx pkpd_two_endpoint",
            "validation/ferx/cases/pkpd_two_endpoint/mantra/model.template.json",
        ),
        ferx(
            "ferx tier0_random_slope",
            "validation/ferx/cases/tier0_random_slope/mantra/model.template.json",
        ),
        Fixture {
            name: "quadrature cell",
            source: "the generic_ode cell of the adaptive quadrature benchmarks, 24 subjects",
            population: agq_models::population(cell, &cell_plan),
            plan: cell_plan,
        },
        from_files(
            root,
            "Michaelis-Menten oral, sparse",
            "validation/calibration_ladder/fixtures/tier6_mm_oral_sparse_truth.model.json",
            "validation/calibration_ladder/fixtures/tier6_mm_oral_sparse.events.json",
        ),
        from_files(
            root,
            "covariate",
            "validation/categorical_covariates/fixtures/truth_sex_generic_ode.model.json",
            "validation/categorical_covariates/fixtures/population_sex_generic_ode.events.json",
        ),
        stiff_binding(),
    ]
}

fn tolerances(rtol: f64) -> GenericOdeTolerances {
    GenericOdeTolerances {
        rtol,
        atol: rtol * 1e-2,
        ..GenericOdeTolerances::default()
    }
}

/// The repository's own Rosenbrock stepper at every order: the one a lane ODE would be.
fn rosenbrock(rtol: f64) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: GenericOdeSolverMethod::Rodas4,
        first_order: GenericOdeSolverMethod::Rodas4Jet,
        second_order: GenericOdeSolverMethod::Rodas4Jet,
        higher_order: GenericOdeSolverMethod::Rodas4Jet,
        tolerances: tolerances(rtol),
    }
}

/// One stepper at every order.
fn every_order(method: GenericOdeSolverMethod, rtol: f64) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        higher_order: method,
        tolerances: tolerances(rtol),
    }
}

fn shipped(rtol: f64) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        tolerances: tolerances(rtol),
        ..GenericOdeSolverPolicy::default()
    }
}

/// The numbers one subject's pass returns at an order, in blocks by derivative order: one block
/// per record and derivative order, so an error is read against the size of its own block.
fn blocks(
    order: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> mantra_types::Result<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    match order {
        "value" => {
            for row in simulate_subject(plan, subject, eta, solver)? {
                out.push(vec![row.prediction]);
            }
        }
        "first" => {
            for row in simulate_subject_with_sensitivities(plan, subject, eta, solver)? {
                out.push(vec![row.prediction.prediction]);
                out.push(
                    row.fixed_log_derivatives
                        .iter()
                        .chain(&row.eta_derivatives)
                        .copied()
                        .collect(),
                );
            }
        }
        "second" => {
            for row in
                simulate_subject_with_joint_second_order_sensitivities(plan, subject, eta, solver)?
            {
                out.push(vec![row.prediction.prediction]);
                out.push(row.gradient);
                out.push(row.hessian.into_iter().flatten().collect());
            }
        }
        "fourth" => {
            for row in simulate_subject_with_joint_higher_order_sensitivities(
                plan,
                subject,
                eta,
                GradingPolicy::Hessian,
                solver,
            )? {
                let dual = row.dual;
                out.push(vec![dual.value]);
                out.push(dual.d1.clone());
                out.push(dual.d2.as_flat_slice().to_vec());
                out.push(dual.d3.as_packed_slice().to_vec());
                out.push(dual.d4.as_packed_slice().to_vec());
            }
        }
        other => unreachable!("order {other}"),
    }
    Ok(out)
}

/// How many blocks a record has at an order: its value, then one per derivative order.
fn blocks_per_record(order: &str) -> usize {
    match order {
        "value" => 1,
        "first" => 2,
        "second" => 3,
        "fourth" => 5,
        other => unreachable!("order {other}"),
    }
}

/// The largest error of a population pass against a reference. For each subject and each
/// derivative order, the largest difference over the subject's records is read against the
/// largest reference magnitude of that order over the same records: a record whose prediction is
/// near zero is held to the size of the subject's curve, not to its own.
fn error_against(order: &str, pass: &[Vec<Vec<f64>>], reference: &[Vec<Vec<f64>>]) -> f64 {
    let per_record = blocks_per_record(order);
    assert_eq!(pass.len(), reference.len());
    let mut worst = 0.0_f64;
    for (subject, wanted) in pass.iter().zip(reference) {
        assert_eq!(subject.len(), wanted.len());
        for derivative in 0..per_record {
            let (mut apart, mut size) = (0.0_f64, 0.0_f64);
            for (block, reference) in subject
                .iter()
                .zip(wanted)
                .skip(derivative)
                .step_by(per_record)
            {
                assert_eq!(block.len(), reference.len());
                for (a, b) in block.iter().zip(reference) {
                    apart = apart.max((a - b).abs());
                    size = size.max(b.abs());
                }
            }
            worst = worst.max(if apart == 0.0 { 0.0 } else { apart / size });
        }
    }
    worst
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// A pass of every subject at its mode under a solver: its blocks, or the first failure.
fn population_pass(
    order: &str,
    fixture: &Fixture,
    plans: &[ExecutableModelPlan],
    modes: &[Vec<f64>],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<Vec<Vec<f64>>>, String> {
    let mut all = Vec::new();
    for ((subject, plan), eta) in fixture.population.subjects.iter().zip(plans).zip(modes) {
        match blocks(order, plan, subject, eta, solver) {
            Ok(rows) => all.push(rows),
            Err(error) => return Err(format!("subject {}: {error}", subject.subject.0)),
        }
    }
    Ok(all)
}

/// Wall time of a population pass: every sample, in seconds. At least three samples, and more
/// until a quarter of a second has been spent, up to fifteen.
fn time_pass(
    order: &str,
    fixture: &Fixture,
    plans: &[ExecutableModelPlan],
    modes: &[Vec<f64>],
    solver: GenericOdeSolverPolicy,
) -> Vec<f64> {
    let mut samples = Vec::new();
    let mut spent = 0.0;
    while samples.len() < 3 || (spent < 0.25 && samples.len() < 15) {
        let started = Instant::now();
        std::hint::black_box(population_pass(order, fixture, plans, modes, solver)).ok();
        let seconds = started.elapsed().as_secs_f64();
        spent += seconds;
        samples.push(seconds);
    }
    samples
}

/// The precondition at one order: the shipped default at its default tolerance against the
/// Rosenbrock stepper down a ladder of tolerances.
fn precondition(
    order: &str,
    fixture: &Fixture,
    plans: &[ExecutableModelPlan],
    modes: &[Vec<f64>],
) -> Value {
    // The reference is a tight solve by a stepper that is neither contestant where one reaches the
    // end: the explicit fifth-order stepper, then the shipped default, then the Rosenbrock stepper.
    // The tight solves that succeed are held against each other: their largest disagreement is
    // the floor below which an error here means nothing.
    let mut failures = Vec::new();
    let mut found = None;
    for rtol in REFERENCE_RTOLS {
        let tight = [
            ("tsit45", every_order(GenericOdeSolverMethod::Tsit45, rtol)),
            ("shipped default", shipped(rtol)),
            ("rosenbrock", rosenbrock(rtol)),
        ]
        .map(|(name, solver)| (name, population_pass(order, fixture, plans, modes, solver)));
        if tight.iter().any(|(_, pass)| pass.is_ok()) {
            found = Some((rtol, tight));
            break;
        }
        failures.push(json!({"rtol": rtol, "failures": tight.iter()
            .map(|(name, pass)| json!([name, pass.as_ref().err()])).collect::<Vec<_>>()}));
    }
    // With no reference there is no error to match: the passes are still timed, at one tolerance.
    let reference = found.as_ref().and_then(|(_, tight)| {
        tight
            .iter()
            .find_map(|(name, pass)| pass.as_ref().ok().map(|pass| (*name, pass)))
    });
    let others: Vec<Value> = found
        .iter()
        .flat_map(|(_, tight)| tight.iter())
        .filter(|(name, _)| reference.is_some_and(|(reference, _)| reference != *name))
        .map(|(name, pass)| match (pass, reference) {
            (Ok(pass), Some((_, reference))) => {
                json!({"stepper": name, "apart": error_against(order, pass, reference)})
            }
            (Err(error), _) => json!({"stepper": name, "failure": error}),
            (Ok(_), None) => unreachable!("a tight solve that succeeded is a reference"),
        })
        .collect();
    let reference_floor = others
        .iter()
        .filter_map(|other| other["apart"].as_f64())
        .fold(None, |floor: Option<f64>, apart| {
            Some(floor.map_or(apart, |floor| floor.max(apart)))
        });
    let error_of = |solver: GenericOdeSolverPolicy| -> Result<Option<f64>, String> {
        let pass = population_pass(order, fixture, plans, modes, solver)?;
        Ok(reference.map(|(_, reference)| error_against(order, &pass, reference)))
    };
    let default_rtol = GenericOdeTolerances::default().rtol;
    // A pass that does not reach the end of every subject has no time: what it took to fail is
    // not what the pass costs.
    let timed = |finished: bool, solver: GenericOdeSolverPolicy| {
        if finished {
            time_pass(order, fixture, plans, modes, solver)
        } else {
            Vec::new()
        }
    };
    let median_of = |samples: &[f64]| (!samples.is_empty()).then(|| median(samples));
    let default_error = error_of(shipped(default_rtol));
    let default_samples = timed(default_error.is_ok(), shipped(default_rtol));
    let mut ladder = Vec::new();
    for rtol in LADDER {
        let error = error_of(rosenbrock(rtol));
        let samples = timed(error.is_ok(), rosenbrock(rtol));
        ladder.push(json!({
            "rtol": rtol,
            "error": error.as_ref().ok().copied().flatten(),
            "failure": error.as_ref().err(),
            "seconds": samples,
            "median_seconds": median_of(&samples),
        }));
    }
    let default_seconds = median_of(&default_samples);
    let against_default = |seconds: Option<f64>| Some(seconds? / default_seconds?);
    // The loosest tolerance at which the Rosenbrock stepper is at least as accurate as the default,
    // or as accurate as the tight solves agree with each other where the default is finer than that.
    let matched = default_error
        .as_ref()
        .ok()
        .copied()
        .flatten()
        .and_then(|wanted| {
            let wanted = wanted.max(reference_floor.unwrap_or(0.0));
            ladder
                .iter()
                .find(|rung| rung["error"].as_f64().is_some_and(|error| error <= wanted))
        });
    let same_tolerance = ladder
        .iter()
        .find(|rung| rung["rtol"].as_f64() == Some(default_rtol))
        .and_then(|rung| against_default(rung["median_seconds"].as_f64()));
    json!({
        "order": order,
        "reference_rtol": found.as_ref().map(|(rtol, _)| *rtol),
        "reference_rtols_no_stepper_finished": failures,
        "reference": reference.map(|(name, _)| name),
        "reference_floor": reference_floor,
        "other_tight_solves": others,
        "default": {
            "rtol": default_rtol,
            "error": default_error.as_ref().ok().copied().flatten(),
            "failure": default_error.as_ref().err(),
            "seconds": default_samples,
            "median_seconds": default_seconds,
        },
        "rosenbrock": ladder,
        "matched_rtol": matched.map(|rung| rung["rtol"].clone()),
        "matched_ratio": matched.and_then(|rung| against_default(rung["median_seconds"].as_f64())),
        "same_tolerance_ratio": same_tolerance,
    })
}

/// A scalar carrier the tape is walked on, with its lane forms.
trait TapeCarrier: DualNumber + Laned<2> + Laned<4> + Laned<8> {
    /// A value with a unit first derivative in one coordinate of `width`, or in none.
    fn seed(value: f64, coordinate: Option<usize>, width: usize) -> Self;
    fn entries(&self) -> Vec<f64>;
}

impl<const N: usize> TapeCarrier for FirstOrderFixed<N> {
    fn seed(value: f64, coordinate: Option<usize>, _width: usize) -> Self {
        let mut seed = Self::constant(value, N);
        if let Some(coordinate) = coordinate {
            seed.derivatives[coordinate] = 1.0;
        }
        seed
    }
    fn entries(&self) -> Vec<f64> {
        std::iter::once(self.value)
            .chain(self.derivatives)
            .collect()
    }
}

impl<const N: usize> TapeCarrier for SecondOrderFixed<N> {
    fn seed(value: f64, coordinate: Option<usize>, _width: usize) -> Self {
        let mut seed = Self::constant(value, N);
        if let Some(coordinate) = coordinate {
            seed.gradient[coordinate] = 1.0;
        }
        seed
    }
    fn entries(&self) -> Vec<f64> {
        std::iter::once(self.value)
            .chain(self.gradient)
            .chain(self.hessian.into_iter().flatten())
            .collect()
    }
}

impl TapeCarrier for HigherOrderDual {
    fn seed(value: f64, coordinate: Option<usize>, width: usize) -> Self {
        let mut seed = Self::constant_through_order(value, width, 4);
        if let Some(coordinate) = coordinate {
            seed.d1[coordinate] = 1.0;
        }
        seed
    }
    fn entries(&self) -> Vec<f64> {
        std::iter::once(self.value)
            .chain(self.d1.iter().copied())
            .chain(self.d2.as_flat_slice().iter().copied())
            .chain(self.d3.as_packed_slice().iter().copied())
            .chain(self.d4.as_packed_slice().iter().copied())
            .collect()
    }
}

/// One lane's leaves in the tape's leaf order: the fixed effects at their values and each seeded
/// in its own coordinate, a covariate at one, the random effects at a grid node, and the states
/// carrying derivatives of every order in every coordinate, as a state inside a solve does.
fn tape_leaves<C: TapeCarrier>(
    plan: &ExecutableModelPlan,
    width: usize,
    eta: &[f64],
    lane: usize,
) -> [Vec<C>; 3] {
    let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids().unwrap();
    let values = plan.fixed_parameter_values();
    let coordinate = |index: usize| (width > 0).then(|| index % width);
    let fixed = fixed_ids
        .iter()
        .enumerate()
        .map(
            |(index, id)| match values.iter().find(|(name, _)| *name == id.0) {
                Some((_, value)) => C::seed(*value, coordinate(index), width),
                None => C::seed(1.0, None, width),
            },
        )
        .collect();
    let random = random_ids
        .iter()
        .enumerate()
        .map(|(index, _)| {
            C::seed(
                eta.get(index).copied().unwrap_or(0.0),
                coordinate(fixed_ids.len() + index),
                width,
            )
        })
        .collect();
    let state = state_ids
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let value = 10.0 * (1.0 + 0.1 * lane as f64) + index as f64;
            let mut dense = C::seed(value, coordinate(0), width);
            for other in 1..width.max(1) {
                dense = dense
                    .multiply(&C::seed(1.0, coordinate(other), width).exp())
                    .scale(std::f64::consts::E.recip());
            }
            dense
        })
        .collect();
    [fixed, random, state]
}

/// Seconds per call of `work`: the median of seven samples, each of enough calls to last a
/// twentieth of a second.
fn seconds_per_call(works: &mut [&mut dyn FnMut()]) -> Vec<(f64, Vec<f64>)> {
    let mut calls = Vec::new();
    for work in works.iter_mut() {
        let mut count = 1usize;
        loop {
            let started = Instant::now();
            for _ in 0..count {
                work();
            }
            if started.elapsed().as_secs_f64() >= 0.05 || count >= 1 << 24 {
                break;
            }
            count *= 2;
        }
        calls.push(count);
    }
    let mut samples = vec![Vec::new(); works.len()];
    for _ in 0..7 {
        for (index, work) in works.iter_mut().enumerate() {
            let started = Instant::now();
            for _ in 0..calls[index] {
                work();
            }
            samples[index].push(started.elapsed().as_secs_f64() / calls[index] as f64);
        }
    }
    samples
        .into_iter()
        .map(|samples| (median(&samples), samples))
        .collect()
}

/// The tape of a plan walked for `L` lanes: by the scalar walk the solvers call, by the lane walk
/// on the scalar carrier (one source for both forms), and by the lane walk on `L` lanes.
fn tape_speedup_at<C: TapeCarrier + Laned<L>, const L: usize>(
    plan: &ExecutableModelPlan,
    width: usize,
    etas: &[Vec<f64>],
) -> Value {
    let alone: Vec<[Vec<C>; 3]> = (0..L)
        .map(|lane| tape_leaves(plan, width, &etas[lane % etas.len()], lane))
        .collect();
    let together: [Vec<<C as Laned<L>>::Lanes>; 3] = std::array::from_fn(|kind| {
        (0..alone[0][kind].len())
            .map(|leaf| LaneCarrier::from_lanes(|lane| alone[lane][kind][leaf].clone()))
            .collect()
    });
    let slots = plan.ode_tape_output_slots().unwrap();
    let (mut scalar, mut one_lane, mut lanes) = (Vec::new(), Vec::new(), Vec::new());
    // The lane walk holds each scalar walk's bits before any of it is timed.
    let mask = plan
        .ode_tape_forward_in_lanes(&together[0], &together[1], &together[2], &mut lanes)
        .unwrap();
    let mut identical = true;
    for (lane, [fixed, random, state]) in alone.iter().enumerate() {
        plan.ode_tape_forward_indexed(fixed, random, state, &mut scalar)
            .unwrap();
        identical &= mantra_model::lanes::LaneMask::lane(mask, lane);
        for slot in slots {
            let (of_lane, of_scalar) = (lanes[*slot].lane(lane).entries(), scalar[*slot].entries());
            identical &= of_lane.len() == of_scalar.len()
                && of_lane
                    .iter()
                    .zip(&of_scalar)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
        }
    }
    let mut the_solvers_walk = || {
        for [fixed, random, state] in &alone {
            plan.ode_tape_forward_indexed(fixed, random, state, &mut scalar)
                .unwrap();
        }
        std::hint::black_box(&scalar);
    };
    let mut one_lane_walk = || {
        for [fixed, random, state] in &alone {
            plan.ode_tape_forward_in_lanes(fixed, random, state, &mut one_lane)
                .unwrap();
        }
        std::hint::black_box(&one_lane);
    };
    let mut lane_walk = || {
        plan.ode_tape_forward_in_lanes(&together[0], &together[1], &together[2], &mut lanes)
            .unwrap();
        std::hint::black_box(&lanes);
    };
    let timed = seconds_per_call(&mut [&mut the_solvers_walk, &mut one_lane_walk, &mut lane_walk]);
    json!({
        "lanes": L,
        "identical": identical,
        "seconds": {
            "scalar_walks_the_solvers_call": timed[0].1,
            "scalar_walks_through_the_lane_source": timed[1].1,
            "one_lane_walk": timed[2].1,
        },
        "median_seconds": [timed[0].0, timed[1].0, timed[2].0],
        // Against the faster of the two scalar walks.
        "speedup": timed[0].0.min(timed[1].0) / timed[2].0,
    })
}

fn tape_speedup<C: TapeCarrier>(
    plan: &ExecutableModelPlan,
    width: usize,
    etas: &[Vec<f64>],
) -> Value {
    json!([
        tape_speedup_at::<C, 2>(plan, width, etas),
        tape_speedup_at::<C, 4>(plan, width, etas),
        tape_speedup_at::<C, 8>(plan, width, etas),
    ])
}

/// The fixed-width carriers at a joint width known only here.
macro_rules! at_width {
    ($carrier:ident, $width:expr, $plan:expr, $etas:expr, [$($n:literal),*]) => {
        match $width {
            $($n => Some(tape_speedup::<$carrier<$n>>($plan, $n, $etas)),)*
            _ => None,
        }
    };
}

/// `sigma(L)` of a fixture's tape at each order a lane carrier exists for: the value alone, first
/// order and second order on the fixed-width carriers, fourth order on the graded carrier stored
/// dense.
fn tape_speedups(plan: &ExecutableModelPlan, width: usize, etas: &[Vec<f64>]) -> Value {
    if !plan.ode_tape_has_a_lane_form() {
        return json!({"lane_form": false});
    }
    json!({
        "lane_form": true,
        "joint_width": width,
        "value": tape_speedup::<FirstOrderFixed<0>>(plan, 0, etas),
        "first": at_width!(FirstOrderFixed, width, plan, etas, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        "second": at_width!(SecondOrderFixed, width, plan, etas, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        "fourth": tape_speedup::<HigherOrderDual>(plan, width, etas),
    })
}

fn cholesky(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            if i == j {
                let pivot = matrix[i][i] - sum;
                if pivot.is_nan() || pivot <= 0.0 {
                    return None;
                }
                lower[i][j] = pivot.sqrt();
            } else {
                lower[i][j] = (matrix[i][j] - sum) / lower[j][j];
            }
        }
    }
    Some(lower)
}

/// The inverse of a symmetric positive definite matrix from its lower Cholesky factor.
#[allow(clippy::needless_range_loop)]
fn inverse(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    let mut inverse_lower = vec![vec![0.0; n]; n];
    for column in 0..n {
        for row in column..n {
            let unit = if row == column { 1.0 } else { 0.0 };
            let sum: f64 = (column..row)
                .map(|k| lower[row][k] * inverse_lower[k][column])
                .sum();
            inverse_lower[row][column] = (unit - sum) / lower[row][row];
        }
    }
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    (0..n)
                        .map(|k| inverse_lower[k][i] * inverse_lower[k][j])
                        .sum()
                })
                .collect()
        })
        .collect()
}

/// The random effects of the nodes of one subject's adaptive Gauss-Hermite grid, in grid order:
/// the mode plus the lower Cholesky factor of the inverse conditional Hessian times each node, as
/// `mantra_engine::agq` places them.
fn node_etas(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    mode: &[f64],
) -> Option<Vec<Vec<f64>>> {
    let q = mode.len();
    let (_, _, hessian) =
        conditional_nll_gradient_hessian(plan, subject, mode, GenericOdeSolverPolicy::default())
            .ok()?;
    let scale = cholesky(&inverse(&cholesky(&hessian)?))?;
    let grid = QuadratureGrid::plan(NODES_PER_DIMENSION, q, usize::MAX).ok()?;
    let rule = AgqRule::cached(NODES_PER_DIMENSION).ok()?;
    Some(
        grid.points(rule)
            .map(|point| {
                (0..q)
                    .map(|i| mode[i] + (0..q).map(|j| scale[i][j] * point.z[j]).sum::<f64>())
                    .collect()
            })
            .collect(),
    )
}

/// What one lane does alone: the attempts it makes up to each time it writes out, per run.
#[derive(Clone)]
struct LaneSteps {
    runs: Vec<RunTrace>,
}

impl LaneSteps {
    /// Attempts between one written time and the next, over the whole stream.
    fn per_record(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for run in &self.runs {
            let mut before = 0;
            for at in &run.attempts_at_target {
                out.push(at - before);
                before = *at;
            }
        }
        out
    }
    fn per_run(&self) -> Vec<u64> {
        self.runs
            .iter()
            .map(|run| run.accepted + run.rejected)
            .collect()
    }
    fn total(&self) -> u64 {
        self.per_run().iter().sum()
    }
    /// The times a lane's runs start at and write out: what must agree for lanes to share a step.
    fn schedule(&self) -> Vec<(u64, Vec<u64>)> {
        self.runs
            .iter()
            .map(|run| {
                (
                    run.base_time.to_bits(),
                    run.targets.iter().map(|time| time.to_bits()).collect(),
                )
            })
            .collect()
    }
}

fn lane_steps(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Option<LaneSteps> {
    let (result, runs) = step_trace::traced(|| simulate_subject(plan, subject, eta, solver));
    result.ok().map(|_| LaneSteps { runs })
}

/// Lane slots that do work over lane slots held, with the lanes waiting for each other at the
/// places `per_lane` splits a stream into; a lane with fewer places than another idles past its end.
fn used_and_held(per_lane: &[Vec<u64>]) -> (u64, u64) {
    let places = per_lane.iter().map(Vec::len).max().unwrap_or(0);
    let used = per_lane.iter().flatten().sum();
    let held = (0..places)
        .map(|place| {
            per_lane
                .iter()
                .map(|lane| lane.get(place).copied().unwrap_or(0))
                .max()
                .unwrap_or(0)
        })
        .sum::<u64>()
        * per_lane.len() as u64;
    (used, held)
}

/// How the lanes of a lockstep group combine their error norms.
#[derive(Clone, Copy)]
enum Combine {
    /// The root mean square over lanes: the error norm of the stacked system.
    Stacked,
    /// The largest over lanes: every lane keeps its own tolerance.
    Largest,
}

struct Exchange {
    submitted: Vec<Option<f64>>,
    active: Vec<bool>,
    round: u64,
    result: f64,
    /// A lane left while another was waiting on a round: the lanes were not in step.
    out_of_step: bool,
}

struct Lockstep {
    exchange: Mutex<Exchange>,
    wake: Condvar,
    combine: Combine,
}

impl Lockstep {
    fn new(lanes: usize, combine: Combine) -> Arc<Self> {
        Arc::new(Self {
            exchange: Mutex::new(Exchange {
                submitted: vec![None; lanes],
                active: vec![true; lanes],
                round: 0,
                result: 0.0,
                out_of_step: false,
            }),
            wake: Condvar::new(),
            combine,
        })
    }

    fn close_round_if_complete(&self, exchange: &mut Exchange) {
        let waiting: Vec<f64> = exchange
            .submitted
            .iter()
            .zip(&exchange.active)
            .filter(|(_, active)| **active)
            .map(|(norm, _)| norm.unwrap_or(f64::NAN))
            .collect();
        let complete = exchange
            .submitted
            .iter()
            .zip(&exchange.active)
            .all(|(norm, active)| !*active || norm.is_some());
        if waiting.is_empty() || !complete {
            return;
        }
        // A norm that is not a number rejects the step for every lane.
        let norms = waiting
            .iter()
            .map(|norm| if norm.is_nan() { f64::INFINITY } else { *norm });
        exchange.result = match self.combine {
            Combine::Largest => norms.fold(0.0, f64::max),
            Combine::Stacked => {
                (norms.map(|norm| norm * norm).sum::<f64>() / waiting.len() as f64).sqrt()
            }
        };
        exchange.submitted.fill(None);
        exchange.round += 1;
        self.wake.notify_all();
    }

    fn share(&self, lane: usize, own: f64) -> f64 {
        let mut exchange = self.exchange.lock().unwrap();
        let round = exchange.round;
        exchange.submitted[lane] = Some(own);
        self.close_round_if_complete(&mut exchange);
        while exchange.round == round {
            exchange = self.wake.wait(exchange).unwrap();
        }
        exchange.result
    }

    fn leave(&self, lane: usize) {
        let mut exchange = self.exchange.lock().unwrap();
        exchange.active[lane] = false;
        if exchange.submitted.iter().any(Option::is_some) {
            exchange.out_of_step = true;
        }
        self.close_round_if_complete(&mut exchange);
    }
}

/// The shared step sequence of a lane group: its number of attempts, when every lane ran to the
/// end in step with the others.
fn lockstep_attempts(
    lanes: &[(&ExecutableModelPlan, &SubjectEvents, &[f64])],
    solver: GenericOdeSolverPolicy,
    combine: Combine,
) -> Option<u64> {
    let lockstep = Lockstep::new(lanes.len(), combine);
    let traces: Vec<Option<LaneSteps>> = std::thread::scope(|scope| {
        let handles: Vec<_> = lanes
            .iter()
            .enumerate()
            .map(|(lane, (plan, subject, eta))| {
                let lockstep = Arc::clone(&lockstep);
                scope.spawn(move || {
                    let shared = Arc::clone(&lockstep);
                    let steps = step_trace::under_shared_error(
                        move |own| shared.share(lane, own),
                        || lane_steps(plan, subject, eta, solver),
                    );
                    lockstep.leave(lane);
                    steps
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });
    let exchange = lockstep.exchange.lock().unwrap();
    let traces: Vec<LaneSteps> = traces.into_iter().collect::<Option<_>>()?;
    let attempts: Vec<Vec<u64>> = traces.iter().map(LaneSteps::per_record).collect();
    let in_step = !exchange.out_of_step
        && attempts.iter().all(|lane| *lane == attempts[0])
        && traces[0].total() == exchange.round;
    in_step.then_some(exchange.round)
}

/// The lane groups of a fixture at a lane count, and what they measure.
fn groups(
    fixture: &Fixture,
    plans: &[ExecutableModelPlan],
    groups: &[Vec<(usize, Vec<f64>)>],
    width: usize,
    solver: GenericOdeSolverPolicy,
    steps: &dyn Fn(usize, &[f64]) -> Option<LaneSteps>,
) -> Value {
    let (mut record, mut run, mut stream) = ((0u64, 0u64), (0u64, 0u64), (0u64, 0u64));
    let mut each = Vec::new();
    let (mut failed, mut counted) = (0usize, 0usize);
    let mut lockstep = [(0u64, 0u64), (0u64, 0u64)];
    let (mut lockstep_groups, mut out_of_schedule, mut out_of_step) = (0usize, 0usize, 0usize);
    for group in groups {
        // A group short of the lane count is the narrower pass a caller would take, and a group
        // of one is not a lane pass.
        if group.len() < 2 {
            continue;
        }
        let lanes: Option<Vec<LaneSteps>> = group
            .iter()
            .map(|(subject, eta)| steps(*subject, eta))
            .collect();
        let Some(lanes) = lanes else {
            failed += 1;
            continue;
        };
        counted += 1;
        let of = |split: &dyn Fn(&LaneSteps) -> Vec<u64>| {
            used_and_held(&lanes.iter().map(split).collect::<Vec<_>>())
        };
        let at_record = of(&LaneSteps::per_record);
        let at_run = of(&LaneSteps::per_run);
        let at_end = of(&|lane| vec![lane.total()]);
        for (sum, part) in [
            (&mut record, at_record),
            (&mut run, at_run),
            (&mut stream, at_end),
        ] {
            sum.0 += part.0;
            sum.1 += part.1;
        }
        each.push(json!([
            at_record.0 as f64 / at_record.1 as f64,
            at_run.0 as f64 / at_run.1 as f64,
            at_end.0 as f64 / at_end.1 as f64,
        ]));
        // One step size for every lane needs every lane on one schedule of runs and written times.
        if lanes
            .iter()
            .any(|lane| lane.schedule() != lanes[0].schedule())
        {
            out_of_schedule += 1;
            continue;
        }
        let seats: Vec<(&ExecutableModelPlan, &SubjectEvents, &[f64])> = group
            .iter()
            .map(|(subject, eta)| {
                (
                    &plans[*subject],
                    &fixture.population.subjects[*subject],
                    eta.as_slice(),
                )
            })
            .collect();
        let alone: u64 = lanes.iter().map(LaneSteps::total).sum();
        let shared = [Combine::Stacked, Combine::Largest]
            .map(|combine| lockstep_attempts(&seats, solver, combine));
        match shared {
            [Some(stacked), Some(largest)] => {
                lockstep_groups += 1;
                lockstep[0].0 += stacked * group.len() as u64;
                lockstep[0].1 += alone;
                lockstep[1].0 += largest * group.len() as u64;
                lockstep[1].1 += alone;
            }
            _ => out_of_step += 1,
        }
    }
    let share = |(used, held): (u64, u64)| (held > 0).then(|| used as f64 / held as f64);
    let waste = |(slots, alone): (u64, u64)| (alone > 0).then(|| slots as f64 / alone as f64);
    json!({
        "lanes": width,
        "groups": counted,
        "groups_with_a_failed_lane": failed,
        "attempts": stream.0,
        "utilisation": {
            "waiting_at_every_record": share(record),
            "waiting_at_every_run": share(run),
            "waiting_at_the_end": share(stream),
        },
        "each_group": each,
        "lockstep": {
            "groups": lockstep_groups,
            "groups_not_on_one_schedule": out_of_schedule,
            "groups_that_left_step": out_of_step,
            "waste_stacked_norm": waste(lockstep[0]),
            "waste_largest_norm": waste(lockstep[1]),
        },
    })
}

fn main() {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let arguments: Vec<String> = std::env::args().collect();
    let value_of = |flag: &str| {
        arguments
            .iter()
            .position(|argument| argument == flag)
            .and_then(|at| arguments.get(at + 1))
    };
    // The fixture built here, as a model package and an event document for the CLI.
    if let Some(model) = value_of("--write-stiff-binding") {
        let events = value_of("--events").expect("--write-stiff-binding MODEL --events EVENTS");
        let (package, population) = stiff_binding_documents();
        let mut records: Vec<_> = population
            .subjects
            .iter()
            .flat_map(|subject| subject.events.iter().cloned())
            .collect();
        for (row, record) in records.iter_mut().enumerate() {
            record.source_row = row;
        }
        let document = mantra_data::CanonicalEventDocument {
            schema_version: mantra_data::EVENTS_SCHEMA.to_string(),
            units: None,
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: Vec::new(),
            records,
        };
        fs::write(model, serde_json::to_string(&package).unwrap()).unwrap();
        fs::write(events, serde_json::to_string(&document).unwrap()).unwrap();
        return;
    }
    let only = value_of("--fixture");
    let skip_timing = arguments.iter().any(|argument| argument == "--no-timing");
    let out = value_of("--to").map_or_else(
        || root.join("validation/execution/reports/ode_gate.json"),
        PathBuf::from,
    );
    let default_rtol = GenericOdeTolerances::default().rtol;
    let mut reports = Vec::new();
    for fixture in fixtures(&root) {
        if only.is_some_and(|name| name != fixture.name) {
            continue;
        }
        eprintln!("{}", fixture.name);
        let subjects = &fixture.population.subjects;
        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let evaluation = evaluate_population(&fixture.plan, &fixture.population, &policy).unwrap();
        // A subject whose mode search failed is taken at zero random effects and counted.
        let modes: Vec<Vec<f64>> = subjects
            .iter()
            .map(|subject| {
                evaluation
                    .subjects
                    .iter()
                    .find(|evaluated| evaluated.subject == subject.subject)
                    .map_or_else(
                        || vec![0.0; fixture.plan.eta_dimension()],
                        |evaluated| evaluated.eta.clone(),
                    )
            })
            .collect();
        let solver = rosenbrock(default_rtol);
        let plans = fixture.plans();

        // Random-effect lanes: the nodes of each subject's grid, in grid order.
        let nodes: Vec<Option<Vec<Vec<f64>>>> = subjects
            .iter()
            .zip(&plans)
            .zip(&modes)
            .map(|((subject, plan), mode)| node_etas(plan, subject, mode))
            .collect();
        let steps = |subject: usize, eta: &[f64]| {
            lane_steps(&plans[subject], &subjects[subject], eta, solver)
        };
        let mut effect_lanes = Vec::new();
        let mut subject_lanes = Vec::new();
        for width in LANES {
            // Groups never straddle two subjects: each subject's nodes in grid order, in groups of
            // the lane count, the last one short.
            let of_nodes: Vec<Vec<(usize, Vec<f64>)>> = nodes
                .iter()
                .enumerate()
                .flat_map(|(subject, etas)| {
                    etas.as_deref()
                        .unwrap_or_default()
                        .chunks(width)
                        .map(move |chunk| chunk.iter().map(|eta| (subject, eta.clone())).collect())
                        .collect::<Vec<_>>()
                })
                .collect();
            effect_lanes.push(groups(&fixture, &plans, &of_nodes, width, solver, &steps));

            // Subject lanes: subjects in order of record count, each at its mode.
            let mut order: Vec<usize> = (0..subjects.len()).collect();
            order.sort_by_key(|subject| subjects[*subject].events.len());
            let of_subjects: Vec<Vec<(usize, Vec<f64>)>> = order
                .chunks(width)
                .map(|chunk| {
                    chunk
                        .iter()
                        .map(|subject| (*subject, modes[*subject].clone()))
                        .collect()
                })
                .collect();
            subject_lanes.push(groups(
                &fixture,
                &plans,
                &of_subjects,
                width,
                solver,
                &steps,
            ));
        }

        // The step sequence is the value pass's whatever the derivative order: the jet stepper
        // steps on the values alone. Check it where the jet stepper runs, on the first subject.
        let jet_attempts = {
            let (result, runs) = step_trace::traced(|| {
                simulate_subject_with_joint_second_order_sensitivities(
                    &plans[0],
                    &subjects[0],
                    &modes[0],
                    solver,
                )
            });
            result.ok().map(|_| {
                runs.iter()
                    .map(|run| run.accepted + run.rejected)
                    .sum::<u64>()
            })
        };
        let value_attempts = steps(0, &modes[0]).map(|lane| lane.total());

        // The joint width of the passes above the value pass: fixed effects and random effects.
        let width = simulate_subject_with_joint_second_order_sensitivities(
            &plans[0],
            &subjects[0],
            &modes[0],
            GenericOdeSolverPolicy::default(),
        )
        .map(|rows| rows[0].gradient.len())
        .unwrap_or(0);
        let tape = if skip_timing {
            json!(null)
        } else {
            eprintln!("  tape");
            let etas = nodes[0].clone().unwrap_or_else(|| vec![modes[0].clone()]);
            tape_speedups(&plans[0], width, &etas)
        };

        let timing: Vec<Value> = if skip_timing {
            Vec::new()
        } else {
            ORDERS
                .iter()
                .map(|order| {
                    eprintln!("  {order}");
                    precondition(order, &fixture, &plans, &modes)
                })
                .collect()
        };
        reports.push(json!({
            "fixture": fixture.name,
            "source": fixture.source,
            "subjects": subjects.len(),
            "records": subjects.iter().map(|subject| subject.events.len()).sum::<usize>(),
            "compartments": fixture.plan.kernel.compartment_names().len(),
            "random_effects": fixture.plan.eta_dimension(),
            "subjects_without_a_mode": evaluation.failed_subjects,
            "subjects_without_a_grid": nodes.iter().filter(|nodes| nodes.is_none()).count(),
            "first_subject_attempts": {"value": value_attempts, "second_order_jet": jet_attempts},
            "random_effect_lanes": effect_lanes,
            "subject_lanes": subject_lanes,
            "tape": tape,
            "precondition": timing,
        }));
    }
    let git = |arguments: &[&str]| {
        std::process::Command::new("git")
            .args(arguments)
            .current_dir(&root)
            .output()
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
            .unwrap_or_default()
    };
    let report = json!({
        "issue": 17,
        "stage": 5,
        "head": git(&["rev-parse", "HEAD"]),
        "working_tree_dirty": !git(&["status", "--porcelain"]).is_empty(),
        "logical_cores": std::thread::available_parallelism().map(|cores| cores.get()).unwrap_or(0),
        "thresholds": {
            "declared": "2026-10-06, in the approved plan, before this was measured",
            "precondition_ratio": PRECONDITION_RATIO,
            "utilisation_floor": UTILISATION_FLOOR,
            "speedup_times_utilisation_floor": PRODUCT_FLOOR,
            "share_of_fixtures": FIXTURE_SHARE,
            "lockstep_waste_ceiling": LOCKSTEP_WASTE_CEILING,
        },
        "nodes_per_dimension": NODES_PER_DIMENSION,
        "rtol": default_rtol,
        "ladder": LADDER,
        "fixtures": reports,
    });
    fs::write(&out, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    eprintln!("wrote {}", out.display());
}
