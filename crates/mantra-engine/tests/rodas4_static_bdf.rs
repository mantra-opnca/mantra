//! `rodas4_static_bdf` (issue #483): the Rodas4 steps with stage matrices eliminated in one fixed
//! order, and `bdf` for a solve that gives up. Its values against a closed form and a tight `bdf`,
//! the fallback and its counts, the refusals by name, and the same bits on any number of threads,
//! recorded programs in force or not.
use std::sync::Arc;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::kernel_program::compiled::{ProgramBackend, RunnableProgram};
use mantra_engine::kernel_program::tape_program::TapePrograms;
use mantra_engine::telemetry::StaticOrderSolves;
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities, telemetry};
use mantra_exec::Axis;
use mantra_model::lanes::recorded::{ScalarProgram, ScalarScratch};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GenericOdeTolerances,
};
use mantra_types::math;
use serde_json::{json, Value};

const STATIC: GenericOdeSolverMethod = GenericOdeSolverMethod::Rodas4StaticBdf;
const BDF: GenericOdeSolverMethod = GenericOdeSolverMethod::Bdf;

struct Interpreter;

struct Interpreted(ScalarProgram);

impl RunnableProgram for Interpreted {
    fn run(&self, inputs: &[f64], outputs: &mut [f64]) -> bool {
        self.0
            .evaluate(inputs, outputs, &mut ScalarScratch::default())
    }
}

impl ProgramBackend for Interpreter {
    fn name(&self) -> &'static str {
        "interpreter"
    }
    fn compile(&self, program: &ScalarProgram) -> Result<Box<dyn RunnableProgram>, String> {
        Ok(Box::new(Interpreted(program.clone())))
    }
}

fn plan_of(model: &Value) -> ExecutableModelPlan {
    let bytes = serde_json::to_vec(model).unwrap();
    load_model_package(&bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population_of(events: &Value) -> SegmentedPopulation {
    let bytes = serde_json::to_vec(events).unwrap();
    compile_event_document(&load_event_document(&bytes).unwrap().document).unwrap()
}

fn case(stem: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let read = |suffix: &str| -> Value {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
        serde_json::from_slice(&std::fs::read(format!("{root}{stem}.{suffix}.json")).unwrap())
            .unwrap()
    };
    (plan_of(&read("model")), population_of(&read("events")))
}

fn policy(method: GenericOdeSolverMethod, rtol: f64) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        backend: GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            rtol,
            atol: rtol * 1e-3,
            step_budget: 200_000,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// `sum rate * state`, every rate a number.
fn linear(terms: &[(f64, &str)]) -> Value {
    let mut terms: Vec<Value> = terms
        .iter()
        .map(|&(rate, id)| {
            json!({"op": "multiply",
                "args": [{"op": "constant", "value": rate}, state(id)]})
        })
        .collect();
    // The grammar refuses a sum of one.
    match terms.len() {
        1 => terms.remove(0),
        _ => json!({"op": "add", "args": terms}),
    }
}

/// A `generic_ode` dosed into its first state and observed in `seen`.
fn model(states: &[&str], derivatives: Vec<Value>, seen: &str) -> Value {
    let parameter = |id: &str, value: f64, role: &str| json!({"id": id, "value": value, "unit": {"symbol": "1"}, "domain": "positive", "role": role});
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "stiff",
            "parameters": [parameter("K", 0.1, "structural"), parameter("SIG", 0.1, "residual")],
            "random_effects": [], "individual_parameters": [],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": states,
                "derivatives": derivatives,
                "dosing": {"mode": "direct", "dose_compartment": states[0]}}],
            "endpoints": [{"id": "DV", "component": "PK",
                "prediction": {"compartment": {"id": seen}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

/// A dose of 100 at time zero and records at `times`.
fn dosed(times: &[f64]) -> SegmentedPopulation {
    let mut records = vec![
        json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
        "kind": "dose", "administration": "iv", "amount": 100.0}),
    ];
    for (row, time) in times.iter().enumerate() {
        records.push(
            json!({"subject": "1", "time": time, "order": null, "source_row": row + 1,
            "endpoint": "DV", "kind": "observation", "value": 1.0}),
        );
    }
    population_of(&json!({"schema_version": "mantra.events/v1alpha5", "records": records}))
}

/// A fast, well damped pair slaved to a slow state, the pair's first state with no loss of its own:
/// where the steps grow, the second pivot is `K^2 / shift` and its own diagonal entry is lost in it.
fn feedback() -> ExecutableModelPlan {
    plan_of(&model(
        &["C", "X", "Y"],
        vec![
            linear(&[(-0.1, "C")]),
            linear(&[(1e-4, "C"), (-1e8, "Y")]),
            linear(&[(1e8, "X"), (-1e8, "Y")]),
        ],
        "C",
    ))
}

fn values(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    solver: GenericOdeSolverPolicy,
) -> Vec<f64> {
    let eta = vec![0.1; plan.eta_dimension()];
    let mut values = Vec::new();
    for subject in population.subjects.iter().take(2) {
        let rows = simulate_subject(plan, subject, &eta, solver).unwrap();
        values.extend(rows.iter().map(|row| row.prediction));
    }
    values
}

/// The values, and what the method did for them.
fn counted(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    rtol: f64,
) -> (Vec<f64>, StaticOrderSolves) {
    let (values, recorder) = telemetry::record(|| values(plan, population, policy(STATIC, rtol)));
    (values, recorder.snapshot().static_order.unwrap())
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

#[test]
fn a_stiff_linear_chain_is_its_closed_form() {
    const FAST: f64 = 1e4;
    const SLOW: f64 = 0.1;
    let plan = plan_of(&model(
        &["A", "B"],
        vec![
            linear(&[(-FAST, "A")]),
            linear(&[(FAST, "A"), (-SLOW, "B")]),
        ],
        "B",
    ));
    let times = [1e-4, 1e-2, 1.0, 10.0, 24.0];
    let exact =
        times.map(|t| 100.0 * FAST / (FAST - SLOW) * (math::exp(-SLOW * t) - math::exp(-FAST * t)));
    let mut errors = Vec::new();
    for rtol in [1e-5, 1e-8] {
        let (values, solves) = counted(&plan, &dosed(&times), rtol);
        assert!(solves.solves > 0 && solves.returned_to_bdf.is_empty());
        errors.push(apart(&values, &exact));
    }
    assert!(errors[1] < 1e-7, "{errors:?}");
    assert!(errors[1] < 0.1 * errors[0], "{errors:?}");
}

#[test]
fn stiff_binding_is_a_tight_bdfs_values() {
    for speed in ["", "_8x", "_64x"] {
        let (plan, population) = case(&format!(
            "validation/execution/fixtures/stiff_binding{speed}"
        ));
        let reference = values(&plan, &population, policy(BDF, 1e-12));
        let error = |rtol| {
            let (values, solves) = counted(&plan, &population, rtol);
            assert!(solves.returned_to_bdf.is_empty(), "{speed}: {solves:?}");
            apart(&values, &reference)
        };
        let (loose, tight) = (error(1e-5), error(1e-8));
        eprintln!("stiff_binding{speed}: {loose:.2e} at 1e-5, {tight:.2e} at 1e-8");
        assert!(tight < 1e-6, "{speed}: {tight:e}");
        assert!(tight < 0.1 * loose, "{speed}: {loose:e} to {tight:e}");
    }
}

/// A solve that meets a refused pivot is `bdf`'s from its start, to the bit, and is counted under
/// that reason.
#[test]
fn a_refused_pivot_hands_the_solve_to_bdf() {
    let (plan, population) = (feedback(), dosed(&[4.0, 24.0, 72.0]));
    let (answers, solves) = counted(&plan, &population, 1e-6);
    assert_eq!(
        solves.returned_to_bdf.keys().collect::<Vec<_>>(),
        ["the fixed elimination order refused a stage matrix"],
        "{solves:?}"
    );
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    if solves.returned_to_bdf.values().sum::<u64>() == solves.solves {
        let bdf = values(&plan, &population, policy(BDF, 1e-6));
        assert_eq!(bits(&answers), bits(&bdf));
    }
    let exact = [4.0, 24.0, 72.0].map(|t| 100.0 * math::exp(-0.1 * t));
    assert!(apart(&answers, &exact) < 1e-4);
}

#[test]
fn a_solve_neither_finishes_names_both() {
    let (plan, population) = case("validation/execution/fixtures/stiff_binding");
    let mut solver = policy(STATIC, 1e-8);
    // Room for the first step's rejections, which the same number bounds, and not for the solve.
    solver.tolerances.step_budget = 20;
    let eta = vec![0.1; plan.eta_dimension()];
    let (error, recorder) = telemetry::record(|| {
        simulate_subject(&plan, &population.subjects[0], &eta, solver)
            .unwrap_err()
            .to_string()
    });
    assert!(
        error.contains("bdf, to which rodas4_static_bdf returned after"),
        "{error}"
    );
    let returned = recorder.snapshot().static_order.unwrap().returned_to_bdf;
    assert_eq!(returned["the step budget ran out"], 1);
}

#[test]
fn what_it_does_not_solve_is_refused_by_name() {
    let refusal = |plan: &ExecutableModelPlan, solver| {
        simulate_subject(plan, &dosed(&[1.0]).subjects[0], &[], solver)
            .unwrap_err()
            .to_string()
    };
    let decay = || vec![linear(&[(-0.1, "A")])];
    let mut root = model(&["A"], decay(), "A");
    root["scientific_model"]["components"][0]["algebraic"] = json!([{"id": "Z",
        "constraint": {"op": "subtract", "left": state("Z"), "right": state("A")}}]);
    let error = refusal(&plan_of(&root), policy(STATIC, 1e-6));
    assert!(
        error.contains("rodas4_static_bdf") && error.contains("algebraic"),
        "{error}"
    );

    let (plan, population) = (plan_of(&model(&["A"], decay(), "A")), dosed(&[1.0]));
    let solver = GenericOdeSolverPolicy {
        first_order: STATIC,
        ..policy(BDF, 1e-6)
    };
    let error = simulate_subject_with_sensitivities(&plan, &population.subjects[0], &[], solver)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("rodas4_static_bdf solves values only"),
        "{error}"
    );
}

/// Dynamics that read the event time need units on the events, so this case is a pair of its own.
#[test]
fn dynamics_that_read_time_are_refused_by_name() {
    let mut package = model(&["A"], vec![linear(&[(-0.1, "A")])], "A");
    let science = &mut package["scientific_model"];
    science["parameters"][0]["unit"] = json!({"symbol": "1/h"});
    science["components"][0]["derivatives"] = json!([{"op": "multiply", "args": [
        {"op": "negate", "arg": fixed("K")},
        {"op": "divide", "numerator": {"op": "time", "unit": {"symbol": "h"}},
         "denominator": {"op": "time", "unit": {"symbol": "h"}}},
        state("A")]}]);
    let plan = plan_of(&package);
    let error = simulate_subject(&plan, &dosed(&[1.0]).subjects[0], &[], policy(STATIC, 1e-6))
        .unwrap_err()
        .to_string();
    assert!(error.contains("dynamics that read time"), "{error}");
}

/// A state lost by a power of itself, and faster above a threshold, with a fast exchange: the tape
/// takes the power of a zero state on a path of its own, so a solve that starts at zero mixes two
/// paths within its first step, and the kink is a selection within one.
fn branching() -> ExecutableModelPlan {
    let constant = |value: f64| json!({"op": "constant", "value": value});
    let above = json!({"op": "max", "right": constant(0.0),
        "left": {"op": "subtract", "left": state("A"), "right": constant(40.0)}});
    let power = json!({"op": "pow", "base": {"op": "max", "left": state("A"), "right": constant(0.0)},
        "exponent": constant(1.25)});
    let lost = json!({"op": "add", "args": [power,
        {"op": "multiply", "args": [constant(3.0), above]}]});
    plan_of(&model(
        &["A", "B"],
        vec![
            json!({"op": "subtract", "left": linear(&[(-500.0, "A"), (900.0, "B")]),
                "right": lost}),
            linear(&[(500.0, "A"), (-900.0, "B")]),
        ],
        "A",
    ))
}

/// Attempts in the whole step's program are the drive's own to the bit, with the same count of
/// steps, rejections, evaluations and Jacobians: over a branch of the right-hand side, under an
/// inflow, and where a pivot is refused. The programs did run: outside them the right-hand side is
/// evaluated at a solve's start and at the attempts no program answers alone.
#[test]
fn a_step_in_one_program_is_the_drives_own_step() {
    let mut infused = Vec::new();
    for (row, time) in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0].into_iter().enumerate() {
        infused.push(if row == 0 {
            json!({"subject": "1", "time": time, "order": 0, "source_row": row, "kind": "dose",
                "administration": "iv", "amount": 150.0, "duration": 1.5})
        } else {
            json!({"subject": "1", "time": time, "order": null, "source_row": row,
                "endpoint": "DV", "kind": "observation", "value": 1.0})
        });
    }
    let infused =
        population_of(&json!({"schema_version": "mantra.events/v1alpha5", "records": infused}));
    let stiff = case("validation/execution/fixtures/stiff_binding");
    let cases = [
        ("branch, inflow", branching(), infused, true),
        ("branch, bolus", branching(), dosed(&[0.5, 2.0, 8.0]), true),
        ("stiff_binding", stiff.0, stiff.1, true),
        ("refused pivot", feedback(), dosed(&[4.0, 24.0]), false),
    ];
    for (name, plan, population, mostly_inside) in cases {
        for rtol in [1e-4, 1e-8] {
            let run = || {
                let work = || values(&plan, &population, policy(STATIC, rtol));
                let (values, recorder) = telemetry::record(work);
                let mut snapshot = recorder.snapshot();
                for order in &mut snapshot.by_order {
                    order.construction_wall_time_ns = 0;
                    order.mean_construction_wall_time_ns = 0.0;
                }
                let bits: Vec<u64> = values.into_iter().map(f64::to_bits).collect();
                (bits, snapshot)
            };
            let own = run();
            let programs = TapePrograms::new(Arc::new(Interpreter));
            for pass in ["recording", "recorded"] {
                assert_eq!(own, programs.run(run), "{name} at {rtol:e}, {pass}");
            }
            let outside = programs.statistics();
            let outside = outside.in_program + outside.walked;
            let evaluations: u64 = own.1.by_order.iter().map(|o| o.rhs_evaluations).sum();
            eprintln!(
                "{name} at {rtol:e}: {outside} of {} outside",
                2 * evaluations
            );
            assert!(
                !mostly_inside || outside * 5 < 2 * evaluations,
                "{name} at {rtol:e}: {outside} of {} evaluations outside the step's programs",
                2 * evaluations
            );
        }
    }
}

/// The same values and the same counts at 1, 2 and 8 threads, with recorded programs in force and
/// without, over solves of both ends.
#[test]
fn values_and_counts_are_the_same_on_any_number_of_threads_and_in_programs() {
    let binding = case("validation/execution/fixtures/stiff_binding");
    let refused = (feedback(), dosed(&[4.0, 24.0]));
    let tasks: Vec<usize> = (0..24).collect();
    let at = |threads: usize| {
        let work = || {
            mantra_exec::map(Axis::Subject, &tasks, |&task| {
                let (plan, population) = if task % 3 == 0 { &refused } else { &binding };
                values(plan, population, policy(STATIC, 1e-6 / (1 + task) as f64))
                    .into_iter()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            })
        };
        let (values, recorder) =
            telemetry::record(|| mantra_exec::scope(Some(threads), work).unwrap());
        (values, recorder.snapshot().static_order.unwrap())
    };
    let one = at(1);
    let returned: u64 = one.1.returned_to_bdf.values().sum();
    assert!(0 < returned && returned < one.1.solves, "{:?}", one.1);
    for threads in [1, 2, 8] {
        assert_eq!(one, at(threads), "{threads} threads");
        let programs = TapePrograms::new(Arc::new(Interpreter));
        assert_eq!(one, programs.run(|| at(threads)), "{threads}, in programs");
    }
}
