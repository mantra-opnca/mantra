//! Issue #329, slice 5: the checkpointed adjoint over what a QSP protocol compiles to, held to the
//! dense forward gradient of the same conditional objective (`conditional_nll_joint_gradient_
//! hessian`, forward sensitivities through every amount).
//!
//! - an equilibrated state start, whose root moves with the parameters (the adjoint reads its
//!   implicit derivatives), observed through a declared output, dosed, with a reset to the
//!   declared state;
//! - the same subject on a negative timeline, which the adjoint moves to time zero;
//! - a step-imputed series-backed covariate, each breakpoint opening a chunk under the binding in
//!   force there (forward and backward imputation), and a smooth one, refused by name.
//!
//! A pass that seeded the root as a constant, dropped a declared output's derivative in the
//! parameters or the state, or kept one binding over the subject fails the comparison: each moves
//! the gradient by far more than the solver's tolerance.

use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{conditional_nll_adjoint_gradient, conditional_nll_joint_gradient_hessian};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, SemanticId,
};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
const SERIES_MODEL: &str =
    "validation/covariates_time_varying/fixtures/oracle_generic_ode.model.json";

fn bdf() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        first_order: GenericOdeSolverMethod::Bdf,
        ..GenericOdeSolverPolicy::default()
    }
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(format!("{ROOT}{path}")).unwrap()).unwrap()
}

/// Worst `|adjoint - dense| / (1 + |dense|)`, and the adjoint gradient.
fn against_dense(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> (f64, Vec<f64>) {
    let adjoint = conditional_nll_adjoint_gradient(plan, subject, eta, bdf()).unwrap();
    let (_, dense, _) = conditional_nll_joint_gradient_hessian(plan, subject, eta, bdf()).unwrap();
    assert_eq!(adjoint.len(), dense.len());
    let error = adjoint
        .iter()
        .zip(&dense)
        .map(|(a, d)| (a - d).abs() / (1.0 + d.abs()))
        .fold(0.0, f64::max);
    (error, adjoint)
}

fn record(
    row: usize,
    time: f64,
    order: Option<i32>,
    observed: bool,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: observed.then(|| SemanticId("COMPLEX".into())),
        subject: SubjectId("s1".into()),
        time,
        order,
        source_row: row,
        event,
    }
}

/// `L + R <-> C` from its declared state or its equilibrium at `start`, ligand dosed 2 h later,
/// the complex observed through its declared output before and after, then a full reset to the
/// declared state and the complex observed after it.
fn binding_subject(start: f64, equilibrate: bool) -> SubjectEvents {
    let equilibrate = equilibrate.then(|| StartEquilibration {
        assignment: None,
        method: RootMethod::Newton,
        residual_tolerance: 1e-10,
        absolute_floor: 1e-12,
        max_iterations: 50,
        covariates: Default::default(),
    });
    let observe = |row, t, value| record(row, t, None, true, EventKind::Observation { value });
    let records = vec![
        record(0, 0.0, None, false, EventKind::StateStart { equilibrate }),
        observe(1, 1.0, 1.1),
        record(2, 2.0, None, false, EventKind::BolusDose { amount: 3.0 }),
        observe(3, 3.0, 1.6),
        observe(4, 6.0, 1.4),
        record(
            5,
            8.0,
            Some(1),
            false,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: None,
            },
        ),
        record(6, 9.0, Some(2), true, EventKind::Observation { value: 0.7 }),
    ];
    let mut subject = compile_events(&records).unwrap().subjects.remove(0);
    // A negative timeline needs a declared origin in an event document (issue #303); the
    // compiled subject is moved in place.
    for record in &mut subject.events {
        record.time += start;
    }
    subject
}

#[test]
fn the_adjoint_crosses_an_equilibrated_start_and_a_declared_output() {
    let plan = compile(&read("fixtures/reactions/binding.model.json"));
    let p = plan.fixed_parameter_ids.len();
    let mut gradients = Vec::new();
    for equilibrate in [false, true] {
        let (error, adjoint) = against_dense(&plan, &binding_subject(0.0, equilibrate), &[]);
        assert!(error < 1e-5, "equilibrate {equilibrate}: {error:e}");
        assert!(adjoint[..p].iter().any(|g| g.abs() > 1e-3), "{adjoint:?}");
        gradients.push(adjoint);
    }
    // The root moves with the binding constants: the equilibrated start's gradient is not the
    // declared start's.
    assert!(
        gradients[0]
            .iter()
            .zip(&gradients[1])
            .any(|(a, b)| (a - b).abs() > 1e-3 * (1.0 + b.abs())),
        "{gradients:?}"
    );
}

#[test]
fn a_negative_timeline_gives_the_gradient_of_the_same_subject_at_time_zero() {
    let plan = compile(&read("fixtures/reactions/binding.model.json"));
    for equilibrate in [false, true] {
        let (_, at_zero) = against_dense(&plan, &binding_subject(0.0, equilibrate), &[]);
        let (error, moved) = against_dense(&plan, &binding_subject(-12.5, equilibrate), &[]);
        assert!(error < 1e-5, "equilibrate {equilibrate}: {error:e}");
        for (a, b) in moved.iter().zip(&at_zero) {
            assert!((a - b).abs() <= 1e-8 * (1.0 + b.abs()), "{a} against {b}");
        }
    }
}

/// The time-varying-covariate oracle's `generic_ode` (`CL_i = CL (WT/70)^THETA_ALLO exp(ETA_CL)`)
/// over `events`, bound to its series.
fn series_subjects(model: &Value, events: &str) -> Vec<(ExecutableModelPlan, SubjectEvents)> {
    let plan = compile(model);
    let document =
        mantra_data::load_event_document(&std::fs::read(format!("{ROOT}{events}")).unwrap())
            .unwrap()
            .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    population
        .subjects
        .into_iter()
        .map(|subject| {
            let bound = mantra_engine::covariates::bind_subject_covariates(&plan, &subject)
                .unwrap()
                .unwrap_or_else(|| plan.clone());
            (bound, subject)
        })
        .collect()
}

fn with_imputation(imputation: Value) -> Value {
    let mut model = read(SERIES_MODEL);
    model["scientific_model"]["covariates"] = json!([{"id": "WT", "imputation": imputation}]);
    model
}

#[test]
fn each_covariate_breakpoint_opens_a_chunk_under_the_binding_in_force() {
    for (imputation, events) in [
        ("step_forward", "oracle_series"),
        ("step_backward", "oracle_step_backward"),
    ] {
        let model = with_imputation(json!(imputation));
        let subjects = series_subjects(
            &model,
            &format!("validation/covariates_time_varying/fixtures/{events}.events.json"),
        );
        assert!(!subjects.is_empty());
        for (plan, subject) in &subjects {
            let eta = vec![0.12; plan.eta_ids.len()];
            let (error, _) = against_dense(plan, subject, &eta);
            assert!(
                error < 1e-5,
                "{imputation} subject {}: {error:e}",
                subject.subject.0
            );
        }
    }
}

#[test]
fn a_smoothly_interpolated_covariate_is_refused_by_name() {
    let model = with_imputation(json!({"smooth": {"curve": "linear"}}));
    let subjects = series_subjects(
        &model,
        "validation/covariates_time_varying/fixtures/oracle_series.events.json",
    );
    let (plan, subject) = &subjects[0];
    let eta = vec![0.0; plan.eta_ids.len()];
    let error = conditional_nll_adjoint_gradient(plan, subject, &eta, bdf())
        .unwrap_err()
        .to_string();
    assert!(error.contains("smoothly interpolated"), "{error}");
}

/// A subject's time-invariant covariate reaches the adjoint as it reaches the forward solve
/// (`extend_fixed_with_covariates`): before issue #329's slice 5, the adjoint's map held the
/// declared parameters alone, and a bound subject was refused as unbound.
#[test]
fn a_time_invariant_covariate_is_read_under_the_subjects_binding() {
    let mut events = read("validation/covariates_time_varying/fixtures/oracle_series.events.json");
    let series = events.as_object_mut().unwrap().remove("series").unwrap();
    events["covariates"] = series;
    let records = events["records"].as_array_mut().unwrap();
    records.retain(|r| r["kind"] != "series_event");
    // The fixture's subject twice, at two weights.
    let copy: Vec<Value> = records
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r["subject"] = json!("heavier");
            r["source_row"] = json!(r["source_row"].as_u64().unwrap() + 5_000);
            r
        })
        .collect();
    records.extend(copy);
    let subjects: std::collections::BTreeSet<String> = records
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_owned())
        .collect();
    for (k, subject) in subjects.iter().enumerate() {
        records.insert(
            0,
            json!({"subject": subject, "time": 0.0, "order": null, "source_row": 10_000 + k,
                   "kind": "covariate_value", "covariate": "WT", "value": 55.0 + 20.0 * k as f64}),
        );
    }
    let mut model = read(SERIES_MODEL);
    // No series declaration: WT is a subject's time-invariant value.
    model["scientific_model"]
        .as_object_mut()
        .unwrap()
        .remove("covariates");
    let plan = compile(&model);
    let document = mantra_data::load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let population = mantra_data::compile_event_document(&document).unwrap();
    let mut gradients = Vec::new();
    for subject in &population.subjects {
        let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject)
            .unwrap()
            .unwrap();
        let eta = vec![0.1; bound.eta_ids.len()];
        let (error, adjoint) = against_dense(&bound, subject, &eta);
        assert!(error < 1e-5, "subject {}: {error:e}", subject.subject.0);
        gradients.push(adjoint);
    }
    // The weights differ, and so do the gradients: the covariate is read, not defaulted.
    assert_eq!(gradients.len(), 2);
    assert_ne!(gradients[0], gradients[1]);
}
