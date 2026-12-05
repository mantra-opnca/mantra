//! Sampling a fitted teacher, proposing, lowering and refitting, on both targets: a covariate
//! effect (a continuous slot) and a bioavailability read from the pre-dose concentration (an
//! event-scoped slot). The teachers here are known expressions, so every recovered number has a
//! value to be held to.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_effect_discovery::*;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{
    load_model_package, ModelPackage, ParameterDomain, ParameterRole, RuntimePolicy,
};
use serde_json::json;

const COVARIATE_MODEL: &[u8] = include_bytes!("../../../fixtures/neural_covariate.model.json");
const COVARIATE_EVENTS: &[u8] = include_bytes!("../../../fixtures/neural_covariate.events.json");
const DOSING_MODEL: &[u8] = include_bytes!(
    "../../../validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json"
);

/// `text` over the model's names and `extra`: names ending in `_i` individual parameters, the
/// others population parameters.
fn parse(text: &str, package: &ModelPackage, extra: &[&str]) -> mantra_model::Expression {
    let mut names =
        mantra_authoring::expression_text::Declarations::of_model(&package.scientific_model);
    for name in extra {
        if name.ends_with("_i") {
            names.individuals.insert(name.to_string());
        } else {
            names.parameters.insert(name.to_string());
        }
    }
    mantra_authoring::expression_text::parse(text, &names).unwrap()
}

fn add_parameter(id: &str, value: f64) -> TransformOperation {
    TransformOperation::AddParameter {
        id: id.into(),
        value,
        unit: "1".into(),
        domain: ParameterDomain::Real,
        role: ParameterRole::Structural,
    }
}

fn a_fit(package: &ModelPackage, population: &SegmentedPopulation, iterations: usize) -> FitResult {
    let config = FitConfig {
        max_iterations: iterations,
        ..FitConfig::default()
    };
    fit_with_optimizer(
        OptimizerKind::Rtr,
        &package.compile().unwrap(),
        population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap()
}

fn value_of(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap_or_else(|| panic!("no parameter {id}"))
        .value
}

/// The network fixture with its network replaced by a known teacher: the effect its own
/// individual parameter, `exp(TH_WT ln(WT / 70) + TH_AGE (AGE - 40) / 10)`.
fn covariate_teacher() -> (ModelPackage, SegmentedPopulation, FitResult) {
    let package = load_model_package(COVARIATE_MODEL).unwrap().package;
    let teacher = parse(
        "exp(TH_WT * log(covariate(WT) / 70) + TH_AGE * ((covariate(AGE) - 40) / 10))",
        &package,
        &["TH_WT", "TH_AGE"],
    );
    let slot = parse("CL * EFF_i * exp(ETA_CL)", &package, &["EFF_i"]);
    // The effect is written into `CL_i` first; the slot operations then drop the network and its
    // weights, which nothing reads any longer.
    let mut operations = slot_operations(COVARIATE_MODEL, "CL_i", &slot, &[]).unwrap();
    operations.insert(0, add_parameter("TH_AGE", -0.1));
    operations.insert(0, add_parameter("TH_WT", 0.75));
    operations.insert(
        2,
        TransformOperation::AddIndividual {
            id: "EFF_i".into(),
            unit: "1".into(),
            expression: teacher,
        },
    );
    let bytes = apply_operations(COVARIATE_MODEL, &operations, Gate::Compile)
        .unwrap()
        .bytes;
    let package = load_model_package(&bytes).unwrap().package;
    assert!(package.scientific_model.networks.is_empty());
    assert_eq!(
        package.scientific_model.parameters.len(),
        7,
        "the weights are gone"
    );
    let population =
        compile_event_document(&load_event_document(COVARIATE_EVENTS).unwrap().document).unwrap();
    let fit = a_fit(&package, &population, 40);
    (package, population, fit)
}

fn covariate_input(id: &str, unit: &str) -> serde_json::Value {
    json!({"id": id, "provenance": {"kind": "baseline_covariate", "covariate": id},
           "unit": unit, "domain": {"kind": "numeric", "lower": 0.0}})
}

fn covariate_sample_request() -> SampleRequest {
    serde_json::from_value(json!({
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "1", "constant": "absorbed"},
        "inputs": [covariate_input("WT", "kg"), covariate_input("AGE", "a")],
        "contexts": [{"kind": "subject_baseline"},
                     {"kind": "design_points", "points": [[70.0, 40.0], [200.0, 40.0]]}],
        "latent": "typical",
        "teacher_kind": "expression"
    }))
    .unwrap()
}

fn covariate_proposal_request() -> ProposalRequest {
    let terms = json!([{"kind": "log"}, {"kind": "linear", "chart": "identity"},
                       {"kind": "saturating", "kappa": 1.0}]);
    serde_json::from_value(json!({
        "schema_version": REQUEST_SCHEMA,
        "library": {"inputs": [
            {"input": "WT", "reference": 70.0, "scale": 15.0, "terms": terms},
            {"input": "AGE", "reference": 40.0, "scale": 10.0, "terms": terms}],
            "interactions": [], "collinearity": 0.999},
        "rows": "observed", "column_scale": "per_column_sd", "weights": "none",
        "solvers": [{"kind": "stlsq", "thresholds": [0.01, 0.05, 0.2], "ridge": 1e-9,
                     "max_iterations": 50}],
        "complexity": {"kind": "bic"},
        "resampling": {"resamples": 10, "seed": 2, "retain_min_frequency": 0.3, "max_proposals": 2},
        "coefficient_prefix": "XI"
    }))
    .unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + b.abs()),
        "{a} against {b}"
    );
}

#[test]
fn a_covariate_teacher_is_sampled_recovered_lowered_and_refitted() {
    let (package, population, fit) = covariate_teacher();
    let policy = RuntimePolicy::default();
    let inputs = SampleInputs {
        package: &package,
        fit: &fit,
        population: &population,
        event_fingerprint: "events",
        policy: &policy,
        fold_fits: &[],
        threads: Some(2),
    };
    let samples = sample(&inputs, &covariate_sample_request()).unwrap();
    assert_eq!(samples.rows.len(), 24 + 2);
    assert_eq!(samples.teacher.kind, "expression");
    // The design point at the references is zero on the log chart: every term is zero there.
    let Output::Value { value } = samples.rows[24].output else {
        panic!("a design point has a value")
    };
    assert!(value.abs() < 1e-14);

    let proposal = propose(&samples, &covariate_proposal_request(), None).unwrap();
    let first = &proposal.proposals[0];
    assert_eq!(first.terms, ["WT:log", "AGE:linear"]);
    // The teacher is in the library: the surrogate reproduces its fitted coefficients.
    close(first.coefficients[0].value, value_of(&fit, "TH_WT"), 1e-8);
    close(first.coefficients[1].value, value_of(&fit, "TH_AGE"), 1e-8);
    assert!(first.approximation.fitted.rmse < 1e-10);
    let outside = first.approximation.evaluated_outside.as_ref().unwrap();
    assert_eq!(outside.rows, 1, "200 kg is outside the fitted range");

    // Lowering: the teacher's own parameters go, the coefficients come, the slot reads them.
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let source = serde_json::to_vec(&fitted).unwrap();
    let lowered = lower(&source, &proposal, 0, ShapeTreatment::Held).unwrap();
    assert_eq!(
        lowered.expression_text,
        "exp(XI_1 * log(WT / 70.0) + XI_2 * ((AGE - 40.0) / 10.0))"
    );
    let after = load_model_package(&lowered.bytes).unwrap().package;
    let ids: Vec<&str> = after
        .scientific_model
        .parameters
        .iter()
        .map(|p| p.id.0.as_str())
        .collect();
    assert!(
        !ids.contains(&"TH_WT") && !ids.contains(&"TH_AGE"),
        "{ids:?}"
    );
    assert!(ids.contains(&"XI_1") && ids.contains(&"XI_2"), "{ids:?}");
    after.compile().unwrap();
    // The source bytes are what they were.
    assert_eq!(source, serde_json::to_vec(&fitted).unwrap());

    // Refit: the proposal is the teacher's own function, so it reaches the teacher's objective;
    // the null is worse; a proposal the document does not hold is kept as a named failure.
    let request: RefitRequest = serde_json::from_value(json!({
        "schema_version": REFIT_REQUEST_SCHEMA,
        "proposals": [0, 7],
        "shape": "held",
        "max_iterations": 60,
        "comparators": [{"kind": "teacher"}, {"kind": "null"},
            {"kind": "form", "name": "allometric",
             "expression": "exp(B_WT * log(covariate(WT) / 70))",
             "parameters": [{"id": "B_WT", "value": 0.75, "domain": "real"}]}],
        "held_out": {"folds": 2, "seed": 9, "subject_terms": true},
        "uncertainty": true
    }))
    .unwrap();
    let refit_inputs = RefitInputs {
        package: &package,
        fit: &fit,
        population: &population,
        event_fingerprint: "events",
        policy: &policy,
        fold_fits: &[],
        threads: Some(4),
    };
    let (report, artifacts) = refit(&refit_inputs, &proposal, &request).unwrap();
    assert_eq!(report.label, RefitLabel::Exploratory);
    assert_eq!(report.objective_name, "LaplaceContinuous");
    let entry = |name: &str| report.entries.iter().find(|e| e.name == name).unwrap();
    let proposed = entry("proposal_0");
    assert_ne!(
        proposed.status,
        RefitStatus::Failed,
        "{:?}",
        proposed.failure
    );
    let teacher = entry("teacher");
    assert!(
        proposed.objective.unwrap() <= teacher.objective.unwrap() + 1e-3,
        "{:?} against the teacher's {:?}",
        proposed.objective,
        teacher.objective
    );
    assert!(entry("null").objective.unwrap() > proposed.objective.unwrap());
    assert_eq!(
        proposed.added_covariance.as_ref().unwrap().parameters,
        ["XI_1", "XI_2"]
    );
    let held = proposed.held_out.as_ref().unwrap();
    assert_eq!(held.folds.len(), 2);
    assert_eq!(
        held.folds
            .iter()
            .map(|f| f.held_out_subjects)
            .sum::<usize>(),
        24
    );
    assert!(held.score.is_some());
    // Asked for, each fold lists its held-out subjects' terms, and they are its sum.
    for fold in &held.folds {
        let terms = fold.subject_terms.as_ref().unwrap();
        assert_eq!(terms.len(), fold.held_out_subjects);
        assert_eq!(terms.iter().map(|t| t.nll).sum::<f64>(), fold.nll.unwrap());
    }
    // The teacher has no fold fits here, and says so; nothing is scored in their place.
    let teacher_held = teacher.held_out.as_ref().unwrap();
    assert!(teacher_held.score.is_none());
    assert!(teacher_held
        .unavailable
        .as_ref()
        .unwrap()
        .contains("no teacher fit"));
    let missing = entry("proposal_7");
    assert_eq!(missing.status, RefitStatus::Failed);
    assert!(missing
        .failure
        .as_ref()
        .unwrap()
        .contains("none at index 7"));
    assert_eq!(report.entries.len(), 5);
    assert_eq!(
        artifacts.len(),
        4,
        "every entry with a model has an artifact"
    );

    // The same report at another thread count.
    let serial = RefitInputs {
        threads: Some(1),
        ..refit_inputs
    };
    let (again, _) = refit(&serial, &proposal, &request).unwrap();
    assert_eq!(
        serde_json::to_string(&report).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
}

#[test]
fn a_cross_fitted_teacher_gives_each_subject_the_fit_made_without_it() {
    let (package, population, fit) = covariate_teacher();
    let policy = RuntimePolicy::default();
    let mut request = covariate_sample_request();
    request.cross_fitting = Some(CrossFittingRequest {
        folds: 2,
        seed: 3,
        unconverged: UnconvergedTeacher::Refuse,
    });
    let assignment = fold_assignment(&population, 2, 3, "events");
    let fold_fit = |fold: usize, iterations: usize| {
        let training = population.filter_subjects(|s| assignment[&s.subject.0] != fold);
        a_fit(&package, &training, iterations)
    };
    // Fold 0's teacher is fitted; fold 1's stops after one iteration, unconverged.
    let (zero, one) = (fold_fit(0, 40), fold_fit(1, 1));
    assert!(zero.converged && !one.converged);
    let fold_fits = [Some(&zero), Some(&one)];
    let inputs = SampleInputs {
        package: &package,
        fit: &fit,
        population: &population,
        event_fingerprint: "events",
        policy: &policy,
        fold_fits: &fold_fits,
        threads: None,
    };
    let samples = sample(&inputs, &request).unwrap();
    let cross = samples.teacher.cross_fitting.as_ref().unwrap();
    assert!(cross.fits[0].converged && cross.fits[0].failure.is_none());
    assert!(cross.fits[1]
        .failure
        .as_ref()
        .unwrap()
        .contains("did not converge"));
    for row in samples.rows.iter().filter(|r| r.fold == Some(0)) {
        // Fold 0's subjects carry fold 0's teacher, not the full fit's.
        let InputValue::Value { value: wt } = row.inputs[0] else {
            panic!()
        };
        let InputValue::Value { value: age } = row.inputs[1] else {
            panic!()
        };
        let expected = value_of(&zero, "TH_WT") * mantra_types::math::ln(wt / 70.0)
            + value_of(&zero, "TH_AGE") * (age - 40.0) / 10.0;
        let Output::Value { value } = row.output else {
            panic!("fold 0 has a teacher")
        };
        close(value, expected, 1e-10);
    }
    // Fold 1's subjects have no teacher: a named state, counted, never a number.
    let lost: Vec<_> = samples.rows.iter().filter(|r| r.fold == Some(1)).collect();
    assert_eq!(lost.len(), 12);
    assert!(lost.iter().all(|r| matches!(
        &r.output,
        Output::State { state: RowState::UnavailableContext, reason } if reason.contains("did not converge")
    )));
    let proposal = propose(&samples, &covariate_proposal_request(), None).unwrap();
    assert_eq!(proposal.rows.excluded["unavailable_context"], 12);
    assert_eq!(proposal.rows.fitted, 12);

    // Declared acceptable, the unconverged fold's teacher is read as it stopped, and the
    // samples still say it did not converge.
    request.cross_fitting.as_mut().unwrap().unconverged = UnconvergedTeacher::Accept;
    let accepted = sample(&inputs, &request).unwrap();
    let cross = accepted.teacher.cross_fitting.as_ref().unwrap();
    assert!(!cross.fits[1].converged && cross.fits[1].failure.is_none());
    assert!(accepted
        .rows
        .iter()
        .all(|r| matches!(r.output, Output::Value { .. })));

    // A fit made on other subjects is refused, not read.
    let wrong = [Some(&zero), Some(&zero)];
    let refusal = sample(
        &SampleInputs {
            fold_fits: &wrong,
            ..inputs
        },
        &request,
    )
    .unwrap_err()
    .to_string();
    assert!(refusal.contains("was not made on the fold's"), "{refusal}");
}

/// Six subjects on repeated intravenous doses of different sizes, with a bioavailability that
/// falls with a named pre-dose concentration: `expit(TH0 + TH1 CPRE / C50)`.
fn dosing_teacher() -> (ModelPackage, SegmentedPopulation, FitResult) {
    let package = load_model_package(DOSING_MODEL).unwrap().package;
    let operations = vec![
        add_parameter("TH0", 1.0),
        add_parameter("TH1", -1.5),
        TransformOperation::AddIndividual {
            id: "CPRE_i".into(),
            unit: "mg/L".into(),
            expression: parse("state(central) / V_i", &package, &[]),
        },
        TransformOperation::SetExpression {
            individual: "F_i".into(),
            expression: parse(
                "expit(TH0 + TH1 * (CPRE_i / C50))",
                &package,
                &["CPRE_i", "TH0", "TH1"],
            ),
        },
    ];
    let bytes = apply_operations(DOSING_MODEL, &operations, Gate::Compile)
        .unwrap()
        .bytes;
    let package = load_model_package(&bytes).unwrap().package;
    let mut records = Vec::new();
    let mut row = 0;
    for subject in 0..6 {
        for dose in 0..4 {
            let time = 12.0 * dose as f64;
            records.push(
                json!({"subject": format!("s{subject}"), "time": time, "order": 0,
                "source_row": row, "kind": "dose", "administration": "iv",
                "amount": 60.0 + 30.0 * subject as f64}),
            );
            row += 1;
            for (offset, value) in [(3.0, 2.0), (9.0, 0.8)] {
                records.push(
                    json!({"subject": format!("s{subject}"), "time": time + offset,
                    "order": null, "source_row": row, "kind": "observation",
                    "value": value * (1.0 + 0.2 * subject as f64)}),
                );
                row += 1;
            }
        }
    }
    let template: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.events.json"
    ))
    .unwrap();
    let document = json!({"schema_version": template["schema_version"],
                          "units": template["units"], "records": records});
    let population = compile_event_document(
        &load_event_document(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let fit = a_fit(&package, &population, 2);
    (package, population, fit)
}

fn dosing_sample_request(side: &str) -> serde_json::Value {
    json!({
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "F_i", "scope": "event_scoped",
                   "chart": {"kind": "logit", "lower": 0.0, "upper": 1.0}, "unit": "1",
                   "constant": "lowered"},
        "inputs": [{"id": "CPRE", "provenance": {"kind": "pre_event_state",
                    "individual_parameter": "CPRE_i"}, "unit": "mg/L",
                    "domain": {"kind": "numeric", "lower": 0.0}}],
        "contexts": [{"kind": "events", "record_classes": ["dose"], "side": side}],
        "latent": "typical",
        "teacher_kind": "expression"
    })
}

fn dosing_proposal_request(terms: serde_json::Value) -> ProposalRequest {
    serde_json::from_value(json!({
        "schema_version": REQUEST_SCHEMA,
        "library": {"inputs": [{"input": "CPRE", "reference": 2.0, "scale": 1.0, "terms": terms}],
            "interactions": [], "collinearity": 0.999},
        "rows": "observed", "column_scale": "per_column_sd", "weights": "none",
        "solvers": [{"kind": "stlsq", "thresholds": [0.01, 0.05, 0.2], "ridge": 1e-9,
                     "max_iterations": 50}],
        "complexity": {"kind": "bic"},
        "resampling": {"resamples": 10, "seed": 2, "retain_min_frequency": 0.3, "max_proposals": 2},
        "coefficient_prefix": "XI"
    }))
    .unwrap()
}

#[test]
fn a_bioavailability_is_sampled_at_each_dose_from_the_state_before_it_and_lowered() {
    let (package, population, fit) = dosing_teacher();
    let policy = RuntimePolicy::default();
    let inputs = SampleInputs {
        package: &package,
        fit: &fit,
        population: &population,
        event_fingerprint: "events",
        policy: &policy,
        fold_fits: &[],
        threads: None,
    };
    let request: SampleRequest = serde_json::from_value(dosing_sample_request("before")).unwrap();
    let samples = sample(&inputs, &request).unwrap();
    assert_eq!(samples.rows.len(), 24, "six subjects, four doses");
    let (th0, th1, c50) = (
        value_of(&fit, "TH0"),
        value_of(&fit, "TH1"),
        value_of(&fit, "C50"),
    );
    let mut empty = 0;
    for row in &samples.rows {
        let InputValue::Value { value: cpre } = row.inputs[0] else {
            panic!()
        };
        let Output::Value { value } = row.output else {
            panic!("every dose has a value")
        };
        // The engine reads the driver where it applies F: from the state before the dose.
        close(value, th0 + th1 * cpre / c50, 1e-9);
        empty += usize::from(cpre == 0.0);
        assert!(matches!(
            row.context,
            RowContext::Event {
                side: EventSide::Before,
                ..
            }
        ));
    }
    assert_eq!(
        empty, 6,
        "each subject's first dose finds an empty compartment"
    );

    // The same target read after its own dose is the circular definition, refused by name at
    // the request and again in a samples document made by hand.
    let circular: SampleRequest = serde_json::from_value(dosing_sample_request("after")).unwrap();
    let refusal = sample(&inputs, &circular).unwrap_err().to_string();
    assert!(refusal.contains("circular_evaluation_context"), "{refusal}");
    let mut forged = samples.clone();
    if let RowContext::Event { side, .. } = &mut forged.rows[1].context {
        *side = EventSide::After;
    }
    let refusal = forged.validate().unwrap_err().to_string();
    assert!(refusal.contains("circular_evaluation_context"), "{refusal}");

    let terms = json!([{"kind": "linear", "chart": "identity"}, {"kind": "sqrt"},
                       {"kind": "saturating", "kappa": 1.0}]);
    let proposal = propose(&samples, &dosing_proposal_request(terms), None).unwrap();
    assert_eq!(proposal.rows.fitted, 24);
    let first = &proposal.proposals[0];
    assert_eq!(first.terms, ["CPRE:linear"]);
    close(first.coefficients[0].value, th1 / c50, 1e-8);
    close(first.constant, th0 + 2.0 * th1 / c50, 1e-8);

    // The lowered slot reads the same pre-dose driver. The driver has a unit and the grammar no
    // literal with one: its reference and scale are parameters in that unit, which a fit holds.
    // What only the old expression read goes with it.
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let source = serde_json::to_vec(&fitted).unwrap();
    let lowered = lower(&source, &proposal, 0, ShapeTreatment::Held).unwrap();
    assert_eq!(
        lowered.expression_text,
        "expit(XI_0 + XI_1 * ((CPRE_i - XI_REF_CPRE) / XI_SCALE_CPRE))"
    );
    assert_eq!(lowered.held(), ["XI_REF_CPRE", "XI_SCALE_CPRE"]);
    let after = load_model_package(&lowered.bytes).unwrap().package;
    let ids: Vec<&str> = after
        .scientific_model
        .parameters
        .iter()
        .map(|p| p.id.0.as_str())
        .collect();
    assert!(
        ["C50", "TH0", "TH1"].iter().all(|id| !ids.contains(id)),
        "{ids:?}"
    );
    let reference = after
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "XI_REF_CPRE")
        .unwrap();
    assert_eq!(
        (reference.value, reference.unit.symbol.as_str()),
        (2.0, "mg/L")
    );
    let held = held_request(Some(&after), None, &lowered.held()).unwrap();
    let plan =
        mantra_fit::uncertainty::compile_with_held(&after, Some(&held), &population).unwrap();
    let refitted = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &FitConfig {
            max_iterations: 2,
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        value_of(&refitted, "XI_REF_CPRE"),
        2.0,
        "a held reference does not move"
    );
    assert_eq!(value_of(&refitted, "XI_SCALE_CPRE"), 1.0);

    // A logarithm has no value at an empty compartment. The regression leaves those doses out
    // and says so; the slot is evaluated at every dose, so the proposal is not lowered.
    let log_only = propose(
        &samples,
        &dosing_proposal_request(json!([{"kind": "log"}])),
        None,
    )
    .unwrap();
    assert_eq!(log_only.rows.excluded["out_of_bounds:CPRE:log"], 6);
    assert_eq!(log_only.library[0].undefined_rows, 6);
    let with_log = log_only
        .proposals
        .iter()
        .position(|p| p.terms == ["CPRE:log"])
        .expect("the falling bioavailability selects the only term");
    let refusal = lower(&source, &log_only, with_log, ShapeTreatment::Held)
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("has no value at 6 sampled contexts"),
        "{refusal}"
    );

    // The null of this slot reads no driver: the pre-dose concentration goes with the old
    // expression, since an event-scoped parameter no dose value reaches does not compile.
    let null_operations = slot_operations(
        &source,
        "F_i",
        &mantra_model::Expression::Constant { value: 1.0 },
        &[],
    )
    .unwrap();
    assert!(null_operations
        .iter()
        .any(|op| matches!(op, TransformOperation::RemoveIndividual { id } if id == "CPRE_i")));
    let null = apply_operations(&source, &null_operations, Gate::Compile).unwrap();
    let null = load_model_package(&null.bytes).unwrap().package;
    assert!(null
        .scientific_model
        .individual_parameters
        .iter()
        .all(|p| p.id.0 != "CPRE_i"));
    assert!(null
        .scientific_model
        .parameters
        .iter()
        .all(|p| p.id.0 != "C50"));

    // A state-derived input cannot be lowered into a slot that is not event-scoped.
    let mut continuous = proposal.clone();
    continuous.target.scope = SlotScope::Continuous;
    let refusal = lowered_expression(&continuous, 0, ShapeTreatment::Held)
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("only an event-scoped slot may read"),
        "{refusal}"
    );
}

#[test]
fn an_estimated_shape_becomes_a_positive_parameter_of_the_lowered_model() {
    let (package, population, fit) = covariate_teacher();
    let policy = RuntimePolicy::default();
    let inputs = SampleInputs {
        package: &package,
        fit: &fit,
        population: &population,
        event_fingerprint: "events",
        policy: &policy,
        fold_fits: &[],
        threads: None,
    };
    let samples = sample(&inputs, &covariate_sample_request()).unwrap();
    let mut request = covariate_proposal_request();
    request.library.inputs[0].terms = vec![TermSpec::Saturating { kappa: 1.0 }];
    request.library.inputs[1].terms = vec![TermSpec::Linear {
        chart: InputChart::Identity,
    }];
    let proposal = propose(&samples, &request, None).unwrap();
    let index = proposal
        .proposals
        .iter()
        .position(|p| p.terms.iter().any(|t| t == "WT:saturating(1)"))
        .expect("the weight effect is strong enough to be selected");
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let source = serde_json::to_vec(&fitted).unwrap();
    let held = lower(&source, &proposal, index, ShapeTreatment::Held).unwrap();
    assert!(held.parameters.iter().all(|p| p.role != "shape"));
    let estimated = lower(&source, &proposal, index, ShapeTreatment::Estimated).unwrap();
    let shape = estimated
        .parameters
        .iter()
        .find(|p| p.role == "shape")
        .unwrap();
    assert_eq!((shape.id.as_str(), shape.value), ("XI_K1", 1.0));
    assert!(estimated.expression_text.contains("XI_K1 + WT / 70.0"));
    assert!(estimated.expression_text.contains("1.0 / (XI_K1 + 1.0)"));
    let after = load_model_package(&estimated.bytes).unwrap().package;
    let declared = after
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "XI_K1")
        .unwrap();
    assert_eq!(declared.domain, ParameterDomain::Positive);
    after.compile().unwrap();
}

#[test]
fn a_log_saturating_term_lowers_to_the_logarithm_of_its_factor_with_a_shape_of_its_own() {
    let (package, population, fit) = covariate_teacher();
    let policy = RuntimePolicy::default();
    let inputs = SampleInputs {
        package: &package,
        fit: &fit,
        population: &population,
        event_fingerprint: "events",
        policy: &policy,
        fold_fits: &[],
        threads: None,
    };
    let samples = sample(&inputs, &covariate_sample_request()).unwrap();
    let mut request = covariate_proposal_request();
    request.library.inputs[0].terms = vec![TermSpec::LogSaturating { kappa: 1.0 }];
    request.library.inputs[1].terms = vec![TermSpec::Linear {
        chart: InputChart::Identity,
    }];
    let proposal = propose(&samples, &request, None).unwrap();
    let index = proposal
        .proposals
        .iter()
        .position(|p| p.terms.iter().any(|t| t == "WT:log_saturating(1)"))
        .expect("the weight effect is strong enough to be selected");
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let source = serde_json::to_vec(&fitted).unwrap();
    let held = lower(&source, &proposal, index, ShapeTreatment::Held).unwrap();
    assert!(held.parameters.iter().all(|p| p.role != "shape"));
    let estimated = lower(&source, &proposal, index, ShapeTreatment::Estimated).unwrap();
    let shape = estimated
        .parameters
        .iter()
        .find(|p| p.role == "shape")
        .unwrap();
    assert_eq!((shape.id.as_str(), shape.value), ("XI_K1", 1.0));
    assert!(
        held.expression_text
            .contains("log((WT / 70.0) * 2.0 / (1.0 + WT / 70.0))"),
        "{}",
        held.expression_text
    );
    assert!(
        estimated
            .expression_text
            .contains("log((WT / 70.0) * (XI_K1 + 1.0) / (XI_K1 + WT / 70.0))"),
        "{}",
        estimated.expression_text
    );
    let after = load_model_package(&estimated.bytes).unwrap().package;
    let declared = after
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == "XI_K1")
        .unwrap();
    assert_eq!(declared.domain, ParameterDomain::Positive);
    after.compile().unwrap();
}
