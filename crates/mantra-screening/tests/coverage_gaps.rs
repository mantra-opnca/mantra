//! Branches of the screening the other suites leave unexercised (issue #432): the feasibility
//! stage's refusals of lumped occasion etas on a `generic_ode` component and of an inferred
//! occasion process, and its failure where a dose cannot be lowered; a fixed real coefficient's interval class in both interval readers; the
//! limit on fitted candidates, refused by name before any fit; a baseline policy's label; an
//! excluded record, which the separation counts apart and never sums; and a segmented occasion
//! fit, which no score test reads as its null.

mod support;

use mantra_data::{
    compile_event_document, load_event_document, CanonicalEventDocument, EventKind,
    SegmentedPopulation,
};
use mantra_model::{load_model_package, RuntimePolicy};
use mantra_screening::policy::PolicyIdentity;
use mantra_screening::separation::separation;
use mantra_screening::stages::feasibility::{compile_against, run, FeasibilityOutput};
use mantra_screening::stages::objective::{
    occasion_intervals, population_intervals, ParameterIntervalKind,
};
use mantra_screening::stages::StageRecord;
use mantra_screening::{
    screen, FailureClass, ResourceLimits, Runtime, RuntimeReference, Stage, StageStatus,
};
use serde_json::{json, Value};
use support::*;

fn model_at(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

fn events_at(path: &str) -> (CanonicalEventDocument, SegmentedPopulation) {
    let document = load_event_document(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    (document, population)
}

/// The feasibility stage of `model` on `events` as a request with an occasion-aware fitter (or
/// none) declares it under catalog `catalog_version`.
fn feasibility(
    model: Value,
    document: &CanonicalEventDocument,
    population: &SegmentedPopulation,
    catalog_version: u32,
    occasion_fitter_declared: bool,
) -> StageRecord<FeasibilityOutput> {
    let package = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package;
    let plan = compile_against(&package, population).unwrap();
    run(
        "cand:test",
        &plan,
        &package,
        document,
        population,
        &[],
        catalog_version,
        occasion_fitter_declared,
    )
}

fn assert_unsupported(record: &StageRecord<FeasibilityOutput>, code: &str, message: &str) {
    assert_eq!(record.status, StageStatus::Unsupported, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some(code));
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, code);
    assert_eq!(failure.operator_or_objective, "feasibility");
    assert!(failure.message.contains(message), "{}", failure.message);
}

/// The lumped fixture with its analytical component replaced by the same one-compartment oral
/// system written as a `generic_ode`.
fn lumped_on_generic_ode() -> Value {
    let mut model = model_at("fixtures/one_compartment_oral_iov_lumped.model.json");
    let individual = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let absorbed = json!({"op": "multiply", "args": [individual("Ka_i"), state("Depot")]});
    model["scientific_model"]["components"] = json!([{
        "kind": "generic_ode",
        "id": "PK",
        "compartments": ["Depot", "Central"],
        "derivatives": [
            {"op": "negate", "arg": absorbed},
            {"op": "subtract", "left": absorbed, "right": {"op": "multiply", "args": [
                {"op": "divide", "numerator": individual("CL_i"),
                 "denominator": individual("V_i")},
                state("Central"),
            ]}},
        ],
        "dosing": {"mode": "direct", "dose_compartment": "Depot"},
    }]);
    model["scientific_model"]["endpoints"][0]["prediction"] =
        json!({"compartment": {"id": "Central"}});
    model
}

/// Lumped occasion etas are screened under catalog v2 on the kernels whose masked per-segment
/// execution exists; on a `generic_ode` component they are refused by their own code, and under
/// catalog v1 by the level, before the kernel is read.
#[test]
fn lumped_occasion_etas_on_a_generic_ode_component_are_refused_by_name() {
    let (document, population) = events_at("fixtures/one_compartment_oral_iov_lumped.events.json");
    let record = feasibility(lumped_on_generic_ode(), &document, &population, 2, false);
    assert_unsupported(
        &record,
        "iov_lumped_kernel_unsupported",
        "lumped inter-occasion effects on a generic_ode component are not executed",
    );
    let record = feasibility(lumped_on_generic_ode(), &document, &population, 1, false);
    assert_unsupported(
        &record,
        "unsupported_random_effect_level",
        "v1 screens subject-level random effects only (catalog v2 screens lumped IOV)",
    );
    // The analytical kernel with the same etas is feasible.
    let analytical = model_at("fixtures/one_compartment_oral_iov_lumped.model.json");
    let record = feasibility(analytical, &document, &population, 2, false);
    assert_eq!(record.status, StageStatus::Completed, "{record:?}");
}

/// An inferred occasion process is a level no catalog screens. Under catalog v1 its occasion
/// block is refused as one; under catalog v2 with an occasion-aware fitter it passes the
/// occasion-block checks and is refused by its own level's word.
#[test]
fn an_inferred_occasion_process_is_refused_with_its_level_named() {
    let (document, population) = events_at("fixtures/one_compartment_oral_iov_lumped.events.json");
    let model = || model_at("fixtures/one_compartment_oral_segmented_iov.model.json");
    let record = feasibility(model(), &document, &population, 1, false);
    assert_unsupported(
        &record,
        "unsupported_random_effect_level",
        "the model declares an occasion-level random-effect block; v1 screens subject-level",
    );
    let record = feasibility(model(), &document, &population, 2, true);
    assert_unsupported(
        &record,
        "unsupported_random_effect_level",
        "the model declares a inferred_occasion-level random-effect block",
    );
}

/// A dose that cannot be lowered for execution (instantaneous, with no amount) fails the stage
/// as a data failure naming the subject, after every declaration was admitted.
#[test]
fn a_dose_that_cannot_be_lowered_fails_feasibility_naming_its_subject() {
    let (document, mut population) = events_at(BASE_EVENTS);
    let subject = &mut population.subjects[1];
    let name = subject.subject.0.clone();
    let dose = subject
        .events
        .iter_mut()
        .find(|r| matches!(r.event, EventKind::Dose { .. }))
        .unwrap();
    if let EventKind::Dose { amount, .. } = &mut dose.event {
        *amount = None;
    }
    let record = feasibility(model_at(BASE_MODEL), &document, &population, 1, false);
    assert_eq!(record.status, StageStatus::Failed, "{record:?}");
    assert_eq!(record.reason.as_deref(), Some("dose_lowering_failed"));
    let failure = record.failure.as_ref().unwrap();
    assert_eq!(failure.code, "dose_lowering_failed");
    assert_eq!(failure.stage, Stage::Feasibility);
    assert_eq!(failure.class, FailureClass::DataGeneration);
    assert_eq!(
        failure.message,
        format!("subject {name}: validation error: instantaneous dose requires amount")
    );
    assert!(record.output.is_none());
}

/// A single-level report's fixed real coefficient (an allometric exponent) is a coefficient, its
/// Omega variance a random-effect variance and everything else `Other`, each with the estimate
/// and standard deviation the committed report states.
#[test]
fn a_fixed_real_coefficient_is_classed_a_coefficient_in_a_population_report() {
    let raw: Value = serde_json::from_slice(
        &std::fs::read(
            root().join("validation/covariates_time_varying/reports/fit_series_aware.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let report: mantra_fit::ParameterUncertaintyReport =
        serde_json::from_value(raw["uncertainty"].clone()).unwrap();
    let intervals = population_intervals(&report);
    let summaries = raw["uncertainty"]["parameter_summaries"]
        .as_array()
        .unwrap();
    assert_eq!(intervals.len(), summaries.len());
    for (interval, summary) in intervals.iter().zip(summaries) {
        assert_eq!(interval.estimate, summary["natural"]["estimate"].as_f64());
        assert_eq!(
            interval.standard_deviation,
            summary["natural"]["standard_deviation"].as_f64()
        );
    }
    let kinds: Vec<(&str, ParameterIntervalKind)> = intervals
        .iter()
        .map(|i| (i.parameter.as_str(), i.kind))
        .collect();
    use ParameterIntervalKind::{Coefficient, Other, RandomEffectVariance};
    assert_eq!(
        kinds,
        [
            ("CL", Other),
            ("V", Other),
            ("THETA_ALLO", Coefficient),
            ("SIGMA_ADD", Other),
            ("SIGMA_PROP", Other),
            ("omega_variance[ETA_CL]", RandomEffectVariance),
        ]
    );
}

/// The occasion reader classes a fixed real coordinate a coefficient too (the committed
/// occasion report holds none, so one of its coordinates is relabelled).
#[test]
fn a_fixed_real_coefficient_is_classed_a_coefficient_in_an_occasion_report() {
    let mut raw: Value = serde_json::from_slice(
        &std::fs::read(
            root().join("validation/iov_uncertainty/reports/occasion_uncertainty_round_trip.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        raw["parameter_summaries"][1]["descriptor"]["parameter"],
        "V"
    );
    raw["parameter_summaries"][1]["descriptor"]["kind"] = json!("fixed_real");
    let report: mantra_fit::OccasionParameterUncertaintyReport =
        serde_json::from_value(raw).unwrap();
    let kinds: Vec<ParameterIntervalKind> =
        occasion_intervals(&report).iter().map(|i| i.kind).collect();
    use ParameterIntervalKind::{Coefficient, Other, RandomEffectVariance};
    assert_eq!(
        kinds,
        [
            Other,
            Coefficient,
            RandomEffectVariance,
            RandomEffectVariance,
            Other
        ]
    );
}

/// A run whose compiling candidates outnumber the request's limit is refused by name, with both
/// counts, before anything is fitted; at the limit it is not refused for it.
#[test]
fn more_compiling_candidates_than_the_limit_are_refused_before_any_fit() {
    let mut request = small_request();
    request.runtime = Some(RuntimeReference {
        runtime_policy: None,
        limits: ResourceLimits {
            max_fitted_candidates: Some(7),
        },
    });
    let (document, population) = events_at(BASE_EVENTS);
    let error = match screen(
        &base_model_bytes(),
        &document,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    ) {
        Ok(_) => panic!("eight compiling candidates are over a limit of seven"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("8 candidates compile; the request's limit on fitted candidates is 7"),
        "{error}"
    );
}

/// A baseline is named by its id and version, a main policy by its preset, or by its id alone.
#[test]
fn a_policy_label_reads_its_version_before_its_preset() {
    let identity = |version: Option<u32>, preset: Option<mantra_screening::PolicyPreset>| {
        PolicyIdentity {
            id: "objective_only".into(),
            version,
            preset,
            levers: None,
        }
        .label()
    };
    assert_eq!(identity(Some(1), None), "objective_only/1");
    assert_eq!(
        identity(Some(1), Some(mantra_screening::PolicyPreset::V6)),
        "objective_only/1"
    );
    assert_eq!(
        identity(None, Some(mantra_screening::PolicyPreset::V6)),
        "objective_only/v6"
    );
    assert_eq!(identity(None, None), "objective_only");
}

/// An excluded observation is counted apart in the separation and never summed: the pair's sums
/// drop by exactly that record's term and its count moves from summed to excluded.
#[test]
fn an_excluded_record_is_skipped_by_the_separation_and_counted() {
    let (_, population) = base_events();
    let a = load_model_package(&base_model_bytes()).unwrap().package;
    let mut changed: Value = serde_json::from_slice(&base_model_bytes()).unwrap();
    changed["scientific_model"]["parameters"][1]["value"] = json!(40.0);
    let b = load_model_package(&serde_json::to_vec(&changed).unwrap())
        .unwrap()
        .package;
    let (plan_a, plan_b) = (a.compile().unwrap(), b.compile().unwrap());
    let solver = RuntimePolicy::default().generic_ode_solver;
    let whole = separation("a", "b", &plan_a, &plan_b, &population, solver);
    assert_eq!(whole.status, StageStatus::Completed, "{whole:?}");
    assert_eq!(whole.records_skipped.excluded, 0);

    let mut thinned = population.clone();
    let record = thinned.subjects[0]
        .events
        .iter_mut()
        .find(|r| matches!(r.event, EventKind::Observation { .. }))
        .unwrap();
    let row = record.source_row;
    record.event = EventKind::ExcludedObservation {
        value: None,
        reason: "assay failure".into(),
    };
    let pair = separation("a", "b", &plan_a, &plan_b, &thinned, solver);
    assert_eq!(pair.status, StageStatus::Completed, "{pair:?}");
    assert_eq!(pair.records_skipped.excluded, 1);
    assert_eq!(pair.records_summed + 1, whole.records_summed);

    // The record's own term, by hand at eta = 0 under each law.
    let subject = &population.subjects[0];
    let eta = vec![0.0; plan_a.eta_ids.len()];
    let pa = mantra_engine::simulate_subject(&plan_a, subject, &eta, solver).unwrap();
    let pb = mantra_engine::simulate_subject(&plan_b, subject, &eta, solver).unwrap();
    let x = pa.iter().find(|p| p.source_row == row).unwrap();
    let y = pb.iter().find(|p| p.source_row == row).unwrap();
    let d = x.prediction - y.prediction;
    assert!(d != 0.0);
    let term_a = d * d / plan_a.endpoint_residual(0).variance(x.prediction, None);
    let term_b = d * d / plan_b.endpoint_residual(0).variance(y.prediction, None);
    let close = |left: f64, right: f64| (left - right).abs() <= 1e-9 * right.abs().max(1.0);
    assert!(close(
        pair.under_law_of_a.unwrap() + term_a,
        whole.under_law_of_a.unwrap()
    ));
    assert!(close(
        pair.under_law_of_b.unwrap() + term_b,
        whole.under_law_of_b.unwrap()
    ));
}

/// A one-compartment IV model whose clearance carries an inferred occasion process (at most one
/// breakpoint, a fixed count law).
fn segmented_plan() -> mantra_model::ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-null",
            "parameters": [
                {"id": "CL", "value": 3.0, "unit": {"symbol": "L/h"}, "domain": "positive",
                 "role": "structural"},
                {"id": "V", "value": 15.0, "unit": {"symbol": "L"}, "domain": "positive",
                 "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.5, "unit": {"symbol": "mg/L"},
                 "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.05]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.1]],
                 "level": {"inferred_occasion": {
                    "max_breakpoints": 1,
                    "count_law": {"kind": "fixed", "probabilities": [0.5, 0.5]},
                    "location_law": {"kind": "uniform_over_admissible_cut_sets"},
                    "inadmissible_count": "error"
                }}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply",
                 "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Four subjects, IV doses at 0 and 24 h and three samples after each.
fn segmented_population() -> SegmentedPopulation {
    use mantra_data::{DoseAdministration, EventRecord};
    let mut records = Vec::new();
    for (subject, shift) in [0.0, 0.5, -0.2, 0.3].into_iter().enumerate() {
        let id = mantra_types::SubjectId(format!("s{subject}"));
        let mut push = |time: f64, event: EventKind| {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: id.clone(),
                time,
                order: None,
                source_row: records.len(),
                event,
            });
        };
        for dose in [0.0, 24.0] {
            push(
                dose,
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
            let k = 0.2 * mantra_types::math::exp(if dose > 0.0 { shift } else { 0.0 });
            for dt in [1.0, 4.0, 12.0] {
                let value = 100.0 / 15.0 * mantra_types::math::exp(-k * dt) + 0.05 * dt;
                push(dose + dt, EventKind::Observation { value });
            }
        }
    }
    mantra_data::compile_events(&records).unwrap()
}

/// A null fit that minimizes an inferred occasion process's objective is refused by its
/// objective's name: its score test is not derived, so no candidate is scored against it.
#[test]
fn a_segmented_occasion_null_is_refused_by_its_objectives_name() {
    use mantra_engine::segmentation::{
        CandidateRecordKind, CandidateRule, SegmentationAnalysis, SegmentationRequest,
        SegmentationSupport, SEGMENTATION_REQUEST_SCHEMA,
    };
    use mantra_fit::segmented_fit::{fit_segmented, SegmentedFitConfig};
    let config = SegmentedFitConfig {
        fit: mantra_fit::FitConfig {
            max_iterations: 1,
            ..mantra_fit::FitConfig::default()
        },
        request: SegmentationRequest {
            schema_version: SEGMENTATION_REQUEST_SCHEMA.into(),
            support: SegmentationSupport {
                candidates: CandidateRule::BeforeRecords {
                    kinds: vec![CandidateRecordKind::Dose],
                },
                min_records_per_segment: 2,
                min_included_observations_per_segment: 1,
                min_cut_separation: None,
                window: None,
                max_configurations: 10,
            },
            analysis: SegmentationAnalysis::Mixture,
        },
    };
    let fit = fit_segmented(
        &segmented_plan(),
        &segmented_population(),
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let objective = fit.objective_name.clone();
    assert_eq!(objective, "SegmentedIovMixtureLaplace");
    let bytes =
        serde_json::to_vec(&mantra_fit::AnyFitResult::SegmentedOccasion(Box::new(fit))).unwrap();
    let error = match mantra_screening::covariate_score::NullFit::from_json(&bytes) {
        Ok(_) => panic!("a segmented null is read"),
        Err(error) => error,
    };
    assert!(
        matches!(error, mantra_types::MantraError::Unsupported(_)),
        "{error:?}"
    );
    assert!(
        error.to_string().contains(&format!(
            "the null fit minimizes {objective}, an inferred occasion process's objective, whose \
             score test is not derived (issue #293)"
        )),
        "{error}"
    );
}

/// A base model that reads a covariate the events do not declare compiles on its own, so every
/// candidate is enumerated; each then fails feasibility when bound against the data, by
/// `binding_failed` with the binder's message, and nothing is fitted.
#[test]
fn a_candidate_that_cannot_be_bound_to_the_data_fails_feasibility_by_name() {
    let mut model: Value = serde_json::from_slice(&base_model_bytes()).unwrap();
    let individuals = model["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let volume = individuals.iter_mut().find(|p| p["id"] == "V_i").unwrap();
    let expression = volume["expression"].take();
    volume["expression"] =
        json!({"op": "multiply", "args": [expression, {"op": "covariate", "id": "WT"}]});
    let bytes = serde_json::to_vec(&model).unwrap();
    let package = load_model_package(&bytes).unwrap().package;
    package.compile().unwrap();

    let mut request = small_request();
    request.base.model_semantic_hash = package.semantic_hash().unwrap();
    request.proposals.residual.truncate(1);
    request.proposals.iiv.truncate(1);
    let (document, population) = events_at(BASE_EVENTS);
    let report = screen(
        &bytes,
        &document,
        &population,
        &request,
        &RuntimePolicy::default(),
        &Runtime::default(),
    )
    .unwrap()
    .report;
    assert_eq!(report.ledger.len(), 2);
    for record in &report.ledger {
        let feasibility = &record.stages.feasibility;
        assert_eq!(feasibility.status, StageStatus::Failed, "{feasibility:?}");
        let failure = feasibility.failure.as_ref().unwrap();
        assert_eq!(
            (failure.code.as_str(), failure.stage, failure.class),
            (
                "binding_failed",
                Stage::Feasibility,
                FailureClass::CompileRejection
            )
        );
        assert_eq!(failure.operator_or_objective, "feasibility");
        assert!(
            failure.message.contains(
                "covariate 'WT' is read by the model but the event document declares no such \
                 covariate or series"
            ),
            "{}",
            failure.message
        );
        assert!(!record.fitted());
    }
}
