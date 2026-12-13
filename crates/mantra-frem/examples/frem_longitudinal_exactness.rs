// Matrices here are indexed by row and column together.
#![allow(clippy::needless_range_loop)]

//! Issue #212's Stage 2 exactness evidence (`validation/frem/longitudinal/`), every commit.
//!
//! `cargo run --release -p mantra-frem --example frem_longitudinal_exactness -- <report.json>`
//! writes:
//!
//! - **oracle**: on the linear random intercept/slope trajectory, where `LaplaceContinuous` is the
//!   joint likelihood, each subject's term, conditional mode and posterior covariance against
//!   `mantra-reference`'s stacked Gaussian and sweep (irregular times, equal repeats, named
//!   missing measurements, a subject with measurements only, one with responses only, one with
//!   nothing observed);
//! - **prediction**: `frem predict`'s retrospective and prospective predictions against the
//!   oracle's posterior predictive mean and variance, and whether moving every value after the
//!   cutoff leaves the prospective report bit-identical (and moves the retrospective one);
//! - **integration**: on the weight/paracetamol example (the paper's time-varying weight rates,
//!   issue #303), the engine's predictions at the true random effects against the weight and
//!   concentration `validation/scripts/frem_weight_pk.py` integrates independently
//!   (`fixtures/weight_pk/reference.json`): the FREM package, which smooths the input's switch,
//!   against the simulator's smoothed switch, and its exact-switch twin against the exact switch,
//!   across nine infusion boundaries and weights asynchronous with the samples; and how far the
//!   smoothing moves the simulator's own truth;
//! - **derivatives**: the dense Laplace closure's gradient on the coupled nonlinear weight/PK
//!   model against central differences of the engine's objective, and its Hessian against central
//!   differences of the implicit adjoint gradient, which is held to the closure's gradient at the
//!   point (issue #333: differencing the closure itself made this the run's slowest node);
//! - **overlap**: the pathway-overlap statistic of a flat trajectory (an exact null) and of one
//!   with a random slope, and the flat one's refusal;
//! - **identification**: the efficient information of a measurement-only trajectory's variance
//!   components and measurement error for four measurement designs, from one baseline
//!   measurement (not identified) to three distinct times;
//! - **refusals**: what compilation and binding refuse by name: the response reading a trajectory
//!   effect (the covariate's effect counted twice), feedback, a dose into the trajectory, the
//!   measured covariate read as known data, a measurement outside the declared window.

use mantra_data::{
    compile_event_document, load_event_document, EventKind, EventRecord, SegmentedPopulation,
    SubjectEvents,
};
use mantra_engine::{eta_posterior_covariance, evaluate_population, simulate_subject_predictions};
use mantra_frem::{predict, FremPredictionMode, FremPredictionRequest};
use mantra_information::{
    laplace_expected_score_information, pathway_overlap, LaplaceDraws, PathwayOverlapOutcome,
};
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem_trajectory::{
    reference_trajectory_posterior, reference_trajectory_prediction,
    reference_trajectory_subject_loglik, ReferenceTrajectoryModel, ReferenceTrajectorySubject,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

const LINEAR: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json");
const LINEAR_EVENTS: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json");
const FLAT: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/flat_trajectory.model.json");
const WEIGHT_PK: &str = include_str!(
    "../../../validation/frem/longitudinal/fixtures/weight_pk/weight_pk_frem.model.json"
);
const WEIGHT_PK_EXACT: &str = include_str!(
    "../../../validation/frem/longitudinal/fixtures/weight_pk/weight_pk_frem_exact_switch.model.json"
);
const WEIGHT_PK_EVENTS: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/weight_pk/weight_pk.events.json");
const REFERENCE: &str =
    include_str!("../../../validation/frem/longitudinal/fixtures/weight_pk/reference.json");

fn policy() -> RuntimePolicy {
    RuntimePolicy::default()
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .and_then(|loaded| loaded.package.compile())
        .map_err(|e| e.to_string())
}

fn bound(document: &Value, population: &SegmentedPopulation) -> ExecutableModelPlan {
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        compile(document).unwrap(),
        &population.declarations,
    )
    .unwrap();
    mantra_engine::frem::bind_frem_declarations(plan, &population.declarations).unwrap()
}

fn population(events: &str) -> SegmentedPopulation {
    compile_event_document(&load_event_document(events.as_bytes()).unwrap().document).unwrap()
}

fn oracle_model() -> ReferenceTrajectoryModel {
    ReferenceTrajectoryModel {
        intercept: 3.2,
        slope: 0.05,
        response_mean: 1.0,
        coupling: 0.4,
        omega: [
            [0.09, 0.03, 0.002],
            [0.03, 0.16, -0.004],
            [0.002, -0.004, 0.0009],
        ],
        measurement_variance: 0.01,
        residual_variance: 0.04,
    }
}

type Records = (Vec<(f64, Option<f64>)>, Vec<(f64, Option<f64>)>);

/// A subject's measurements and responses from the event document itself (before lowering),
/// up to `cutoff` where one is given.
fn document_records(events: &str, subject: &str, cutoff: Option<f64>) -> Records {
    let document = load_event_document(events.as_bytes()).unwrap().document;
    let mut measurements = Vec::new();
    let mut responses = Vec::new();
    for record in document.records.iter().filter(|r| r.subject.0 == subject) {
        if cutoff.is_some_and(|c| record.time > c) {
            continue;
        }
        match &record.event {
            EventKind::CovariateMeasurement { value, .. } => {
                measurements.push((record.time, *value))
            }
            EventKind::Observation { value } => responses.push((record.time, Some(*value))),
            _ => responses.push((record.time, None)),
        }
    }
    (measurements, responses)
}

fn oracle_section() -> Value {
    let document: Value = serde_json::from_str(LINEAR).unwrap();
    let pop = population(LINEAR_EVENTS);
    let plan = bound(&document, &pop);
    let evaluation = evaluate_population(&plan, &pop, &policy()).unwrap();
    let mut rows = Vec::new();
    for (subject, events) in evaluation.subjects.iter().zip(&pop.subjects) {
        let (measurements, responses) = document_records(LINEAR_EVENTS, &subject.subject.0, None);
        let reference = ReferenceTrajectorySubject {
            measurements: &measurements,
            responses: &responses,
        };
        let loglik = reference_trajectory_subject_loglik(&reference, &oracle_model());
        let (mean, covariance) = reference_trajectory_posterior(&reference, &oracle_model());
        let posterior =
            eta_posterior_covariance(&plan, events, &subject.eta, Default::default()).unwrap();
        let mode_error = (0..3)
            .map(|i| (subject.eta[i] - mean[i]).abs())
            .fold(0.0f64, f64::max);
        let covariance_error = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| {
                (posterior[i][j] - covariance[i][j]).abs()
                    / (covariance[i][i] * covariance[j][j]).sqrt()
            })
            .fold(0.0f64, f64::max);
        rows.push(json!({
            "subject": subject.subject.0,
            "measurements_observed": measurements.iter().filter(|m| m.1.is_some()).count(),
            "measurements_missing": measurements.iter().filter(|m| m.1.is_none()).count(),
            "responses_observed": responses.iter().filter(|r| r.1.is_some()).count(),
            "objective_term": subject.laplace_nll,
            "oracle_negative_loglik": 0.0 - loglik,
            "objective_error": (subject.laplace_nll + loglik).abs(),
            "mode_error": mode_error,
            "covariance_relative_error": covariance_error,
        }));
    }
    json!({"subjects": rows})
}

fn prediction_request(mode: FremPredictionMode, cutoff: Option<f64>) -> FremPredictionRequest {
    FremPredictionRequest {
        schema_version: mantra_frem::FREM_PREDICTION_REQUEST_SCHEMA.into(),
        mode,
        cutoff,
        times: vec![2.0, 9.0, 30.0],
        subjects: Vec::new(),
        replicates: 4000,
        seed: 20_261_024,
        quantile_probabilities: vec![0.5],
    }
}

fn prediction_report(
    events: &str,
    request: &FremPredictionRequest,
) -> mantra_frem::FremPredictionReport {
    let document: Value = serde_json::from_str(LINEAR).unwrap();
    let pop = population(events);
    let plan = bound(&document, &pop);
    predict(&plan, "linear", &pop, None, request, &policy()).unwrap()
}

/// The event document with every value after `cutoff` multiplied by 1.3.
fn later_values_moved(cutoff: f64) -> String {
    let mut document: Value = serde_json::from_str(LINEAR_EVENTS).unwrap();
    for record in document["records"].as_array_mut().unwrap() {
        if record["time"].as_f64().unwrap() > cutoff && record["value"].is_number() {
            record["value"] = json!(record["value"].as_f64().unwrap() * 1.3);
        }
    }
    serde_json::to_string(&document).unwrap()
}

fn prediction_section() -> Value {
    let mut modes = Vec::new();
    for (mode, cutoff, name) in [
        (FremPredictionMode::Retrospective, None, "retrospective"),
        (FremPredictionMode::Prospective, Some(4.0), "prospective"),
    ] {
        let report = prediction_report(LINEAR_EVENTS, &prediction_request(mode, cutoff));
        let (mut mean_error, mut variance_error, mut points) = (0.0f64, 0.0f64, 0);
        for subject in &report.subjects {
            let (measurements, responses) =
                document_records(LINEAR_EVENTS, &subject.subject, cutoff);
            let reference = ReferenceTrajectorySubject {
                measurements: &measurements,
                responses: &responses,
            };
            for point in subject.predictions.iter().filter(|p| p.kind == "requested") {
                let oracle =
                    reference_trajectory_prediction(&reference, &oracle_model(), point.time);
                let (mean, variance) = if point.covariate.is_some() {
                    (oracle.trajectory_mean, oracle.trajectory_variance)
                } else {
                    (oracle.response_mean, oracle.response_variance)
                };
                mean_error = mean_error.max((point.at_mode - mean).abs());
                let sd = point.standard_deviation.unwrap();
                variance_error = variance_error.max((sd * sd / variance - 1.0).abs());
                points += 1;
            }
        }
        modes.push(
            json!({"mode": name, "cutoff": cutoff, "requested_points": points,
            "largest_mean_error": mean_error, "largest_relative_variance_error": variance_error,
            "replicates": 4000,
            "variance_tolerance": 0.1}),
        );
    }
    let prospective = prediction_request(FremPredictionMode::Prospective, Some(4.0));
    let retrospective = prediction_request(FremPredictionMode::Retrospective, None);
    let moved = later_values_moved(4.0);
    let same = |events: &str, request: &FremPredictionRequest| {
        serde_json::to_string(&prediction_report(events, request)).unwrap()
    };
    json!({
        "modes": modes,
        "prospective_unchanged_by_later_values":
            same(LINEAR_EVENTS, &prospective) == same(&moved, &prospective),
        "retrospective_changed_by_later_values":
            same(LINEAR_EVENTS, &retrospective) != same(&moved, &retrospective),
    })
}

/// The engine's predictions of one package at each reference subject's true random effects, against
/// the reference's `{prefix}_wt` and `{prefix}_conc`: `(subjects, records, largest weight error,
/// largest concentration error)`, both relative.
fn against_reference(model: &str, prefix: &str) -> (usize, usize, f64, f64) {
    let document: Value = serde_json::from_str(model).unwrap();
    let pop = population(WEIGHT_PK_EVENTS);
    let plan = bound(&document, &pop);
    let reference: Value = serde_json::from_str(REFERENCE).unwrap();
    let concentration = plan
        .endpoint_index(Some(&SemanticId("pk.CONC".into())))
        .unwrap();
    let (mut weight_error, mut concentration_error, mut records) = (0.0f64, 0.0f64, 0);
    for (subject, truth) in pop
        .subjects
        .iter()
        .zip(reference["subjects"].as_array().unwrap())
    {
        assert_eq!(subject.subject.0, truth["id"].as_str().unwrap());
        let eta: Vec<f64> = serde_json::from_value(truth["eta"].clone()).unwrap();
        let predictions =
            simulate_subject_predictions(&plan, subject, &eta, Default::default()).unwrap();
        let lookup = |times: &str, values: &str, time: f64| -> f64 {
            let t = truth[times].as_array().unwrap();
            let k = t.iter().position(|x| x.as_f64().unwrap() == time).unwrap();
            truth[values][k].as_f64().unwrap()
        };
        for prediction in &predictions {
            let (want, error) = if prediction.endpoint == concentration {
                (
                    lookup("pk_times", &format!("{prefix}_conc"), prediction.time),
                    &mut concentration_error,
                )
            } else {
                (
                    lookup("wt_times", &format!("{prefix}_wt"), prediction.time),
                    &mut weight_error,
                )
            };
            *error = error.max((prediction.prediction - want).abs() / want.abs());
            records += 1;
        }
    }
    (
        pop.subjects.len(),
        records,
        weight_error,
        concentration_error,
    )
}

/// The largest relative difference between the reference's smoothed and exact truths: how far the
/// declared smoothing moves what the model predicts, from the independent simulator alone.
fn smoothing_effect() -> (f64, f64) {
    let reference: Value = serde_json::from_str(REFERENCE).unwrap();
    let largest = |exact: &str, smoothed: &str| {
        let mut out = 0.0f64;
        for subject in reference["subjects"].as_array().unwrap() {
            for (a, b) in subject[exact]
                .as_array()
                .unwrap()
                .iter()
                .zip(subject[smoothed].as_array().unwrap())
            {
                let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                out = out.max((a - b).abs() / a.abs());
            }
        }
        out
    };
    (
        largest("true_wt", "smoothed_wt"),
        largest("true_conc", "smoothed_conc"),
    )
}

fn integration_section() -> Value {
    let (subjects, records, weight_error, concentration_error) =
        against_reference(WEIGHT_PK, "smoothed");
    let (_, _, exact_weight_error, exact_concentration_error) =
        against_reference(WEIGHT_PK_EXACT, "true");
    let (smoothing_weight, smoothing_concentration) = smoothing_effect();
    json!({"subjects": subjects, "records": records,
           "largest_weight_relative_error": weight_error,
           "largest_concentration_relative_error": concentration_error,
           "exact_switch": {"largest_weight_relative_error": exact_weight_error,
                            "largest_concentration_relative_error": exact_concentration_error},
           "smoothing_effect": {"largest_weight_relative_difference": smoothing_weight,
                                "largest_concentration_relative_difference":
                                    smoothing_concentration}})
}

fn derivatives_section() -> Value {
    let document: Value = serde_json::from_str(WEIGHT_PK).unwrap();
    let pop = population(WEIGHT_PK_EVENTS);
    let plan = bound(&document, &pop);
    let theta = |p: &ExecutableModelPlan| {
        let mut t = p.free_fixed_coordinates();
        t.extend(p.free_residual_log_coordinates());
        t.extend(p.free_omega_chart_point().unwrap().coordinates().unwrap());
        t
    };
    let at = |t: &[f64]| {
        let p = plan.free_fixed_coordinates().len();
        let r = plan.free_residual_log_coordinates().len();
        plan.with_free_fixed_coordinates(&t[..p])
            .unwrap()
            .with_free_residual_log_coordinates(&t[p..p + r])
            .unwrap()
            .with_free_omega_coordinates(&t[p + r..])
            .unwrap()
    };
    let point = theta(&plan);
    let (gradient, hessian) =
        mantra_information::population_laplace_nll_implicit_function_theorem_closure(
            &plan,
            &pop,
            &policy(),
        )
        .unwrap();
    // The Hessian's columns are differenced from the implicit adjoint gradient, a separate
    // algorithm from the closure's (one adjoint solve per subject, no population Hessian), whose
    // value at the point is held to the closure's own gradient. The two differ by the integrator's
    // error, the closure's derivatives coming from a higher-order solve than the adjoint's.
    let adjoint = |p: &ExecutableModelPlan| {
        let result = mantra_information::population_laplace_nll_implicit_adjoint_gradient(
            p,
            &pop,
            &policy(),
        )
        .unwrap();
        assert!(
            result.failed_subjects.is_empty() && result.unconverged_subjects.is_empty(),
            "the adjoint gradient left subjects out: {:?} failed, {:?} unconverged",
            result.failed_subjects,
            result.unconverged_subjects
        );
        result.gradient.gradient
    };
    let at_point = adjoint(&plan);
    assert_eq!(at_point.parameters, gradient.gradient.parameters);
    let objective = |t: &[f64]| {
        evaluate_population(&at(t), &pop, &policy())
            .unwrap()
            .objective
            .unwrap()
    };
    let h = 1e-5;
    let scale = hessian
        .information
        .values
        .iter()
        .flatten()
        .fold(0.0f64, |a, b| a.max(b.abs()));
    let mut worst_gradient = 0.0f64;
    let mut worst_adjoint = 0.0f64;
    let mut worst_hessian = 0.0f64;
    for i in 0..point.len() {
        let closure_i = gradient.gradient.values[i];
        worst_adjoint =
            worst_adjoint.max((at_point.values[i] - closure_i).abs() / closure_i.abs().max(1.0));
        let (mut plus, mut minus) = (point.clone(), point.clone());
        plus[i] += h;
        minus[i] -= h;
        let fd = (objective(&plus) - objective(&minus)) / (2.0 * h);
        worst_gradient = worst_gradient.max((fd - closure_i).abs() / closure_i.abs().max(1.0));
        let gp = adjoint(&at(&plus)).values;
        let gm = adjoint(&at(&minus)).values;
        for j in 0..point.len() {
            let fd = (gp[j] - gm[j]) / (2.0 * h);
            worst_hessian =
                worst_hessian.max((fd - hessian.information.values[j][i]).abs() / scale.max(1.0));
        }
    }
    json!({"model": "weight_pk_frem", "subjects": pop.subjects.len(),
           "coordinates": gradient.gradient.parameters, "step": h,
           "hessian_differences": "implicit_adjoint_gradient",
           "largest_gradient_relative_error": worst_gradient,
           "largest_adjoint_closure_gradient_difference": worst_adjoint,
           "largest_hessian_error_over_scale": worst_hessian})
}

fn overlap_section() -> Value {
    let pop = population(LINEAR_EVENTS);
    let draws = LaplaceDraws {
        virtual_subjects: 8,
        seed: 20_261_024,
        run_id: None,
    };
    let mut rows = Vec::new();
    for (name, model) in [("flat (no time course)", FLAT), ("random slope", LINEAR)] {
        let plan = compile(&serde_json::from_str(model).unwrap()).unwrap();
        let check =
            pathway_overlap(&plan, &pop, &draws, "the model's own values", &policy()).unwrap();
        let trajectory = &check.trajectories[0];
        rows.push(json!({
            "trajectory": name,
            "structural_coordinates": trajectory.structural_coordinates,
            "association_coordinates": trajectory.association_coordinates,
            "relative_eigenvalue": trajectory.relative_eigenvalue,
            "least_informed_direction": trajectory.least_informed_direction,
            "outcome": trajectory.outcome,
            "refusal": mantra_information::pathway_overlap_refusal(&check).map(|e| e.to_string()),
        }));
        assert_eq!(
            trajectory.outcome == PathwayOverlapOutcome::Null,
            name.starts_with("flat")
        );
    }
    json!({"null_below": mantra_information::PATHWAY_OVERLAP_NULL_BELOW, "trajectories": rows})
}

/// The linear trajectory without the response: a covariate process measured with error alone.
fn measurement_only_model() -> Value {
    let mut model: Value = serde_json::from_str(LINEAR).unwrap();
    let sm = &mut model["scientific_model"];
    sm["id"] = json!("measurement-only-trajectory");
    let keep = ["A0", "A1", "SIGMA_W"];
    let parameters: Vec<Value> = sm["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| keep.contains(&p["id"].as_str().unwrap()))
        .cloned()
        .collect();
    sm["parameters"] = json!(parameters);
    sm["random_effects"][0]["effects"] = json!(["ETA_B0", "ETA_B1"]);
    sm["random_effects"][0]["covariance"] = json!([[0.16, -0.004], [-0.004, 0.0009]]);
    let individuals: Vec<Value> = sm["individual_parameters"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["id"] != "MU_i")
        .cloned()
        .collect();
    sm["individual_parameters"] = json!(individuals);
    let endpoints: Vec<Value> = sm["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["id"] == "WT_OBS")
        .cloned()
        .collect();
    sm["endpoints"] = json!(endpoints);
    sm["interface"]["outputs"] = json!([]);
    let trajectory = &mut sm["frem"]["trajectories"][0];
    trajectory["associated_effects"] = json!([]);
    trajectory["structural"] = json!(false);
    trajectory["structural_parameters"] = json!([]);
    model
}

/// Twenty subjects, each measured at `times` (one record per entry; a time listed twice is a
/// repeat).
fn measurement_design(times: &[f64]) -> SegmentedPopulation {
    let subjects: Vec<SubjectEvents> = (0..20)
        .map(|i| {
            let subject = SubjectId(format!("S{i:02}"));
            SubjectEvents {
                subject: subject.clone(),
                events: times
                    .iter()
                    .enumerate()
                    .map(|(row, &time)| EventRecord {
                        record_values: Default::default(),
                        nominal_time: None,
                        subject: subject.clone(),
                        time,
                        order: None,
                        source_row: i * times.len() + row,
                        endpoint: Some(SemanticId("WT".into())),
                        event: EventKind::Observation { value: 3.2 },
                    })
                    .collect(),
            }
        })
        .collect();
    SegmentedPopulation {
        total_records: subjects.iter().map(|s| s.events.len()).sum(),
        subjects,
        declarations: Default::default(),
    }
}

fn identification_section() -> Result<Value, String> {
    let plan = compile(&measurement_only_model())?;
    let draws = LaplaceDraws {
        virtual_subjects: 8,
        seed: 20_261_024,
        run_id: None,
    };
    let mut rows = Vec::new();
    for (name, times) in [
        ("one baseline measurement", vec![0.0]),
        ("two times", vec![0.0, 10.0]),
        ("two times, one repeated", vec![0.0, 0.0, 10.0]),
        ("three times", vec![0.0, 5.0, 10.0]),
    ] {
        let information = laplace_expected_score_information(
            &plan,
            &measurement_design(&times),
            &draws,
            0.0,
            &policy(),
        )
        .map_err(|e| e.to_string())?;
        let full = information.score.ok_or("a virtual subject failed")?;
        // Every coordinate is tested (nothing profiled): where every measurement is at time
        // zero the slope's fixed effect is itself uninformed, and a profiled block would not
        // factor. The least-informed direction names what the design cannot separate.
        let n = full.len();
        let scale: Vec<f64> = (0..n).map(|i| full[i][i].sqrt()).collect();
        let scaled: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        // An uninformed coordinate's row is zero: its eigenvalue is a null.
                        if scale[i] > 0.0 && scale[j] > 0.0 {
                            full[i][j] / (scale[i] * scale[j])
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let system = mantra_manifolds::symmetric_eigen(&scaled).map_err(|e| e.to_string())?;
        let smallest = system.values.iter().copied().fold(f64::INFINITY, f64::min);
        let cutoff = mantra_information::PATHWAY_OVERLAP_NULL_BELOW;
        // Every null direction, by the coordinates that carry it.
        let nulls: Vec<Value> = system
            .values
            .iter()
            .zip(&system.vectors)
            .filter(|(value, _)| **value < cutoff)
            .map(|(value, vector)| {
                let carried: Vec<Value> = vector
                    .iter()
                    .zip(&information.parameters)
                    .filter(|(v, _)| v.abs() > 0.1)
                    .map(|(v, name)| json!({"coordinate": name, "component": v}))
                    .collect();
                json!({"eigenvalue": value, "carried_by": carried})
            })
            .collect();
        rows.push(json!({
            "design": name, "times": times, "coordinates": information.parameters,
            "relative_eigenvalue": smallest, "null_directions": nulls,
            "identified": smallest >= cutoff,
        }));
    }
    Ok(
        json!({"operator": "laplace_expected_score_information", "virtual_subjects": 8,
              "subjects": 20, "designs": rows}),
    )
}

fn refusal_section() -> Value {
    let linear: Value = serde_json::from_str(LINEAR).unwrap();
    let mutate = |f: &dyn Fn(&mut Value)| {
        let mut model = linear.clone();
        f(&mut model["scientific_model"]);
        compile(&model).err()
    };
    let rows = vec![
        (
            "the response reads a trajectory effect (double counting)",
            mutate(&|sm| {
                sm["interface"]["outputs"][0]["expression"]["args"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"op": "random_effect", "id": "ETA_B0"}));
            }),
        ),
        (
            "the trajectory reads another state (feedback)",
            mutate(&|sm| {
                sm["components"][0]["derivatives"][0] = json!({"op": "add", "args": [
                {"op": "individual", "id": "S_i"},
                {"op": "multiply", "args": [{"op": "constant", "value": 0.01}, {"op": "state", "id": "R"}]}]});
            }),
        ),
        (
            "a dose enters the trajectory state",
            mutate(&|sm| {
                sm["components"][0]["dosing"]["iv"]["compartment"] = json!("W");
            }),
        ),
        (
            "the measured covariate is read as known data",
            mutate(&|sm| {
                sm["individual_parameters"][0]["expression"]["args"]
                    .as_array_mut()
                    .unwrap()
                    .push(
                        json!({"op": "multiply", "args": [{"op": "constant", "value": 0.0},
                                                         {"op": "covariate", "id": "WT"}]}),
                    );
            }),
        ),
    ];
    let pop = population(LINEAR_EVENTS);
    let plan = bound(&linear, &pop);
    let mut outside = pop.subjects[0].clone();
    if let Some(record) = outside
        .events
        .iter_mut()
        .find(|r| r.endpoint.as_ref().is_some_and(|e| e.0 == "WT"))
    {
        record.time = 150.0;
    }
    outside.events.sort_by(mantra_data::execution_order);
    let window = mantra_engine::covariates::bind_subject_covariates(&plan, &outside)
        .err()
        .map(|e| e.to_string());
    let mut out: Vec<Value> = rows
        .into_iter()
        .map(|(case, refusal)| json!({"case": case, "stage": "compile", "refusal": refusal}))
        .collect();
    out.push(
        json!({"case": "a measurement outside the declared window", "stage": "binding",
                    "refusal": window}),
    );
    json!(out)
}

fn main() {
    let path = std::env::args().nth(1).expect("the report path");
    let report = json!({
        "schema_version": "mantra.frem-longitudinal-exactness/v1alpha1",
        "oracle": oracle_section(),
        "prediction": prediction_section(),
        "integration": integration_section(),
        "derivatives": derivatives_section(),
        "overlap": overlap_section(),
        "identification": identification_section().unwrap_or_else(|e| json!({"error": e})),
        "refusals": refusal_section(),
    });
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
}
