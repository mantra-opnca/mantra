// Matrices here are indexed by row and column together.
#![allow(clippy::needless_range_loop)]

//! Issue #212's exactness evidence (`validation/frem/`), every commit.
//!
//! `cargo run --release -p mantra-frem --example frem_exactness -- <report.json>` writes:
//!
//! - **oracle**: on a linear-Gaussian FREM, where `LaplaceContinuous` is the joint likelihood,
//!   each subject's term against `mantra-reference`'s dense elimination of the stacked
//!   `(y, z_O)` vector, for complete, partially observed and all-missing subjects, with weight
//!   recorded in kg and in g;
//! - **mutants**: the objective a plausible wrong implementation would report (density omitted,
//!   Jacobian omitted, the density counted once per response row, a missing covariate imputed at
//!   its mean or at its reference and scored as observed), each by the oracle, beside how far the
//!   production objective is from the right one;
//! - **units**: the objective shift of recording weight in grams, against `ln 1000` per observed
//!   weight, and the modes, which must not move;
//! - **identity**: on the nonlinear one-compartment fixture, a complete subject's joint term minus
//!   its covariate density against the response-only Laplace term with prior `N(0, V)` and each
//!   effect shifted by `B (z - mu)` (the sweep's moments), at randomly moved FREM and Omega
//!   coordinates;
//! - **conditioning**: `frem report`'s `B_S` and `V_S` against the sweep, for random joint blocks;
//! - **derivatives**: the dense Laplace closure's gradient and Hessian on the fixture against
//!   central differences of the engine's objective;
//! - **refusals**: a duplicated covariate (a singular joint block) refused, not repaired.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::{evaluate_population, evaluate_subject};
use mantra_manifolds::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem::{
    reference_frem_conditional_moments, reference_frem_subject_loglik, ReferenceCovariateTransform,
    ReferenceFremSubject,
};
use mantra_types::math::{exp, ln};
use serde_json::{json, Value};

const FIXTURE: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
const EVENTS: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.events.json");

const DOSE: f64 = 10.0;
const R: [f64; 2] = [0.8, -0.4];
const SIG: [f64; 2] = [0.9, 0.6];
const MU: [f64; 2] = [0.05, 3.0];
const OMEGA: [[f64; 4]; 4] = [
    [0.30, 0.12, 0.06, -1.1],
    [0.12, 0.20, 0.02, 0.4],
    [0.06, 0.02, 0.05, 0.5],
    [-1.1, 0.4, 0.5, 90.0],
];

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 500,
        ..RuntimePolicy::default()
    }
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(document: &Value) -> SegmentedPopulation {
    compile_event_document(
        &load_event_document(&serde_json::to_vec(document).unwrap())
            .unwrap()
            .document,
    )
    .unwrap()
}

fn linear_model(duplicate: bool) -> Value {
    let mut covariance: Vec<Vec<f64>> = OMEGA.iter().map(|r| r.to_vec()).collect();
    let mut effects = vec!["ETA1", "ETA2", "Z_WT", "Z_AGE"];
    let mut frem = vec![
        json!({"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
               "unit": {"symbol": "kg"}, "mean": "MU_WT"}),
        json!({"effect": "Z_AGE", "covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0},
               "unit": {"symbol": "a"}, "mean": "MU_AGE"}),
    ];
    let mut parameters = vec![
        json!({"id": "R1", "value": R[0], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"}),
        json!({"id": "R2", "value": R[1], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"}),
        json!({"id": "SIG1", "value": SIG[0], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        json!({"id": "SIG2", "value": SIG[1], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        json!({"id": "MU_WT", "value": MU[0], "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"}),
        json!({"id": "MU_AGE", "value": MU[1], "unit": {"symbol": "a"}, "domain": "real", "role": "covariate_mean"}),
    ];
    if duplicate {
        // A second weight coordinate identical to the first: the joint block is singular.
        for (i, row) in covariance.iter_mut().enumerate() {
            row.push(OMEGA[i][2]);
        }
        let mut last: Vec<f64> = OMEGA[2].to_vec();
        last.push(OMEGA[2][2]);
        covariance.push(last);
        effects.push("Z_WT2");
        frem.push(json!({"effect": "Z_WT2", "covariate": "WT2", "transform": {"kind": "log", "reference": 70.0},
                         "unit": {"symbol": "kg"}, "mean": "MU_WT2"}));
        parameters.push(json!({"id": "MU_WT2", "value": MU[0], "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"}));
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-exact-gaussian",
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": effects, "covariance": covariance}],
            "individual_parameters": [
                {"id": "r1_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R1"}, {"op": "random_effect", "id": "ETA1"}]}},
                {"id": "r2_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R2"}, {"op": "random_effect", "id": "ETA2"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Periph"],
                "derivatives": [{"op": "individual", "id": "r1_i"}, {"op": "individual", "id": "r2_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV1", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG1"}},
                {"id": "DV2", "component": "PK", "prediction": {"compartment": {"id": "Periph"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG2"}}
            ],
            "frem": {"covariates": frem}
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

struct Subject {
    name: &'static str,
    pattern: &'static str,
    observations: Vec<(f64, usize, f64)>,
    covariates: [Option<f64>; 2],
}

fn subjects() -> Vec<Subject> {
    vec![
        Subject {
            name: "s1",
            pattern: "complete",
            observations: vec![
                (1.0, 0, 18.4),
                (3.0, 0, 11.5),
                (1.0, 1, -0.2),
                (6.0, 1, -1.5),
            ],
            covariates: [Some(82.0), Some(35.0)],
        },
        Subject {
            name: "s2",
            pattern: "weight only",
            observations: vec![(2.0, 0, 13.1), (5.0, 0, 15.2), (5.0, 1, -3.0)],
            covariates: [Some(61.0), None],
        },
        Subject {
            name: "s3",
            pattern: "age only",
            observations: vec![(1.5, 0, 9.9), (4.0, 1, 0.7)],
            covariates: [None, Some(57.0)],
        },
        Subject {
            name: "s4",
            pattern: "none",
            observations: vec![(1.0, 0, 11.0), (2.0, 1, -1.0), (7.0, 1, -0.1)],
            covariates: [None, None],
        },
        Subject {
            name: "s5",
            pattern: "complete",
            observations: vec![
                (0.5, 0, 12.2),
                (1.0, 0, 9.6),
                (2.0, 0, 13.0),
                (4.0, 0, 15.5),
                (1.0, 1, -0.9),
                (3.0, 1, -1.1),
                (8.0, 1, -4.2),
            ],
            covariates: [Some(102.0), Some(64.0)],
        },
    ]
}

fn events(per_kg: f64, duplicate: bool) -> Value {
    let mut records = Vec::new();
    for s in subjects() {
        let mut row = 0;
        let mut covariates = vec![
            ("WT", s.covariates[0], per_kg),
            ("AGE", s.covariates[1], 1.0),
        ];
        if duplicate {
            covariates.push(("WT2", s.covariates[0], per_kg));
        }
        for (id, value, scale) in covariates {
            let mut record = json!({"subject": s.name, "time": 0.0, "order": null, "source_row": row,
                                    "kind": "covariate_value", "covariate": id});
            match value {
                Some(v) => record["value"] = json!(v * scale),
                None => record["missing"] = json!("not_recorded"),
            }
            records.push(record);
            row += 1;
        }
        records.push(
            json!({"subject": s.name, "time": 0.0, "order": null, "source_row": row,
                            "kind": "dose", "administration": "iv", "amount": DOSE}),
        );
        row += 1;
        for (t, e, v) in s.observations {
            let endpoint = ["DV1", "DV2"][e];
            records.push(
                json!({"subject": s.name, "time": t, "order": null, "source_row": row,
                                "kind": "observation", "value": v, "endpoint": endpoint}),
            );
            row += 1;
        }
    }
    let wt_unit = if per_kg == 1.0 { "kg" } else { "g" };
    let mut declarations = vec![
        json!({"id": "WT", "value": {"type": "numeric", "unit": wt_unit, "lower": 0.001},
               "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}),
        json!({"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 0.0},
               "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}),
    ];
    if duplicate {
        declarations.push(json!({"id": "WT2", "value": {"type": "numeric", "unit": wt_unit, "lower": 0.001},
                                 "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}));
    }
    json!({"schema_version": "mantra.events/v1alpha5",
           "units": {"time": "h", "amount": "1", "concentration": "1"},
           "covariates": declarations, "records": records})
}

/// The oracle's `-ln p(y_i, c_iO)` with the given covariate values, unit scale and Jacobian.
fn oracle(s: &Subject, covariates: [Option<f64>; 2], per_kg: f64, jacobian: bool) -> f64 {
    let y: Vec<f64> = s.observations.iter().map(|o| o.2).collect();
    let mean: Vec<f64> = s
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { DOSE + R[0] * t } else { R[1] * t })
        .collect();
    let residual: Vec<f64> = s
        .observations
        .iter()
        .map(|&(_, e, _)| SIG[e] * SIG[e])
        .collect();
    let loading: Vec<Vec<f64>> = s
        .observations
        .iter()
        .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
        .collect();
    let recorded = [covariates[0].map(|w| w * per_kg), covariates[1]];
    let omega: Vec<Vec<f64>> = OMEGA.iter().map(|r| r.to_vec()).collect();
    let transforms = [
        ReferenceCovariateTransform::Log { reference: 70.0 },
        ReferenceCovariateTransform::Identity { reference: 40.0 },
    ];
    let value = -reference_frem_subject_loglik(
        &ReferenceFremSubject {
            y: &y,
            mean: &mean,
            residual_variance: &residual,
            loading: &loading,
            covariates: &recorded,
            unit_scale: &[1.0 / per_kg, 1.0],
        },
        &omega,
        &MU,
        &transforms,
    );
    if jacobian {
        value
    } else {
        // The same density with the Jacobian of the recorded values left out.
        let mut log_jacobian = 0.0;
        for (k, c) in recorded.iter().enumerate() {
            if let Some(c) = c {
                let scale = [1.0 / per_kg, 1.0][k];
                log_jacobian += transforms[k].log_jacobian(scale * c) + ln(scale);
            }
        }
        value + log_jacobian
    }
}

fn covariate_density(s: &Subject) -> f64 {
    // The oracle's density of the covariates alone: a subject with no response rows.
    let omega: Vec<Vec<f64>> = OMEGA.iter().map(|r| r.to_vec()).collect();
    -reference_frem_subject_loglik(
        &ReferenceFremSubject {
            y: &[],
            mean: &[],
            residual_variance: &[],
            loading: &[],
            covariates: &s.covariates,
            unit_scale: &[1.0, 1.0],
        },
        &omega,
        &MU,
        &[
            ReferenceCovariateTransform::Log { reference: 70.0 },
            ReferenceCovariateTransform::Identity { reference: 40.0 },
        ],
    )
}

fn oracle_section() -> (Value, Value, Value) {
    let mut rows = Vec::new();
    let mut evaluations = Vec::new();
    for per_kg in [1.0, 1000.0] {
        let pop = population(&events(per_kg, false));
        let plan = bind_series_backed_covariates(compile(&linear_model(false)), &pop.declarations)
            .unwrap();
        let evaluation = evaluate_population(&plan, &pop, &policy()).unwrap();
        for (s, e) in subjects().iter().zip(&evaluation.subjects) {
            let exact = oracle(s, s.covariates, per_kg, true);
            rows.push(json!({"subject": s.name, "pattern": s.pattern, "weight_unit": if per_kg == 1.0 {"kg"} else {"g"},
                "mantra": e.laplace_nll, "oracle": exact, "absolute_error": (e.laplace_nll - exact).abs()}));
        }
        evaluations.push(evaluation);
    }
    // Mutants on the kg document.
    let evaluation = &evaluations[0];
    let mantra: f64 = evaluation.objective.unwrap();
    let exact: f64 = subjects()
        .iter()
        .map(|s| oracle(s, s.covariates, 1.0, true))
        .sum();
    let agreement = (mantra - exact).abs();
    let mean_value = [70.0 * exp(MU[0]), 40.0 + MU[1]];
    let mutant = |name: &str, description: &str, value: f64| {
        json!({"mutant": name, "description": description, "objective": value,
               "distance_from_exact": (value - exact).abs(), "production_distance": agreement,
               "margin": (value - exact).abs() / agreement.max(f64::EPSILON * exact.abs())})
    };
    let omitted: f64 = subjects()
        .iter()
        .map(|s| oracle(s, s.covariates, 1.0, true) - covariate_density(s))
        .sum();
    let no_jacobian: f64 = subjects()
        .iter()
        .map(|s| oracle(s, s.covariates, 1.0, false))
        .sum();
    let duplicated: f64 = subjects()
        .iter()
        .map(|s| {
            oracle(s, s.covariates, 1.0, true)
                + (s.observations.len() as f64 - 1.0) * covariate_density(s)
        })
        .sum();
    let imputed_mean: f64 = subjects()
        .iter()
        .map(|s| {
            let filled = [
                s.covariates[0].or(Some(mean_value[0])),
                s.covariates[1].or(Some(mean_value[1])),
            ];
            oracle(s, filled, 1.0, true)
        })
        .sum();
    let imputed_reference: f64 = subjects()
        .iter()
        .map(|s| {
            let filled = [
                s.covariates[0].or(Some(70.0)),
                s.covariates[1].or(Some(40.0)),
            ];
            oracle(s, filled, 1.0, true)
        })
        .sum();
    let mutants = json!([
        mutant(
            "density_omitted",
            "the response given the covariates alone, p(y | c_O)",
            omitted
        ),
        mutant(
            "jacobian_omitted",
            "the coordinates' density, without d z / d c",
            no_jacobian
        ),
        mutant(
            "density_per_response_row",
            "the covariate density counted once per response record",
            duplicated
        ),
        mutant(
            "missing_imputed_at_mean",
            "a missing covariate filled at exp(mu)/mu + reference and scored as observed",
            imputed_mean
        ),
        mutant(
            "missing_imputed_at_reference",
            "a missing covariate filled at its reference and scored as observed",
            imputed_reference
        ),
    ]);
    // Units: the gram document's objective is the kg one plus ln 1000 per observed weight.
    let observed_weights = subjects()
        .iter()
        .filter(|s| s.covariates[0].is_some())
        .count() as f64;
    let shift = evaluations[1].objective.unwrap() - mantra;
    let mode_change = evaluations[0]
        .subjects
        .iter()
        .zip(&evaluations[1].subjects)
        .flat_map(|(a, b)| a.eta.iter().zip(&b.eta).map(|(x, y)| (x - y).abs()))
        .fold(0.0f64, f64::max);
    let units = json!({"observed_weights": observed_weights, "objective_shift": shift,
        "expected_shift": observed_weights * ln(1000.0), "shift_error": (shift - observed_weights * ln(1000.0)).abs(),
        "largest_mode_change": mode_change});
    (json!(rows), mutants, units)
}

fn identity_section() -> Value {
    let document: Value = serde_json::from_str(FIXTURE).unwrap();
    let pop =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    let base = bind_series_backed_covariates(compile(&document), &pop.declarations).unwrap();
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let mut points = Vec::new();
    for point in 0..10 {
        // Move every FREM and Omega coordinate by up to 0.2.
        let mut frem = base.frem_coordinates();
        let mut omega = base
            .free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap();
        if point > 0 {
            for v in frem.iter_mut().chain(omega.iter_mut()) {
                *v += 0.4 * uniform();
            }
        }
        let plan = base
            .with_free_omega_coordinates(&omega)
            .unwrap()
            .with_frem_coordinates(&frem)
            .unwrap();
        let block = plan.frem().unwrap();
        let q = block.response_dimension;
        let n = q + block.dimension();
        let lee = plan.omega_lower().unwrap();
        let mut joint = vec![vec![0.0; n]; n];
        for i in 0..q {
            joint[i][..q].copy_from_slice(&lee[i][..q]);
        }
        for (k, row) in block.rows.iter().enumerate() {
            joint[q + k].clone_from(row);
        }
        let omega_joint = mantra_model::covariance_from_lower(&joint);
        let (b, v) = reference_frem_conditional_moments(&omega_joint, q, &[0, 1]);
        let mut largest = 0.0f64;
        for (subject, wt, age) in [
            ("S01", 82.0f64, 35.0),
            ("S02", 61.5, 52.0),
            ("S06", 95.0, 61.0),
        ] {
            let events = pop
                .subjects
                .iter()
                .find(|s| s.subject.0 == subject)
                .unwrap();
            let joint_term = evaluate_subject(&plan, events, &policy()).unwrap();
            let z = [
                ln(wt / 70.0) - block.means[0],
                (age - 40.0) - block.means[1],
            ];
            let shift: Vec<f64> = (0..q).map(|r| b[r][0] * z[0] + b[r][1] * z[1]).collect();
            let mut conditional = serde_json::to_value(&plan.model).unwrap();
            conditional.as_object_mut().unwrap().remove("frem");
            conditional["parameters"]
                .as_array_mut()
                .unwrap()
                .retain(|p| p["role"] != "covariate_mean");
            conditional["random_effects"][0] =
                json!({"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"], "covariance": v});
            for (index, name) in ["ETA_CL", "ETA_V", "ETA_KA"].iter().enumerate() {
                conditional["individual_parameters"][index]["expression"]["args"][1]["arg"] = json!({
                    "op": "add", "args": [{"op": "random_effect", "id": name}, {"op": "constant", "value": shift[index]}]});
            }
            let conditional = compile(&json!({"schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": conditional, "data_bindings": [], "capability_requirements": [], "extensions": {}}));
            let mut stripped = events.clone();
            stripped
                .events
                .retain(|r| !matches!(r.event, mantra_data::EventKind::CovariateValue { .. }));
            let response = evaluate_subject(&conditional, &stripped, &policy()).unwrap();
            largest = largest.max(
                (joint_term.laplace_nll
                    - joint_term.covariate_density_nll.unwrap()
                    - response.laplace_nll)
                    .abs(),
            );
        }
        points.push(json!({"point": point, "largest_difference": largest}));
    }
    json!(points)
}

fn conditioning_section() -> Value {
    let pop =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    let mut state = 0xdead_beef_cafe_f00du64;
    let mut normal = move || {
        let mut u = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (a, b) = (u(), u());
        (-2.0 * ln(a)).sqrt() * mantra_types::math::cos(2.0 * std::f64::consts::PI * b)
    };
    let mut largest = 0.0f64;
    let blocks = 20;
    for _ in 0..blocks {
        // A random positive-definite joint block over (ETA_CL, ETA_V, Z_WT, Z_AGE), ETA_KA apart.
        let a: Vec<Vec<f64>> = (0..4).map(|_| (0..6).map(|_| normal()).collect()).collect();
        let mut joint = vec![vec![0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                joint[i][j] = (0..6).map(|c| a[i][c] * a[j][c]).sum::<f64>() / 6.0
                    * if i >= 2 && j >= 2 { 1.0 } else { 0.1 };
            }
        }
        for i in 0..4 {
            joint[i][i] += 0.05;
        }
        let mut document: Value = serde_json::from_str(FIXTURE).unwrap();
        let full = vec![
            vec![joint[0][0], joint[0][1], 0.0, joint[0][2], joint[0][3]],
            vec![joint[1][0], joint[1][1], 0.0, joint[1][2], joint[1][3]],
            vec![0.0, 0.0, 0.16, 0.0, 0.0],
            vec![joint[2][0], joint[2][1], 0.0, joint[2][2], joint[2][3]],
            vec![joint[3][0], joint[3][1], 0.0, joint[3][2], joint[3][3]],
        ];
        document["scientific_model"]["random_effects"][0]["covariance"] = json!(full);
        let report = mantra_frem::report(
            &serde_json::to_vec(&document).unwrap(),
            &pop,
            None,
            &mantra_frem::FremReportRequest::default(),
        )
        .unwrap();
        for subset in &report.subsets {
            let indices: Vec<usize> = subset
                .subset
                .iter()
                .map(|n| if n == "WT" { 0 } else { 1 })
                .collect();
            let (b, v) = reference_frem_conditional_moments(&full, 3, &indices);
            for (r, effect) in subset.effects.iter().enumerate() {
                for (k, c) in effect.coefficients.iter().enumerate() {
                    largest = largest.max((c.estimate - b[r][k]).abs());
                }
                largest = largest.max((effect.remaining_variance.estimate - v[r][r]).abs());
            }
        }
    }
    json!({"random_blocks": blocks, "largest_absolute_error": largest})
}

fn derivatives_section() -> Value {
    let document: Value = serde_json::from_str(FIXTURE).unwrap();
    let pop =
        compile_event_document(&load_event_document(EVENTS.as_bytes()).unwrap().document).unwrap();
    let plan = bind_series_backed_covariates(compile(&document), &pop.declarations).unwrap();
    let theta = |p: &ExecutableModelPlan| {
        let mut t = p.free_fixed_coordinates();
        t.extend(p.free_residual_log_coordinates());
        t.extend(p.free_omega_chart_point().unwrap().coordinates().unwrap());
        t.extend(p.frem_coordinates());
        t
    };
    let at = |t: &[f64]| {
        let p = plan.free_fixed_coordinates().len();
        let r = plan.free_residual_log_coordinates().len();
        let m = plan
            .free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap()
            .len();
        plan.with_free_fixed_coordinates(&t[..p])
            .unwrap()
            .with_free_residual_log_coordinates(&t[p..p + r])
            .unwrap()
            .with_free_omega_coordinates(&t[p + r..p + r + m])
            .unwrap()
            .with_frem_coordinates(&t[p + r + m..])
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
    let objective = |t: &[f64]| {
        evaluate_population(&at(t), &pop, &policy())
            .unwrap()
            .objective
            .unwrap()
    };
    let h = 1e-5;
    let mut worst_gradient = 0.0f64;
    let mut worst_hessian = 0.0f64;
    let scale = hessian
        .information
        .values
        .iter()
        .flatten()
        .fold(0.0f64, |a, b| a.max(b.abs()));
    for i in 0..point.len() {
        let (mut plus, mut minus) = (point.clone(), point.clone());
        plus[i] += h;
        minus[i] -= h;
        let fd = (objective(&plus) - objective(&minus)) / (2.0 * h);
        worst_gradient = worst_gradient.max(
            (fd - gradient.gradient.values[i]).abs() / gradient.gradient.values[i].abs().max(1.0),
        );
        let gp = mantra_information::population_laplace_nll_implicit_function_theorem_closure(
            &at(&plus),
            &pop,
            &policy(),
        )
        .unwrap()
        .0
        .gradient
        .values;
        let gm = mantra_information::population_laplace_nll_implicit_function_theorem_closure(
            &at(&minus),
            &pop,
            &policy(),
        )
        .unwrap()
        .0
        .gradient
        .values;
        for j in 0..point.len() {
            let fd = (gp[j] - gm[j]) / (2.0 * h);
            worst_hessian =
                worst_hessian.max((fd - hessian.information.values[j][i]).abs() / scale.max(1.0));
        }
    }
    json!({"coordinates": point.len(), "frem_coordinates": plan.frem_coordinate_dimension(),
           "largest_gradient_relative_error": worst_gradient, "largest_hessian_error_over_scale": worst_hessian})
}

fn refusal_section() -> Value {
    let refusal = load_model_package(&serde_json::to_vec(&linear_model(true)).unwrap())
        .and_then(|loaded| loaded.package.compile())
        .err()
        .map(|e| e.to_string());
    json!({"duplicated_covariate": refusal})
}

fn main() {
    let path = std::env::args().nth(1).expect("the report path");
    let (oracle, mutants, units) = oracle_section();
    let report = json!({
        "schema_version": "mantra.frem-exactness/v1alpha1",
        "oracle": oracle,
        "mutants": mutants,
        "units": units,
        "identity": identity_section(),
        "conditioning": conditioning_section(),
        "derivatives": derivatives_section(),
        "refusals": refusal_section(),
    });
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
}
