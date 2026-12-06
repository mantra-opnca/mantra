//! Issue #213: the Louis information of a baseline FREM plan.
//!
//! On a linear-Gaussian FREM the marginal `p(y, c_O)` is a closed form, and
//! `mantra-reference`'s `frem_geometry` differentiates it exactly (dense second-order jets through
//! a quadrature that is exact here, no sampler and no Laplace term). The production estimate must
//! reproduce that observed information, and Fisher's identity the score, within its own reported
//! Monte Carlo error, for subjects with every covariate, with one missing and with none, with the
//! random effects and with the individual parameters as the latent variable. A sampler that
//! targeted `p(eta | y)` alone, or blocks without the covariate term, would report the
//! response-only information: the same oracle with every covariate dropped, which the estimate
//! must be far from.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_information::louis::{
    complete_data_louis_information, CenteredCoordinate, LatentCentering, LouisRequest,
};
use mantra_information::theta_parameter_names;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::frem_geometry::{
    jet_normal_loglik, reference_frem_quadrature_marginal, Jet2, ReferenceFremJoint,
};
use mantra_types::math::ln;
use serde_json::{json, Value};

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

struct Subject {
    name: &'static str,
    /// `(time, endpoint, value)`.
    observations: Vec<(f64, usize, f64)>,
    /// Weight in kg and age in years.
    covariates: [Option<f64>; 2],
}

fn subjects() -> Vec<Subject> {
    vec![
        Subject {
            name: "s1",
            observations: vec![
                (1.0, 0, 10.4),
                (3.0, 0, 13.5),
                (1.0, 1, -0.2),
                (6.0, 1, -1.5),
            ],
            covariates: [Some(82.0), Some(35.0)],
        },
        Subject {
            name: "s2",
            observations: vec![(2.0, 0, 13.1), (5.0, 0, 15.2), (5.0, 1, -3.0)],
            covariates: [Some(61.0), None],
        },
        Subject {
            name: "s3",
            observations: vec![(1.5, 0, 9.9), (4.0, 1, 0.7)],
            covariates: [None, Some(57.0)],
        },
        Subject {
            name: "s4",
            observations: vec![(1.0, 0, 11.0), (2.0, 1, -1.0), (7.0, 1, -0.1)],
            covariates: [None, None],
        },
    ]
}

/// `y_1 = DOSE + (R1 + eta_1) t`, `y_2 = (R2 + eta_2) t`: linear in the effects.
fn model() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "frem-louis-gaussian",
            "parameters": [
                {"id": "R1", "value": R[0], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "R2", "value": R[1], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG1", "value": SIG[0], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIG2", "value": SIG[1], "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "MU_WT", "value": MU[0], "unit": {"symbol": "1"}, "domain": "real", "role": "covariate_mean"},
                {"id": "MU_AGE", "value": MU[1], "unit": {"symbol": "a"}, "domain": "real", "role": "covariate_mean"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA1", "ETA2", "Z_WT", "Z_AGE"],
                                "covariance": OMEGA.iter().map(|r| r.to_vec()).collect::<Vec<_>>()}],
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
            "frem": {"covariates": [
                {"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
                 "unit": {"symbol": "kg"}, "mean": "MU_WT"},
                {"effect": "Z_AGE", "covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0},
                 "unit": {"symbol": "a"}, "mean": "MU_AGE"}
            ]}
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn events() -> Value {
    let mut records = Vec::new();
    for s in subjects() {
        let mut row = 0;
        for (id, value) in [("WT", s.covariates[0]), ("AGE", s.covariates[1])] {
            let mut record = json!({"subject": s.name, "time": 0.0, "order": null, "source_row": row,
                                    "kind": "covariate_value", "covariate": id});
            match value {
                Some(v) => record["value"] = json!(v),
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
    json!({"schema_version": "mantra.events/v1alpha5",
           "units": {"time": "h", "amount": "1", "concentration": "1"},
           "covariates": [
               {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.001},
                "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}},
               {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 0.0},
                "missingness": {"policy": "explicit_states", "states": ["not_recorded"]}}
           ], "records": records})
}

fn setup() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(&serde_json::to_vec(&model()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population = compile_event_document(
        &load_event_document(&serde_json::to_vec(&events()).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    (plan, population)
}

/// The exact marginal negative log-likelihood's gradient and Hessian over the production chart
/// `[R1, R2, log SIG1, log SIG2, omega log-Cholesky; frem means; frem log-Cholesky rows]`, summed
/// over the subjects, with the covariates each subject is `given`.
fn oracle(
    plan: &ExecutableModelPlan,
    given: impl Fn(&Subject) -> [Option<f64>; 2],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let names = theta_parameter_names(plan);
    let m = names.len();
    assert_eq!(m, 16);
    let mut point = plan.free_fixed_coordinates();
    point.extend(plan.free_residual_log_coordinates());
    let lower = plan.omega_lower().unwrap();
    point.extend([ln(lower[0][0]), lower[1][0], ln(lower[1][1])]);
    point.extend(plan.frem().unwrap().coordinates());
    let coordinate = |i: usize| Jet2::variable(m, i, point[i]);
    let zero = Jet2::constant(m, 0.0);
    // The joint lower factor, diagonals logged in the chart.
    let mut factor = vec![vec![zero.clone(); 4]; 4];
    factor[0][0] = coordinate(4).exp();
    factor[1][0] = coordinate(5);
    factor[1][1] = coordinate(6).exp();
    let mut next = 9;
    for row in 2..4 {
        for column in 0..=row {
            let entry = coordinate(next);
            factor[row][column] = if row == column { entry.exp() } else { entry };
            next += 1;
        }
    }
    let omega: Vec<Vec<Jet2>> = (0..4)
        .map(|a| {
            (0..4)
                .map(|b| {
                    (0..4).fold(zero.clone(), |sum, c| {
                        sum.add(&factor[a][c].mul(&factor[b][c]))
                    })
                })
                .collect()
        })
        .collect();
    let mu = [coordinate(7), coordinate(8)];
    let rate = [coordinate(0), coordinate(1)];
    let variance = [
        coordinate(2).scale(2.0).exp(),
        coordinate(3).scale(2.0).exp(),
    ];
    let mut gradient = vec![0.0; m];
    let mut hessian = vec![vec![0.0; m]; m];
    for subject in subjects() {
        let response = |eta: &[f64]| -> Jet2 {
            subject
                .observations
                .iter()
                .fold(zero.clone(), |sum, &(time, endpoint, value)| {
                    let mean = rate[endpoint]
                        .add_constant(eta[endpoint])
                        .scale(time)
                        .add_constant(if endpoint == 0 { DOSE } else { 0.0 });
                    sum.add(&jet_normal_loglik(value, &mean, &variance[endpoint]))
                })
        };
        let covariates = given(&subject);
        let coordinates = [
            covariates[0].map(|weight| ln(weight / 70.0)),
            covariates[1].map(|age| age - 40.0),
        ];
        let marginal = reference_frem_quadrature_marginal(
            &response,
            &ReferenceFremJoint {
                omega: &omega,
                mu: &mu,
                covariates: &coordinates,
            },
            6,
        )
        .unwrap();
        for a in 0..m {
            gradient[a] -= marginal.score[a];
            for b in 0..m {
                hessian[a][b] += marginal.observed_information[a][b];
            }
        }
    }
    (gradient, hessian)
}

fn request() -> LouisRequest {
    LouisRequest {
        chains: 8,
        burn_in_sweeps: 300,
        draws: 2000,
        ..LouisRequest::default()
    }
}

/// How many of its own standard errors each entry is from the exact value, at most.
fn worst_in_standard_errors(
    estimate: &[Vec<f64>],
    error: &[Vec<f64>],
    exact: &[Vec<f64>],
    floor: f64,
) -> f64 {
    let mut worst = 0.0_f64;
    for a in 0..exact.len() {
        for b in 0..exact.len() {
            worst = worst.max((estimate[a][b] - exact[a][b]).abs() / (error[a][b] + floor));
        }
    }
    worst
}

fn check(centering: &LatentCentering) {
    let (plan, population) = setup();
    let (gradient, hessian) = oracle(&plan, |subject| subject.covariates);
    let (_, response_only) = oracle(&plan, |_| [None, None]);
    let louis = complete_data_louis_information(
        &plan,
        &population,
        &RuntimePolicy::default(),
        centering,
        &request(),
    )
    .unwrap();
    assert_eq!(louis.information.parameters, theta_parameter_names(&plan));
    assert_eq!(louis.subjects, 4);
    assert!(louis.failed_proposals.is_empty());
    let scale = hessian
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let floor = 1e-9 * scale;
    // Eight chains: an entry's error over its standard error is a Student's t with seven
    // degrees of freedom, and 136 entries are read.
    let worst = worst_in_standard_errors(
        &louis.information.values,
        &louis.standard_error,
        &hessian,
        floor,
    );
    assert!(
        worst < 6.5,
        "an entry is {worst} standard errors from the exact information"
    );
    for a in 0..gradient.len() {
        let distance =
            (louis.score[a] - gradient[a]).abs() / (louis.score_standard_error[a] + floor);
        assert!(distance < 6.5, "score {a}: {distance} standard errors out");
    }
    // The estimate resolves the matrix, not only its own noise.
    let mut error = 0.0;
    let mut norm = 0.0;
    let mut from_response_only = 0.0_f64;
    for a in 0..hessian.len() {
        for b in 0..hessian.len() {
            error += (louis.information.values[a][b] - hessian[a][b]).powi(2);
            norm += hessian[a][b].powi(2);
            from_response_only = from_response_only.max(
                (louis.information.values[a][b] - response_only[a][b]).abs()
                    / (louis.standard_error[a][b] + floor),
            );
        }
    }
    let relative = (error / norm).sqrt();
    assert!(relative < 0.06, "relative error {relative}");
    // Without the covariates the information is another matrix, tens of standard errors away.
    assert!(
        from_response_only > 30.0,
        "only {from_response_only} from the response-only matrix"
    );
}

#[test]
fn louis_reproduces_the_exact_observed_information_of_the_joint_likelihood() {
    check(&LatentCentering::none());
}

#[test]
fn the_individual_parameters_as_the_latent_variable_give_the_same_information() {
    let centering = LatentCentering {
        coordinates: vec![
            CenteredCoordinate {
                theta: 0,
                effect: 0,
                values: vec![1.0; 4],
                name: "R1".into(),
            },
            CenteredCoordinate {
                theta: 1,
                effect: 1,
                values: vec![1.0; 4],
                name: "R2".into(),
            },
        ],
    };
    check(&centering);
}

fn refusal(model: &str, events: &str) -> String {
    let plan = load_model_package(model.as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let population =
        compile_event_document(&load_event_document(events.as_bytes()).unwrap().document).unwrap();
    let plan = bind_series_backed_covariates(plan, &population.declarations).unwrap();
    complete_data_louis_information(
        &plan,
        &population,
        &RuntimePolicy::default(),
        &LatentCentering::none(),
        &LouisRequest::default(),
    )
    .unwrap_err()
    .to_string()
}

#[test]
fn the_frem_plans_the_identity_does_not_cover_are_refused_by_name() {
    let categorical = refusal(
        include_str!("../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json"),
        include_str!("../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json"),
    );
    assert!(categorical.contains("Louis information"), "{categorical}");
    let ordinal = refusal(
        include_str!("../../../fixtures/frem/linear_ordinal.model.json"),
        include_str!("../../../fixtures/frem/linear_ordinal.events.json"),
    );
    assert!(
        ordinal.contains("ordinal covariate under the latent threshold model"),
        "{ordinal}"
    );
}
