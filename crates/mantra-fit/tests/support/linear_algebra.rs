//! Shared scenario for the `linear_algebra` recovery evidence (issue #68), used by
//! `tests/linear_algebra_recovery.rs` and `examples/linear_algebra_evidence.rs` so the committed
//! evidence and the heavy test exercise identical code.
//!
//! The scenario is a *conditional* parameterization. `eta_CL` and `eta_V` are correlated, so
//! `eta_CL = beta * eta_V + eps` with the conditional slope `beta = Omega_CV / Omega_VV` -- the
//! solution of `Omega_VV beta = Omega_VC` -- and residual variance `s2 = Omega_CC - Omega_CV beta`.
//! A modeler who wants `CLC` to be the mean clearance of a subject at the typical volume
//! (`eta_V = 0`) writes `CL_i = CLC * exp(eta_CL - s2 / 2)`; `s2` needs the solve, so the model
//! reads a `linear_algebra` node over diagonal and off-diagonal cells. The control writes the
//! marginal correction `exp(-Omega_CC / 2)`, whose estimate is inflated by
//! `exp(beta^2 Omega_VV / 2)`, a different quantity.

#![allow(dead_code)]

use super::support::{subject_records, Rng, DOSE, TIMES};
use mantra_data::{compile_events, SegmentedPopulation};
use mantra_types::math;
use serde_json::{json, Value};

pub const TRUE_V: f64 = 20.0;
pub const TRUE_CLC: f64 = 4.0;
pub const TRUE_OMEGA: [[f64; 2]; 2] = [[0.49, 0.35], [0.35, 0.36]];
pub const SIGMA_ADD: f64 = 0.05;
pub const SIGMA_PROP: f64 = 0.10;
pub const SUBJECTS: usize = 80;
pub const SEEDS: [u64; 6] = [1, 2, 3, 4, 5, 6];

/// `s2 = Omega_CC - Omega_CV * beta`, the variance of `eta_CL` given `eta_V`.
pub fn conditional_variance(omega: &[[f64; 2]; 2]) -> f64 {
    omega[0][0] - omega[0][1] * omega[0][1] / omega[1][1]
}

pub fn cohort(seed: u64) -> SegmentedPopulation {
    compile_events(&records(seed)).unwrap()
}

/// The cohort's canonical event records, as written to the committed fixtures.
pub fn records(seed: u64) -> Vec<mantra_data::EventRecord> {
    let mut rng = Rng::seeded(seed);
    let l00 = TRUE_OMEGA[0][0].sqrt();
    let l10 = TRUE_OMEGA[1][0] / l00;
    let l11 = (TRUE_OMEGA[1][1] - l10 * l10).sqrt();
    let s2 = conditional_variance(&TRUE_OMEGA);
    let mut records = Vec::new();
    for index in 0..SUBJECTS {
        let (z0, z1) = (rng.normal(), rng.normal());
        let (eta_cl, eta_v) = (l00 * z0, l10 * z0 + l11 * z1);
        let v = TRUE_V * math::exp(eta_v);
        let cl = TRUE_CLC * math::exp(eta_cl - 0.5 * s2);
        let observations: Vec<(f64, f64)> = TIMES
            .iter()
            .map(|&t| {
                let f = DOSE / v * math::exp(-cl / v * t);
                let y = f * (1.0 + SIGMA_PROP * rng.normal()) + SIGMA_ADD * rng.normal();
                (t, y.max(1e-6))
            })
            .collect();
        records.extend(subject_records(&format!("S{index:03}"), &observations));
    }
    records
}

pub fn cell(row: &str, col: &str) -> Value {
    json!({"op": "omega", "block": "IIV", "row": row, "col": col, "form": "variance"})
}

pub fn times(factor: f64, node: Value) -> Value {
    json!({"op": "multiply", "args": [{"op": "constant", "value": factor}, node]})
}

/// The conditional correction (a `solve` over cells) or the marginal control.
pub fn correction(conditional: bool) -> Value {
    let s2 = if conditional {
        let beta = json!({"op": "linear_algebra", "function": "solve", "n": 1,
            "matrix": [cell("ETA_V", "ETA_V")], "vector": [cell("ETA_V", "ETA_CL")], "index": 0});
        json!({"op": "add", "args": [
            cell("ETA_CL", "ETA_CL"),
            times(-1.0, json!({"op": "multiply", "args": [cell("ETA_CL", "ETA_V"), beta]}))]})
    } else {
        cell("ETA_CL", "ETA_CL")
    };
    json!({"op": "exp", "arg": times(-0.5, s2)})
}

pub fn document(conditional: bool) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "linear-algebra-conditional-clearance",
            "parameters": [
                {"id": "V", "value": TRUE_V * 0.8, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "CLC", "value": TRUE_CLC * 1.4, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": SIGMA_ADD * 2.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": SIGMA_PROP * 2.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                                "covariance": [[0.3, 0.0], [0.0, 0.25]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CLC"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                    correction(conditional)]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "combined_normal",
                                "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

pub fn start_plan(conditional: bool) -> mantra_model::ExecutableModelPlan {
    let document = document(conditional);
    mantra_model::load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// The 5x5 motivating case, as a path model. Etas 1-3 are biomarker baselines (BM1-BM3), 4 the
// progression-rate baseline (PROG), 5 the severity-index baseline (SEV):
//
//   PROG = a . BM + eps_P                    each BM drives progression
//   SEV  = c PROG + d . BM + eps_S           progression drives severity (the indirect effect of
//                                            BM_j is a_j c) and each BM also acts directly (d_j)
//
// so the total effect of BM_j on severity is d_j + a_j c, which is also the slope of SEV on the
// biomarkers alone. The covariance is *built* from these coefficients, so the conditional slopes the
// model reads back through solves over covariance cells have a ground truth no solver produced:
// `a = Sigma_BB^-1 Sigma_BP` (3x3 solve), `(d, c) = Sigma_xx^-1 Sigma_xS` with x = (BM, PROG) (4x4
// solve). The independent impacts are `eps_P = eta_PROG - a . eta_BM` and
// `eps_S = eta_SEV - d . eta_BM - c eta_PROG`, and clearance carries both.
//
// One-compartment PK data inform only `CL` and `V`, so the 15 covariance cells are *not*
// identifiable from them: the block is held at its truth and the recovered quantity is the mean
// clearance `CLC`, whose estimate depends on the solves through `s2_P + s2_S`. Recovery of the
// covariance cells themselves, through the derivative of a solve, is the 2x2 scenario above.
// ---------------------------------------------------------------------------------------------

pub const FIVE: [&str; 5] = ["BM1", "BM2", "BM3", "PROG", "SEV"];
/// Variance of the one free random effect (volume's own, independent of the held block): the fitter
/// needs at least one free covariance coordinate.
pub const TRUE_OMEGA_EXTRA: f64 = 0.09;
/// Biomarker covariance, symmetric positive definite with every off-diagonal nonzero.
pub const BIOMARKER_BLOCK: [[f64; 3]; 3] = [
    [0.200, 0.048, 0.032],
    [0.048, 0.160, 0.040],
    [0.032, 0.040, 0.140],
];
/// Progression on each biomarker.
pub const PATH_A: [f64; 3] = [0.8, 0.6, -0.5];
/// Severity on progression.
pub const PATH_C: f64 = 0.9;
/// Direct effect of each biomarker on severity.
pub const PATH_D: [f64; 3] = [0.5, -0.4, 0.6];
/// Variance of progression and of severity left after their predictors (`s2_P`, `s2_S`).
pub const RESIDUAL_P: f64 = 0.06;
pub const RESIDUAL_S: f64 = 0.08;

/// The 5x5 covariance the path model implies.
pub fn five_covariance() -> [[f64; 5]; 5] {
    let b = BIOMARKER_BLOCK;
    let mut sigma = [[0.0; 5]; 5];
    for i in 0..3 {
        for j in 0..3 {
            sigma[i][j] = b[i][j];
        }
    }
    // Cov(BM_i, PROG) = (B a)_i; Cov(BM_i, SEV) = (B (d + c a))_i.
    for i in 0..3 {
        let cov_p: f64 = (0..3).map(|j| b[i][j] * PATH_A[j]).sum();
        let cov_s: f64 = (0..3)
            .map(|j| b[i][j] * (PATH_D[j] + PATH_C * PATH_A[j]))
            .sum();
        sigma[i][3] = cov_p;
        sigma[3][i] = cov_p;
        sigma[i][4] = cov_s;
        sigma[4][i] = cov_s;
    }
    let var_p: f64 = (0..3).map(|i| PATH_A[i] * sigma[i][3]).sum::<f64>() + RESIDUAL_P;
    sigma[3][3] = var_p;
    // Cov(PROG, SEV) = c Var(PROG) + d . Cov(BM, PROG).
    let cov_ps = PATH_C * var_p + (0..3).map(|i| PATH_D[i] * sigma[i][3]).sum::<f64>();
    sigma[3][4] = cov_ps;
    sigma[4][3] = cov_ps;
    // Var(SEV) = c^2 Var(PROG) + 2 c d . Cov(BM, PROG) + d' B d + s2_S.
    let d_b_d: f64 = (0..3)
        .map(|i| (0..3).map(|j| PATH_D[i] * b[i][j] * PATH_D[j]).sum::<f64>())
        .sum();
    sigma[4][4] = PATH_C * PATH_C * var_p
        + 2.0 * PATH_C * (0..3).map(|i| PATH_D[i] * sigma[i][3]).sum::<f64>()
        + d_b_d
        + RESIDUAL_S;
    sigma
}

/// The variance the predictors explain, summed over the two layers: what the marginal correction
/// absorbs into `CLC` (`Sigma_PP - s2_P + Sigma_SS - s2_S`).
pub fn five_explained_variance() -> f64 {
    let sigma = five_covariance();
    sigma[3][3] - RESIDUAL_P + sigma[4][4] - RESIDUAL_S
}

fn cholesky3(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut l = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            l[i][j] = if i == j {
                (a[i][i] - sum).sqrt()
            } else {
                (a[i][j] - sum) / l[j][j]
            };
        }
    }
    l
}

pub fn five_cohort(seed: u64) -> SegmentedPopulation {
    compile_events(&five_records(seed)).unwrap()
}

/// Etas drawn by walking the path model forward (biomarkers, then progression, then severity), never
/// through a solve; `CL = CLC exp(eps_P + eps_S - (s2_P + s2_S)/2)` and `V = V exp(eta_BM1 + eta_X)`.
pub fn five_records(seed: u64) -> Vec<mantra_data::EventRecord> {
    let mut rng = Rng::seeded(seed);
    let l = cholesky3(&BIOMARKER_BLOCK);
    let mut records = Vec::new();
    for index in 0..SUBJECTS {
        let z: Vec<f64> = (0..3).map(|_| rng.normal()).collect();
        let bm: Vec<f64> = (0..3)
            .map(|i| (0..=i).map(|k| l[i][k] * z[k]).sum())
            .collect();
        let eps_p = RESIDUAL_P.sqrt() * rng.normal();
        let eps_s = RESIDUAL_S.sqrt() * rng.normal();
        let progression: f64 = (0..3).map(|j| PATH_A[j] * bm[j]).sum::<f64>() + eps_p;
        let _severity: f64 =
            PATH_C * progression + (0..3).map(|j| PATH_D[j] * bm[j]).sum::<f64>() + eps_s;
        let v = TRUE_V * math::exp(bm[0] + TRUE_OMEGA_EXTRA.sqrt() * rng.normal());
        let cl = TRUE_CLC * math::exp(eps_p + eps_s - 0.5 * (RESIDUAL_P + RESIDUAL_S));
        let observations: Vec<(f64, f64)> = TIMES
            .iter()
            .map(|&t| {
                let f = DOSE / v * math::exp(-cl / v * t);
                let y = f * (1.0 + SIGMA_PROP * rng.normal()) + SIGMA_ADD * rng.normal();
                (t, y.max(1e-6))
            })
            .collect();
        records.extend(subject_records(&format!("S{index:03}"), &observations));
    }
    records
}

fn five_cell(row: usize, col: usize) -> Value {
    cell(FIVE[row], FIVE[col])
}

/// Component `index` of the solve of the leading `n x n` block against column `target`:
/// the conditional slope of effect `target` on effects `0..n`.
pub fn five_slope(n: usize, target: usize, index: usize) -> Value {
    json!({"op": "linear_algebra", "function": "solve", "n": n, "index": index,
           "matrix": (0..n * n).map(|k| five_cell(k / n, k % n)).collect::<Vec<_>>(),
           "vector": (0..n).map(|r| five_cell(r, target)).collect::<Vec<_>>()})
}

fn five_eta(i: usize) -> Value {
    json!({"op": "random_effect", "id": FIVE[i]})
}

/// `conditional`: the correction `exp(-(s2_P + s2_S)/2)` with each `s2 = Sigma_yy - Sigma_yx beta`
/// from the layer's solve; otherwise the marginal `exp(-(Sigma_PP + Sigma_SS)/2)` control. Both
/// subtract the same conditional slopes from the etas, so only the correction differs.
pub fn five_document(conditional: bool) -> Value {
    // Progression layer: 3x3 solve of PROG on the biomarkers.
    let mut eps_p = vec![five_eta(3)];
    let mut explained_p = vec![];
    for j in 0..3 {
        eps_p.push(times(
            -1.0,
            json!({"op": "multiply", "args": [five_slope(3, 3, j), five_eta(j)]}),
        ));
        explained_p.push(times(
            -1.0,
            json!({"op": "multiply", "args": [five_cell(3, j), five_slope(3, 3, j)]}),
        ));
    }
    // Severity layer: 4x4 solve of SEV on (BM1, BM2, BM3, PROG); the last slope is progression's.
    let mut eps_s = vec![five_eta(4)];
    let mut explained_s = vec![];
    for k in 0..4 {
        eps_s.push(times(
            -1.0,
            json!({"op": "multiply", "args": [five_slope(4, 4, k), five_eta(k)]}),
        ));
        explained_s.push(times(
            -1.0,
            json!({"op": "multiply", "args": [five_cell(4, k), five_slope(4, 4, k)]}),
        ));
    }
    let variance = if conditional {
        let mut parts = vec![five_cell(3, 3), five_cell(4, 4)];
        parts.extend(explained_p);
        parts.extend(explained_s);
        json!({"op": "add", "args": parts})
    } else {
        json!({"op": "add", "args": [five_cell(3, 3), five_cell(4, 4)]})
    };
    let mut document = document(true);
    let model = &mut document["scientific_model"];
    model["id"] = json!("linear-algebra-five-by-five");
    let mut covariance: Vec<Vec<f64>> = five_covariance().iter().map(|row| row.to_vec()).collect();
    covariance.iter_mut().for_each(|row| row.push(0.0));
    covariance.push(vec![0.0, 0.0, 0.0, 0.0, 0.0, TRUE_OMEGA_EXTRA * 1.5]);
    let mut effects = FIVE.to_vec();
    effects.push("ETA_X");
    model["random_effects"] = json!([{"id": "IIV", "effects": effects, "covariance": covariance}]);
    model["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "CLC"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "add", "args": eps_p}, {"op": "add", "args": eps_s},
            times(-0.5, variance)]}}]});
    model["individual_parameters"][1]["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "V"},
        {"op": "exp", "arg": {"op": "add", "args": [
            five_eta(0), {"op": "random_effect", "id": "ETA_X"}]}}]});
    document
}

/// The model's own value of one conditional slope: the clearance of a probe model whose only
/// individual-parameter expression is `100 + slope`, read at zero etas. This is the number the
/// model computes through the production solve.
pub fn five_slope_value(n: usize, target: usize, index: usize) -> f64 {
    let mut document = five_document(true);
    document["scientific_model"]["individual_parameters"][0]["expression"] = json!({
        "op": "add", "args": [{"op": "constant", "value": 100.0}, five_slope(n, target, index)]});
    let plan = mantra_model::load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap();
    let etas = vec![0.0; plan.eta_dimension()];
    plan.individual_values(&etas).unwrap().clearance.value - 100.0
}

/// The sidecar request holding the five covariance effects at their declared values.
pub fn five_held_request() -> mantra_model::held::HeldParameterRequest {
    use mantra_model::held::{HeldParameterRequest, HeldTarget};
    HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: mantra_types::SemanticId("IIV".into()),
        effects: FIVE
            .iter()
            .map(|e| mantra_types::SemanticId((*e).into()))
            .collect(),
    }])
}

/// The plan with the 5x5 covariance sub-block held at its declared (true) value.
pub fn five_start_plan(conditional: bool) -> mantra_model::ExecutableModelPlan {
    use mantra_model::held::resolve_held_parameters;
    let model = mantra_model::load_model_package(
        serde_json::to_vec(&five_document(conditional))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .scientific_model;
    let request = five_held_request();
    let held = resolve_held_parameters(&model, &request).unwrap();
    model
        .compile()
        .unwrap()
        .with_held_parameters(&held)
        .unwrap()
}
