//! Issue #188: quantitative evidence for the `transform_both_sides` (dTBS) likelihood kind.
//!
//! Writes `validation/tbs_likelihoods/reports/evidence.json`: for each transform family
//! (`box_cox`, `tukey_gh`, `heavy_tail_t_dist`) and error model, the accuracy of the production
//! `observed_nll` against an independently hand-coded reference formula over a grid of shape
//! parameters and observation/prediction values, and the accuracy of the closed-form Fisher
//! weight against a finite-difference evaluation of the general heteroscedastic-Gaussian
//! information identity `1/V_eff + 0.5*(V_eff'/V_eff)^2` (computed from an independently
//! hand-coded `V_eff(pred)`, not by calling any `mantra_model` internals).
//! `validation/scripts/plot_tbs_likelihoods.py` renders the figure and README table from this
//! file; nothing in the README is typed by hand.

use mantra_model::{evaluate_likelihood_expression, CensoringLimits, ResidualError};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / (1.0 + want.abs())
}

/// Builds a one-endpoint model package around the standard one-compartment-oral fixture's PK
/// component, with a `transform_both_sides` likelihood, and compiles it.
fn compile_tbs_model(transform: Value, error: Value, extra_params: Vec<Value>) -> ResidualError {
    let mut params = vec![
        json!({"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
        json!({"id": "KA", "value": 1.0, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
    ];
    params.extend(extra_params);
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "tbs-evidence",
            "parameters": params,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KA"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "extravascular_first_order",
                            "clearance": "CL_i", "volume": "V_i", "absorption_rate": "KA_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "transform_both_sides", "transform": transform, "error": error}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    });
    let load = mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap()).unwrap();
    let plan = load.package.compile().unwrap();
    plan.endpoint_residual(0).clone()
}

fn production_nll(
    residual: &ResidualError,
    params: &BTreeMap<mantra_types::SemanticId, f64>,
    pred: f64,
    obs: f64,
) -> f64 {
    let ResidualError::Custom(custom) = residual else {
        unreachable!("transform_both_sides always desugars into a custom likelihood")
    };
    evaluate_likelihood_expression(
        &custom.observed_nll,
        &BTreeMap::new(),
        params,
        pred,
        Some(obs),
        CensoringLimits::NONE,
    )
    .unwrap()
}

fn production_fisher_weight(
    residual: &ResidualError,
    params: &BTreeMap<mantra_types::SemanticId, f64>,
    pred: f64,
) -> f64 {
    let ResidualError::Custom(custom) = residual else {
        unreachable!("transform_both_sides always desugars into a custom likelihood")
    };
    evaluate_likelihood_expression(
        custom.fisher_weight.as_ref().unwrap(),
        &BTreeMap::new(),
        params,
        pred,
        None,
        CensoringLimits::NONE,
    )
    .unwrap()
}

fn params_of(pairs: &[(&str, f64)]) -> BTreeMap<mantra_types::SemanticId, f64> {
    pairs
        .iter()
        .map(|(k, v)| (mantra_types::SemanticId((*k).into()), *v))
        .collect()
}

/// The general (not `dg/dpred = 1`-assumed) heteroscedastic-Gaussian Fisher-information identity
/// for a location-scale family whose mean is `mu(pred)` and variance is `V_eff(pred) =
/// V(mu(pred))`: `I(pred) = mu'(pred)^2 / V_eff(pred) + 0.5*(V_eff'(pred)/V_eff(pred))^2`. This
/// is the *general* form of `1/V + 0.5*(V'/V)^2` (the special case `mu(pred) = pred`, `mu' = 1`,
/// used directly for `sample_size_scaled`, which has no transform) — omitting the `mu'(pred)^2`
/// factor here is exactly the mistake `transform_both_sides`'s own production code made and this
/// generator caught (see `docs/likelihood-library.md`'s dTBS section / the fix commit). `V_eff'`
/// is obtained by finite-differencing `v_eff` directly, not by finite-differencing the whole NLL
/// surface (which conflates the observed-vs-expected-curvature gap, a different, provably unequal
/// quantity away from `r = 0`'s special case — see `sample_size_scaled_fisher_weight_matches_finite_difference_hessian`
/// in `crates/mantra-model/src/lib.rs` for that derivation).
fn expected_fisher_weight(mu_prime: f64, v_eff: impl Fn(f64) -> f64, pred: f64) -> f64 {
    let h = 1e-4;
    let v = v_eff(pred);
    let v_prime = (v_eff(pred + h) - v_eff(pred - h)) / (2.0 * h);
    mu_prime * mu_prime / v + 0.5 * (v_prime / v).powi(2)
}

fn box_cox_case(lambda: f64, sigma_add: f64) -> Value {
    let residual = compile_tbs_model(
        json!({"kind": "box_cox", "lambda": "LAMBDA"}),
        json!({"kind": "additive_normal", "sigma_add": "SIGMA"}),
        vec![
            json!({"id": "LAMBDA", "value": lambda, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
            json!({"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        ],
    );
    let params = params_of(&[("LAMBDA", lambda), ("SIGMA", sigma_add)]);
    let g = |z: f64| (z.powf(lambda) - 1.0) / lambda;

    let mut nll_errors = Vec::new();
    for &pred in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
        for &obs in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
            let variance = sigma_add * sigma_add;
            let diff = g(obs) - g(pred);
            let reference = 0.5
                * ((2.0 * std::f64::consts::PI * variance).ln() + diff * diff / variance)
                - (lambda - 1.0) * obs.ln();
            let production = production_nll(&residual, &params, pred, obs);
            nll_errors.push(rel_err(production, reference));
        }
    }
    let mut fisher_errors = Vec::new();
    for &pred in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
        // mu(pred) = g(pred), mu'(pred) = pred^(lambda-1); V_eff is additive_normal's constant
        // sigma_add^2 (no pred-dependence at all).
        let mu_prime = pred.powf(lambda - 1.0);
        let expected = expected_fisher_weight(mu_prime, |_| sigma_add * sigma_add, pred);
        let production = production_fisher_weight(&residual, &params, pred);
        fisher_errors.push(rel_err(production, expected));
    }
    json!({
        "transform": "box_cox", "lambda": lambda,
        "nll_max_rel_error": nll_errors.iter().cloned().fold(0.0_f64, f64::max),
        "fisher_weight_max_rel_error": fisher_errors.iter().cloned().fold(0.0_f64, f64::max),
    })
}

fn tukey_gh_case(g_param: f64, h_param: f64, sigma_prop: f64) -> Value {
    let residual = compile_tbs_model(
        json!({"kind": "tukey_gh", "g": "G", "h": "H"}),
        json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
        vec![
            json!({"id": "G", "value": g_param, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
            json!({"id": "H", "value": h_param, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
            json!({"id": "SIGMA_PROP", "value": sigma_prop, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        ],
    );
    let params = params_of(&[("G", g_param), ("H", h_param), ("SIGMA_PROP", sigma_prop)]);
    let boxcox = |lambda: f64, z: f64| {
        if lambda.abs() < 1e-8 {
            z
        } else {
            ((lambda * z).exp() - 1.0) / lambda
        }
    };
    let g = |z: f64| boxcox(g_param, z) * (h_param * z * z / 2.0).exp();
    // g'(z) = exp(h*z^2/2) * [exp(g*z) + h*z*boxcox(g,z)] — reused for both the observed
    // branch's Jacobian (at `obs`) and the Fisher weight's `mu'(pred)` (at `pred`).
    let g_prime = |z: f64| {
        (h_param * z * z / 2.0).exp() * ((g_param * z).exp() + h_param * z * boxcox(g_param, z))
    };

    let mut nll_errors = Vec::new();
    for &pred in &[-1.0_f64, -0.3, 0.5, 1.5, 3.0] {
        for &obs in &[-1.0_f64, -0.3, 0.5, 1.5, 3.0] {
            let g_pred = g(pred);
            let variance = (sigma_prop * g_pred).powi(2);
            let diff = g(obs) - g_pred;
            let reference = 0.5
                * ((2.0 * std::f64::consts::PI * variance).ln() + diff * diff / variance)
                - g_prime(obs).abs().ln();
            let production = production_nll(&residual, &params, pred, obs);
            nll_errors.push(rel_err(production, reference));
        }
    }
    let mut fisher_errors = Vec::new();
    for &pred in &[-1.0_f64, -0.3, 0.5, 1.5, 3.0] {
        let expected = expected_fisher_weight(g_prime(pred), |p| (sigma_prop * g(p)).powi(2), pred);
        let production = production_fisher_weight(&residual, &params, pred);
        fisher_errors.push(rel_err(production, expected));
    }
    json!({
        "transform": "tukey_gh", "g": g_param, "h": h_param,
        "nll_max_rel_error": nll_errors.iter().cloned().fold(0.0_f64, f64::max),
        "fisher_weight_max_rel_error": fisher_errors.iter().cloned().fold(0.0_f64, f64::max),
    })
}

fn heavy_tail_t_dist_case(df: f64, sigma_add: f64) -> Value {
    let residual = compile_tbs_model(
        json!({"kind": "heavy_tail_t_dist", "df": "DF"}),
        json!({"kind": "additive_normal", "sigma_add": "SIGMA"}),
        vec![
            json!({"id": "DF", "value": df, "unit": {"symbol": "1"}, "domain": {"greater_than": {"lower": 0.25}}, "role": "residual"}),
            json!({"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
        ],
    );
    let params = params_of(&[("DF", df), ("SIGMA", sigma_add)]);
    let g = |z: f64| {
        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z2 * z4;
        z * (1.0
            + (z2 + 1.0) / (4.0 * df)
            + (5.0 * z4 + 16.0 * z2 + 3.0) / (96.0 * df * df)
            + (3.0 * z6 + 19.0 * z4 + 17.0 * z2 - 15.0) / (384.0 * df.powi(3)))
    };
    let g_prime = |z: f64| {
        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z2 * z4;
        1.0 + (3.0 * z2 + 1.0) / (4.0 * df)
            + (25.0 * z4 + 48.0 * z2 + 3.0) / (96.0 * df * df)
            + (21.0 * z6 + 95.0 * z4 + 51.0 * z2 - 15.0) / (384.0 * df.powi(3))
    };

    let mut nll_errors = Vec::new();
    for &pred in &[-1.0_f64, -0.3, 0.0, 0.7, 2.0] {
        for &obs in &[-1.0_f64, -0.3, 0.0, 0.7, 2.0] {
            let variance = sigma_add * sigma_add;
            let diff = g(obs) - g(pred);
            let reference = 0.5
                * ((2.0 * std::f64::consts::PI * variance).ln() + diff * diff / variance)
                - g_prime(obs).abs().ln();
            let production = production_nll(&residual, &params, pred, obs);
            nll_errors.push(rel_err(production, reference));
        }
    }
    let mut fisher_errors = Vec::new();
    for &pred in &[-1.0_f64, -0.3, 0.0, 0.7, 2.0] {
        let expected = expected_fisher_weight(g_prime(pred), |_| sigma_add * sigma_add, pred);
        let production = production_fisher_weight(&residual, &params, pred);
        fisher_errors.push(rel_err(production, expected));
    }
    json!({
        "transform": "heavy_tail_t_dist", "df": df,
        "nll_max_rel_error": nll_errors.iter().cloned().fold(0.0_f64, f64::max),
        "fisher_weight_max_rel_error": fisher_errors.iter().cloned().fold(0.0_f64, f64::max),
    })
}

fn main() {
    let mut cases = Vec::new();
    for &lambda in &[-1.5_f64, -0.5, 0.001, 0.4, 1.0, 2.5] {
        cases.push(box_cox_case(lambda, 0.25));
    }
    for &(g_param, h_param) in &[(0.3_f64, 0.15), (-0.5, 0.0), (0.0, 0.4), (0.8, 0.05)] {
        cases.push(tukey_gh_case(g_param, h_param, 0.2));
    }
    for &df in &[0.5_f64, 1.0, 3.0, 8.0, 30.0] {
        cases.push(heavy_tail_t_dist_case(df, 0.25));
    }

    let max_nll_error = cases
        .iter()
        .map(|c| c["nll_max_rel_error"].as_f64().unwrap())
        .fold(0.0_f64, f64::max);
    let max_fisher_error = cases
        .iter()
        .map(|c| c["fisher_weight_max_rel_error"].as_f64().unwrap())
        .fold(0.0_f64, f64::max);

    let report = json!({
        "cases": cases,
        "summary": {
            "max_nll_rel_error": max_nll_error,
            "max_fisher_weight_rel_error": max_fisher_error,
        },
    });
    std::fs::create_dir_all("validation/tbs_likelihoods/reports").unwrap();
    std::fs::write(
        "validation/tbs_likelihoods/reports/evidence.json",
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "wrote validation/tbs_likelihoods/reports/evidence.json ({} cases, max NLL rel error {:.2e}, max Fisher weight rel error {:.2e})",
        cases.len(), max_nll_error, max_fisher_error
    );
}
