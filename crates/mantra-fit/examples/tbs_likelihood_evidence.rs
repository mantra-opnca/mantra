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
use mantra_types::math;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::rng::KeyedRng;
use mantra_engine::{simulate_subject_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{
    evaluate_likelihood_expression, CensoringLimits, ExecutableModelPlan, ResidualError,
    RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const RECOVERY_SUBJECTS: usize = 60;
const RECOVERY_TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
const RECOVERY_DOSE: f64 = 100.0;
const RECOVERY_OMEGA: f64 = 0.09;
const RECOVERY_SEEDS: [u64; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
const TRUE_LAMBDA: f64 = 0.4;
const TRUE_SIGMA_ADD: f64 = 0.15;

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / (1.0 + want.abs())
}

fn quantile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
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
    let g = |z: f64| (math::powf(z, lambda) - 1.0) / lambda;

    let mut nll_errors = Vec::new();
    for &pred in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
        for &obs in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
            let variance = sigma_add * sigma_add;
            let diff = g(obs) - g(pred);
            let reference = 0.5
                * (math::ln(2.0 * std::f64::consts::PI * variance) + diff * diff / variance)
                - (lambda - 1.0) * math::ln(obs);
            let production = production_nll(&residual, &params, pred, obs);
            nll_errors.push(rel_err(production, reference));
        }
    }
    let mut fisher_errors = Vec::new();
    for &pred in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
        // mu(pred) = g(pred), mu'(pred) = pred^(lambda-1); V_eff is additive_normal's constant
        // sigma_add^2 (no pred-dependence at all).
        let mu_prime = math::powf(pred, lambda - 1.0);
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
            (math::exp(lambda * z) - 1.0) / lambda
        }
    };
    let g = |z: f64| boxcox(g_param, z) * math::exp(h_param * z * z / 2.0);
    // g'(z) = exp(h*z^2/2) * [exp(g*z) + h*z*boxcox(g,z)] — reused for both the observed
    // branch's Jacobian (at `obs`) and the Fisher weight's `mu'(pred)` (at `pred`).
    let g_prime = |z: f64| {
        math::exp(h_param * z * z / 2.0)
            * (math::exp(g_param * z) + h_param * z * boxcox(g_param, z))
    };

    let mut nll_errors = Vec::new();
    for &pred in &[-1.0_f64, -0.3, 0.5, 1.5, 3.0] {
        for &obs in &[-1.0_f64, -0.3, 0.5, 1.5, 3.0] {
            let g_pred = g(pred);
            let variance = (sigma_prop * g_pred).powi(2);
            let diff = g(obs) - g_pred;
            let reference = 0.5
                * (math::ln(2.0 * std::f64::consts::PI * variance) + diff * diff / variance)
                - math::ln(g_prime(obs).abs());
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
                * (math::ln(2.0 * std::f64::consts::PI * variance) + diff * diff / variance)
                - math::ln(g_prime(obs).abs());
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

/// A `box_cox`/`proportional_normal` transform-both-sides plan on an IV-bolus one-compartment
/// model, for the recovery and skew-normalization study below.
// The recovery study pairs `box_cox` with `additive_normal` (not `proportional_normal`, which
// `box_cox_case`/`tukey_gh_case` above already verify for formula correctness): the classical
// dTBS use case, since the whole point of the transform is to bring the data onto a scale where
// *additive*, constant-variance noise applies. `proportional_normal` on an already-power-law
// (box_cox) scale makes lambda and sigma_prop both control something like a power-law scaling of
// variance with `pred`, a much harder-to-separate combination — not the case this recovery study
// is trying to demonstrate.
fn tbs_recovery_plan(structural: (f64, f64), lambda: f64, sigma_add: f64) -> ExecutableModelPlan {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "tbs-recovery",
            "parameters": [
                {"id": "CL", "value": structural.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": structural.1, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "LAMBDA", "value": lambda, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"},
                {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[RECOVERY_OMEGA]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "transform_both_sides",
                               "transform": {"kind": "box_cox", "lambda": "LAMBDA"},
                               "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    });
    mantra_model::load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(subject: &str, row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// Simulates a population from the *true* transformed-scale generating process: draws the
/// structural prediction (with random effects, no residual noise — the production simulator's
/// deterministic path) at every subject/time, then draws `z ~ N(0, 1)` itself and inverts
/// `box_cox` in closed form (`y = (1 + lambda*(g(pred) + sigma*z))^(1/lambda)`) — the transform
/// the production `custom`-likelihood fallback sampler does *not* perform (this example's own
/// stand-in for the not-yet-built `LikelihoodFamily`-tagged sampler the README's "Known
/// limitation" section describes). Returns the compiled population plus every `(pred, y)` pair,
/// for the skew-normalization comparison.
fn simulate_tbs_population(
    truth: &ExecutableModelPlan,
    lambda: f64,
    sigma_add: f64,
    seed: u64,
) -> (SegmentedPopulation, Vec<(f64, f64)>) {
    let mut records = Vec::new();
    for s in 0..RECOVERY_SUBJECTS {
        let subject = format!("S{s:03}");
        let mut row = 0;
        records.push(record(
            &subject,
            row,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(RECOVERY_DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
        for &time in &RECOVERY_TIMES {
            row += 1;
            records.push(record(
                &subject,
                row,
                time,
                EventKind::Observation { value: 1.0 },
            ));
        }
    }
    let template = compile_events(&records).unwrap();
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        seed,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: false,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: Default::default(),
        grid_rows: Default::default(),
    };
    let mut observed = Vec::new();
    let mut pairs = Vec::new();
    for subject in &template.subjects {
        let simulated = simulate_subject_stochastic(truth, subject, 0, &config).unwrap();
        let mut rng = KeyedRng::new(seed, None, 0, &subject.subject.0, "tbs_box_cox_noise");
        for r in simulated {
            let pred = r.prediction;
            let g_pred = (math::powf(pred, lambda) - 1.0) / lambda;
            // additive_normal on the transformed scale: g(Y) ~ N(g_pred, sigma_add^2), i.e.
            // g(Y) = g_pred + sigma_add * z. Guard the removable domain (1 + lambda*g(Y) must
            // stay positive); resampling on a rare invalid draw is exact (not a biased
            // truncation) since it only re-runs the same N(0,1) draw.
            let y = loop {
                let z = rng.sample_standard_normal();
                let g_y = g_pred + sigma_add * z;
                let base = 1.0 + lambda * g_y;
                if base > 0.0 {
                    break math::powf(base, 1.0 / lambda);
                }
            };
            observed.push((subject.subject.0.clone(), r.source_row, y));
            pairs.push((pred, y));
        }
    }
    for r in &mut records {
        if let EventKind::Observation { value } = &mut r.event {
            *value = observed
                .iter()
                .find(|(s, row, _)| *s == r.subject.0 && *row == r.source_row)
                .map(|(_, _, v)| *v)
                .expect("every observation was simulated");
        }
    }
    (compile_events(&records).unwrap(), pairs)
}

/// Simulates `RECOVERY_SEEDS.len()` independent datasets from the true transformed-scale process,
/// refits each from a perturbed start with the default `Rtr`, and returns per-parameter recovery
/// summaries plus the pooled `(pred, y)` pairs from the first seed (for the skew-normalization
/// figure — one dataset's worth is enough to show the shape).
fn tbs_recovery_and_skew_study() -> (Vec<Value>, Vec<(f64, f64)>) {
    let truth = tbs_recovery_plan((4.0, 20.0), TRUE_LAMBDA, TRUE_SIGMA_ADD);
    let start = tbs_recovery_plan(
        (4.0 * 1.3, 20.0 * 0.8),
        TRUE_LAMBDA + 0.3,
        TRUE_SIGMA_ADD * 1.5,
    );
    let mut lambda_estimates = Vec::new();
    let mut sigma_estimates = Vec::new();
    let mut converged = 0;
    let mut first_pairs = Vec::new();
    for (i, &seed) in RECOVERY_SEEDS.iter().enumerate() {
        let (population, pairs) =
            simulate_tbs_population(&truth, TRUE_LAMBDA, TRUE_SIGMA_ADD, seed);
        if i == 0 {
            first_pairs = pairs;
        }
        let config = FitConfig {
            max_iterations: 120,
            ..FitConfig::default()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &start,
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();
        if fit.converged {
            converged += 1;
        }
        let fitted = fit.model.compile().expect("the fitted model recompiles");
        let estimates = fitted.residual_parameter_values();
        lambda_estimates.push(estimates.iter().find(|(n, _)| n == "LAMBDA").unwrap().1);
        sigma_estimates.push(estimates.iter().find(|(n, _)| n == "SIGMA_ADD").unwrap().1);
    }
    let rows = vec![
        json!({
            "parameter": "LAMBDA", "truth": TRUE_LAMBDA,
            "median": quantile(&lambda_estimates, 0.5),
            "q25": quantile(&lambda_estimates, 0.25), "q75": quantile(&lambda_estimates, 0.75),
            "converged": converged, "fits": RECOVERY_SEEDS.len(),
        }),
        json!({
            "parameter": "SIGMA_ADD", "truth": TRUE_SIGMA_ADD,
            "median": quantile(&sigma_estimates, 0.5),
            "q25": quantile(&sigma_estimates, 0.25), "q75": quantile(&sigma_estimates, 0.75),
            "converged": converged, "fits": RECOVERY_SEEDS.len(),
        }),
    ];
    (rows, first_pairs)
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

    let (recovery, pairs) = tbs_recovery_and_skew_study();
    // Cross-check kept even though the recovery study now uses the well-identified
    // box_cox/additive_normal pairing: confirms the true generating parameters minimize the
    // summed per-record `observed_nll` on the simulated data, independent of the optimizer.
    let recovery_diagnostic = {
        let residual = compile_tbs_model(
            json!({"kind": "box_cox", "lambda": "LAMBDA"}),
            json!({"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}),
            vec![
                json!({"id": "LAMBDA", "value": TRUE_LAMBDA, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
                json!({"id": "SIGMA_ADD", "value": TRUE_SIGMA_ADD, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
            ],
        );
        let nll_at = |lambda: f64, sigma_add: f64| -> f64 {
            let params = params_of(&[("LAMBDA", lambda), ("SIGMA_ADD", sigma_add)]);
            pairs
                .iter()
                .map(|(pred, y)| production_nll(&residual, &params, *pred, *y))
                .sum::<f64>()
        };
        let fit_lambda = recovery[0]["median"].as_f64().unwrap();
        let fit_sigma = recovery[1]["median"].as_f64().unwrap();
        json!({
            "nll_sum_at_truth": nll_at(TRUE_LAMBDA, TRUE_SIGMA_ADD),
            "nll_sum_at_fit_median": nll_at(fit_lambda, fit_sigma),
        })
    };
    let g = |z: f64| (math::powf(z, TRUE_LAMBDA) - 1.0) / TRUE_LAMBDA;
    let raw_residuals: Vec<f64> = pairs.iter().map(|(pred, y)| y - pred).collect();
    let transformed_residuals: Vec<f64> = pairs.iter().map(|(pred, y)| g(*y) - g(*pred)).collect();

    let report = json!({
        "cases": cases,
        "summary": {
            "max_nll_rel_error": max_nll_error,
            "max_fisher_weight_rel_error": max_fisher_error,
        },
        "recovery": recovery,
        "recovery_diagnostic": recovery_diagnostic,
        "skew_normalization": {
            "lambda": TRUE_LAMBDA,
            "sigma_add": TRUE_SIGMA_ADD,
            "raw_residuals": raw_residuals,
            "transformed_residuals": transformed_residuals,
        },
    });
    std::fs::create_dir_all("validation/tbs_likelihoods/reports").unwrap();
    std::fs::write(
        "validation/tbs_likelihoods/reports/evidence.json",
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "wrote validation/tbs_likelihoods/reports/evidence.json ({} cases, max NLL rel error {:.2e}, max Fisher weight rel error {:.2e}, {} recovery rows, {} skew-plot residuals)",
        cases.len(), max_nll_error, max_fisher_error, recovery.len(), pairs.len()
    );
}
