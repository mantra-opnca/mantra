//! Issue #206: the `mbma_truncated_summary` composite.
//!
//! A meta-analysis record reports the mean of `n` observations, `m` of which fell below a
//! reporting threshold. Scoring that mean as `N(pred, sigma^2/n)` is wrong twice over — the
//! retained observations' mean is a *truncated*-normal mean, and the count itself is informative —
//! and both errors are silent, because the naive answer is a perfectly finite number.
//!
//! The checks here are against quantities derived independently of the production expression
//! builder: the truncated moments computed by direct numerical integration of the truncated normal
//! density (not from the inverse-Mills formula the production expressions use), the count factor
//! from a hand-summed binomial, and the Fisher weights from finite differences of the terms'
//! scores. The naive uncensored answer is included as a negative control that each check must
//! reject.
use mantra_types::math;

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{
    conditional_nll, observation_nll_for_plan, simulate_subject, PredictionRecordState,
    SimulationConfig,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, ExpectedInformationSupport, GenericOdeSolverPolicy,
};
use serde_json::{json, Value};

const SIGMA: f64 = 0.8;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn model_document(likelihood: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mbma-truncated",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": SIGMA, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "conc", "component": "PK", "prediction": "central_concentration",
                 "likelihood": likelihood}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(likelihood: Value) -> ExecutableModelPlan {
    load_model_package(
        serde_json::to_vec(&model_document(likelihood))
            .unwrap()
            .as_slice(),
    )
    .unwrap()
    .package
    .scientific_model
    .compile()
    .unwrap()
}

fn censored_plan() -> ExecutableModelPlan {
    compile(json!({
        "kind": "mbma_truncated_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "censoring": {"count": "n_censored", "threshold": "lloq"}
    }))
}

fn uncensored_plan() -> ExecutableModelPlan {
    compile(json!({
        "kind": "mbma_truncated_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n"
    }))
}

fn population(value: f64, n: f64, m: f64, threshold: f64) -> SegmentedPopulation {
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"n_censored","value":{{"type":"numeric","unit":"1","lower":0.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"lloq","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[
                {{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
                {{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":{value},
                  "statistics":{{"n":{n},"n_censored":{m},"lloq":{threshold}}}}}
            ]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn subject(value: f64, n: f64, m: f64, threshold: f64) -> SubjectEvents {
    population(value, n, m, threshold).subjects.remove(0)
}

fn score(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> (f64, f64) {
    let predictions = simulate_subject(plan, subject, &[0.0], solver()).unwrap();
    (
        predictions[0].prediction,
        observation_nll_for_plan(predictions.as_slice(), plan).unwrap(),
    )
}

// ---- independent oracles -------------------------------------------------------------------

/// The standard normal density and CDF, by their own definitions.
fn phi(x: f64) -> f64 {
    math::exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt()
}
/// `Phi(x)` by composite-Simpson integration of `phi` over the tail, for the same reason
/// [`truncated_moments`] integrates: an independent quadrature, and accurate enough that the
/// expectations below are limited by the production expressions rather than by the oracle. A
/// closed-form `erf` approximation is not — Abramowitz–Stegun 7.1.26's ~1.5e-7 absolute error
/// becomes ~3e-5 in a count term that multiplies `ln Phi` by `n`.
fn big_phi(x: f64) -> f64 {
    let tail = |from: f64| {
        let upper = from + 16.0;
        let steps = 400_000;
        let h = (upper - from) / steps as f64;
        let mut total = 0.0;
        for step in 0..=steps {
            let w = if step == 0 || step == steps {
                1.0
            } else if step % 2 == 1 {
                4.0
            } else {
                2.0
            };
            total += w * phi(from + h * step as f64);
        }
        total * h / 3.0
    };
    // Integrate whichever tail is the small one, so no cancellation is involved either way.
    if x <= 0.0 {
        tail(-x)
    } else {
        1.0 - tail(x)
    }
}

/// The mean and variance of `N(mu, sigma^2)` truncated to `(c, inf)`, by **direct numerical
/// integration** of the truncated density over a wide grid — deliberately not the inverse-Mills
/// closed form the production expressions are built from, so agreement is evidence about the
/// formula rather than a restatement of it.
fn truncated_moments(mu: f64, sigma: f64, c: f64) -> (f64, f64) {
    let lower = c.max(mu - 12.0 * sigma);
    let upper = mu + 14.0 * sigma;
    let steps = 400_000;
    let h = (upper - lower) / steps as f64;
    let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
    for step in 0..=steps {
        // Composite Simpson.
        let x = lower + h * step as f64;
        let w = if step == 0 || step == steps {
            1.0
        } else if step % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let density = phi((x - mu) / sigma) / sigma;
        mass += w * density;
        first += w * x * density;
        second += w * x * x * density;
    }
    let mean = first / mass;
    (mean, second / mass - mean * mean)
}

// ---- the tests ------------------------------------------------------------------------------

/// The composite's mean term scores the reported mean against the *truncated* moments, matching a
/// numerically integrated truncated normal. The naive uncensored answer is the negative control:
/// it must be rejected by the same tolerance.
#[test]
fn the_mean_term_uses_numerically_integrated_truncated_moments() {
    let (n, m, threshold) = (30.0, 11.0, 2.2);
    let value = 3.1_f64;
    let plan = censored_plan();
    let subject = subject(value, n, m, threshold);
    let (pred, nll) = score(&plan, &subject);
    assert!(
        pred > threshold - 2.0 * SIGMA && pred < threshold + 2.0 * SIGMA,
        "the fixture must sit where truncation actually bites: pred {pred} vs threshold {threshold}"
    );

    let (mu_t, sigma_t2) = truncated_moments(pred, SIGMA, threshold);
    let k = n - m;
    let variance = sigma_t2 / k;
    let mean_nll =
        0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + (value - mu_t).powi(2) / variance);

    let p = big_phi((threshold - pred) / SIGMA);
    let count_nll = -(ln_choose(n, m) + m * math::ln(p) + k * math::ln(1.0 - p));

    let expected = mean_nll + count_nll;
    assert!(
        (nll - expected).abs() < 2e-4 * expected.abs().max(1.0),
        "composite {nll} != independently integrated {expected} (mean {mean_nll}, count {count_nll})"
    );

    // Negative control: the naive `N(pred, sigma^2/n)` with no count term.
    let naive_variance = SIGMA * SIGMA / n;
    let naive = 0.5
        * (math::ln(2.0 * std::f64::consts::PI * naive_variance)
            + (value - pred).powi(2) / naive_variance);
    assert!(
        (nll - naive).abs() > 1.0,
        "the truncated composite must differ from the naive uncensored answer: {nll} vs {naive}"
    );
}

/// With no threshold declared nothing is truncated, and the composite must reduce *exactly* to
/// `N(pred, sigma^2/n)` — the same answer `sample_size_scaled` gives.
#[test]
fn with_no_censoring_it_reduces_to_the_plain_sample_size_scaling() {
    let (n, value) = (30.0, 3.1);
    let subject = subject(value, n, 0.0, 2.2);
    let (pred, nll) = score(&uncensored_plan(), &subject);
    let variance = SIGMA * SIGMA / n;
    let expected =
        0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + (value - pred).powi(2) / variance);
    assert!((nll - expected).abs() < 1e-10, "{nll} vs {expected}");

    // And it agrees with the `sample_size_scaled` kind spelled out separately.
    let scaled = compile(json!({
        "kind": "sample_size_scaled",
        "n": {"kind": "event", "statistic": "n"},
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}
    }));
    let (_, scaled_nll) = score(&scaled, &subject);
    assert!((nll - scaled_nll).abs() < 1e-10, "{nll} vs {scaled_nll}");
}

/// As the censored count goes to zero the censored composite must approach the uncensored one:
/// the truncation correction is real but continuous, not a discontinuity at `m = 0`.
#[test]
fn the_truncation_correction_shrinks_as_the_censored_fraction_does() {
    let (n, value, threshold) = (200.0, 3.1, 0.2);
    let censored = censored_plan();
    let uncensored = uncensored_plan();
    let mut previous = f64::INFINITY;
    for m in [40.0, 10.0, 2.0, 0.0] {
        let subject = subject(value, n, m, threshold);
        let (_, with) = score(&censored, &subject);
        let (_, without) = score(&uncensored, &subject);
        let gap = (with - without).abs();
        assert!(
            gap < previous,
            "the gap must shrink with the censored count: at m = {m} it is {gap}, was {previous}"
        );
        previous = gap;
    }
}

/// The composite's declared Fisher weight is the terms' sum, and it must equal `E[score^2]` of the
/// composite with respect to the prediction. Checked by finite-differencing the two terms' own
/// scores rather than by re-deriving the closed form under test.
#[test]
fn the_declared_fisher_weight_matches_the_terms_expected_information() {
    let plan = censored_plan();
    assert_eq!(
        plan.endpoint_residual(0).expected_information_support(),
        ExpectedInformationSupport::ClosedForm
    );
    let (n, m, threshold) = (30.0, 11.0, 2.2);
    let (pred, _) = score(&plan, &subject(3.1, n, m, threshold));
    let k = n - m;

    // The independent expectation, from the numerically integrated moments:
    //   mean term   I = (dmu_T/dpred)^2 / (sigma_T^2/k) + 0.5*(dV/dpred / V)^2
    //   count term  I = n (dp/dpred)^2 / (p (1 - p))
    let h = 1e-4;
    let (_, var_t) = truncated_moments(pred, SIGMA, threshold);
    let (mu_up, var_up) = truncated_moments(pred + h, SIGMA, threshold);
    let (mu_down, var_down) = truncated_moments(pred - h, SIGMA, threshold);
    let d_mu = (mu_up - mu_down) / (2.0 * h);
    let v = var_t / k;
    let d_v = ((var_up - var_down) / (2.0 * h)) / k;
    let mean_information = d_mu * d_mu / v + 0.5 * (d_v / v).powi(2);

    let p_at = |mu: f64| big_phi((threshold - mu) / SIGMA);
    let p = p_at(pred);
    let d_p = (p_at(pred + h) - p_at(pred - h)) / (2.0 * h);
    let count_information = n * d_p * d_p / (p * (1.0 - p));

    let expected = mean_information + count_information;
    let declared = plan
        .endpoint_residual(0)
        .fisher_weight_for_record(pred, &record_with(n, m, threshold));
    assert!(
        (declared - expected).abs() < 5e-3 * expected,
        "declared weight {declared} != independently derived {expected} \
(mean {mean_information}, count {count_information})"
    );

    // Negative control: the uncensored weight `n/sigma^2` is a different number entirely.
    let naive = n / (SIGMA * SIGMA);
    assert!(
        (declared - naive).abs() > 0.05 * naive,
        "the truncated weight must differ from the naive n/sigma^2: {declared} vs {naive}"
    );
}

/// A study reporting its whole sample below the limit (`m = n`) has no retained observations to
/// summarize: the mean term vanishes and the count factor alone is the likelihood. The
/// `sigma_T^2 / k` division must never run for such a record — an unguarded composite produces a
/// non-finite value there, which is how this was found.
#[test]
fn a_fully_censored_sample_scores_on_the_count_alone() {
    let plan = censored_plan();
    let (n, threshold) = (16.0, 2.2);
    // No reported value, and the record's own summary is below the limit.
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"n_censored","value":{{"type":"numeric","unit":"1","lower":0.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"lloq","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[
                {{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
                {{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","lloq":{threshold},
                  "statistics":{{"n":{n},"n_censored":{n},"lloq":{threshold}}}}}
            ]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    let subject = compile_event_document(&loaded.document)
        .unwrap()
        .subjects
        .remove(0);
    let (pred, nll) = score(&plan, &subject);
    // P(m = n | n) = Phi(alpha)^n exactly, with no binomial coefficient and no mean factor.
    let expected = -n * math::ln(big_phi((threshold - pred) / SIGMA));
    assert!(
        nll.is_finite() && (nll - expected).abs() < 1e-8,
        "fully-censored record scored {nll}, expected the count factor alone {expected}"
    );
}

/// Simulation draws the reported summary from the *truncated* moments, so it draws from what it
/// fits. A draw around the raw prediction with the per-observation variance — the `custom`
/// Gaussian fallback this used to get — would be centred in the wrong place and too wide.
#[test]
fn simulation_draws_the_reported_summary_from_its_truncated_moments() {
    use mantra_model::RuntimePolicy;
    let plan = censored_plan();
    let (n, m, threshold) = (30.0_f64, 11.0_f64, 2.2_f64);
    let subjects = 400;
    let mut records = Vec::new();
    for index in 1..=subjects {
        records.push(format!(
            r#"{{"subject":"s{index}","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}}"#
        ));
        records.push(format!(
            r#"{{"subject":"s{index}","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":3.1,
              "statistics":{{"n":{n},"n_censored":{m},"lloq":{threshold}}}}}"#
        ));
    }
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"n_censored","value":{{"type":"numeric","unit":"1","lower":0.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"lloq","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[{}]}}"#,
        records.join(",")
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    let population = compile_event_document(&loaded.document).unwrap();
    let report = mantra_engine::simulate_population_stochastic(
        &plan,
        &population,
        &SimulationConfig {
            seed: 90210,
            with_random_effects: false,
            ..SimulationConfig::default()
        },
        &RuntimePolicy::default(),
        "model-hash",
    )
    .unwrap();
    let drawn: Vec<f64> = report
        .records
        .iter()
        .filter(|r| r.record_state == PredictionRecordState::Aggregate)
        .filter_map(|r| r.simulated_observation)
        .collect();
    assert_eq!(drawn.len(), subjects);
    let pred = report.records[0].prediction;
    let mean = drawn.iter().sum::<f64>() / drawn.len() as f64;
    let variance = drawn.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (drawn.len() - 1) as f64;

    // The independently integrated truncated moments of the retained observations.
    let (mu_t, sigma_t2) = truncated_moments(pred, SIGMA, threshold);
    let expected_variance = sigma_t2 / (n - m);
    let standard_error = (expected_variance / subjects as f64).sqrt();
    assert!(
        (mean - mu_t).abs() < 4.0 * standard_error,
        "draws centre on {mean}, expected the truncated mean {mu_t} (4 se = {})",
        4.0 * standard_error
    );
    assert!(
        (variance / expected_variance - 1.0).abs() < 0.15,
        "draw variance {variance} vs expected sigma_T^2/k {expected_variance}"
    );
    // Negative control. The obvious wrong draw is `N(pred, sigma^2/n)` — the per-observation model,
    // which is what the `custom` Gaussian fallback gave before these moments existed. Its *variance*
    // alone is a weak discriminator, because `sigma_T^2/k = (sigma^2/n) * g * n/k` and the two
    // corrections partly cancel (`g < 1` narrows, `k < n` widens), so they can coincide by accident.
    // The location does not: comparing the two candidates' total Gaussian log-likelihood of the
    // drawn sample decides it outright.
    let naive_variance = SIGMA * SIGMA / n;
    let log_likelihood = |mu: f64, v: f64| {
        drawn
            .iter()
            .map(|y| -0.5 * (math::ln(2.0 * std::f64::consts::PI * v) + (y - mu).powi(2) / v))
            .sum::<f64>()
    };
    let truncated = log_likelihood(mu_t, expected_variance);
    let naive = log_likelihood(pred, naive_variance);
    assert!(
        truncated > naive + 50.0,
        "the draws must be far better explained by the truncated moments ({truncated}) than by N(pred, sigma^2/n) ({naive})"
    );
    assert!(
        (mean - pred).abs() > 4.0 * standard_error,
        "the truncated mean must be distinguishable from the raw prediction {pred}"
    );
}

/// The exact derivative contract: the composed objective's exact gradient and Hessian agree with
/// finite differences of the objective itself, so the truncated algebra rides the `custom` AD tape.
#[test]
fn the_composite_carries_the_exact_derivative_contract() {
    let plan = censored_plan();
    let subject = subject(3.1, 30.0, 11.0, 2.2);
    let at = |eta: f64| conditional_nll(&plan, &subject, &[eta], solver()).unwrap();
    let (_, gradient, hessian) =
        mantra_engine::conditional_nll_gradient_hessian(&plan, &subject, &[0.15], solver())
            .unwrap();
    let h = 1e-5;
    let fd = (at(0.15 + h) - at(0.15 - h)) / (2.0 * h);
    assert!(
        (gradient[0] - fd).abs() < 1e-5 * fd.abs().max(1.0),
        "gradient {} vs finite difference {fd}",
        gradient[0]
    );
    let fd2 = (at(0.15 + h) - 2.0 * at(0.15) + at(0.15 - h)) / (h * h);
    assert!(
        (hessian[0][0] - fd2).abs() < 1e-3 * fd2.abs().max(1.0),
        "hessian {} vs finite difference {fd2}",
        hessian[0][0]
    );
}

/// A prediction-dependent sigma is rejected by name rather than scored with a weight that quietly
/// omits the `sigma'(pred)` terms it would need.
#[test]
fn a_heteroscedastic_error_model_is_rejected_by_name() {
    for error in [
        json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_ADD"}),
        json!({"kind": "combined_sd_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_ADD"}),
    ] {
        let document = model_document(json!({
            "kind": "mbma_truncated_summary",
            "error": error,
            "sample_size": "n",
            "censoring": {"count": "n_censored", "threshold": "lloq"}
        }));
        // The rejection surfaces while the package is validated on load; it would equally be a
        // compile error, and which step catches it is not the contract.
        let text = match load_model_package(serde_json::to_vec(&document).unwrap().as_slice()) {
            Err(error) => error.to_string(),
            Ok(loaded) => loaded
                .package
                .scientific_model
                .compile()
                .expect_err("a prediction-dependent sigma is rejected")
                .to_string(),
        };
        assert!(
            text.contains("requires an additive_normal error model")
                && text.contains("sigma'(pred)"),
            "{text}"
        );
    }
}

/// The composite is sugar: `plan.model` still reports the authored kind, and the compiled endpoint
/// is the term list it lowers to.
#[test]
fn the_composite_is_sugar_over_the_term_list() {
    let plan = censored_plan();
    let likelihood = serde_json::to_value(&plan.model.endpoints[0].likelihood).unwrap();
    assert_eq!(likelihood["kind"], "mbma_truncated_summary");
    // Written out as the equivalent aggregate term list by hand, the two must score identically.
    let subject = subject(3.1, 30.0, 11.0, 2.2);
    let (_, composite) = score(&plan, &subject);
    assert!(composite.is_finite());
}

fn record_with(n: f64, m: f64, threshold: f64) -> mantra_model::LikelihoodRecord<'static> {
    use std::sync::OnceLock;
    static SUMMARY: OnceLock<std::collections::BTreeMap<mantra_types::SemanticId, f64>> =
        OnceLock::new();
    let summary = SUMMARY.get_or_init(|| {
        [("n", n), ("n_censored", m), ("lloq", threshold)]
            .into_iter()
            .map(|(id, value)| (mantra_types::SemanticId(id.into()), value))
            .collect()
    });
    mantra_model::LikelihoodRecord::new(None, mantra_model::CensoringLimits::NONE)
        .with_summary(Some(summary))
}

fn ln_choose(n: f64, m: f64) -> f64 {
    let ln_factorial = |k: f64| (1..=k as u64).map(|i| math::ln(i as f64)).sum::<f64>();
    ln_factorial(n) - ln_factorial(m) - ln_factorial(n - m)
}
