//! Issue #206: the `mbma_order_statistic_summary` composite.
//!
//! A meta-analysis source that reports a median and interquartile range is reporting **order
//! statistics** of the underlying sample. Standard practice converts them to a mean and SD by the
//! Wan/Luo moment formulas and scores those instead — an approximation on top of an approximation.
//! This kind scores their exact joint density.
//!
//! The ranks are `r_i = p_i (n + 1)`, which is not an integer in general. That convention is the
//! whole design decision, and its justification is a *provable property*: the Dirichlet parameters
//! it produces sum to exactly `n + 1` for any `n`, so the interpolated expression is a proper
//! density rather than an unnormalized interpolation. So the headline tests here are:
//!
//! 1. it **integrates to one** — at a non-integer rank, which is the case the convention exists
//!    for, and at an integer one;
//! 2. at an integer rank it equals the **discrete** joint order-statistic density, computed
//!    independently from explicit factorials;
//! 3. it matches a **Monte Carlo** histogram of the actual order statistic of normal draws;
//! 4. it is not the Wan/Luo mean-and-SD conversion — the negative control that shows the kind is
//!    doing something the standard practice does not.
use mantra_types::math;

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{conditional_nll, observation_nll_for_plan, simulate_subject};
use mantra_model::{
    load_model_package, ExecutableModelPlan, ExpectedInformationSupport, GenericOdeSolverPolicy,
};
use serde_json::{json, Value};

/// A homoscedastic residual, so the oracles below are plain normal order statistics.
const SIGMA: f64 = 0.9;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn model_document(likelihood: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "mbma-order-statistics",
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

fn plan_of(quantiles: Value) -> ExecutableModelPlan {
    let document = model_document(json!({
        "kind": "mbma_order_statistic_summary",
        "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
        "sample_size": "n",
        "quantiles": quantiles
    }));
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// Median only: the record's own value is the median, and nothing else is reported.
fn median_only_plan() -> ExecutableModelPlan {
    plan_of(json!([{"probability": 0.5}]))
}

/// Median and IQR: `q1` and `q3` are declared statistics, the median is the record's value.
fn quartiles_plan() -> ExecutableModelPlan {
    plan_of(json!([
        {"probability": 0.25, "statistic": "q1"},
        {"probability": 0.5},
        {"probability": 0.75, "statistic": "q3"}
    ]))
}

fn population(statistics: &str, value: Option<f64>) -> SegmentedPopulation {
    let value = match value {
        Some(value) => format!(r#""value":{value},"#),
        None => String::new(),
    };
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"q1","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"q3","value":{{"type":"numeric","unit":"mg/L"}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[
                {{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
                {{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation",{value}
                  "statistics":{{{statistics}}}}}
            ]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

/// The declarations require every statistic, so a median-only model still lists `q1`/`q3`; they are
/// simply never read.
fn median_subject(n: f64, median: f64) -> SubjectEvents {
    population(&format!(r#""n":{n},"q1":0.0,"q3":0.0"#), Some(median))
        .subjects
        .remove(0)
}

fn quartile_subject(n: f64, q1: f64, median: f64, q3: f64) -> SubjectEvents {
    population(&format!(r#""n":{n},"q1":{q1},"q3":{q3}"#), Some(median))
        .subjects
        .remove(0)
}

fn score(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> (f64, f64) {
    let predictions = simulate_subject(plan, subject, &[0.0], solver()).unwrap();
    (
        predictions[0].prediction,
        observation_nll_for_plan(predictions.as_slice(), plan).unwrap(),
    )
}

/// The structural prediction this fixture's record sits at, so the oracles can centre on it.
fn prediction() -> f64 {
    score(&median_only_plan(), &median_subject(9.0, 1.0)).0
}

// ---- independent oracles -------------------------------------------------------------------

fn phi(x: f64) -> f64 {
    math::exp(-0.5 * x * x) / (2.0 * std::f64::consts::PI).sqrt()
}

/// `Phi(x)` by composite-Simpson integration of `phi`, for the same reason the truncated-summary
/// tests integrate: an independent quadrature, accurate enough that the expectations are limited by
/// the production expressions rather than by the oracle.
fn big_phi(x: f64) -> f64 {
    let tail = |from: f64| {
        let steps = 200_000;
        let h = 16.0 / steps as f64;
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
    if x <= 0.0 {
        tail(-x)
    } else {
        1.0 - tail(x)
    }
}

fn ln_factorial(k: u64) -> f64 {
    (1..=k).map(|i| math::ln(i as f64)).sum()
}

/// The **discrete** density of the `r`-th order statistic of `n` i.i.d. `N(mu, sigma^2)` draws,
/// from explicit factorials: `n!/((r-1)!(n-r)!) F^{r-1} (1-F)^{n-r} f`. Independent of the
/// production expression tree in every respect.
fn discrete_single_order_statistic_density(x: f64, mu: f64, sigma: f64, n: u64, r: u64) -> f64 {
    let z = (x - mu) / sigma;
    let f = big_phi(z);
    let density = phi(z) / sigma;
    let ln_c = ln_factorial(n) - ln_factorial(r - 1) - ln_factorial(n - r);
    math::exp(
        ln_c + (r - 1) as f64 * math::ln(f)
            + (n - r) as f64 * math::ln(1.0 - f)
            + math::ln(density),
    )
}

/// The **discrete** joint density of the `(r, s, t)`-th order statistics, likewise from factorials.
#[allow(clippy::too_many_arguments)]
fn discrete_joint_order_statistic_density(
    x: (f64, f64, f64),
    mu: f64,
    sigma: f64,
    n: u64,
    ranks: (u64, u64, u64),
) -> f64 {
    let (r, s, t) = ranks;
    let z = |v: f64| (v - mu) / sigma;
    let (f1, f2, f3) = (big_phi(z(x.0)), big_phi(z(x.1)), big_phi(z(x.2)));
    let ln_c = ln_factorial(n)
        - ln_factorial(r - 1)
        - ln_factorial(s - r - 1)
        - ln_factorial(t - s - 1)
        - ln_factorial(n - t);
    let ln_density = ln_c
        + (r - 1) as f64 * math::ln(f1)
        + (s - r - 1) as f64 * math::ln(f2 - f1)
        + (t - s - 1) as f64 * math::ln(f3 - f2)
        + (n - t) as f64 * math::ln(1.0 - f3)
        + math::ln(phi(z(x.0)) / sigma)
        + math::ln(phi(z(x.1)) / sigma)
        + math::ln(phi(z(x.2)) / sigma);
    math::exp(ln_density)
}

// ---- the tests ------------------------------------------------------------------------------

/// **The headline claim of the continuous-rank convention.** The interpolated density integrates to
/// one — at a non-integer rank, which is the case the convention exists for, as well as at an
/// integer one. A convention that produced an unnormalized interpolation would fail this; a
/// likelihood whose normalizing constant is wrong by any factor of `n` would too.
#[test]
fn the_continuous_rank_density_integrates_to_one() {
    let plan = median_only_plan();
    let pred = prediction();
    for n in [9.0_f64, 10.0, 23.0, 40.0] {
        // n = 9, 23 give integer ranks (0.5*(n+1) = 5, 12); n = 10, 40 give 5.5 and 20.5.
        let rank = 0.5 * (n + 1.0);
        let steps = 2_000;
        let (lower, upper) = (pred - 8.0 * SIGMA, pred + 8.0 * SIGMA);
        let h = (upper - lower) / steps as f64;
        let mut mass = 0.0;
        for step in 0..=steps {
            let x = lower + h * step as f64;
            let w = if step == 0 || step == steps {
                1.0
            } else if step % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let (_, nll) = score(&plan, &median_subject(n, x));
            mass += w * math::exp(-nll);
        }
        mass *= h / 3.0;
        assert!(
            (mass - 1.0).abs() < 2e-4,
            "n = {n} (rank {rank}): the density integrates to {mass}, not 1"
        );
    }
}

/// At a sample size where the rank *is* an integer, the interpolation is not an approximation: it
/// equals the discrete order-statistic density computed from explicit factorials.
#[test]
fn at_an_integer_rank_it_is_the_discrete_order_statistic_density() {
    let plan = median_only_plan();
    let pred = prediction();
    // n = 9 -> rank 0.5*(9+1) = 5, the 5th of 9.
    for offset in [-1.4_f64, -0.5, 0.0, 0.7, 1.9] {
        let x = pred + offset * SIGMA;
        let (_, nll) = score(&plan, &median_subject(9.0, x));
        let expected = discrete_single_order_statistic_density(x, pred, SIGMA, 9, 5);
        assert!(
            (math::exp(-nll) - expected).abs() < 1e-8 * expected.max(1e-12),
            "at x = {x}: density {} != discrete {expected}",
            math::exp(-nll)
        );
    }
}

/// The same for the *joint* three-quantile density: at `n = 7` the quartile ranks are 2, 4 and 6.
#[test]
fn the_joint_quartile_density_matches_the_discrete_joint_density() {
    let plan = quartiles_plan();
    let pred = prediction();
    let cases = [
        (-1.0_f64, 0.1_f64, 1.2_f64),
        (-1.8, -0.4, 0.9),
        (-0.3, 0.2, 0.8),
    ];
    for (a, b, c) in cases {
        let (q1, median, q3) = (pred + a * SIGMA, pred + b * SIGMA, pred + c * SIGMA);
        let (_, nll) = score(&plan, &quartile_subject(7.0, q1, median, q3));
        let expected =
            discrete_joint_order_statistic_density((q1, median, q3), pred, SIGMA, 7, (2, 4, 6));
        assert!(
            (math::exp(-nll) - expected).abs() < 1e-7 * expected.max(1e-12),
            "at ({q1}, {median}, {q3}): density {} != discrete {expected}",
            math::exp(-nll)
        );
    }
}

/// The density describes the order statistic of *actual normal draws*: a Monte Carlo histogram of
/// the 5th of 9 draws matches it. This is the end-to-end check that the whole construction — ranks,
/// spacings, normalizer — describes the sampling process it claims to.
#[test]
fn the_density_matches_a_monte_carlo_histogram_of_the_order_statistic() {
    let plan = median_only_plan();
    let pred = prediction();
    // A plain xorshift, so the draws owe nothing to the production RNG.
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut normal = move || {
        let (u1, u2) = (uniform().max(1e-12), uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    };
    let draws = 200_000;
    let (bin_lo, bin_hi, bins) = (pred - 2.0 * SIGMA, pred + 2.0 * SIGMA, 16_usize);
    let width = (bin_hi - bin_lo) / bins as f64;
    let mut counts = vec![0_usize; bins];
    for _ in 0..draws {
        let mut sample: Vec<f64> = (0..9).map(|_| pred + SIGMA * normal()).collect();
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sample[4];
        if median >= bin_lo && median < bin_hi {
            counts[((median - bin_lo) / width) as usize] += 1;
        }
    }
    let mut worst = 0.0_f64;
    for (index, count) in counts.iter().enumerate() {
        // The bin's *probability*, by Simpson across the bin — not the density at its centre times
        // its width, whose O(width^2) midpoint bias is larger than the sampling error at 200k draws
        // and would make this compare the quadrature rule rather than the density.
        let left = bin_lo + width * index as f64;
        let nodes = 8;
        let step = width / nodes as f64;
        let mut predicted = 0.0;
        for node in 0..=nodes {
            let x = left + step * node as f64;
            let w = if node == 0 || node == nodes {
                1.0
            } else if node % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let (_, nll) = score(&plan, &median_subject(9.0, x));
            predicted += w * math::exp(-nll);
        }
        predicted *= step / 3.0;
        let empirical = *count as f64 / draws as f64;
        // Binomial standard error of the bin proportion; 4 se is a generous but non-vacuous band.
        let se = (predicted * (1.0 - predicted) / draws as f64)
            .sqrt()
            .max(1e-9);
        let z = (empirical - predicted).abs() / se;
        worst = worst.max(z);
        assert!(
            z < 4.0,
            "bin starting at {left}: empirical {empirical} vs integrated {predicted} ({z:.1} se)"
        );
    }
    assert!(
        worst > 0.0,
        "the histogram must actually have been compared"
    );
}

/// The negative control: this is *not* the Wan/Luo practice of converting the median and IQR to a
/// mean and SD and scoring `N(pred, sigma^2/n)`. If it agreed with that, the kind would have no
/// reason to exist.
#[test]
fn it_differs_from_the_wan_luo_mean_and_sd_conversion() {
    let plan = quartiles_plan();
    let pred = prediction();
    let n = 25.0_f64;
    let (q1, median, q3) = (pred - 0.7 * SIGMA, pred + 0.1 * SIGMA, pred + 0.8 * SIGMA);
    let (_, nll) = score(&plan, &quartile_subject(n, q1, median, q3));

    // Wan et al. (2014): mean ~ (q1 + median + q3)/3, sd ~ (q3 - q1)/eta(n) with
    // eta(n) = 2*Phi^-1((0.75n - 0.125)/(n + 0.25)). Scored as a reported mean of n observations.
    let mean = (q1 + median + q3) / 3.0;
    let quantile = (0.75 * n - 0.125) / (n + 0.25);
    // Invert Phi by bisection on the integrated CDF — no production code involved.
    let (mut lo, mut hi) = (0.0_f64, 6.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if big_phi(mid) < quantile {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let eta = 2.0 * 0.5 * (lo + hi);
    let sd = (q3 - q1) / eta;
    let variance = sd * sd / n;
    let wan_luo =
        0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + (mean - pred).powi(2) / variance);
    assert!(
        (nll - wan_luo).abs() > 1.0,
        "the order-statistic density must differ from the Wan/Luo conversion: {nll} vs {wan_luo}"
    );
}

/// Exact derivatives come through the `custom` AD tape, and the kind declares `MonteCarloScore`
/// because the score's Dirichlet expectation is not analytic.
#[test]
fn the_composite_carries_the_derivative_contract_and_declares_monte_carlo_information() {
    let plan = quartiles_plan();
    let pred = prediction();
    let subject = quartile_subject(
        25.0,
        pred - 0.7 * SIGMA,
        pred + 0.1 * SIGMA,
        pred + 0.8 * SIGMA,
    );
    assert_eq!(
        plan.endpoint_residual(0).expected_information_support(),
        ExpectedInformationSupport::MonteCarloScore
    );
    let at = |eta: f64| conditional_nll(&plan, &subject, &[eta], solver()).unwrap();
    let (_, gradient, hessian) =
        mantra_engine::conditional_nll_gradient_hessian(&plan, &subject, &[0.1], solver()).unwrap();
    let h = 1e-5;
    let fd = (at(0.1 + h) - at(0.1 - h)) / (2.0 * h);
    assert!(
        (gradient[0] - fd).abs() < 1e-5 * fd.abs().max(1.0),
        "gradient {} vs finite difference {fd}",
        gradient[0]
    );
    let fd2 = (at(0.1 + h) - 2.0 * at(0.1) + at(0.1 - h)) / (h * h);
    assert!(
        (hessian[0][0] - fd2).abs() < 1e-3 * fd2.abs().max(1.0),
        "hessian {} vs finite difference {fd2}",
        hessian[0][0]
    );
}

/// Quantiles reported out of order make a spacing non-positive. The record is wrong, and an
/// explicit error beats scoring it.
#[test]
fn quantiles_reported_out_of_order_are_an_error() {
    let plan = quartiles_plan();
    let pred = prediction();
    // q3 below q1.
    let subject = quartile_subject(
        25.0,
        pred + 0.8 * SIGMA,
        pred + 0.1 * SIGMA,
        pred - 0.7 * SIGMA,
    );
    let predictions = simulate_subject(&plan, &subject, &[0.0], solver()).unwrap();
    assert!(
        observation_nll_for_plan(predictions.as_slice(), &plan).is_err(),
        "an out-of-order quantile triple must not be scored"
    );
}

/// The declaration's own invariants, each rejected by name.
#[test]
fn invalid_quantile_declarations_are_rejected_by_name() {
    let cases: Vec<(Value, &str)> = vec![
        (json!([]), "declares no quantiles"),
        (json!([{"probability": 0.0}]), "must lie in"),
        (
            json!([{"probability": 0.5, "statistic": "q1"}]),
            "exactly one",
        ),
        (
            json!([{"probability": 0.5}, {"probability": 0.25, "statistic": "q1"}]),
            "strictly increasing",
        ),
        (
            json!([
                {"probability": 0.25, "statistic": "q1"},
                {"probability": 0.5},
                {"probability": 0.75, "statistic": "q1"}
            ]),
            "for two quantiles",
        ),
    ];
    for (quantiles, expected) in cases {
        let document = model_document(json!({
            "kind": "mbma_order_statistic_summary",
            "error": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"},
            "sample_size": "n",
            "quantiles": quantiles
        }));
        let error = match load_model_package(serde_json::to_vec(&document).unwrap().as_slice()) {
            Err(error) => error.to_string(),
            Ok(loaded) => loaded
                .package
                .scientific_model
                .compile()
                .expect_err("an invalid quantile declaration")
                .to_string(),
        };
        assert!(
            error.contains(expected),
            "expected {expected:?}, got {error}"
        );
    }
}

/// Unlike the truncated composite, a prediction-dependent sigma is fine here: it enters only
/// through `F` and `f`, both differentiated exactly, and there is no closed-form weight whose
/// derivation could omit a term.
#[test]
fn a_heteroscedastic_error_model_is_accepted() {
    let document = model_document(json!({
        "kind": "mbma_order_statistic_summary",
        "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_ADD"},
        "sample_size": "n",
        "quantiles": [{"probability": 0.5}]
    }));
    let plan = load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .expect("a prediction-dependent sigma is supported here");
    let pred = prediction();
    let (_, nll) = score(&plan, &median_subject(9.0, pred));
    assert!(nll.is_finite(), "{nll}");
}
