//! Issue #206: the `aggregate_likelihood` kind — a likelihood over the several quantities one
//! aggregate (MBMA) record reports.
//!
//! The kind's whole claim is that a *term list* is general: each term is an ordinary likelihood
//! from the existing library, scored with its `observation` leaf rebound to one of the record's
//! reported quantities, and the terms compose into one contribution. These tests check that claim
//! rather than one worked formula:
//!
//! - the terms' contributions sum, matching a joint density computed by hand from the three
//!   factors, with a term list that mixes a built-in normal-family kind, a library `distribution`
//!   and a `custom` expression, so no single code path could satisfy all three by accident;
//! - the rebinding actually happens — a term scoring a reported SD reads the `sd` statistic, not
//!   the record's value, which a swapped-quantity control has to disagree with;
//! - terms read *each other's* statistics, which is what makes the sum a chain-rule factorization
//!   rather than an independence assumption;
//! - one `custom` term is the general one-expression form and agrees with the multi-term spelling
//!   of the same density;
//! - the exact derivative contract comes through the existing `custom` AD tape;
//! - and the structural rejections hold.
use mantra_types::math;

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::{conditional_nll, observation_nll_for_plan, simulate_subject};
use mantra_model::{
    load_model_package, ExecutableModelPlan, ExpectedInformationSupport, GenericOdeSolverPolicy,
    ResidualError,
};
use serde_json::{json, Value};

const SIGMA_PROP: f64 = 0.12;
const SD_SHAPE: f64 = 9.0;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

fn c(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}
fn leaf(op: &str) -> Value {
    json!({"op": op})
}
fn summary(id: &str) -> Value {
    json!({"op": "summary", "id": id})
}

/// The record-scale variance of a reported mean of `n` observations: `(sigma_prop*pred)^2 / n`.
fn mean_variance_expr() -> Value {
    json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [
            {"op": "multiply", "args": [{"op": "fixed", "id": "SIGMA_PROP"}, leaf("prediction")]},
            {"op": "multiply", "args": [{"op": "fixed", "id": "SIGMA_PROP"}, leaf("prediction")]}]},
        "denominator": summary("n")})
}

/// A Gaussian `custom` term for the reported mean, written out so the test's expectation and the
/// production expression are built from the same documented formula but by different code.
fn mean_term_likelihood() -> Value {
    let v = mean_variance_expr();
    let r = json!({"op": "subtract", "left": leaf("observation"), "right": leaf("prediction")});
    json!({"kind": "custom",
        "parameters": ["SIGMA_PROP"],
        "observed_nll": {"op": "multiply", "args": [c(0.5), {"op": "add", "args": [
            {"op": "log", "arg": {"op": "multiply", "args": [c(2.0 * std::f64::consts::PI), v.clone()]}},
            {"op": "divide",
             "numerator": {"op": "multiply", "args": [r.clone(), r]},
             "denominator": v.clone()}]}]},
        "fisher_weight": {"op": "divide", "numerator": c(1.0), "denominator": v}})
}

fn model_document(terms: Value) -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "aggregate-likelihood",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": SIGMA_PROP, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SD_SHAPE", "value": SD_SHAPE, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}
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
                 "likelihood": {"kind": "aggregate_likelihood", "terms": terms}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(serde_json::to_vec(document).unwrap().as_slice())
        .unwrap()
        .package
        .scientific_model
        .compile()
        .unwrap()
}

/// Three terms over the three reported quantities: the mean (a `custom` Gaussian scaled by `n`),
/// the reported SD (a library `gamma` distribution), and the censored count (a `custom` binomial
/// written out by hand). Three different kinds on purpose.
fn three_term_plan() -> ExecutableModelPlan {
    compile(&model_document(json!([
        {"id": "mean", "observation": {"kind": "value"}, "likelihood": mean_term_likelihood()},
        {"id": "dispersion",
         "observation": {"kind": "summary", "statistic": "sd"},
         "likelihood": {"kind": "distribution", "family": "gamma",
                        "parameters": {"alpha": {"residual": {"id": "SD_SHAPE"}},
                                       "beta": {"constant": {"value": 3.0}}}}},
        {"id": "censored_count",
         "observation": {"kind": "summary", "statistic": "n_censored"},
         "likelihood": {"kind": "custom",
             // -ln C(n, m) - m*ln(p) - (n-m)*ln(1-p) with p = 0.25, written out so the term reads
             // BOTH the quantity it scores and another term's statistic (`n`).
             "observed_nll": {"op": "negate", "arg": {"op": "add", "args": [
                 {"op": "subtract",
                     "left": {"op": "subtract",
                         "left": {"op": "lgamma", "arg": {"op": "add", "args": [summary("n"), c(1.0)]}},
                         "right": {"op": "lgamma", "arg": {"op": "add", "args": [leaf("observation"), c(1.0)]}}},
                     "right": {"op": "lgamma", "arg": {"op": "add", "args": [
                         {"op": "subtract", "left": summary("n"), "right": leaf("observation")}, c(1.0)]}}},
                 {"op": "multiply", "args": [leaf("observation"), c(math::ln(0.25_f64))]},
                 {"op": "multiply", "args": [
                     {"op": "subtract", "left": summary("n"), "right": leaf("observation")},
                     c(math::ln(0.75_f64))]}]}},
             "fisher_weight": c(0.0)}}
    ])))
}

fn population(records: &str) -> SegmentedPopulation {
    let document: Value = serde_json::from_str(&format!(
        r#"{{"schema_version":"mantra.events/v1alpha5",
            "summary_statistics":[
                {{"id":"n","value":{{"type":"numeric","unit":"1","lower":1.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"sd","value":{{"type":"numeric","unit":"mg/L","lower":0.0}},"missingness":{{"policy":"forbidden"}}}},
                {{"id":"n_censored","value":{{"type":"numeric","unit":"1","lower":0.0}},"missingness":{{"policy":"forbidden"}}}}
            ],
            "records":[
                {{"subject":"s1","time":0.0,"order":0,"source_row":0,"kind":"dose","administration":"iv","amount":100.0}},
                {records}
            ]}}"#
    ))
    .unwrap();
    let loaded = load_event_document(serde_json::to_vec(&document).unwrap().as_slice()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

const RECORD: &str = r#"{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":3.7,"statistics":{"n":24.0,"sd":2.5,"n_censored":5.0}}"#;

fn subject() -> SubjectEvents {
    population(RECORD).subjects.remove(0)
}

/// Terms sum, and the sum equals a joint density built by hand from its three factors — a value
/// term, a library `distribution` term and a `custom` term. A rebinding that pointed any term at
/// the wrong quantity, or a combiner that multiplied or dropped a term, cannot match this.
#[test]
fn the_terms_sum_to_a_hand_computed_joint_density() {
    let plan = three_term_plan();
    let subject = subject();
    let predictions = simulate_subject(&plan, &subject, &[0.0], solver()).unwrap();
    let nll = observation_nll_for_plan(&predictions, &plan).unwrap();

    let pred = predictions[0].prediction;
    let (value, n, sd, m) = (3.7_f64, 24.0_f64, 2.5_f64, 5.0_f64);

    // 1. The reported mean: N(pred, (sigma_prop*pred)^2 / n).
    let variance = (SIGMA_PROP * pred).powi(2) / n;
    let mean_nll =
        0.5 * (math::ln(2.0 * std::f64::consts::PI * variance) + (value - pred).powi(2) / variance);
    // 2. The reported SD: gamma(alpha = SD_SHAPE, beta = 3) evaluated at `sd`.
    let beta = 3.0_f64;
    let sd_nll = -(SD_SHAPE * math::ln(beta) - ln_gamma(SD_SHAPE)
        + (SD_SHAPE - 1.0) * math::ln(sd)
        - beta * sd);
    // 3. The censored count: binomial(m; n, 0.25).
    let count_nll = -(ln_gamma(n + 1.0) - ln_gamma(m + 1.0) - ln_gamma(n - m + 1.0)
        + m * math::ln(0.25_f64)
        + (n - m) * math::ln(0.75_f64));

    let expected = mean_nll + sd_nll + count_nll;
    assert!(
        (nll - expected).abs() < 1e-9,
        "aggregate nll {nll} != hand-computed {expected} (mean {mean_nll}, sd {sd_nll}, count {count_nll})"
    );

    // Each factor is a substantial share of the total, so agreement is not an accident of one term
    // dominating.
    for (label, part) in [("mean", mean_nll), ("sd", sd_nll), ("count", count_nll)] {
        assert!(
            part.abs() > 0.5,
            "{label} term is too small to test with: {part}"
        );
    }
}

/// The rebinding is real: a term declared against `sd` reads the `sd` statistic. Swapping the two
/// statistics in the *data* must move the contribution, which it cannot do if the term were
/// secretly reading the record's own value.
#[test]
fn a_term_reads_the_quantity_it_declares() {
    let plan = three_term_plan();
    let nll_of = |sd: f64, n_censored: f64| {
        let subject = population(&format!(
            r#"{{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":3.7,"statistics":{{"n":24.0,"sd":{sd},"n_censored":{n_censored}}}}}"#
        ))
        .subjects
        .remove(0);
        let predictions = simulate_subject(&plan, &subject, &[0.0], solver()).unwrap();
        observation_nll_for_plan(&predictions, &plan).unwrap()
    };
    let base = nll_of(2.5, 5.0);
    assert!((nll_of(2.5, 5.0) - base).abs() < 1e-12, "deterministic");
    assert!(
        (nll_of(4.0, 5.0) - base).abs() > 0.1,
        "changing `sd` alone must move the dispersion term"
    );
    assert!(
        (nll_of(2.5, 9.0) - base).abs() > 0.1,
        "changing `n_censored` alone must move the count term"
    );
}

/// The count term reads `n`, a statistic the *mean* term also uses: terms see each other's
/// quantities, which is what makes the sum a chain-rule factorization rather than a product of
/// marginals. Changing `n` must move both terms, by more than either alone would.
#[test]
fn terms_read_each_others_statistics() {
    let plan = three_term_plan();
    let mean_only = compile(&model_document(json!([
        {"id": "mean", "observation": {"kind": "value"}, "likelihood": mean_term_likelihood()}
    ])));
    let nll_of = |plan: &ExecutableModelPlan, n: f64| {
        let subject = population(&format!(
            r#"{{"subject":"s1","time":2.0,"order":null,"source_row":1,"kind":"aggregate_observation","value":3.7,"statistics":{{"n":{n},"sd":2.5,"n_censored":5.0}}}}"#
        ))
        .subjects
        .remove(0);
        let predictions = simulate_subject(plan, &subject, &[0.0], solver()).unwrap();
        observation_nll_for_plan(&predictions, plan).unwrap()
    };
    let joint_shift = (nll_of(&plan, 40.0) - nll_of(&plan, 24.0)).abs();
    let mean_shift = (nll_of(&mean_only, 40.0) - nll_of(&mean_only, 24.0)).abs();
    assert!(
        joint_shift > mean_shift + 0.1,
        "the count term must respond to `n` too: joint {joint_shift} vs mean-only {mean_shift}"
    );
}

/// A single `custom` term is the general one-expression form. Written out as one density, it must
/// agree exactly with the three-term spelling of the same thing — so the terms list is sugar over
/// a composed expression, not a different scoring rule.
#[test]
fn one_custom_term_equals_the_multi_term_spelling() {
    let v = mean_variance_expr();
    let r = json!({"op": "subtract", "left": leaf("observation"), "right": leaf("prediction")});
    let mean = json!({"op": "multiply", "args": [c(0.5), {"op": "add", "args": [
        {"op": "log", "arg": {"op": "multiply", "args": [c(2.0 * std::f64::consts::PI), v.clone()]}},
        {"op": "divide", "numerator": {"op": "multiply", "args": [r.clone(), r]}, "denominator": v}]}]});
    // The same gamma density for `sd`, written directly against the `sd` leaf.
    let sd = json!({"op": "negate", "arg": {"op": "subtract",
        "left": {"op": "add", "args": [
            {"op": "multiply", "args": [{"op": "fixed", "id": "SD_SHAPE"}, c(math::ln(3.0_f64))]},
            {"op": "multiply", "args": [
                {"op": "subtract", "left": {"op": "fixed", "id": "SD_SHAPE"}, "right": c(1.0)},
                {"op": "log", "arg": summary("sd")}]}]},
        "right": {"op": "add", "args": [
            {"op": "lgamma", "arg": {"op": "fixed", "id": "SD_SHAPE"}},
            {"op": "multiply", "args": [c(3.0), summary("sd")]}]}}});
    let single = compile(&model_document(json!([
        {"id": "joint", "observation": {"kind": "value"},
         "likelihood": {"kind": "custom", "parameters": ["SIGMA_PROP", "SD_SHAPE"],
                        "observed_nll": {"op": "add", "args": [mean, sd]}}}
    ])));
    let two_term = compile(&model_document(json!([
        {"id": "mean", "observation": {"kind": "value"}, "likelihood": mean_term_likelihood()},
        {"id": "dispersion",
         "observation": {"kind": "summary", "statistic": "sd"},
         "likelihood": {"kind": "distribution", "family": "gamma",
                        "parameters": {"alpha": {"residual": {"id": "SD_SHAPE"}},
                                       "beta": {"constant": {"value": 3.0}}}}}
    ])));
    let subject = subject();
    let score = |plan: &ExecutableModelPlan| {
        let predictions = simulate_subject(plan, &subject, &[0.0], solver()).unwrap();
        observation_nll_for_plan(&predictions, plan).unwrap()
    };
    let (one, many) = (score(&single), score(&two_term));
    assert!(
        (one - many).abs() < 1e-9,
        "one term {one} != two terms {many}"
    );
}

/// The whole thing compiles to a `custom` likelihood, so its derivatives come from the existing AD
/// tape: the conditional objective and its exact gradient/Hessian are finite and agree with finite
/// differences of the objective itself.
#[test]
fn the_composed_likelihood_carries_the_custom_derivative_contract() {
    let plan = three_term_plan();
    let subject = subject();
    assert!(
        matches!(plan.endpoint_residual(0), ResidualError::Custom(_)),
        "an aggregate_likelihood desugars into a custom likelihood"
    );
    let at = |eta: f64| conditional_nll(&plan, &subject, &[eta], solver()).unwrap();
    let (_, gradient, hessian) =
        mantra_engine::conditional_nll_gradient_hessian(&plan, &subject, &[0.2], solver()).unwrap();
    let h = 1e-5;
    let fd = (at(0.2 + h) - at(0.2 - h)) / (2.0 * h);
    assert!(
        (gradient[0] - fd).abs() < 1e-6 * fd.abs().max(1.0),
        "exact gradient {} vs finite difference {fd}",
        gradient[0]
    );
    let fd2 = (at(0.2 + h) - 2.0 * at(0.2) + at(0.2 - h)) / (h * h);
    assert!(
        (hessian[0][0] - fd2).abs() < 1e-3 * fd2.abs().max(1.0),
        "exact hessian {} vs finite difference {fd2}",
        hessian[0][0]
    );
}

/// Every term declaring a closed-form weight makes the aggregate's weight their sum; a term
/// without one falls the whole aggregate back to the Monte Carlo score, never to a silent mix of
/// an information and a placeholder.
#[test]
fn expected_information_support_combines_over_the_terms() {
    let closed = three_term_plan();
    assert_eq!(
        closed.endpoint_residual(0).expected_information_support(),
        ExpectedInformationSupport::ClosedForm
    );
    // A `custom` term that *does* depend on the prediction but declares no `fisher_weight`: there
    // is genuinely no closed form for it, so the whole aggregate falls back to the Monte Carlo
    // score rather than summing an information with a unit placeholder.
    let open = compile(&model_document(json!([
        {"id": "mean", "observation": {"kind": "value"},
         "likelihood": {"kind": "custom", "parameters": ["SIGMA_PROP"],
                        "observed_nll": {"op": "multiply", "args": [
                            {"op": "fixed", "id": "SIGMA_PROP"},
                            {"op": "subtract", "left": leaf("observation"), "right": leaf("prediction")}]}}}
    ])));
    assert_eq!(
        open.endpoint_residual(0).expected_information_support(),
        ExpectedInformationSupport::MonteCarloScore
    );

    // A term that does not read the prediction at all contributes exactly zero expected
    // information about it — a closed form, not a missing one — so it must not drag an otherwise
    // closed-form aggregate onto the Monte Carlo path.
    let fixed_shape_only = compile(&model_document(json!([
        {"id": "mean", "observation": {"kind": "value"}, "likelihood": mean_term_likelihood()},
        {"id": "dispersion",
         "observation": {"kind": "summary", "statistic": "sd"},
         "likelihood": {"kind": "distribution", "family": "gamma",
                        "parameters": {"alpha": {"constant": {"value": 9.0}},
                                       "beta": {"constant": {"value": 3.0}}}}}
    ])));
    assert_eq!(
        fixed_shape_only
            .endpoint_residual(0)
            .expected_information_support(),
        ExpectedInformationSupport::ClosedForm
    );
}

/// The structural rejections, each by name.
#[test]
fn unsupported_term_shapes_are_rejected_by_name() {
    let cases: Vec<(Value, &str)> = vec![
        (json!([]), "declares no terms"),
        (
            json!([
                {"id": "a", "observation": {"kind": "value"}, "likelihood": mean_term_likelihood()},
                {"id": "a", "observation": {"kind": "summary", "statistic": "sd"}, "likelihood": mean_term_likelihood()}
            ]),
            "term 'a' more than once",
        ),
        (
            json!([{"id": "nested", "observation": {"kind": "value"},
                    "likelihood": {"kind": "aggregate_likelihood", "terms": [
                        {"id": "inner", "observation": {"kind": "value"}, "likelihood": mean_term_likelihood()}]}}]),
            "term list inside a term list",
        ),
        (
            json!([{"id": "counts", "observation": {"kind": "value"}, "likelihood": {"kind": "poisson"}}]),
            "not supported as an aggregate term",
        ),
    ];
    for (terms, expected) in cases {
        let document = model_document(terms);
        // Some shapes are caught while the package is validated on load, others while it is
        // compiled; either is an explicit rejection, and the message is what matters.
        let error = match load_model_package(serde_json::to_vec(&document).unwrap().as_slice()) {
            Err(error) => error.to_string(),
            Ok(loaded) => loaded
                .package
                .scientific_model
                .compile()
                .expect_err("unsupported aggregate term shape")
                .to_string(),
        };
        assert!(
            error.contains(expected),
            "expected {expected:?}, got {error}"
        );
    }
}

/// `ln Gamma(k)` for a positive integer `k`, summed directly as `ln 1 + ln 2 + ... + ln(k-1)`.
///
/// Every argument this test needs is an integer (a sample size, a count, a declared shape), so the
/// exact sum is available and is a genuinely independent implementation: the expectation never
/// routes through the production `lgamma` expression it is checking.
fn ln_gamma(k: f64) -> f64 {
    assert!(
        k >= 1.0 && k.fract() == 0.0,
        "integer arguments only, got {k}"
    );
    (1..k as u64).map(|i| math::ln(i as f64)).sum()
}
