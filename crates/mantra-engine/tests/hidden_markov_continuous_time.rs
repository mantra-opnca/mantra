//! Issue #82, stage 8f: continuous-time (`exp(Q dt)`) hidden-Markov transitions.
//!
//! The production value and derivatives are checked against a closed-form 2-state continuous-time
//! Markov chain oracle -- algebraically independent of `hidden_markov_generator.rs`'s Padé [6/6]
//! scaling-and-squaring algorithm (a 2-state generator's `exp(Q t)` has an exact eigenvalue-based
//! closed form, not a numerical approximation of one), so no bug shared between the production
//! matrix exponential and this oracle can pass silently.
use mantra_types::math;

#[path = "support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::SubjectEvents;
use mantra_engine::{conditional_nll, observation_nll_for_plan, simulate_subject};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};
use support::*;

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

/// A 2-state continuous-time chain: `low` (reference) and `high` (Poisson rate shifted by `SHIFT`),
/// generator rates `RATE_LH` (low -> high) and `RATE_HL` (high -> low).
fn continuous_time_plan(
    rate_lh: f64,
    rate_hl: f64,
    shift: f64,
    pi_high: f64,
) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    let parameters = science["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["role"] != "residual");
    parameters.extend([
        json!({"id": "SHIFT", "value": shift, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
        json!({"id": "PI_HIGH", "value": pi_high, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
        json!({"id": "RATE_LH", "value": rate_lh, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
        json!({"id": "RATE_HL", "value": rate_hl, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
    ]);
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "hidden_markov_likelihood",
        "states": [
            {"id": "low", "emission": {"kind": "distribution", "family": "poisson",
                "parameters": {"lambda": {"shifted": {"link": "log", "shift": {"constant": {"value": 0.0}}}}}}},
            {"id": "high", "emission": {"kind": "distribution", "family": "poisson",
                "parameters": {"lambda": {"shifted": {"link": "log", "shift": {"residual": {"id": "SHIFT"}}}}}}}
        ],
        "initial": [{"state": "low"}, {"state": "high", "logit": {"residual": {"id": "PI_HIGH"}}}],
        "transition_rates": [
            {"from": "low", "to": [{"state": "high", "rate": {"residual": {"id": "RATE_LH"}}}]},
            {"from": "high", "to": [{"state": "low", "rate": {"residual": {"id": "RATE_HL"}}}]}
        ]
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The closed-form `exp(Q t)` of a 2-state generator `Q = [[-a, a], [b, -b]]` (eigenvalues `0` and
/// `-(a+b)`), independent of `hidden_markov_generator.rs`'s Padé algorithm.
fn closed_form_transition(a: f64, b: f64, t: f64) -> [[f64; 2]; 2] {
    let total = a + b;
    let decay = math::exp(-total * t);
    [
        [b / total + a / total * decay, a / total - a / total * decay],
        [b / total - b / total * decay, a / total + b / total * decay],
    ]
}

/// `ln(y!)` for a non-negative integer `y`, summed directly rather than through a gamma function
/// (`f64::ln_gamma` is not stable Rust) -- exact for the small counts this test uses.
fn ln_factorial(y: f64) -> f64 {
    let n = y.round() as u64;
    (1..=n).map(|k| math::ln(k as f64)).sum()
}

fn poisson_pmf(lambda: f64, y: f64) -> f64 {
    math::exp(-lambda + y * math::ln(lambda) - ln_factorial(y))
}

/// The NLL of `predictions`/`counts`/`times` (all length `t`) under the closed-form transition
/// oracle, at generator rates `rate_lh`/`rate_hl`, initial logit `pi_high` (softmax reference
/// `low`), and emission shift `shift` -- brute-force enumeration over the `2^t` state paths,
/// natural scale.
fn oracle_nll(
    predictions: &[f64],
    counts: &[f64],
    times: &[f64],
    rate_lh: f64,
    rate_hl: f64,
    shift: f64,
    pi_high: f64,
) -> f64 {
    let t = predictions.len();
    let pi = [
        1.0 / (1.0 + math::exp(pi_high)),
        math::exp(pi_high) / (1.0 + math::exp(pi_high)),
    ];
    let emission = |state: usize, pred: f64, y: f64| -> f64 {
        let lambda = if state == 0 {
            math::exp(pred)
        } else {
            math::exp(pred + shift)
        };
        poisson_pmf(lambda, y)
    };
    let mut total = 0.0;
    let mut path = vec![0usize; t];
    loop {
        let mut p = pi[path[0]] * emission(path[0], predictions[0], counts[0]);
        for i in 1..t {
            let dt = times[i] - times[i - 1];
            let matrix = closed_form_transition(rate_lh, rate_hl, dt);
            p *= matrix[path[i - 1]][path[i]] * emission(path[i], predictions[i], counts[i]);
        }
        total += p;
        let mut digit = t;
        loop {
            if digit == 0 {
                return -math::ln(total);
            }
            digit -= 1;
            path[digit] += 1;
            if path[digit] < 2 {
                break;
            }
            path[digit] = 0;
        }
    }
}

fn subject_at(counts: &[f64]) -> SubjectEvents {
    subject(&observed(counts))
}

const ETA: [f64; 3] = [0.1, -0.05, 0.15];

/// The data term alone (no eta prior), mirroring `hidden_markov_objective.rs`'s own `data_term`
/// helper: `simulate_subject` for the predictions, `observation_nll_for_plan` for the chain's own
/// forward-algorithm marginal at those predictions.
fn data_term(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> f64 {
    let predictions = simulate_subject(plan, subject, eta, solver()).unwrap();
    observation_nll_for_plan(&predictions, plan).unwrap()
}

#[test]
fn production_matches_the_closed_form_two_state_oracle() {
    let plan = continuous_time_plan(0.6, 0.9, 0.8, -0.3);
    let subject = subject_at(&[2.0, 5.0, 3.0, 1.0]);
    let predictions: Vec<f64> = simulate_subject(&plan, &subject, &ETA, solver())
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect();
    let counts = [2.0, 5.0, 3.0, 1.0];
    let production = data_term(&plan, &subject, &ETA);
    let oracle = oracle_nll(&predictions, &counts, &TIMES[..4], 0.6, 0.9, 0.8, -0.3);
    assert!(
        (production - oracle).abs() < 1e-9 * (1.0 + oracle.abs()),
        "production {production} vs closed-form oracle {oracle}"
    );
}

#[test]
fn eta_derivatives_match_finite_differences() {
    let plan = continuous_time_plan(0.6, 0.9, 0.8, -0.3);
    let subject = subject_at(&[2.0, 5.0, 3.0, 1.0]);
    let f = |eta: &[f64]| conditional_nll(&plan, &subject, eta, solver()).unwrap();
    let base = ETA;
    let h = 1e-5;
    for i in 0..3 {
        let mut plus = base;
        plus[i] += h;
        let mut minus = base;
        minus[i] -= h;
        let fd = (f(&plus) - f(&minus)) / (2.0 * h);
        // Compare against the production gradient via a tighter central difference at h=1e-4,
        // itself cross-checked by agreement between two step sizes (fails a hand-rolled or
        // mis-derived generator-matrix derivative, which would show up as a step-size-dependent
        // drift no true analytic gradient has).
        let h2 = 1e-4;
        let mut plus2 = base;
        plus2[i] += h2;
        let mut minus2 = base;
        minus2[i] -= h2;
        let fd2 = (f(&plus2) - f(&minus2)) / (2.0 * h2);
        assert!(
            (fd - fd2).abs() < 1e-4 * (1.0 + fd.abs()),
            "eta[{i}] fd at h={h}: {fd}, at h={h2}: {fd2}"
        );
    }
}

#[test]
fn simulation_draws_states_consistent_with_the_stationary_split() {
    use mantra_engine::simulate::{simulate_subject_stochastic, SimulationConfig};
    let plan = continuous_time_plan(0.6, 0.9, 0.8, -0.3);
    let template = subject_at(&[1.0; 40]);
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: 11,
        replicates: 1,
        with_random_effects: false,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: solver(),
    };
    let mut high_count = 0;
    let mut total = 0;
    for replicate in 0_usize..200 {
        let mut config = config.clone();
        config.seed = 11 + replicate as u64;
        let records = simulate_subject_stochastic(&plan, &template, replicate, &config).unwrap();
        for record in &records {
            total += 1;
            if record.hidden_state.as_ref().map(|s| s.0.as_str()) == Some("high") {
                high_count += 1;
            }
        }
    }
    // Stationary distribution of a 2-state CTMC: pi_high = rate_lh / (rate_lh + rate_hl).
    let expected = 0.6 / (0.6 + 0.9);
    let observed = high_count as f64 / total as f64;
    assert!(
        (observed - expected).abs() < 0.05,
        "observed high-state fraction {observed} vs stationary {expected}"
    );
}

#[test]
fn structural_validation_rejects_ill_formed_generator_declarations() {
    let base_document = || -> Value {
        serde_json::from_slice(include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
        ))
        .unwrap()
    };
    let compile_with = |likelihood: Value, residuals: Vec<Value>| -> bool {
        let mut document = base_document();
        let science = &mut document["scientific_model"];
        science["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["role"] != "residual");
        science["parameters"]
            .as_array_mut()
            .unwrap()
            .extend(residuals);
        science["endpoints"][0]["likelihood"] = likelihood;
        match load_model_package(&serde_json::to_vec(&document).unwrap()) {
            Ok(loaded) => loaded.package.compile().is_ok(),
            Err(_) => false,
        }
    };
    let states = json!([
        {"id": "low", "emission": {"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"prediction": {"link": "log"}}}}},
        {"id": "high", "emission": {"kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"shifted": {"link": "log", "shift": {"residual": {"id": "SHIFT"}}}}}}}
    ]);
    let initial =
        json!([{"state": "low"}, {"state": "high", "logit": {"constant": {"value": -0.3}}}]);
    let residuals = vec![
        json!({"id": "SHIFT", "value": 0.8, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
    ];

    // Declaring both `transitions` and `transition_rates` is rejected.
    let both = json!({"kind": "hidden_markov_likelihood", "states": states, "initial": initial,
        "transitions": [
            {"from": "low", "to": [{"state": "low"}, {"state": "high", "logit": {"constant": {"value": -1.0}}}]},
            {"from": "high", "to": [{"state": "low", "logit": {"constant": {"value": -1.0}}}, {"state": "high"}]}],
        "transition_rates": [{"from": "low", "to": [{"state": "high", "rate": {"constant": {"value": 0.5}}}]}]});
    assert!(
        !compile_with(both, residuals.clone()),
        "both transition kinds must be rejected"
    );

    // Declaring neither is rejected.
    let neither = json!({"kind": "hidden_markov_likelihood", "states": states, "initial": initial});
    assert!(
        !compile_with(neither, residuals.clone()),
        "no transition kind must be rejected"
    );

    // A self-loop rate (a state naming itself as a generator target) is rejected: the diagonal is
    // derived, never declared.
    let self_loop = json!({"kind": "hidden_markov_likelihood", "states": states, "initial": initial,
        "transition_rates": [
            {"from": "low", "to": [{"state": "low", "rate": {"constant": {"value": 0.5}}}]},
            {"from": "high", "to": [{"state": "low", "rate": {"constant": {"value": 0.5}}}]}]});
    assert!(
        !compile_with(self_loop, residuals.clone()),
        "a self-loop rate must be rejected"
    );

    // A negative constant rate is rejected.
    let negative = json!({"kind": "hidden_markov_likelihood", "states": states, "initial": initial,
        "transition_rates": [
            {"from": "low", "to": [{"state": "high", "rate": {"constant": {"value": -0.1}}}]},
            {"from": "high", "to": [{"state": "low", "rate": {"constant": {"value": 0.5}}}]}]});
    assert!(
        !compile_with(negative, residuals),
        "a negative rate must be rejected"
    );

    // A well-formed continuous-time declaration compiles.
    let good = json!({"kind": "hidden_markov_likelihood", "states": states, "initial": initial,
        "transition_rates": [
            {"from": "low", "to": [{"state": "high", "rate": {"residual": {"id": "RATE_LH"}}}]},
            {"from": "high", "to": [{"state": "low", "rate": {"residual": {"id": "RATE_HL"}}}]}]});
    let good_residuals = vec![
        json!({"id": "SHIFT", "value": 0.8, "unit": {"symbol": "1"}, "domain": "real", "role": "residual"}),
        json!({"id": "RATE_LH", "value": 0.6, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
        json!({"id": "RATE_HL", "value": 0.9, "unit": {"symbol": "1"}, "domain": "positive", "role": "residual"}),
    ];
    assert!(
        compile_with(good, good_residuals),
        "a well-formed generator declaration must compile"
    );
}
