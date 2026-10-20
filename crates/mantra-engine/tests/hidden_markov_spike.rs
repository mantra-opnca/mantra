//! Issue #82, stage 7a (research spike): a subject-level hidden-Markov forward algorithm over the
//! existing dual-number types.
//!
//! Nothing here is a production API. The forward recursion is generic over `DualNumber`, so the same
//! code yields the value, the eta gradient/Hessian (`SecondOrderDual`) and third/fourth-order tensors
//! (`HigherOrderDual`). It is checked against an independent oracle that enumerates every state path
//! in natural scale (algorithmically unrelated to the recursion) and against finite differences of
//! that oracle. Findings are written up in `validation/hidden_markov_spike/README.md`.

#![allow(clippy::needless_range_loop)]

use mantra_types::math;
use std::collections::BTreeMap;

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::{simulate_subject_with_second_order_sensitivities, Prediction};
use mantra_model::{
    load_model_package, DistributionFamily as F, DualNumber, ExecutableModelPlan,
    GenericOdeSolverPolicy, HigherOrderDual, ResidualError, SecondOrderDual,
};
use mantra_reference::distributions::reference_log_density;
use mantra_types::Result;
use serde_json::json;

// ---------------------------------------------------------------------------------------------
// The forward algorithm (the object under study)
// ---------------------------------------------------------------------------------------------

/// `ln sum_i exp(t_i)`, shifted by the largest value so nothing overflows.
fn logsumexp<D: DualNumber>(terms: &[D]) -> Result<D> {
    let max = terms
        .iter()
        .map(DualNumber::value)
        .fold(f64::NEG_INFINITY, f64::max);
    let dimension = terms[0].dimension();
    let shift = D::constant(max, dimension);
    let mut sum = D::constant(0.0, dimension);
    for term in terms {
        sum = sum.add_owned(&term.subtract(&shift).exp());
    }
    Ok(sum.log()?.add(&shift))
}

/// `-ln p(y_1..y_T)` of a hidden Markov chain: `emission_nll[t][k]` is the negative log emission of
/// record `t` in state `k`, `log_initial[k]` the log initial probability and `log_transition[j][k]`
/// the log probability of moving from state `j` to `k` between consecutive records.
fn forward_nll<D: DualNumber>(
    emission_nll: &[Vec<D>],
    log_initial: &[D],
    log_transition: &[Vec<D>],
) -> Result<D> {
    let states = log_initial.len();
    let mut alpha: Vec<D> = (0..states)
        .map(|k| log_initial[k].subtract(&emission_nll[0][k]))
        .collect();
    for emission in &emission_nll[1..] {
        let mut next = Vec::with_capacity(states);
        for k in 0..states {
            let arrivals: Vec<D> = (0..states)
                .map(|j| alpha[j].add(&log_transition[j][k]))
                .collect();
            next.push(logsumexp(&arrivals)?.subtract(&emission[k]));
        }
        alpha = next;
    }
    Ok(logsumexp(&alpha)?.scale(-1.0))
}

// ---------------------------------------------------------------------------------------------
// The independent oracle: every state path, natural scale
// ---------------------------------------------------------------------------------------------

struct Chain {
    initial: Vec<f64>,
    transition: Vec<Vec<f64>>,
    /// State `k` scales the Poisson rate by `exp(delta_k)`.
    delta: Vec<f64>,
}

impl Chain {
    fn states(&self) -> usize {
        self.initial.len()
    }

    fn log_initial(&self) -> Vec<f64> {
        self.initial.iter().map(|p| math::ln(*p)).collect()
    }

    fn log_transition(&self) -> Vec<Vec<f64>> {
        self.transition
            .iter()
            .map(|row| row.iter().map(|p| math::ln(*p)).collect())
            .collect()
    }
}

fn two_state() -> Chain {
    Chain {
        initial: vec![0.7, 0.3],
        transition: vec![vec![0.85, 0.15], vec![0.30, 0.70]],
        delta: vec![-0.4, 0.9],
    }
}

fn three_state() -> Chain {
    Chain {
        initial: vec![0.5, 0.3, 0.2],
        transition: vec![
            vec![0.80, 0.15, 0.05],
            vec![0.10, 0.75, 0.15],
            vec![0.25, 0.05, 0.70],
        ],
        delta: vec![-0.6, 0.1, 0.8],
    }
}

/// `-ln sum_paths pi_{s_1} prod A_{s_{t-1} s_t} prod Poisson(y_t; pred_t exp(delta_{s_t}))`.
fn oracle_nll(chain: &Chain, predictions: &[f64], counts: &[f64]) -> f64 {
    let k = chain.states();
    let t = predictions.len();
    let mut total = 0.0;
    let mut path = vec![0usize; t];
    loop {
        let mut p = chain.initial[path[0]];
        for i in 1..t {
            p *= chain.transition[path[i - 1]][path[i]];
        }
        for i in 0..t {
            let lambda = predictions[i] * math::exp(chain.delta[path[i]]);
            p *= math::exp(reference_log_density(F::Poisson, counts[i], &[lambda]).unwrap());
        }
        total += p;
        let mut digit = t;
        loop {
            if digit == 0 {
                return -math::ln(total);
            }
            digit -= 1;
            path[digit] += 1;
            if path[digit] < k {
                break;
            }
            path[digit] = 0;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Production seam: predictions and eta derivatives from the engine, emissions from the library
// ---------------------------------------------------------------------------------------------

fn poisson_plan() -> ExecutableModelPlan {
    let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_negative_binomial.model.json"
    ))
    .unwrap();
    let science = &mut document["scientific_model"];
    science["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["role"] != "residual");
    science["endpoints"][0]["likelihood"] = json!({
        "kind": "distribution", "family": "poisson",
        "parameters": {"lambda": {"prediction": {"link": "identity"}}}});
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> SubjectEvents {
    let bytes = include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
    );
    let document = load_event_document(bytes).unwrap().document;
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

struct Sensitivities {
    predictions: Vec<Prediction>,
    duals: Vec<SecondOrderDual>,
}

fn sensitivities(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> Sensitivities {
    let rows = simulate_subject_with_second_order_sensitivities(
        plan,
        subject,
        eta,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let duals = rows
        .iter()
        .map(|row| SecondOrderDual {
            value: row.prediction.prediction,
            gradient: row.eta_gradient.clone(),
            hessian: mantra_model::FlatSquare::from_rows(&row.eta_hessian),
        })
        .collect();
    Sensitivities {
        predictions: rows.into_iter().map(|row| row.prediction).collect(),
        duals,
    }
}

/// The subject's `-ln p` and eta derivatives through the forward algorithm, with the per-record
/// per-state emission scored by the production `distribution` expression at `pred * exp(delta_k)`.
fn forward_second_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    chain: &Chain,
) -> SecondOrderDual {
    let s = sensitivities(plan, subject, eta);
    let q = eta.len();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("the library kind compiles to a custom likelihood");
    };
    let no_parameters: BTreeMap<_, SecondOrderDual> = BTreeMap::new();
    let no_definitions = BTreeMap::new();
    let emission: Vec<Vec<SecondOrderDual>> = s
        .predictions
        .iter()
        .zip(&s.duals)
        .map(|(prediction, dual)| {
            chain
                .delta
                .iter()
                .map(|delta| {
                    mantra_model::evaluate_likelihood_expression_forward_with_lag(
                        &custom.observed_nll,
                        &no_definitions,
                        &no_parameters,
                        &dual.scale(math::exp(*delta)),
                        prediction.observation,
                        prediction.censoring(),
                        None,
                    )
                    .unwrap()
                })
                .collect()
        })
        .collect();
    let constant = |value: f64| SecondOrderDual::constant(value, q);
    let log_initial: Vec<_> = chain.log_initial().into_iter().map(constant).collect();
    let log_transition: Vec<Vec<_>> = chain
        .log_transition()
        .into_iter()
        .map(|row| row.into_iter().map(constant).collect())
        .collect();
    forward_nll(&emission, &log_initial, &log_transition).unwrap()
}

fn oracle_at(
    chain: &Chain,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
) -> f64 {
    let s = sensitivities(plan, subject, eta);
    let predictions: Vec<f64> = s.predictions.iter().map(|p| p.prediction).collect();
    let counts: Vec<f64> = s
        .predictions
        .iter()
        .map(|p| p.observation.unwrap())
        .collect();
    oracle_nll(chain, &predictions, &counts)
}

const ETA: [f64; 3] = [0.15, -0.10, 0.20];

#[test]
fn forward_value_matches_path_enumeration() {
    let (plan, subject) = (poisson_plan(), subject());
    for chain in [two_state(), three_state()] {
        let forward = forward_second_order(&plan, &subject, &ETA, &chain);
        let oracle = oracle_at(&chain, &plan, &subject, &ETA);
        assert!(
            (forward.value - oracle).abs() < 1e-12,
            "K={} forward {} oracle {}",
            chain.states(),
            forward.value,
            oracle
        );
    }
}

#[test]
fn forward_eta_derivatives_match_finite_differences_of_the_oracle() {
    let (plan, subject) = (poisson_plan(), subject());
    for chain in [two_state(), three_state()] {
        let forward = forward_second_order(&plan, &subject, &ETA, &chain);
        let f = |eta: &[f64]| oracle_at(&chain, &plan, &subject, eta);
        let shifted = |i: usize, j: usize, hi: f64, hj: f64| {
            let mut eta = ETA;
            eta[i] += hi;
            eta[j] += hj;
            f(&eta)
        };
        let h = 1e-5;
        for i in 0..3 {
            let g = (shifted(i, i, h, 0.0) - shifted(i, i, -h, 0.0)) / (2.0 * h);
            assert!(
                (g - forward.gradient[i]).abs() < 1e-7 * (1.0 + g.abs()),
                "K={} gradient[{i}] fd {g} ad {}",
                chain.states(),
                forward.gradient[i]
            );
        }
        let h = 1e-4;
        for i in 0..3 {
            for j in 0..3 {
                let fd = (shifted(i, j, h, h) - shifted(i, j, h, -h) - shifted(i, j, -h, h)
                    + shifted(i, j, -h, -h))
                    / (4.0 * h * h);
                assert!(
                    (fd - forward.hessian[i][j]).abs() < 1e-5 * (1.0 + fd.abs()),
                    "K={} hessian[{i}][{j}] fd {fd} ad {}",
                    chain.states(),
                    forward.hessian[i][j]
                );
            }
        }
    }
}

#[test]
fn the_wrong_recursions_are_caught() {
    let (plan, subject) = (poisson_plan(), subject());
    let chain = two_state();
    let oracle = oracle_at(&chain, &plan, &subject, &ETA);
    let correct = forward_second_order(&plan, &subject, &ETA, &chain).value;
    assert!((correct - oracle).abs() < 1e-12);

    // A transposed transition matrix (rows and columns swapped) scores a different chain.
    let transposed = Chain {
        transition: vec![
            vec![chain.transition[0][0], chain.transition[1][0]],
            vec![chain.transition[0][1], chain.transition[1][1]],
        ],
        ..two_state()
    };
    let wrong = forward_second_order(&plan, &subject, &ETA, &transposed).value;
    assert!(
        (wrong - oracle).abs() > 1e-3,
        "transposed {wrong} vs {oracle}"
    );

    // Dropping the transitions (a static mixture per record) is not a Markov chain.
    let independent = Chain {
        transition: vec![chain.initial.clone(), chain.initial.clone()],
        ..two_state()
    };
    let wrong = forward_second_order(&plan, &subject, &ETA, &independent).value;
    assert!(
        (wrong - oracle).abs() > 1e-3,
        "independent {wrong} vs {oracle}"
    );

    // An unnormalised initial distribution shifts the value by exactly -ln(sum).
    let unnormalised = Chain {
        initial: vec![0.7, 0.6],
        ..two_state()
    };
    let wrong = forward_second_order(&plan, &subject, &ETA, &unnormalised).value;
    assert!(
        (wrong - oracle).abs() > 1e-3,
        "unnormalised {wrong} vs {oracle}"
    );
}

// ---------------------------------------------------------------------------------------------
// Orders 3 and 4 and numerical stability, on a generic coordinate vector
// ---------------------------------------------------------------------------------------------

const COUNTS: [f64; 5] = [2.0, 0.0, 3.0, 5.0, 4.0];

/// Coordinates `x = [ln lambda_0, ln lambda_1, logit p01, logit p10]`.
fn generic_nll<D: DualNumber>(x: &[D], counts: &[f64]) -> Result<D> {
    let dimension = x[0].dimension();
    let one = D::constant(1.0, dimension);
    let expit = |v: &D| one.divide(&one.add(&v.scale(-1.0).exp()));
    let (p01, p10) = (expit(&x[2]), expit(&x[3]));
    let ln = |v: &D| v.log();
    let log_transition = vec![
        vec![ln(&one.subtract(&p01))?, ln(&p01)?],
        vec![ln(&p10)?, ln(&one.subtract(&p10))?],
    ];
    let log_initial = vec![D::constant(math::ln(0.5f64), dimension); 2];
    let emission: Vec<Vec<D>> = counts
        .iter()
        .map(|&y| {
            let constant = D::constant(ln_factorial(y), dimension);
            (0..2)
                .map(|k| x[k].exp().subtract(&x[k].scale(y)).add(&constant))
                .collect()
        })
        .collect();
    forward_nll(&emission, &log_initial, &log_transition)
}

fn ln_factorial(y: f64) -> f64 {
    (1..=y as u64).map(|i| math::ln(i as f64)).sum()
}

fn seeded(point: &[f64]) -> Vec<HigherOrderDual> {
    let n = point.len();
    point
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            HigherOrderDual::seeded_coordinate_through_order(
                value,
                n,
                4,
                0,
                mantra_model::GradingPolicy::Dense,
                i,
                [1.0, 0.0, 0.0, 0.0],
                None,
            )
        })
        .collect()
}

fn second_order(point: &[f64]) -> SecondOrderDual {
    let n = point.len();
    let x: Vec<SecondOrderDual> = point
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let mut d = SecondOrderDual::constant(value, n);
            d.gradient[i] = 1.0;
            d
        })
        .collect();
    generic_nll(&x, &COUNTS).unwrap()
}

const POINT: [f64; 4] = [0.4, 1.3, -1.1, -0.7];

#[test]
fn orders_one_to_four_match_finite_differences_of_the_next_lower_order() {
    let n = POINT.len();
    let at = |point: &[f64]| generic_nll(&seeded(point), &COUNTS).unwrap();
    let base = at(&POINT);
    let so = second_order(&POINT);
    assert!((base.value - so.value).abs() < 1e-13);
    for i in 0..n {
        assert!((base.d1[i] - so.gradient[i]).abs() < 1e-12);
        for j in 0..n {
            assert!((base.d2[i][j] - so.hessian[i][j]).abs() < 1e-11);
        }
    }
    let h = 1e-5;
    let shifted = |i: usize, sign: f64| {
        let mut point = POINT;
        point[i] += sign * h;
        at(&point)
    };
    for l in 0..n {
        let (plus, minus) = (shifted(l, 1.0), shifted(l, -1.0));
        for i in 0..n {
            for j in 0..n {
                let fd = (plus.d2[i][j] - minus.d2[i][j]) / (2.0 * h);
                assert!(
                    (fd - base.d3[[i, j, l]]).abs() < 1e-6 * (1.0 + fd.abs()),
                    "d3[{i},{j},{l}] fd {fd} ad {}",
                    base.d3[[i, j, l]]
                );
                for k in 0..n {
                    let fd = (plus.d3[[i, j, k]] - minus.d3[[i, j, k]]) / (2.0 * h);
                    assert!(
                        (fd - base.d4[[i, j, k, l]]).abs() < 1e-5 * (1.0 + fd.abs()),
                        "d4[{i},{j},{k},{l}] fd {fd} ad {}",
                        base.d4[[i, j, k, l]]
                    );
                }
            }
        }
    }
}

#[test]
fn an_almost_forbidden_transition_stays_finite_with_exact_derivatives() {
    // p01 = expit(-40) ~ 4e-18: a path through the transition has probability far below anything a
    // natural-scale product would resolve, but the log-space recursion keeps the value and its
    // derivatives finite and agreeing with second-order AD.
    let point = [0.4, 1.3, -40.0, -0.7];
    let d = generic_nll(&seeded(&point), &COUNTS).unwrap();
    let so = second_order(&point);
    assert!(d.value.is_finite() && so.value.is_finite());
    assert!((d.value - so.value).abs() < 1e-12);
    for i in 0..4 {
        assert!(d.d1[i].is_finite() && (d.d1[i] - so.gradient[i]).abs() < 1e-10);
        for j in 0..4 {
            assert!(d.d2[i][j].is_finite() && (d.d2[i][j] - so.hessian[i][j]).abs() < 1e-9);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RQ5: the adjoint seed. The subject-level dL/dpred_t is available from one forward pass, and it
// equals the forward-backward posterior expectation of the per-state emission derivative.
// ---------------------------------------------------------------------------------------------

/// `dL/dpred_t` for every record, by seeding each record's prediction as its own coordinate.
fn prediction_gradient(chain: &Chain, predictions: &[f64], counts: &[f64]) -> Vec<f64> {
    let t = predictions.len();
    let no_parameters: BTreeMap<_, SecondOrderDual> = BTreeMap::new();
    let no_definitions = BTreeMap::new();
    let plan = poisson_plan();
    let ResidualError::Custom(custom) = plan.endpoint_residual(0) else {
        panic!("the library kind compiles to a custom likelihood");
    };
    let emission: Vec<Vec<SecondOrderDual>> = (0..t)
        .map(|i| {
            let mut pred = SecondOrderDual::constant(predictions[i], t);
            pred.gradient[i] = 1.0;
            chain
                .delta
                .iter()
                .map(|delta| {
                    mantra_model::evaluate_likelihood_expression_forward_with_lag(
                        &custom.observed_nll,
                        &no_definitions,
                        &no_parameters,
                        &pred.scale(math::exp(*delta)),
                        Some(counts[i]),
                        Default::default(),
                        None,
                    )
                    .unwrap()
                })
                .collect()
        })
        .collect();
    let constant = |value: f64| SecondOrderDual::constant(value, t);
    let log_initial: Vec<_> = chain.log_initial().into_iter().map(constant).collect();
    let log_transition: Vec<Vec<_>> = chain
        .log_transition()
        .into_iter()
        .map(|row| row.into_iter().map(constant).collect())
        .collect();
    forward_nll(&emission, &log_initial, &log_transition)
        .unwrap()
        .gradient
}

/// Smoothed state posteriors `gamma_t(k)` by the plain forward-backward recursion in natural scale.
fn posteriors(chain: &Chain, predictions: &[f64], counts: &[f64]) -> Vec<Vec<f64>> {
    let (t, k) = (predictions.len(), chain.states());
    let emit = |i: usize, s: usize| {
        math::exp(
            reference_log_density(
                F::Poisson,
                counts[i],
                &[predictions[i] * math::exp(chain.delta[s])],
            )
            .unwrap(),
        )
    };
    let mut alpha = vec![vec![0.0; k]; t];
    let mut beta = vec![vec![1.0; k]; t];
    for (s, a) in alpha[0].iter_mut().enumerate() {
        *a = chain.initial[s] * emit(0, s);
    }
    for i in 1..t {
        for s in 0..k {
            let arrive: f64 = (0..k)
                .map(|j| alpha[i - 1][j] * chain.transition[j][s])
                .sum();
            alpha[i][s] = arrive * emit(i, s);
        }
    }
    for i in (0..t - 1).rev() {
        for j in 0..k {
            beta[i][j] = (0..k)
                .map(|s| chain.transition[j][s] * emit(i + 1, s) * beta[i + 1][s])
                .sum();
        }
    }
    (0..t)
        .map(|i| {
            let z: f64 = (0..k).map(|s| alpha[i][s] * beta[i][s]).sum();
            (0..k).map(|s| alpha[i][s] * beta[i][s] / z).collect()
        })
        .collect()
}

#[test]
fn the_subject_level_prediction_gradient_seeds_the_adjoint_and_equals_the_posterior_expectation() {
    let (plan, subject) = (poisson_plan(), subject());
    for chain in [two_state(), three_state()] {
        let s = sensitivities(&plan, &subject, &ETA);
        let predictions: Vec<f64> = s.predictions.iter().map(|p| p.prediction).collect();
        let counts: Vec<f64> = s
            .predictions
            .iter()
            .map(|p| p.observation.unwrap())
            .collect();
        let g = prediction_gradient(&chain, &predictions, &counts);
        // Chain rule: sum_t g_t grad_eta pred_t is the eta gradient of the forward objective.
        let forward = forward_second_order(&plan, &subject, &ETA, &chain);
        for a in 0..ETA.len() {
            let chained: f64 = g.iter().zip(&s.duals).map(|(g, d)| g * d.gradient[a]).sum();
            assert!(
                (chained - forward.gradient[a]).abs() < 1e-11 * (1.0 + chained.abs()),
                "K={} eta gradient[{a}] chained {chained} forward {}",
                chain.states(),
                forward.gradient[a]
            );
        }
        // Fisher identity: g_t = sum_k gamma_t(k) d(emission nll_{t,k})/d pred_t, and the Poisson
        // emission at pred*exp(delta) has d nll / d pred = exp(delta) - y / pred.
        let gamma = posteriors(&chain, &predictions, &counts);
        for i in 0..predictions.len() {
            let expected: f64 = (0..chain.states())
                .map(|k| gamma[i][k] * (math::exp(chain.delta[k]) - counts[i] / predictions[i]))
                .sum();
            assert!(
                (expected - g[i]).abs() < 1e-11 * (1.0 + g[i].abs()),
                "record {i}: posterior expectation {expected} vs AD {}",
                g[i]
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// RQ4 and RQ6: simulation and expected information
// ---------------------------------------------------------------------------------------------

struct SplitMix(u64);

impl SplitMix {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn poisson(&mut self, lambda: f64) -> f64 {
        let u = self.uniform();
        let mut k = 0.0;
        let mut pmf = math::exp(-lambda);
        let mut cdf = pmf;
        while u > cdf && k < 200.0 {
            k += 1.0;
            pmf *= lambda / k;
            cdf += pmf;
        }
        k
    }

    fn pick(&mut self, probabilities: &[f64]) -> usize {
        let u = self.uniform();
        let mut cdf = 0.0;
        for (k, p) in probabilities.iter().enumerate() {
            cdf += p;
            if u <= cdf {
                return k;
            }
        }
        probabilities.len() - 1
    }
}

/// Draws a latent path then emissions; `transition_rows_are_columns` deliberately walks the chain by
/// the wrong axis, as the negative control.
fn simulate(point: &[f64], t: usize, rng: &mut SplitMix, wrong_axis: bool) -> Vec<f64> {
    let expit = |v: f64| 1.0 / (1.0 + math::exp(-v));
    let (p01, p10) = (expit(point[2]), expit(point[3]));
    let transition = [[1.0 - p01, p01], [p10, 1.0 - p10]];
    let rates = [math::exp(point[0]), math::exp(point[1])];
    let mut state = rng.pick(&[0.5, 0.5]);
    let mut counts = Vec::with_capacity(t);
    for i in 0..t {
        if i > 0 {
            state = if wrong_axis {
                rng.pick(&[transition[0][state], transition[1][state]])
            } else {
                rng.pick(&transition[state])
            };
        }
        counts.push(rng.poisson(rates[state]));
    }
    counts
}

struct Study {
    mean_score: Vec<f64>,
    score_se: Vec<f64>,
    mean_neg_hessian: Vec<Vec<f64>>,
    mean_outer: Vec<Vec<f64>>,
    outer_diff_z: f64,
    non_positive_definite: f64,
}

fn is_positive_definite(matrix: &[Vec<f64>]) -> bool {
    let n = matrix.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = matrix[i][i] - sum;
                if d <= 0.0 {
                    return false;
                }
                l[i][j] = d.sqrt();
            } else {
                l[i][j] = (matrix[i][j] - sum) / l[j][j];
            }
        }
    }
    true
}

fn study(point: &[f64], wrong_axis: bool, draws: usize) -> Study {
    let n = point.len();
    let mut rng = SplitMix(20_260_921);
    let (mut score_sum, mut score_sq) = (vec![0.0; n], vec![0.0; n]);
    let mut neg_hessian = vec![vec![0.0; n]; n];
    let mut outer = vec![vec![0.0; n]; n];
    let mut diff_samples: Vec<f64> = Vec::new();
    let mut indefinite = 0usize;
    for _ in 0..draws {
        let counts = simulate(point, 6, &mut rng, wrong_axis);
        let x: Vec<SecondOrderDual> = point
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let mut d = SecondOrderDual::constant(value, n);
                d.gradient[i] = 1.0;
                d
            })
            .collect();
        let nll = generic_nll(&x, &counts).unwrap();
        for i in 0..n {
            score_sum[i] += nll.gradient[i];
            score_sq[i] += nll.gradient[i] * nll.gradient[i];
            for j in 0..n {
                neg_hessian[i][j] += nll.hessian[i][j];
                outer[i][j] += nll.gradient[i] * nll.gradient[j];
            }
        }
        if !is_positive_definite(&nll.hessian.to_rows()) {
            indefinite += 1;
        }
        diff_samples.push(nll.hessian[2][2] - nll.gradient[2] * nll.gradient[2]);
    }
    let m = draws as f64;
    let mean_diff = diff_samples.iter().sum::<f64>() / m;
    let var = diff_samples
        .iter()
        .map(|d| (d - mean_diff).powi(2))
        .sum::<f64>()
        / (m - 1.0);
    Study {
        mean_score: score_sum.iter().map(|s| s / m).collect(),
        score_se: (0..n)
            .map(|i| ((score_sq[i] / m - (score_sum[i] / m).powi(2)) / m).sqrt())
            .collect(),
        mean_neg_hessian: neg_hessian
            .iter()
            .map(|r| r.iter().map(|v| v / m).collect())
            .collect(),
        mean_outer: outer
            .iter()
            .map(|r| r.iter().map(|v| v / m).collect())
            .collect(),
        outer_diff_z: mean_diff / (var / m).sqrt(),
        non_positive_definite: indefinite as f64 / m,
    }
}

#[test]
fn the_latent_path_sampler_agrees_with_the_forward_likelihood_and_the_information_identity_holds() {
    let right = study(&POINT, false, 4000);
    for i in 0..POINT.len() {
        let z = right.mean_score[i] / right.score_se[i];
        assert!(z.abs() < 4.0, "score[{i}] z {z}");
    }
    // Information identity: E[d2 nll] = E[score score^T], so the mean Hessian of the nll is the
    // expected information and the two estimators agree up to Monte Carlo error.
    assert!(
        right.outer_diff_z.abs() < 4.0,
        "information identity z {}",
        right.outer_diff_z
    );
    for i in 0..POINT.len() {
        let (h, o) = (right.mean_neg_hessian[i][i], right.mean_outer[i][i]);
        assert!(
            h > 0.0 && (h - o).abs() < 0.15 * h.max(o),
            "diag[{i}] {h} vs {o}"
        );
    }
    // A sampler that walks the transition matrix by the wrong axis is not the fitted model: the
    // transition-logit scores are decisively off zero.
    let wrong = study(&POINT, true, 4000);
    let worst = (2..4)
        .map(|i| (wrong.mean_score[i] / wrong.score_se[i]).abs())
        .fold(0.0, f64::max);
    assert!(worst > 6.0, "negative control z {worst}");
}

// ---------------------------------------------------------------------------------------------
// RQ2: a missing/excluded record is a real modelling decision, not a bookkeeping detail
// ---------------------------------------------------------------------------------------------

#[test]
fn skipping_a_record_and_scoring_it_with_unit_emission_are_different_models() {
    let point = POINT;
    let n = point.len();
    let x = seeded(&point);
    let _ = n;
    let counts = [2.0, 0.0, 3.0, 5.0];
    let emit = |kept: &[f64], unit_at: Option<usize>| {
        let dimension = x[0].dimension();
        let emission: Vec<Vec<HigherOrderDual>> = kept
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                (0..2)
                    .map(|k| {
                        if Some(i) == unit_at {
                            HigherOrderDual::constant(0.0, dimension)
                        } else {
                            x[k].exp().subtract(&x[k].scale(y))
                        }
                    })
                    .collect()
            })
            .collect();
        let one = HigherOrderDual::constant(1.0, dimension);
        let expit = |v: &HigherOrderDual| one.divide(&one.add(&v.scale(-1.0).exp()));
        let (p01, p10) = (expit(&x[2]), expit(&x[3]));
        let log_transition = vec![
            vec![one.subtract(&p01).log().unwrap(), p01.log().unwrap()],
            vec![p10.log().unwrap(), one.subtract(&p10).log().unwrap()],
        ];
        let log_initial = vec![HigherOrderDual::constant(math::ln(0.5f64), dimension); 2];
        forward_nll(&emission, &log_initial, &log_transition)
            .unwrap()
            .value
    };
    // Record 1 (y = 0) unobserved: dropped (no time step) versus a transition step with no emission.
    let dropped = emit(&[counts[0], counts[2], counts[3]], None);
    let unit = emit(&counts, Some(1));
    assert!(
        (dropped - unit).abs() > 1e-3,
        "dropped {dropped} unit-emission {unit}"
    );
}

// ---------------------------------------------------------------------------------------------
// RQ3: cost. Not part of `just check` or `just check-heavy`; `just hidden-markov-spike-reports`
// rewrites validation/hidden_markov_spike/reports/cost.json and information.json.
// ---------------------------------------------------------------------------------------------

fn cost_case<D: DualNumber>(x: &[D], states: usize, records: usize) -> f64 {
    let dimension = x[0].dimension();
    let emission: Vec<Vec<D>> = (0..records)
        .map(|t| {
            let y = (t % 5) as f64;
            (0..states)
                .map(|k| {
                    let xk = &x[k % x.len()];
                    xk.exp().subtract(&xk.scale(y))
                })
                .collect()
        })
        .collect();
    let constant = D::constant(math::ln(1.0 / states as f64), dimension);
    let log_initial = vec![constant.clone(); states];
    let log_transition = vec![vec![constant; states]; states];
    let start = std::time::Instant::now();
    let result = forward_nll(&emission, &log_initial, &log_transition).unwrap();
    assert!(result.value().is_finite());
    start.elapsed().as_secs_f64()
}

#[test]
#[ignore = "on demand: run with just hidden-markov-spike-reports"]
fn on_demand_cost_report() {
    let mut rows = Vec::new();
    for &states in &[2usize, 3, 5] {
        for &records in &[10usize, 50, 200] {
            for &dimension in &[3usize, 12] {
                let point: Vec<f64> = (0..dimension).map(|i| 0.1 * (i as f64 + 1.0)).collect();
                let second: Vec<SecondOrderDual> = point
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let mut d = SecondOrderDual::constant(v, dimension);
                        d.gradient[i] = 1.0;
                        d
                    })
                    .collect();
                let seconds = cost_case(&second, states, records);
                rows.push(json!({"order": 2, "states": states, "records": records,
                                 "dimension": dimension, "seconds": seconds}));
            }
            let dimension = 6usize;
            let point: Vec<f64> = (0..dimension).map(|i| 0.1 * (i as f64 + 1.0)).collect();
            for order in [3u8, 4] {
                let higher: Vec<HigherOrderDual> = point
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        HigherOrderDual::seeded_coordinate_through_order(
                            v,
                            dimension,
                            order,
                            0,
                            mantra_model::GradingPolicy::Dense,
                            i,
                            [1.0, 0.0, 0.0, 0.0],
                            None,
                        )
                    })
                    .collect();
                let seconds = cost_case(&higher, states, records);
                rows.push(json!({"order": order, "states": states, "records": records,
                                 "dimension": dimension, "seconds": seconds}));
            }
        }
    }
    let directory = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/hidden_markov_spike/reports"
    );
    std::fs::create_dir_all(directory).unwrap();
    std::fs::write(
        format!("{directory}/cost.json"),
        serde_json::to_string_pretty(&rows).unwrap(),
    )
    .unwrap();

    let right = study(&POINT, false, 20_000);
    let wrong = study(&POINT, true, 20_000);
    let report = json!({
        "draws": 20_000, "records": 6, "coordinates": ["ln_lambda_0", "ln_lambda_1", "logit_p01", "logit_p10"],
        "correct_sampler": {"mean_score": right.mean_score, "score_se": right.score_se,
            "mean_hessian": right.mean_neg_hessian, "mean_score_outer_product": right.mean_outer,
            "hessian_minus_outer_z": right.outer_diff_z,
            "fraction_hessian_not_positive_definite": right.non_positive_definite},
        "wrong_axis_sampler": {"mean_score": wrong.mean_score, "score_se": wrong.score_se}});
    std::fs::write(
        format!("{directory}/information.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
}
