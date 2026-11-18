//! The NUTS kernel on analytic targets (issue #304): a standard normal's mean and standard
//! deviation within four Monte Carlo standard errors, a badly scaled Gaussian whose metric the
//! warm-up must find, Neal's funnel whose divergences must be counted, a potential that fails in
//! a region (counted and named, never a draw), and the same draws from the same key.

use mantra_engine::chain_diagnostics::{ess_bulk, mcse_mean, mcse_sd, rank_normalized_r_hat};
use mantra_fit::posterior_sampling::nuts::{
    ChainKey, NutsChain, NutsSettings, Potential, Transition,
};
use mantra_types::{math, MantraError, Result};

/// `U(q) = 1/2 sum (q_i / s_i)^2`.
struct Gaussian {
    scales: Vec<f64>,
}

impl Potential for Gaussian {
    fn dimension(&self) -> usize {
        self.scales.len()
    }
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let value = q
            .iter()
            .zip(&self.scales)
            .map(|(x, s)| 0.5 * (x / s) * (x / s))
            .sum();
        let gradient = q
            .iter()
            .zip(&self.scales)
            .map(|(x, s)| x / (s * s))
            .collect();
        Ok((value, gradient))
    }
}

/// Neal's funnel: `v ~ N(0, 3^2)`, `x_j | v ~ N(0, e^v)`, centred.
struct Funnel {
    dimension: usize,
}

impl Potential for Funnel {
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let v = q[0];
        let k = (self.dimension - 1) as f64;
        let precision = math::exp(-v);
        let squares: f64 = q[1..].iter().map(|x| x * x).sum();
        let value = v * v / 18.0 + 0.5 * k * v + 0.5 * squares * precision;
        let mut gradient = vec![v / 9.0 + 0.5 * k - 0.5 * squares * precision];
        gradient.extend(q[1..].iter().map(|x| x * precision));
        Ok((value, gradient))
    }
}

/// A standard normal whose evaluation fails beyond `q_0 > 1.5`.
/// The same funnel non-centred: `x_j = e^(v/2) z_j` with `z_j ~ N(0, 1)`, so the potential is
/// Gaussian in `(v, z)`.
struct NonCentredFunnel {
    dimension: usize,
}

impl Potential for NonCentredFunnel {
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        let value = q[0] * q[0] / 18.0 + 0.5 * q[1..].iter().map(|z| z * z).sum::<f64>();
        let mut gradient = vec![q[0] / 9.0];
        gradient.extend_from_slice(&q[1..]);
        Ok((value, gradient))
    }
}

struct FailsBeyond;

impl Potential for FailsBeyond {
    fn dimension(&self) -> usize {
        2
    }
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        if q[0] > 1.5 {
            return Err(MantraError::Numerical(
                "the model cannot be evaluated here".into(),
            ));
        }
        Ok((0.5 * (q[0] * q[0] + q[1] * q[1]), q.to_vec()))
    }
}

/// `chains` chains of `warmup` and `draws` transitions from `start`, the retained ones.
fn run<P: Potential>(
    potential: &P,
    chains: usize,
    warmup: usize,
    draws: usize,
    start: &[f64],
) -> Vec<Vec<Transition>> {
    (0..chains)
        .map(|chain| {
            let key = ChainKey {
                seed: 304,
                run: "nuts-kernel-test".into(),
                chain,
            };
            let mut sampler =
                NutsChain::new(potential, &NutsSettings::default(), key, start, warmup).unwrap();
            for iteration in 0..warmup {
                sampler.transition(iteration);
            }
            sampler.end_warmup();
            (warmup..warmup + draws)
                .map(|iteration| sampler.transition(iteration))
                .collect()
        })
        .collect()
}

fn coordinate(transitions: &[Vec<Transition>], i: usize) -> Vec<Vec<f64>> {
    transitions
        .iter()
        .map(|chain| chain.iter().map(|t| t.q[i]).collect())
        .collect()
}

#[test]
fn a_standard_normal_is_sampled_within_its_monte_carlo_error() {
    let target = Gaussian {
        scales: vec![1.0; 5],
    };
    let transitions = run(&target, 4, 500, 500, &[0.5, -0.3, 0.2, 1.0, -1.0]);
    for i in 0..5 {
        let draws = coordinate(&transitions, i);
        let all: Vec<f64> = draws.iter().flatten().copied().collect();
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        let sd = (all.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()
            / (all.len() as f64 - 1.0))
            .sqrt();
        let (mcse_m, mcse_s) = (mcse_mean(&draws).unwrap(), mcse_sd(&draws).unwrap());
        assert!(
            mean.abs() < 4.0 * mcse_m,
            "coordinate {i}: mean {mean} (mcse {mcse_m})"
        );
        assert!(
            (sd - 1.0).abs() < 4.0 * mcse_s,
            "coordinate {i}: sd {sd} (mcse {mcse_s})"
        );
        assert!(rank_normalized_r_hat(&draws).unwrap() < 1.01);
        assert!(ess_bulk(&draws).unwrap() > 400.0);
    }
    let all: Vec<&Transition> = transitions.iter().flatten().collect();
    assert!(all.iter().all(|t| !t.divergent && t.failure.is_none()));
    let accept = all.iter().map(|t| t.accept_stat).sum::<f64>() / all.len() as f64;
    assert!(accept > 0.7, "mean acceptance {accept}");
}

#[test]
fn the_warm_up_finds_the_scales_of_a_badly_scaled_gaussian() {
    let target = Gaussian {
        scales: vec![0.01, 1.0, 100.0],
    };
    let key = ChainKey {
        seed: 7,
        run: "nuts-kernel-test".into(),
        chain: 0,
    };
    let mut sampler = NutsChain::new(
        &target,
        &NutsSettings::default(),
        key,
        &[0.0, 0.0, 0.0],
        1000,
    )
    .unwrap();
    for iteration in 0..1000 {
        sampler.transition(iteration);
    }
    sampler.end_warmup();
    for (metric, scale) in sampler.inverse_metric().iter().zip(&target.scales) {
        let ratio = metric / (scale * scale);
        assert!(
            ratio > 0.5 && ratio < 2.0,
            "inverse metric {metric} for scale {scale}"
        );
    }
    let draws: Vec<Transition> = (1000..1500).map(|i| sampler.transition(i)).collect();
    let depth = draws.iter().map(|t| t.depth).sum::<usize>() as f64 / draws.len() as f64;
    assert!(depth < 4.0, "mean depth {depth} after adapting the metric");
}

#[test]
fn the_funnel_s_divergences_are_counted() {
    let target = Funnel { dimension: 10 };
    let mut start = vec![0.0; 10];
    start[0] = 1.0;
    let transitions = run(&target, 4, 1000, 1000, &start);
    let divergent = transitions.iter().flatten().filter(|t| t.divergent).count();
    assert!(divergent > 0, "a centred funnel without a divergence");
    assert!(transitions.iter().flatten().all(|t| t.failure.is_none()));
}

#[test]
fn the_non_centred_funnel_has_no_divergence_and_reaches_the_neck() {
    let target = NonCentredFunnel { dimension: 10 };
    let mut start = vec![0.0; 10];
    start[0] = 1.0;
    let transitions = run(&target, 4, 1000, 1000, &start);
    assert!(transitions.iter().flatten().all(|t| !t.divergent));
    // v ~ N(0, 3^2): its 5% quantile is -4.935, which the centred chains do not reach.
    let draws = coordinate(&transitions, 0);
    let mut all: Vec<f64> = draws.iter().flatten().copied().collect();
    all.sort_by(f64::total_cmp);
    let q05 = all[(0.05 * all.len() as f64) as usize];
    let mcse = mantra_engine::chain_diagnostics::mcse_quantile(&draws, 0.05).unwrap();
    assert!(
        (q05 + 4.935).abs() < 4.0 * mcse,
        "v's 5% quantile {q05} (mcse {mcse})"
    );
}

#[test]
fn a_failed_evaluation_ends_the_trajectory_and_is_named() {
    let transitions = run(&FailsBeyond, 2, 200, 300, &[0.0, 0.0]);
    let failed: Vec<&Transition> = transitions
        .iter()
        .flatten()
        .filter(|t| t.failure.is_some())
        .collect();
    assert!(!failed.is_empty());
    assert!(failed.iter().all(|t| !t.divergent
        && t.failure
            .as_deref()
            .unwrap()
            .contains("cannot be evaluated")));
    // Never a draw where the model fails.
    assert!(transitions.iter().flatten().all(|t| t.q[0] <= 1.5));
}

#[test]
fn a_chain_s_draws_depend_on_its_key_alone() {
    let target = Gaussian {
        scales: vec![1.0, 2.0],
    };
    let once = run(&target, 2, 100, 50, &[0.1, 0.1]);
    let again = run(&target, 2, 100, 50, &[0.1, 0.1]);
    assert_eq!(once, again);
    assert_ne!(once[0], once[1]);
}
