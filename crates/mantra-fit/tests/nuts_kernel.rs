//! The NUTS kernel on analytic targets (issue #304): a standard normal's mean and standard
//! deviation within four Monte Carlo standard errors, a badly scaled Gaussian whose metric the
//! warm-up must find, Neal's funnel whose divergences must be counted, a potential that fails in
//! a region (counted and named, never a draw), one of zero density in a region (a divergence), the same draws from the same key at every thread
//! count, each chain's summary, and a chain resumed from a checkpoint to the same bits.

use mantra_engine::chain_diagnostics::{ess_bulk, mcse_mean, mcse_sd, rank_normalized_r_hat};
use std::sync::atomic::{AtomicUsize, Ordering};

use mantra_fit::checkpointing::Checkpointing;
use mantra_fit::posterior_sampling::nuts::{
    e_bfmi, run_chains, ChainKey, ChainRun, ChainSchedule, ChainState, ChainSummary, NutsChain,
    NutsSettings, Potential, Transition,
};
use mantra_jobs::Checkpoint;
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

/// A standard normal whose evaluation fails beyond `q_0 > 1.5`.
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
    run_chains(
        potential,
        &NutsSettings::default(),
        &schedule(warmup, draws),
        &vec![start.to_vec(); chains],
        None,
    )
    .unwrap()
    .into_iter()
    .map(|run| run.draws)
    .collect()
}

fn schedule(warmup: usize, draws: usize) -> ChainSchedule {
    ChainSchedule {
        seed: 304,
        run: "nuts-kernel-test".into(),
        warmup,
        draws,
    }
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

/// A standard normal of zero density beyond `q_0 > 1.5`: an infinite potential there, as the
/// posterior target gives where a record's density is zero (gate GB).
struct ZeroBeyond;

impl Potential for ZeroBeyond {
    fn dimension(&self) -> usize {
        2
    }
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        if q[0] > 1.5 {
            return Ok((f64::INFINITY, vec![0.0; 2]));
        }
        Ok((0.5 * (q[0] * q[0] + q[1] * q[1]), q.to_vec()))
    }
}

/// A zero density ends the trajectory as a divergence, as Stan ends one at a log density of minus
/// infinity: never a failure, and never a draw.
#[test]
fn a_zero_density_ends_the_trajectory_as_a_divergence() {
    let transitions = run(&ZeroBeyond, 2, 200, 300, &[0.0, 0.0]);
    let all: Vec<&Transition> = transitions.iter().flatten().collect();
    assert!(all.iter().any(|t| t.divergent));
    assert!(all.iter().all(|t| t.failure.is_none()));
    assert!(all.iter().all(|t| t.q[0] <= 1.5));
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

#[test]
fn chains_on_the_chain_axis_give_the_same_bits_at_every_thread_count() {
    let target = Funnel { dimension: 4 };
    let starts: Vec<Vec<f64>> = (0..4)
        .map(|c| vec![0.5 * c as f64 - 0.5, 0.1, -0.1, 0.2])
        .collect();
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            run_chains(
                &target,
                &NutsSettings::default(),
                &schedule(150, 100),
                &starts,
                Some(threads),
            )
        })
        .unwrap()
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
    assert_eq!(
        one.iter().map(|run| run.chain).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
}

#[test]
fn e_bfmi_is_the_squared_energy_steps_over_the_energy_spread() {
    // Steps 1, -2, 3: 1 + 4 + 9 = 14; mean 1.5, deviations -0.5, 0.5, -1.5, 1.5: spread 5.
    assert_eq!(e_bfmi(&[1.0, 2.0, 0.0, 3.0]), Some(14.0 / 5.0));
    assert_eq!(e_bfmi(&[2.0]), None);
    assert_eq!(e_bfmi(&[2.0, 2.0, 2.0]), None);
    assert_eq!(e_bfmi(&[1.0, f64::INFINITY]), None);
}

#[test]
fn each_chain_s_summary_counts_its_own_transitions() {
    let mut start = vec![0.0; 10];
    start[0] = 1.0;
    let runs = run_chains(
        &Funnel { dimension: 10 },
        &NutsSettings::default(),
        &schedule(1000, 1000),
        &vec![start; 4],
        None,
    )
    .unwrap();
    for run in &runs {
        assert_eq!(run.sampling, ChainSummary::of(&run.draws));
        assert_eq!(run.warmup.transitions, 1000);
        assert_eq!(
            run.sampling.leapfrog_steps,
            run.draws
                .iter()
                .map(|t| t.leapfrog_steps as u64)
                .sum::<u64>()
        );
        assert_eq!(run.sampling.failed_transitions(), 0);
    }
    let divergences: usize = runs.iter().map(|run| run.sampling.divergences).sum();
    assert_eq!(
        divergences,
        runs.iter()
            .flat_map(|run| &run.draws)
            .filter(|t| t.divergent)
            .count()
    );
    let failing = run_chains(
        &FailsBeyond,
        &NutsSettings::default(),
        &schedule(200, 300),
        &vec![vec![0.0, 0.0]; 2],
        None,
    )
    .unwrap();
    for run in &failing {
        let counted = run.sampling.failed_transitions();
        assert_eq!(
            counted,
            run.draws.iter().filter(|t| t.failure.is_some()).count()
        );
        assert!(run
            .sampling
            .failures
            .iter()
            .all(|f| f.reason.contains("cannot be evaluated")));
    }
    assert!(failing
        .iter()
        .any(|run| run.sampling.failed_transitions() > 0));
}

/// Every float a transition carries, as bits, so a comparison cannot pass on `-0.0 == 0.0`.
fn transition_bits(t: &Transition) -> Vec<u64> {
    let mut bits: Vec<u64> = t.q.iter().map(|x| x.to_bits()).collect();
    bits.extend(
        [t.potential, t.energy, t.accept_stat, t.step_size]
            .iter()
            .map(|x| x.to_bits()),
    );
    bits.extend([t.leapfrog_steps as u64, t.depth as u64]);
    bits
}

fn run_bits(runs: &[ChainRun]) -> Vec<Vec<u64>> {
    runs.iter()
        .map(|run| {
            let mut bits: Vec<u64> = run.draws.iter().flat_map(transition_bits).collect();
            bits.push(run.step_size.to_bits());
            bits.extend(run.inverse_metric.iter().map(|x| x.to_bits()));
            bits
        })
        .collect()
}

fn funnel_key() -> ChainKey {
    ChainKey {
        seed: 304,
        run: "nuts-resume-test".into(),
        chain: 0,
    }
}

#[test]
fn a_chain_resumed_from_its_snapshot_continues_with_the_same_bits() {
    let target = Funnel { dimension: 4 };
    let settings = NutsSettings::default();
    let start = [0.5, 0.1, -0.1, 0.2];
    let (warmup, total) = (150, 250);
    let advance = |chain: &mut NutsChain<Funnel>, from: usize, to: usize| -> Vec<Transition> {
        (from..to)
            .map(|iteration| {
                if iteration == warmup {
                    chain.end_warmup();
                }
                chain.transition(iteration)
            })
            .collect()
    };
    let mut whole = NutsChain::new(&target, &settings, funnel_key(), &start, warmup).unwrap();
    let uninterrupted: Vec<Vec<u64>> = advance(&mut whole, 0, total)
        .iter()
        .map(transition_bits)
        .collect();
    // Inside the first buffer, inside the slow windows, the last warm-up transition, and the
    // sampling phase.
    for cut in [0, 37, 90, 149, 150, 200] {
        let mut first = NutsChain::new(&target, &settings, funnel_key(), &start, warmup).unwrap();
        let mut resumed_bits: Vec<Vec<u64>> = advance(&mut first, 0, cut)
            .iter()
            .map(transition_bits)
            .collect();
        let json = serde_json::to_string(&first.snapshot()).unwrap();
        drop(first);
        let state: ChainState = serde_json::from_str(&json).unwrap();
        let mut second = NutsChain::resume(&target, &settings, funnel_key(), &state).unwrap();
        resumed_bits.extend(advance(&mut second, cut, total).iter().map(transition_bits));
        assert_eq!(
            resumed_bits, uninterrupted,
            "resumed after {cut} transitions"
        );
        assert_eq!(second.step_size().to_bits(), whole.step_size().to_bits());
        assert_eq!(second.inverse_metric(), whole.inverse_metric());
    }
    let state = whole.snapshot();
    let other = ChainKey {
        chain: 1,
        ..funnel_key()
    };
    let refused = NutsChain::resume(&target, &settings, other, &state)
        .err()
        .unwrap();
    assert!(
        refused.to_string().contains("cannot resume chain 1"),
        "{refused}"
    );
    let refused = NutsChain::resume(&Funnel { dimension: 5 }, &settings, funnel_key(), &state)
        .err()
        .unwrap();
    assert!(refused.to_string().contains("5 coordinates"), "{refused}");
}

/// The funnel, counting its evaluations.
struct CountedFunnel {
    funnel: Funnel,
    evaluations: AtomicUsize,
}

impl Potential for CountedFunnel {
    fn dimension(&self) -> usize {
        self.funnel.dimension()
    }
    fn potential_with_gradient(&self, q: &[f64]) -> Result<(f64, Vec<f64>)> {
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        self.funnel.potential_with_gradient(q)
    }
}

#[test]
fn an_interrupted_run_resumes_from_its_checkpoints_to_the_same_bits() {
    let root = std::env::temp_dir().join(format!("mantra-nuts-resume-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let target = CountedFunnel {
        funnel: Funnel { dimension: 4 },
        evaluations: AtomicUsize::new(0),
    };
    let starts: Vec<Vec<f64>> = (0..4)
        .map(|c| vec![0.5 * c as f64 - 0.5, 0.1, -0.1, 0.2])
        .collect();
    let schedule = schedule(150, 100);
    let at = |threads: usize, checkpointed: bool| {
        let work = || {
            mantra_exec::scope(Some(threads), || {
                run_chains(
                    &target,
                    &NutsSettings::default(),
                    &schedule,
                    &starts,
                    Some(threads),
                )
            })
            .unwrap()
            .unwrap()
        };
        target.evaluations.store(0, Ordering::Relaxed);
        let runs = if checkpointed {
            let store = Checkpoint::new(&root, "request").unwrap();
            Checkpointing::new(store, 40).unwrap().install(work)
        } else {
            work()
        };
        (runs, target.evaluations.load(Ordering::Relaxed))
    };
    let (plain, fresh_evaluations) = at(1, false);
    let (written, _) = at(2, true);
    assert_eq!(written, plain);
    assert_eq!(run_bits(&written), run_bits(&plain));
    // 250 transitions in segments of 40: six full ones and one of 10.
    let segment = |chain: usize, k: usize| {
        root.join(format!(
            "request/nuts/nuts-kernel-test/chain-{chain}/segment-{k}.json"
        ))
    };
    for chain in 0..4 {
        assert!((0..7).all(|k| segment(chain, k).exists()));
        assert!(!segment(chain, 7).exists());
    }
    // Every segment present: nothing is evaluated again.
    let (reread, evaluations) = at(8, true);
    assert_eq!(run_bits(&reread), run_bits(&plain));
    assert_eq!(evaluations, 0);
    // Interrupted at different points: chain 1 in the sampling phase, chain 3 in the warm-up,
    // chain 2 with a stray later segment past a missing one, which is not read.
    for k in 4..7 {
        std::fs::remove_file(segment(1, k)).unwrap();
    }
    for k in 2..7 {
        std::fs::remove_file(segment(3, k)).unwrap();
    }
    std::fs::remove_file(segment(2, 3)).unwrap();
    let (resumed, evaluations) = at(8, true);
    assert_eq!(resumed, plain);
    assert_eq!(run_bits(&resumed), run_bits(&plain));
    assert!(evaluations > 0 && evaluations < fresh_evaluations);
    for chain in 0..4 {
        assert!((0..7).all(|k| segment(chain, k).exists()));
    }
    let _ = std::fs::remove_dir_all(&root);
}
