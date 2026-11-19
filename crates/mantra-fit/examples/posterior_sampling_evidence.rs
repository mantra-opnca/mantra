//! Issue #304's evidence for the posterior samplers, first slice. Writes
//! `validation/posterior_sampling/reports/evidence.json` (`--mode full`, on demand) or
//! `evidence_smoke.json` (`--mode smoke`, every commit); `posterior_sampling_numpy_gibbs.py` adds an
//! independent sampler of the same posterior, `posterior_sampling_evidence.py` draws the figures and
//! `render_posterior_sampling.py` the README's tables.
//!
//! 1. `exact_marginal`: the linear-Gaussian model's posterior under a proper prior (a Student's t on
//!    one coefficient, an inverse-Wishart on Omega). Its population marginal is exact in closed form,
//!    so a random-walk Metropolis on that marginal, written from the definitions in the test support
//!    (`linear_gaussian_posterior.rs`), is a reference for NUTS (non-centred joint state) and
//!    Metropolis-within-Gibbs (centred), each summarized per coordinate: mean, sd, their Monte Carlo
//!    errors, quantiles, rank-normalized R-hat, bulk and tail ESS, and a histogram on edges shared
//!    with every other sampler. The data go into the report, so the NumPy sampler reads the same
//!    records.
//! 2. `oral` (full tier only): the one-compartment oral fixture (two subjects, a proper prior on every coordinate),
//!    a nonlinear posterior with no closed form: the two samplers against each other, and each one's
//!    cost per effective draw.
//!
//! Cost is counted in subject passes: NUTS evaluates every subject's observation term and its
//! gradient at each leapfrog step; Metropolis-within-Gibbs evaluates one subject's term per subject
//! proposal and every subject's per population proposal (value only). Wall time is recorded apart.

#![allow(clippy::needless_range_loop)]

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "../tests/support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "../tests/support/linear_gaussian_posterior.rs"]
mod linear_gaussian_posterior;
#[path = "../tests/support/oral_posterior.rs"]
mod oral_posterior;

use std::path::PathBuf;
use std::time::Instant;

use mantra_engine::chain_diagnostics::{
    ess_bulk, ess_tail, mcse_mean, mcse_sd, rank_normalized_r_hat,
};
use mantra_fit::posterior_sampling::gibbs::{
    run_gibbs_chains, GibbsChainRun, GibbsSettings, GibbsStart,
};
use mantra_fit::posterior_sampling::nuts::{run_chains, ChainRun, ChainSchedule, NutsSettings};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_model::RuntimePolicy;
use mantra_types::quantile::{quantile_sorted, QuantileType};
use serde_json::{json, Value};

const CHAINS: usize = 4;
const BINS: usize = 40;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Smoke,
    Full,
}

struct Schedules {
    nuts: (usize, usize),
    gibbs: (usize, usize),
    oral_nuts: (usize, usize),
    oral_gibbs: (usize, usize),
}

impl Mode {
    fn schedules(self) -> Schedules {
        match self {
            // The full tier's NUTS schedule is the one the defect was measured under at 68371ab4.
            Mode::Full => Schedules {
                nuts: (1000, 16000),
                gibbs: (1000, 16000),
                oral_nuts: (1000, 8000),
                oral_gibbs: (1000, 16000),
            },
            // The every-commit slice: the exact comparison alone, at about a minute; the oral case is
            // the full tier's.
            Mode::Smoke => Schedules {
                nuts: (300, 600),
                gibbs: (300, 1500),
                oral_nuts: (0, 0),
                oral_gibbs: (0, 0),
            },
        }
    }
}

fn schedule(run: &str, (warmup, draws): (usize, usize)) -> ChainSchedule {
    ChainSchedule {
        seed: 11,
        run: run.into(),
        warmup,
        draws,
    }
}

fn sorted(chains: &[Vec<f64>]) -> Vec<f64> {
    let mut all: Vec<f64> = chains.iter().flatten().copied().collect();
    all.sort_by(f64::total_cmp);
    all
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    quantile_sorted(sorted, p, QuantileType::Type7).unwrap()
}

/// One coordinate's draws, chain by chain, summarized.
fn summary(chains: &[Vec<f64>]) -> Value {
    let all = sorted(chains);
    let n = all.len() as f64;
    let mean = all.iter().sum::<f64>() / n;
    let sd = (all.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    json!({
        "mean": mean,
        "sd": sd,
        "mcse_mean": mcse_mean(chains),
        "mcse_sd": mcse_sd(chains),
        "q05": quantile(&all, 0.05),
        "q50": quantile(&all, 0.5),
        "q95": quantile(&all, 0.95),
        "r_hat": rank_normalized_r_hat(chains),
        "ess_bulk": ess_bulk(chains),
        "ess_tail": ess_tail(chains),
        "draws": all.len(),
    })
}

/// Shared histogram edges for one coordinate: the reference's 0.1% to 99.9% range, widened by a
/// tenth on each side.
fn edges(reference: &[Vec<f64>]) -> Vec<f64> {
    let all = sorted(reference);
    let (low, high) = (quantile(&all, 0.001), quantile(&all, 0.999));
    let pad = 0.1 * (high - low);
    let (low, high) = (low - pad, high + pad);
    (0..=BINS)
        .map(|k| low + (high - low) * k as f64 / BINS as f64)
        .collect()
}

/// A density on `edges` (integrating to the share of draws inside them) and the share outside.
fn histogram(chains: &[Vec<f64>], edges: &[f64]) -> Value {
    let width = edges[1] - edges[0];
    let mut counts = vec![0usize; BINS];
    let mut outside = 0usize;
    let mut total = 0usize;
    for &x in chains.iter().flatten() {
        total += 1;
        let k = ((x - edges[0]) / width).floor();
        if k >= 0.0 && (k as usize) < BINS {
            counts[k as usize] += 1;
        } else {
            outside += 1;
        }
    }
    json!({
        "density": counts.iter().map(|&c| c as f64 / (total as f64 * width)).collect::<Vec<_>>(),
        "outside": outside as f64 / total as f64,
    })
}

fn column(runs: &[Vec<Vec<f64>>], index: usize) -> Vec<Vec<f64>> {
    runs.iter()
        .map(|chain| chain.iter().map(|x| x[index]).collect())
        .collect()
}

fn nuts_draws(runs: &[ChainRun], dimension: usize) -> Vec<Vec<Vec<f64>>> {
    runs.iter()
        .map(|run| {
            run.draws
                .iter()
                .map(|t| t.q[..dimension].to_vec())
                .collect()
        })
        .collect()
}

fn gibbs_draws(runs: &[GibbsChainRun]) -> Vec<Vec<Vec<f64>>> {
    runs.iter()
        .map(|run| run.draws.iter().map(|d| d.population.clone()).collect())
        .collect()
}

/// What each NUTS chain did, and the subject passes its sampling phase took.
fn nuts_run(runs: &[ChainRun], subjects: usize, seconds: f64) -> Value {
    let chains: Vec<Value> = runs
        .iter()
        .map(|run| {
            json!({
                "chain": run.chain,
                "step_size": run.step_size,
                "divergences": run.sampling.divergences,
                "warmup_divergences": run.warmup.divergences,
                "failed_transitions": run.sampling.failed_transitions(),
                "saturations": run.sampling.saturations,
                "mean_accept_stat": run.sampling.mean_accept_stat,
                "mean_depth": run.sampling.mean_depth,
                "leapfrog_steps": run.sampling.leapfrog_steps,
                "warmup_leapfrog_steps": run.warmup.leapfrog_steps,
                "e_bfmi": run.sampling.e_bfmi,
                "heuristic_failures": run.heuristic_failures,
            })
        })
        .collect();
    let steps: u64 = runs.iter().map(|r| r.sampling.leapfrog_steps).sum();
    json!({
        "chains": chains,
        "cost": {"kind": "gradient", "subject_passes": steps * subjects as u64},
        "wall_seconds": seconds,
    })
}

fn gibbs_run(runs: &[GibbsChainRun], subjects: usize, seconds: f64) -> Value {
    let chains: Vec<Value> = runs
        .iter()
        .map(|run| {
            let s = &run.sampling;
            json!({
                "chain": run.chain,
                "failed_proposals": s.failed(),
                "failures": run.failures.iter().map(|f| format!("{}: {}", f.block, f.message)).collect::<Vec<_>>(),
                "subject_kernels": s.subjects.iter().map(|k| json!({"proposed": k.proposed, "accepted": k.accepted})).collect::<Vec<_>>(),
                "omega_exact_draws": s.omega_exact_draws,
                "omega_walk": {"proposed": s.omega_walk.proposed, "accepted": s.omega_walk.accepted},
                "mean": {"proposed": s.mean.proposed, "accepted": s.mean.accepted},
                "walk": {"proposed": s.walk.proposed, "accepted": s.walk.accepted},
                "walk_scales": run.walk_scales.iter().map(|(l, s)| json!({"coordinate": l, "scale": s})).collect::<Vec<_>>(),
            })
        })
        .collect();
    let passes: usize = runs
        .iter()
        .map(|run| {
            let s = &run.sampling;
            s.subjects.iter().map(|k| k.proposed).sum::<usize>()
                + subjects * (s.mean.proposed + s.walk.proposed)
        })
        .sum();
    json!({
        "chains": chains,
        "cost": {"kind": "value", "subject_passes": passes},
        "wall_seconds": seconds,
    })
}

fn coordinates(
    labels: &[String],
    samplers: &[(&str, &[Vec<Vec<f64>>])],
    reference: Option<&[Vec<Vec<f64>>]>,
) -> Vec<Value> {
    labels
        .iter()
        .enumerate()
        .map(|(index, label)| {
            let shared = edges(&column(reference.unwrap_or(samplers[0].1), index));
            let mut entry = json!({"coordinate": label, "edges": shared});
            for (name, draws) in samplers {
                let chains = column(draws, index);
                let mut value = summary(&chains);
                value["histogram"] = histogram(&chains, &shared);
                entry[*name] = value;
            }
            if let Some(reference) = reference {
                let chains = column(reference, index);
                let mut value = summary(&chains);
                value["histogram"] = histogram(&chains, &shared);
                entry["marginal_random_walk"] = value;
            }
            entry
        })
        .collect()
}

fn exact_marginal(mode: Mode) -> Value {
    let schedules = mode.schedules();
    let plan = linear_gaussian::plan(linear_gaussian::LMM_MODEL);
    let (subjects, population) = linear_gaussian::lmm_data(30);
    let policy = RuntimePolicy::default();
    let prior = linear_gaussian_posterior::prior();
    let nuts_target = PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
    let gibbs_target =
        PosteriorTarget::new(&plan, &population, &policy, &prior, "metropolis-gibbs").unwrap();
    let dimension = nuts_target.population_dimension();
    let starts: Vec<Vec<f64>> = (0..CHAINS)
        .map(|c| {
            let mut x = nuts_target.start().unwrap();
            x[0] += 0.05 * c as f64;
            x
        })
        .collect();

    let clock = Instant::now();
    let nuts = run_chains(
        &nuts_target,
        &NutsSettings::default(),
        &schedule("exact-marginal/nuts", schedules.nuts),
        &starts,
        None,
    )
    .unwrap();
    let nuts_seconds = clock.elapsed().as_secs_f64();
    eprintln!("exact marginal: nuts {nuts_seconds:.1} s");

    let gibbs_starts: Vec<GibbsStart> = starts
        .iter()
        .map(|x| {
            let mut state = gibbs_target.start().unwrap();
            state[..dimension].copy_from_slice(&x[..dimension]);
            GibbsStart::of_state(&gibbs_target, &state).unwrap()
        })
        .collect();
    let clock = Instant::now();
    let gibbs = run_gibbs_chains(
        &gibbs_target,
        &GibbsSettings::default(),
        &schedule("exact-marginal/metropolis-gibbs", schedules.gibbs),
        &gibbs_starts,
        false,
        None,
    )
    .unwrap();
    let gibbs_seconds = clock.elapsed().as_secs_f64();
    eprintln!("exact marginal: metropolis-gibbs {gibbs_seconds:.1} s");

    let clock = Instant::now();
    let oracle = linear_gaussian_posterior::marginal_random_walk(&subjects, CHAINS);
    let oracle_seconds = clock.elapsed().as_secs_f64();

    let nuts_chains = nuts_draws(&nuts, dimension);
    let gibbs_chains = gibbs_draws(&gibbs);
    json!({
        "case": "linear-Gaussian model, 30 subjects, 5 records each",
        "data": {
            "times": linear_gaussian::TIMES,
            "y": subjects.iter().map(|s| s.y.clone()).collect::<Vec<_>>(),
            "truth": {"A": 10.0, "B": 0.5, "omega": [[1.0, 0.05], [0.05, 0.04]], "sigma": 0.3},
        },
        "prior": serde_json::to_value(&prior).unwrap(),
        "schedules": {
            "seed": 11,
            "chains": CHAINS,
            "nuts": {"warmup": schedules.nuts.0, "draws": schedules.nuts.1},
            "metropolis_gibbs": {"warmup": schedules.gibbs.0, "draws": schedules.gibbs.1},
            "marginal_random_walk": {"pilot": 20000, "adapted_from": 20000, "kept_from": 40000, "iterations": 140000},
        },
        "nuts_settings": serde_json::to_value(NutsSettings::default()).unwrap(),
        "nuts": nuts_run(&nuts, nuts_target.subjects(), nuts_seconds),
        "metropolis_gibbs": gibbs_run(&gibbs, gibbs_target.subjects(), gibbs_seconds),
        "marginal_random_walk": {"wall_seconds": oracle_seconds},
        "coordinates": coordinates(
            nuts_target.labels(),
            &[("nuts", &nuts_chains), ("metropolis_gibbs", &gibbs_chains)],
            Some(&oracle),
        ),
    })
}

fn oral(mode: Mode) -> Value {
    let schedules = mode.schedules();
    let plan = oral_posterior::plan_with(|_| {});
    let population = oral_posterior::population();
    let policy = RuntimePolicy::default();
    let prior = oral_posterior::full_prior();
    let nuts_target = PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
    let gibbs_target =
        PosteriorTarget::new(&plan, &population, &policy, &prior, "metropolis-gibbs").unwrap();
    let dimension = nuts_target.population_dimension();
    let base = oral_posterior::state(&nuts_target);
    let starts: Vec<Vec<f64>> = (0..CHAINS)
        .map(|c| {
            let mut x = base.clone();
            for value in x.iter_mut().take(dimension) {
                *value += 0.05 * c as f64;
            }
            x
        })
        .collect();
    let clock = Instant::now();
    let nuts = run_chains(
        &nuts_target,
        &NutsSettings::default(),
        &schedule("oral/nuts", schedules.oral_nuts),
        &starts,
        None,
    )
    .unwrap();
    let nuts_seconds = clock.elapsed().as_secs_f64();
    eprintln!("oral: nuts {nuts_seconds:.1} s");
    let gibbs_base = oral_posterior::state(&gibbs_target);
    let gibbs_starts: Vec<GibbsStart> = (0..CHAINS)
        .map(|c| {
            let mut x = gibbs_base.clone();
            for value in x.iter_mut().take(dimension) {
                *value += 0.05 * c as f64;
            }
            GibbsStart::of_state(&gibbs_target, &x).unwrap()
        })
        .collect();
    let clock = Instant::now();
    let gibbs = run_gibbs_chains(
        &gibbs_target,
        &GibbsSettings::default(),
        &schedule("oral/metropolis-gibbs", schedules.oral_gibbs),
        &gibbs_starts,
        false,
        None,
    )
    .unwrap();
    let gibbs_seconds = clock.elapsed().as_secs_f64();
    eprintln!("oral: metropolis-gibbs {gibbs_seconds:.1} s");
    let nuts_chains = nuts_draws(&nuts, dimension);
    let gibbs_chains = gibbs_draws(&gibbs);
    json!({
        "case": "one-compartment oral fixture, 2 subjects, 9 records",
        "prior": serde_json::to_value(&prior).unwrap(),
        "schedules": {
            "seed": 11,
            "chains": CHAINS,
            "nuts": {"warmup": schedules.oral_nuts.0, "draws": schedules.oral_nuts.1},
            "metropolis_gibbs": {"warmup": schedules.oral_gibbs.0, "draws": schedules.oral_gibbs.1},
        },
        "nuts": nuts_run(&nuts, nuts_target.subjects(), nuts_seconds),
        "metropolis_gibbs": gibbs_run(&gibbs, gibbs_target.subjects(), gibbs_seconds),
        "coordinates": coordinates(
            nuts_target.labels(),
            &[("nuts", &nuts_chains), ("metropolis_gibbs", &gibbs_chains)],
            None,
        ),
    })
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let mode = match arguments
        .windows(2)
        .find(|w| w[0] == "--mode")
        .map(|w| w[1].as_str())
    {
        Some("smoke") => Mode::Smoke,
        Some("full") => Mode::Full,
        _ => panic!("usage: posterior_sampling_evidence --mode smoke|full"),
    };
    let mut report = json!({
        "issue": 304,
        "mode": if mode == Mode::Full { "full" } else { "smoke" },
    });
    if mode == Mode::Full {
        evidence_provenance::stamp(&mut report, &root());
    }
    report["exact_marginal"] = exact_marginal(mode);
    if mode == Mode::Full {
        report["oral"] = oral(mode);
    }
    let dir = root().join("validation/posterior_sampling/reports");
    std::fs::create_dir_all(&dir).unwrap();
    let name = if mode == Mode::Full {
        "evidence.json"
    } else {
        "evidence_smoke.json"
    };
    let mut bytes = serde_json::to_vec_pretty(&report).unwrap();
    bytes.push(b'\n');
    std::fs::write(dir.join(name), bytes).unwrap();
    println!("wrote validation/posterior_sampling/reports/{name}");
}
