//! Shared toy scenario and exact nested Gauss-Hermite oracle for issue #81 axis 1's group-hub
//! feasibility spikes (`nested_group_hub_spike.rs`'s RQ2 joint-MAP spike and
//! `nested_group_hub_profiled_spike.rs`'s phase 4a profiled-Laplace spike). Both spikes check a
//! different estimator against the *exact same* generated data and the *same* ground truth, so
//! the generator, the per-subject data likelihood, and the exact oracle live here once rather
//! than being duplicated or (worse) subtly diverging between the two files.
//!
//! Neither spike touches `mantra.model-package`, `compile()`, or any production fit path — this
//! module doesn't either. See `validation/nested_random_effects/README.md` for how this evidence
//! feeds the Stage 1 decision gate and the phase 4a decision on the group-hub production path.

#![allow(dead_code)]

use mantra_model::gauss_hermite::nodes_and_weights;

pub const DOSE: f64 = 100.0;
pub const VOLUME: f64 = 10.0;
pub const SAMPLE_TIMES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
pub const SIGMA_PROP: f64 = 0.10;

pub const N_GROUPS: usize = 4;
pub const SUBJECTS_PER_GROUP: usize = 3;
pub const N_SUBJECTS: usize = N_GROUPS * SUBJECTS_PER_GROUP;

pub const TRUE_CL_POP: f64 = 5.0;
pub const TRUE_OMEGA_G: f64 = 0.30;
pub const TRUE_OMEGA_S: f64 = 0.20;

pub const QUAD_ORDER: usize = 21;

/// A plain xorshift + Box-Muller generator, so the draws owe nothing to MANTRA's own simulator —
/// same convention as `crates/mantra-engine/tests/mbma_order_statistic_summary.rs`.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

pub fn one_compartment_bolus(cl: f64, t: f64) -> f64 {
    (DOSE / VOLUME) * (-(cl / VOLUME) * t).exp()
}

pub struct SubjectData {
    pub group: usize,
    pub observations: [f64; SAMPLE_TIMES.len()],
}

pub fn generate_population(rng: &mut Rng) -> Vec<SubjectData> {
    let mut subjects = Vec::with_capacity(N_SUBJECTS);
    for group in 0..N_GROUPS {
        let kappa_g = TRUE_OMEGA_G * rng.normal();
        for _ in 0..SUBJECTS_PER_GROUP {
            let eta_i = TRUE_OMEGA_S * rng.normal();
            let cl_i = TRUE_CL_POP * (kappa_g + eta_i).exp();
            let mut observations = [0.0; SAMPLE_TIMES.len()];
            for (slot, &t) in SAMPLE_TIMES.iter().enumerate() {
                let pred = one_compartment_bolus(cl_i, t);
                observations[slot] = pred * (1.0 + SIGMA_PROP * rng.normal());
            }
            subjects.push(SubjectData {
                group,
                observations,
            });
        }
    }
    subjects
}

/// `-ln p(subject's observations | cl_i)` under the fixed proportional-normal residual, i.e. the
/// per-subject conditional data NLL at one trial clearance `cl_i` (not yet integrating over
/// `eta_i`).
pub fn subject_data_nll(subject: &SubjectData, cl_i: f64) -> f64 {
    let mut nll = 0.0;
    for (slot, &t) in SAMPLE_TIMES.iter().enumerate() {
        // Floored, not left to underflow to a hard zero: an absurdly large trial `cl_i` (which
        // the quadrature tails and either estimator's own search both visit transiently) would
        // otherwise drive `pred` to exactly 0.0, making `sd.ln() = -inf` collide with the
        // residual term's `+inf` into a `NaN` that silently poisons every sum built from it,
        // rather than the large-but-finite "bad fit" penalty this floor makes it instead.
        let pred = one_compartment_bolus(cl_i, t).max(1e-12);
        let sd = SIGMA_PROP * pred;
        let resid = (subject.observations[slot] - pred) / sd;
        nll += 0.5 * resid * resid + sd.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln();
    }
    nll
}

/// `ln integral_eta p(data_i | cl_pop, kappa_g, eta) p(eta) d(eta)` via Gauss-Hermite, reusing
/// the production Golub-Welsch nodes.
pub fn subject_log_marginal_given_kappa(
    subject: &SubjectData,
    cl_pop: f64,
    kappa_g: f64,
    omega_s: f64,
    nodes: &[mantra_model::gauss_hermite::GaussHermiteNode],
) -> f64 {
    let log_terms: Vec<f64> = nodes
        .iter()
        .map(|node| {
            let eta = std::f64::consts::SQRT_2 * omega_s * node.node;
            let cl_i = cl_pop * (kappa_g + eta).exp();
            node.weight.ln() - subject_data_nll(subject, cl_i)
        })
        .collect();
    log_sum_exp(&log_terms)
}

pub fn log_sum_exp(terms: &[f64]) -> f64 {
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return f64::NEG_INFINITY;
    }
    max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln()
}

/// The exact (up to quadrature order) population marginal NLL: `-sum_g ln integral_kappa
/// [prod_i integral_eta p(data_i | ...) p(eta)] p(kappa) d(kappa)`.
pub fn marginal_nll(subjects: &[SubjectData], cl_pop: f64, omega_g: f64, omega_s: f64) -> f64 {
    let outer = nodes_and_weights(QUAD_ORDER).expect("valid quadrature order");
    let inner = nodes_and_weights(QUAD_ORDER).expect("valid quadrature order");
    let mut total = 0.0;
    for group in 0..N_GROUPS {
        let members: Vec<&SubjectData> = subjects.iter().filter(|s| s.group == group).collect();
        let log_terms: Vec<f64> = outer
            .iter()
            .map(|node| {
                let kappa_g = std::f64::consts::SQRT_2 * omega_g * node.node;
                let log_group_given_kappa: f64 = members
                    .iter()
                    .map(|subject| {
                        subject_log_marginal_given_kappa(subject, cl_pop, kappa_g, omega_s, &inner)
                    })
                    .sum();
                node.weight.ln() + log_group_given_kappa
            })
            .collect();
        total -= log_sum_exp(&log_terms);
    }
    total
}

/// One-dimensional golden-section minimization on `[lo, hi]`.
pub fn golden_section(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64, iterations: usize) -> f64 {
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iterations {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = f(d);
        }
    }
    0.5 * (lo + hi)
}

/// Coordinate-wise refinement of the marginal NLL's minimizer over `(log cl_pop, log omega_g, log
/// omega_s)`: a few rounds of per-coordinate golden section, each round narrowing around the
/// previous round's optimum. Simple and robust for a smooth 3-parameter objective; not claimed to
/// be a general-purpose optimizer.
pub fn oracle_estimate(subjects: &[SubjectData]) -> (f64, f64, f64) {
    let mut log_cl = TRUE_CL_POP.ln() + 0.3;
    let mut log_og = TRUE_OMEGA_G.ln() + 0.3;
    let mut log_os = TRUE_OMEGA_S.ln() - 0.3;
    for round in 0..6 {
        let half_width = 0.6 / (round as f64 + 1.0);
        log_cl = golden_section(
            log_cl - half_width,
            log_cl + half_width,
            |x| marginal_nll(subjects, x.exp(), log_og.exp(), log_os.exp()),
            40,
        );
        log_og = golden_section(
            log_og - half_width,
            log_og + half_width,
            |x| marginal_nll(subjects, log_cl.exp(), x.exp(), log_os.exp()),
            40,
        );
        log_os = golden_section(
            log_os - half_width,
            log_os + half_width,
            |x| marginal_nll(subjects, log_cl.exp(), log_og.exp(), x.exp()),
            40,
        );
    }
    (log_cl.exp(), log_og.exp(), log_os.exp())
}
