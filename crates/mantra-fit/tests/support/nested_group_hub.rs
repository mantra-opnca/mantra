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
use mantra_types::math;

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
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

pub fn one_compartment_bolus(cl: f64, t: f64) -> f64 {
    (DOSE / VOLUME) * math::exp(-(cl / VOLUME) * t)
}

pub struct SubjectData {
    pub group: usize,
    pub observations: [f64; SAMPLE_TIMES.len()],
}

pub fn generate_population(rng: &mut Rng) -> Vec<SubjectData> {
    generate_population_sized(rng, N_GROUPS, SUBJECTS_PER_GROUP)
}

/// Same generator as `generate_population`, but with the group/subject counts as real parameters
/// instead of reading `N_GROUPS`/`SUBJECTS_PER_GROUP` — the group-count scaling spike
/// (`nested_group_hub_scaling_evidence.rs`) sweeps `n_groups`; `generate_population` stays a
/// one-line wrapper over this so the two existing fixed-`N_GROUPS` spikes need zero edits.
pub fn generate_population_sized(
    rng: &mut Rng,
    n_groups: usize,
    subjects_per_group: usize,
) -> Vec<SubjectData> {
    let mut subjects = Vec::with_capacity(n_groups * subjects_per_group);
    for group in 0..n_groups {
        let kappa_g = TRUE_OMEGA_G * rng.normal();
        for _ in 0..subjects_per_group {
            let eta_i = TRUE_OMEGA_S * rng.normal();
            let cl_i = TRUE_CL_POP * math::exp(kappa_g + eta_i);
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

/// `-ln p(observations | cl_i)` under the fixed proportional-normal residual, i.e. the
/// conditional data NLL at one trial clearance `cl_i` (not yet integrating over `eta_i`). Shared
/// by both the 2-tier (`SubjectData`) and 3-tier (`SubjectData3`, issue #81 axis 1 item D1) toys,
/// which differ only in how many nested random-effect levels feed `cl_i`, never in the data
/// likelihood itself.
fn data_nll(observations: &[f64; SAMPLE_TIMES.len()], cl_i: f64) -> f64 {
    let mut nll = 0.0;
    for (slot, &t) in SAMPLE_TIMES.iter().enumerate() {
        // Floored, not left to underflow to a hard zero: an absurdly large trial `cl_i` (which
        // the quadrature tails and either estimator's own search both visit transiently) would
        // otherwise drive `pred` to exactly 0.0, making `sd.ln() = -inf` collide with the
        // residual term's `+inf` into a `NaN` that silently poisons every sum built from it,
        // rather than the large-but-finite "bad fit" penalty this floor makes it instead.
        let pred = one_compartment_bolus(cl_i, t).max(1e-12);
        let sd = SIGMA_PROP * pred;
        let resid = (observations[slot] - pred) / sd;
        nll += 0.5 * resid * resid + math::ln(sd) + 0.5 * math::ln(2.0 * std::f64::consts::PI);
    }
    nll
}

/// `-ln p(subject's observations | cl_i)` under the fixed proportional-normal residual, i.e. the
/// per-subject conditional data NLL at one trial clearance `cl_i` (not yet integrating over
/// `eta_i`).
pub fn subject_data_nll(subject: &SubjectData, cl_i: f64) -> f64 {
    data_nll(&subject.observations, cl_i)
}

/// `ln integral_eta p(data | cl_pop, kappa, eta) p(eta) d(eta)` via Gauss-Hermite, reusing the
/// production Golub-Welsch nodes. `kappa` is whatever sum of outer random effects (a 2-tier
/// `kappa_g` or a 3-tier `kappa_study + kappa_site`) already shifted `cl_i`'s log-mean — this
/// helper only ever sees their sum, never the individual terms.
fn subject_log_marginal_given_kappa_obs(
    observations: &[f64; SAMPLE_TIMES.len()],
    cl_pop: f64,
    kappa: f64,
    omega_s: f64,
    nodes: &[mantra_model::gauss_hermite::GaussHermiteNode],
) -> f64 {
    let log_terms: Vec<f64> = nodes
        .iter()
        .map(|node| {
            let eta = std::f64::consts::SQRT_2 * omega_s * node.node;
            let cl_i = cl_pop * math::exp(kappa + eta);
            math::ln(node.weight) - data_nll(observations, cl_i)
        })
        .collect();
    log_sum_exp(&log_terms)
}

pub fn subject_log_marginal_given_kappa(
    subject: &SubjectData,
    cl_pop: f64,
    kappa_g: f64,
    omega_s: f64,
    nodes: &[mantra_model::gauss_hermite::GaussHermiteNode],
) -> f64 {
    subject_log_marginal_given_kappa_obs(&subject.observations, cl_pop, kappa_g, omega_s, nodes)
}

pub fn log_sum_exp(terms: &[f64]) -> f64 {
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return f64::NEG_INFINITY;
    }
    max + math::ln(terms.iter().map(|t| math::exp(t - max)).sum::<f64>())
}

/// The exact (up to quadrature order) population marginal NLL: `-sum_g ln integral_kappa
/// [prod_i integral_eta p(data_i | ...) p(eta)] p(kappa) d(kappa)`.
pub fn marginal_nll(subjects: &[SubjectData], cl_pop: f64, omega_g: f64, omega_s: f64) -> f64 {
    marginal_nll_sized(subjects, N_GROUPS, cl_pop, omega_g, omega_s)
}

/// Same oracle NLL as `marginal_nll`, with the group count as a real parameter instead of reading
/// `N_GROUPS` — group membership itself is already carried on `SubjectData::group`, so nothing
/// else needs a count parameter.
pub fn marginal_nll_sized(
    subjects: &[SubjectData],
    n_groups: usize,
    cl_pop: f64,
    omega_g: f64,
    omega_s: f64,
) -> f64 {
    let outer = nodes_and_weights(QUAD_ORDER).expect("valid quadrature order");
    let inner = nodes_and_weights(QUAD_ORDER).expect("valid quadrature order");
    let mut total = 0.0;
    for group in 0..n_groups {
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
                math::ln(node.weight) + log_group_given_kappa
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
    oracle_estimate_sized(subjects, N_GROUPS)
}

/// Same coordinate-wise refinement as `oracle_estimate`, with the group count as a real parameter.
pub fn oracle_estimate_sized(subjects: &[SubjectData], n_groups: usize) -> (f64, f64, f64) {
    let mut log_cl = math::ln(TRUE_CL_POP) + 0.3;
    let mut log_og = math::ln(TRUE_OMEGA_G) + 0.3;
    let mut log_os = math::ln(TRUE_OMEGA_S) - 0.3;
    for round in 0..6 {
        let half_width = 0.6 / (round as f64 + 1.0);
        log_cl = golden_section(
            log_cl - half_width,
            log_cl + half_width,
            |x| {
                marginal_nll_sized(
                    subjects,
                    n_groups,
                    math::exp(x),
                    math::exp(log_og),
                    math::exp(log_os),
                )
            },
            40,
        );
        log_og = golden_section(
            log_og - half_width,
            log_og + half_width,
            |x| {
                marginal_nll_sized(
                    subjects,
                    n_groups,
                    math::exp(log_cl),
                    math::exp(x),
                    math::exp(log_os),
                )
            },
            40,
        );
        log_os = golden_section(
            log_os - half_width,
            log_os + half_width,
            |x| {
                marginal_nll_sized(
                    subjects,
                    n_groups,
                    math::exp(log_cl),
                    math::exp(log_og),
                    math::exp(x),
                )
            },
            40,
        );
    }
    (math::exp(log_cl), math::exp(log_og), math::exp(log_os))
}

// --- Phase 4a's profiled two-level (subject-then-group) nested Laplace estimator, shared with
// the group-count scaling spike (`nested_group_hub_scaling_evidence.rs`). Moved here from
// `nested_group_hub_profiled_spike.rs` (which keeps a same-signature `profiled_laplace_estimate`
// wrapper calling `profiled_laplace_estimate_sized(subjects, N_GROUPS)`, so its own test body is
// unedited) once the scaling spike needed to call it at group counts other than `N_GROUPS`. See
// that spike's own module doc for the full derivation (inner subject profile, outer group
// profile, the dropped-constant cancellation) — this is a relocation, not a rewrite.

/// Finite-difference second derivative of a scalar function at `x`, central difference of central
/// differences of a nearby step — matches `nested_group_hub_spike.rs::numerical_hessian` exactly,
/// but for a scalar (this module never needs the multi-dimensional case).
pub fn second_derivative(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
}

/// The inner profile: for a fixed `kappa_g` and `theta`, minimizes
/// `q(eta) = subject_data_nll(cl_pop * exp(kappa_g + eta)) + 0.5*(eta/omega_s)^2 + omega_s.ln()`
/// over `eta`, returning `(eta_hat, q(eta_hat))`.
pub fn inner_profile(subject: &SubjectData, cl_pop: f64, kappa_g: f64, omega_s: f64) -> (f64, f64) {
    let q = |eta: f64| {
        let cl_i = cl_pop * math::exp(kappa_g + eta);
        subject_data_nll(subject, cl_i) + 0.5 * (eta / omega_s).powi(2) + math::ln(omega_s)
    };
    let eta_hat = golden_section(-3.0, 3.0, q, 80);
    (eta_hat, q(eta_hat))
}

/// A subject's Laplace-approximated `L_i(kappa_g)`: the inner profile's value plus the
/// log-determinant correction from the second derivative of `q` at its own minimizer.
pub fn subject_laplace_given_kappa(
    subject: &SubjectData,
    cl_pop: f64,
    kappa_g: f64,
    omega_s: f64,
) -> f64 {
    let (eta_hat, q_at_hat) = inner_profile(subject, cl_pop, kappa_g, omega_s);
    let q = |eta: f64| {
        let cl_i = cl_pop * math::exp(kappa_g + eta);
        subject_data_nll(subject, cl_i) + 0.5 * (eta / omega_s).powi(2) + math::ln(omega_s)
    };
    let h_i = second_derivative(q, eta_hat, 1e-3).max(1e-8);
    q_at_hat + 0.5 * math::ln(h_i)
}

/// The outer profile: for a fixed `theta`, minimizes `G(kappa_g) = sum_i L_i(kappa_g) +
/// 0.5*(kappa_g/omega_g)^2 + omega_g.ln()` over the group's own members, returning the group's
/// Laplace-approximated contribution to the population NLL.
pub fn group_laplace_contribution(
    members: &[&SubjectData],
    cl_pop: f64,
    omega_g: f64,
    omega_s: f64,
) -> f64 {
    let big_g = |kappa_g: f64| {
        let inner_sum: f64 = members
            .iter()
            .map(|subject| subject_laplace_given_kappa(subject, cl_pop, kappa_g, omega_s))
            .sum();
        inner_sum + 0.5 * (kappa_g / omega_g).powi(2) + math::ln(omega_g)
    };
    let kappa_g_hat = golden_section(-3.0, 3.0, big_g, 80);
    let h_outer = second_derivative(big_g, kappa_g_hat, 1e-2).max(1e-8);
    big_g(kappa_g_hat) + 0.5 * math::ln(h_outer)
}

/// The doubly-nested profiled-Laplace population NLL(theta), summed over every group.
pub fn profiled_population_nll_sized(
    subjects: &[SubjectData],
    n_groups: usize,
    cl_pop: f64,
    omega_g: f64,
    omega_s: f64,
) -> f64 {
    let mut total = 0.0;
    for group in 0..n_groups {
        let members: Vec<&SubjectData> = subjects.iter().filter(|s| s.group == group).collect();
        total += group_laplace_contribution(&members, cl_pop, omega_g, omega_s);
    }
    total
}

/// Coordinate-wise golden-section refinement of `theta = (cl_pop, omega_g, omega_s)` against the
/// profiled-Laplace population NLL — same refinement pattern `oracle_estimate_sized` uses for the
/// exact marginal, applied to this estimator's own (approximate) objective instead.
pub fn profiled_laplace_estimate_sized(
    subjects: &[SubjectData],
    n_groups: usize,
) -> (f64, f64, f64) {
    let mut log_cl = math::ln(TRUE_CL_POP) + 0.3;
    let mut log_og = math::ln(TRUE_OMEGA_G) + 0.3;
    let mut log_os = math::ln(TRUE_OMEGA_S) - 0.3;
    for round in 0..6 {
        let half_width = 0.6 / (round as f64 + 1.0);
        log_cl = golden_section(
            log_cl - half_width,
            log_cl + half_width,
            |x| {
                profiled_population_nll_sized(
                    subjects,
                    n_groups,
                    math::exp(x),
                    math::exp(log_og),
                    math::exp(log_os),
                )
            },
            40,
        );
        log_og = golden_section(
            log_og - half_width,
            log_og + half_width,
            |x| {
                profiled_population_nll_sized(
                    subjects,
                    n_groups,
                    math::exp(log_cl),
                    math::exp(x),
                    math::exp(log_os),
                )
            },
            40,
        );
        log_os = golden_section(
            log_os - half_width,
            log_os + half_width,
            |x| {
                profiled_population_nll_sized(
                    subjects,
                    n_groups,
                    math::exp(log_cl),
                    math::exp(log_og),
                    math::exp(x),
                )
            },
            40,
        );
    }
    (math::exp(log_cl), math::exp(log_og), math::exp(log_os))
}

// --- Issue #81 axis 1 item D1: a multi-tier depth spike, one nested random-effect level deeper
// than everything above (subject `eta` -> site `kappa_site` -> study `kappa_study`, three latent
// levels total, two group tiers above subject). `RandomEffectLevel::Group`'s own `parent` chain
// already compiles at any depth; only `group_membership::require_single_group_tier` blocks a
// chain deeper than one tier from reaching a production population-objective/information/fit
// path, because (per that function's own doc comment) "nothing has characterized a third level's
// own bias behavior" — this section is exactly that characterization. Mirrors the 2-tier toy
// above (same per-subject data likelihood, same Gauss-Hermite nodes, same golden-section
// refinement pattern) one level deeper; the 2-tier types/functions above are untouched.

/// Deliberately smaller than the 2-tier toy's `N_GROUPS`/`SUBJECTS_PER_GROUP`/`QUAD_ORDER`: a
/// third nested quadrature multiplies the oracle's per-call cost by roughly
/// `N_SITES_PER_STUDY * QUAD_ORDER_3TIER`, and the coordinate-wise refinement now has a fourth
/// parameter to sweep, so both the toy's population size and the quadrature order are trimmed to
/// keep this spike's own tests fast under `just check`'s debug-profile `cargo test --workspace`
/// (no `--release`).
pub const N_STUDIES: usize = 3;
pub const N_SITES_PER_STUDY: usize = 4;
pub const N_SUBJECTS_PER_SITE: usize = 4;

pub const TRUE_OMEGA_STUDY: f64 = 0.30;
pub const TRUE_OMEGA_SITE: f64 = 0.25;
// TRUE_CL_POP and TRUE_OMEGA_S (the innermost, subject-level SD) are reused unchanged from the
// 2-tier toy above — the data likelihood and the subject tier are identical; only the number of
// random-effect levels feeding `cl_i`'s log-mean changes.

pub const QUAD_ORDER_3TIER: usize = 15;

pub struct SubjectData3 {
    /// Which study this subject's site belongs to (redundant with `site` given `site`'s own
    /// stride, but kept explicit so callers never have to recompute it from a site index).
    pub study: usize,
    /// Global site index (`0..n_studies * n_sites_per_study`), not reset per study.
    pub site: usize,
    pub observations: [f64; SAMPLE_TIMES.len()],
}

pub fn generate_population_3tier(rng: &mut Rng) -> Vec<SubjectData3> {
    generate_population_3tier_sized(rng, N_STUDIES, N_SITES_PER_STUDY, N_SUBJECTS_PER_SITE)
}

/// Same generator shape as `generate_population_sized`, one level deeper: draws one
/// `kappa_study` per study, one `kappa_site` per site nested in it, then one `eta_i` per subject,
/// with `cl_i = TRUE_CL_POP * exp(kappa_study + kappa_site + eta_i)`.
pub fn generate_population_3tier_sized(
    rng: &mut Rng,
    n_studies: usize,
    n_sites_per_study: usize,
    n_subjects_per_site: usize,
) -> Vec<SubjectData3> {
    let mut subjects = Vec::with_capacity(n_studies * n_sites_per_study * n_subjects_per_site);
    for study in 0..n_studies {
        let kappa_study = TRUE_OMEGA_STUDY * rng.normal();
        for site_in_study in 0..n_sites_per_study {
            let site = study * n_sites_per_study + site_in_study;
            let kappa_site = TRUE_OMEGA_SITE * rng.normal();
            for _ in 0..n_subjects_per_site {
                let eta_i = TRUE_OMEGA_S * rng.normal();
                let cl_i = TRUE_CL_POP * math::exp(kappa_study + kappa_site + eta_i);
                let mut observations = [0.0; SAMPLE_TIMES.len()];
                for (slot, &t) in SAMPLE_TIMES.iter().enumerate() {
                    let pred = one_compartment_bolus(cl_i, t);
                    observations[slot] = pred * (1.0 + SIGMA_PROP * rng.normal());
                }
                subjects.push(SubjectData3 {
                    study,
                    site,
                    observations,
                });
            }
        }
    }
    subjects
}

/// The exact (up to quadrature order) 3-tier population marginal NLL: triple-nested 1D
/// Gauss-Hermite (study outer -> site middle -> subject inner), the mechanical generalization of
/// `marginal_nll_sized` one level. Still linear cost per level (conditional independence
/// factorizes each integral), not a tensor-product grid: cost is `O(n_studies * quad *
/// n_sites_per_study * quad * n_subjects_per_site * quad)`, cubic in `quad` but linear in every
/// population count.
#[allow(clippy::too_many_arguments)]
pub fn marginal_nll_3tier_sized(
    subjects: &[SubjectData3],
    n_studies: usize,
    n_sites_per_study: usize,
    cl_pop: f64,
    omega_study: f64,
    omega_site: f64,
    omega_subject: f64,
) -> f64 {
    let outer = nodes_and_weights(QUAD_ORDER_3TIER).expect("valid quadrature order");
    let middle = nodes_and_weights(QUAD_ORDER_3TIER).expect("valid quadrature order");
    let inner = nodes_and_weights(QUAD_ORDER_3TIER).expect("valid quadrature order");
    let mut total = 0.0;
    for study in 0..n_studies {
        let sites: Vec<usize> = (0..n_sites_per_study)
            .map(|s| study * n_sites_per_study + s)
            .collect();
        let log_terms_study: Vec<f64> = outer
            .iter()
            .map(|study_node| {
                let kappa_study = std::f64::consts::SQRT_2 * omega_study * study_node.node;
                let log_study_given_kappa_study: f64 = sites
                    .iter()
                    .map(|&site| {
                        let members: Vec<&SubjectData3> =
                            subjects.iter().filter(|s| s.site == site).collect();
                        let log_terms_site: Vec<f64> = middle
                            .iter()
                            .map(|site_node| {
                                let kappa_site =
                                    std::f64::consts::SQRT_2 * omega_site * site_node.node;
                                let log_site_given_kappas: f64 = members
                                    .iter()
                                    .map(|subject| {
                                        subject_log_marginal_given_kappa_obs(
                                            &subject.observations,
                                            cl_pop,
                                            kappa_study + kappa_site,
                                            omega_subject,
                                            &inner,
                                        )
                                    })
                                    .sum();
                                math::ln(site_node.weight) + log_site_given_kappas
                            })
                            .collect();
                        log_sum_exp(&log_terms_site)
                    })
                    .sum();
                math::ln(study_node.weight) + log_study_given_kappa_study
            })
            .collect();
        total -= log_sum_exp(&log_terms_study);
    }
    total
}

/// Coordinate-wise golden-section refinement of `(cl_pop, omega_study, omega_site,
/// omega_subject)` against the exact 3-tier marginal NLL, one more coordinate than
/// `oracle_estimate_sized`'s own 3-parameter refinement.
pub fn oracle_estimate_3tier_sized(
    subjects: &[SubjectData3],
    n_studies: usize,
    n_sites_per_study: usize,
) -> (f64, f64, f64, f64) {
    let mut log_cl = math::ln(TRUE_CL_POP) + 0.3;
    let mut log_ot = math::ln(TRUE_OMEGA_STUDY) + 0.3;
    let mut log_oi = math::ln(TRUE_OMEGA_SITE) - 0.2;
    let mut log_os = math::ln(TRUE_OMEGA_S) - 0.3;
    for round in 0..6 {
        let half_width = 0.6 / (round as f64 + 1.0);
        log_cl = golden_section(
            log_cl - half_width,
            log_cl + half_width,
            |x| {
                marginal_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(x),
                    math::exp(log_ot),
                    math::exp(log_oi),
                    math::exp(log_os),
                )
            },
            15,
        );
        log_ot = golden_section(
            log_ot - half_width,
            log_ot + half_width,
            |x| {
                marginal_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(log_cl),
                    math::exp(x),
                    math::exp(log_oi),
                    math::exp(log_os),
                )
            },
            15,
        );
        log_oi = golden_section(
            log_oi - half_width,
            log_oi + half_width,
            |x| {
                marginal_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(log_cl),
                    math::exp(log_ot),
                    math::exp(x),
                    math::exp(log_os),
                )
            },
            15,
        );
        log_os = golden_section(
            log_os - half_width,
            log_os + half_width,
            |x| {
                marginal_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(log_cl),
                    math::exp(log_ot),
                    math::exp(log_oi),
                    math::exp(x),
                )
            },
            15,
        );
    }
    (
        math::exp(log_cl),
        math::exp(log_ot),
        math::exp(log_oi),
        math::exp(log_os),
    )
}

/// The 3-tier inner profile: [`inner_profile`]'s own sibling for `SubjectData3`, taking the
/// combined outer shift `kappa = kappa_study + kappa_site` (this level never needs the individual
/// terms, only their sum, exactly like [`subject_log_marginal_given_kappa_obs`]).
fn inner_profile3(subject: &SubjectData3, cl_pop: f64, kappa: f64, omega_s: f64) -> (f64, f64) {
    let q = |eta: f64| {
        let cl_i = cl_pop * math::exp(kappa + eta);
        data_nll(&subject.observations, cl_i) + 0.5 * (eta / omega_s).powi(2) + math::ln(omega_s)
    };
    let eta_hat = golden_section(-3.0, 3.0, q, 20);
    (eta_hat, q(eta_hat))
}

/// [`subject_laplace_given_kappa`]'s own sibling for `SubjectData3`.
fn subject_laplace_given_kappa3(
    subject: &SubjectData3,
    cl_pop: f64,
    kappa: f64,
    omega_s: f64,
) -> f64 {
    let (eta_hat, q_at_hat) = inner_profile3(subject, cl_pop, kappa, omega_s);
    let q = |eta: f64| {
        let cl_i = cl_pop * math::exp(kappa + eta);
        data_nll(&subject.observations, cl_i) + 0.5 * (eta / omega_s).powi(2) + math::ln(omega_s)
    };
    let h_i = second_derivative(q, eta_hat, 1e-3).max(1e-8);
    q_at_hat + 0.5 * math::ln(h_i)
}

/// The site-level (middle) profile: [`group_laplace_contribution`]'s own sibling one level
/// shallower than the study level — profiles `kappa_site` over the site's own members' subject
/// Laplace terms (each already a function of `kappa_study + kappa_site`), given a trial
/// `kappa_study` from the outer (study) profile.
fn site_laplace_contribution(
    members: &[&SubjectData3],
    cl_pop: f64,
    kappa_study: f64,
    omega_site: f64,
    omega_subject: f64,
) -> f64 {
    let big_g_site = |kappa_site: f64| {
        let inner_sum: f64 = members
            .iter()
            .map(|subject| {
                subject_laplace_given_kappa3(
                    subject,
                    cl_pop,
                    kappa_study + kappa_site,
                    omega_subject,
                )
            })
            .sum();
        inner_sum + 0.5 * (kappa_site / omega_site).powi(2) + math::ln(omega_site)
    };
    let kappa_site_hat = golden_section(-3.0, 3.0, big_g_site, 20);
    let h_site = second_derivative(big_g_site, kappa_site_hat, 1e-2).max(1e-8);
    big_g_site(kappa_site_hat) + 0.5 * math::ln(h_site)
}

/// The study-level (outer) profile: profiles `kappa_study` over its sites' own
/// [`site_laplace_contribution`]s — Laplace-on-Laplace-on-Laplace, the mechanical extension of
/// [`group_laplace_contribution`]'s pattern one level up.
fn study_laplace_contribution(
    subjects: &[SubjectData3],
    sites: &[usize],
    cl_pop: f64,
    omega_study: f64,
    omega_site: f64,
    omega_subject: f64,
) -> f64 {
    let big_g_study = |kappa_study: f64| {
        let inner_sum: f64 = sites
            .iter()
            .map(|&site| {
                let members: Vec<&SubjectData3> =
                    subjects.iter().filter(|s| s.site == site).collect();
                site_laplace_contribution(&members, cl_pop, kappa_study, omega_site, omega_subject)
            })
            .sum();
        inner_sum + 0.5 * (kappa_study / omega_study).powi(2) + math::ln(omega_study)
    };
    let kappa_study_hat = golden_section(-3.0, 3.0, big_g_study, 20);
    let h_study = second_derivative(big_g_study, kappa_study_hat, 1e-2).max(1e-8);
    big_g_study(kappa_study_hat) + 0.5 * math::ln(h_study)
}

/// The triply-nested profiled-Laplace population NLL(theta), summed over every study.
pub fn profiled_population_nll_3tier_sized(
    subjects: &[SubjectData3],
    n_studies: usize,
    n_sites_per_study: usize,
    cl_pop: f64,
    omega_study: f64,
    omega_site: f64,
    omega_subject: f64,
) -> f64 {
    let mut total = 0.0;
    for study in 0..n_studies {
        let sites: Vec<usize> = (0..n_sites_per_study)
            .map(|s| study * n_sites_per_study + s)
            .collect();
        total += study_laplace_contribution(
            subjects,
            &sites,
            cl_pop,
            omega_study,
            omega_site,
            omega_subject,
        );
    }
    total
}

/// Coordinate-wise golden-section refinement of `(cl_pop, omega_study, omega_site,
/// omega_subject)` against the triply-nested profiled-Laplace population NLL — same refinement
/// pattern `oracle_estimate_3tier_sized` uses for the exact marginal, applied to this estimator's
/// own (approximate) objective instead.
pub fn profiled_laplace_estimate_3tier_sized(
    subjects: &[SubjectData3],
    n_studies: usize,
    n_sites_per_study: usize,
) -> (f64, f64, f64, f64) {
    let mut log_cl = math::ln(TRUE_CL_POP) + 0.3;
    let mut log_ot = math::ln(TRUE_OMEGA_STUDY) + 0.3;
    let mut log_oi = math::ln(TRUE_OMEGA_SITE) - 0.2;
    let mut log_os = math::ln(TRUE_OMEGA_S) - 0.3;
    for round in 0..6 {
        let half_width = 0.6 / (round as f64 + 1.0);
        log_cl = golden_section(
            log_cl - half_width,
            log_cl + half_width,
            |x| {
                profiled_population_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(x),
                    math::exp(log_ot),
                    math::exp(log_oi),
                    math::exp(log_os),
                )
            },
            25,
        );
        log_ot = golden_section(
            log_ot - half_width,
            log_ot + half_width,
            |x| {
                profiled_population_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(log_cl),
                    math::exp(x),
                    math::exp(log_oi),
                    math::exp(log_os),
                )
            },
            25,
        );
        log_oi = golden_section(
            log_oi - half_width,
            log_oi + half_width,
            |x| {
                profiled_population_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(log_cl),
                    math::exp(log_ot),
                    math::exp(x),
                    math::exp(log_os),
                )
            },
            25,
        );
        log_os = golden_section(
            log_os - half_width,
            log_os + half_width,
            |x| {
                profiled_population_nll_3tier_sized(
                    subjects,
                    n_studies,
                    n_sites_per_study,
                    math::exp(log_cl),
                    math::exp(log_ot),
                    math::exp(log_oi),
                    math::exp(x),
                )
            },
            25,
        );
    }
    (
        math::exp(log_cl),
        math::exp(log_ot),
        math::exp(log_oi),
        math::exp(log_os),
    )
}
