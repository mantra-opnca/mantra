//! Issue #81, Stage 2b phase 4a: does a *profiled* (default-`Rtr`-style) nested Laplace over a
//! group hub avoid the log-determinant-correction bias `nested_group_hub_spike.rs`'s RQ2 spike
//! found for the *joint-simultaneous* path?
//!
//! This is a standalone feasibility spike, not a MANTRA model-package capability — same
//! non-goals as the RQ2 spike (does not touch `mantra.model-package`, `RandomEffectLevel`,
//! `compile()`, or any production fit/information path). The toy scenario, per-subject data
//! likelihood, and exact nested Gauss-Hermite oracle are shared with the RQ2 spike via
//! `support/nested_group_hub.rs`, so both estimators are checked against the exact same
//! generated cohort and ground truth. See `validation/nested_random_effects/README.md` for how
//! this evidence feeds the Stage 1 decision gate and the phase 4a production-path decision.
//!
//! **Why this is the open question phase 4a asks.** MANTRA's default `Rtr` optimizer profiles
//! out random effects via a per-subject Laplace approximation, not the joint-penalized merit
//! `OptimizerKind::JointSimultaneous` uses. A Laplace approximation of a marginal likelihood
//! *does* include the log-determinant (curvature) correction the RQ2 spike found the joint-MAP
//! merit lacks — so unlike RQ2 (which checked whether a known bias mechanism generalizes to a
//! group hub), this spike asks whether the profiled path's own correction actually pays off one
//! level up: is a doubly-nested profiled Laplace (subject eta profiled inside a group kappa
//! profiled inside the fixed effects) numerically well-posed at all, and does it recover with
//! substantially less bias than the joint-hub estimator on the same data?
//!
//! **The finding is asymmetric, not a clean win.** On this toy's fixed seed, the profiled
//! estimator's `omega_s` (subject-level, 12 subjects each informed by 4 observations) recovers to
//! within 3% of the oracle — a large improvement over the joint-MAP's ~26% low bias on the same
//! cohort. But `omega_g` (group-level, only `N_GROUPS = 4` groups, each with just
//! `SUBJECTS_PER_GROUP = 3` members informing its own outer curvature) stays biased low by ~41%,
//! barely better than the joint-MAP's ~45%. This is stable under a 10x change to the outer
//! finite-difference step (checked manually, not asserted below — the outer curvature value
//! itself does not move), so it is not a differencing artifact. The plausible mechanism (recorded
//! as a hypothesis, not separately verified by this spike): a Laplace approximation's own bias
//! shrinks as the amount of data informing that level's curvature grows, and the outer level here
//! has only 3 subjects' worth of curvature per group to work with — compounding a second Laplace
//! approximation on top of an already-approximate inner one is more fragile at a tier with few
//! members than at the many-observations-per-subject inner tier. Unlike the joint-MAP's
//! structural absence of *any* log-determinant correction (biased regardless of sample size),
//! this failure mode is a plausibly small-sample one — but this spike's single toy scenario does
//! not itself establish that the bias shrinks with more groups; that would need a further,
//! separate check before relying on it.
//!
//! **The profiled two-level Laplace estimator** (`profiled_laplace_estimate`), for given
//! `theta = (cl_pop, omega_g, omega_s)`.
//!
//! **Inner step, per subject, given a trial `kappa_g`:** minimize `q(eta) = subject_data_nll
//! (cl_pop * exp(kappa_g + eta)) + 0.5*(eta/omega_s)^2 + omega_s.ln()` over `eta` (golden
//! section), giving `eta_hat(kappa_g)`. A finite-difference second derivative of `q` at `eta_hat`
//! gives `H_i(kappa_g)`. The subject's Laplace-approximated contribution is `L_i(kappa_g) =
//! q(eta_hat) + 0.5*ln(H_i)` — the standard Laplace-approximated marginal NLL. (The `0.5*ln(2*pi)`
//! a fully-normalized normal density carries, folded into `omega_s.ln()` by this module's
//! dropped-constant convention, cancels exactly against the Laplace formula's own `-0.5*ln(2*pi)`;
//! see the worked derivation below.)
//!
//! **Outer step, per group, given `theta`:** minimize `G(kappa_g) = sum_i L_i(kappa_g) +
//! 0.5*(kappa_g/omega_g)^2 + omega_g.ln()` over `kappa_g` (golden section again), giving
//! `kappa_g_hat`. A finite-difference second derivative of `G` at `kappa_g_hat` gives `H_outer`.
//! The group's contribution to the population NLL is `G(kappa_g_hat) + 0.5*ln(H_outer)` — the
//! same Laplace formula, one level up.
//!
//! **Population NLL(theta)** is the sum over groups of their outer contributions. **`theta`** is
//! estimated by the same coordinate-wise golden-section refinement `support::oracle_estimate`
//! uses (reused pattern, not code — the objective differs) rather than a full numerical Hessian
//! over `theta`, deliberately avoiding the catastrophic-cancellation problem
//! `nested_group_hub_spike.rs::numerical_hessian`'s own doc comment found empirically for a
//! *singly*-profiled objective; a doubly-profiled one would be more fragile still.
//!
//! **Constant-dropping derivation.** Let `h(eta) = subject_data_nll(...) + 0.5*(eta/omega_s)^2 +
//! omega_s.ln() + 0.5*ln(2*pi)` be the *fully* normalized `-ln[p(data|eta) p(eta)]`. The Laplace
//! approximation of `-ln integral exp(-h(eta)) d(eta)` is `h(eta_hat) + 0.5*ln(H) - 0.5*ln(2*pi)`.
//! Substituting `h = q + 0.5*ln(2*pi)` (this module's `q` omits the `0.5*ln(2*pi)` term, matching
//! `nested_group_hub_spike.rs::joint_penalized_nll`'s own dropped-constant convention) gives
//! `q(eta_hat) + 0.5*ln(2*pi) + 0.5*ln(H) - 0.5*ln(2*pi) = q(eta_hat) + 0.5*ln(H)` — the two
//! `0.5*ln(2*pi)` terms cancel exactly, so `L_i(kappa_g) = q(eta_hat) + 0.5*ln(H)` is already the
//! *fully normalized* Laplace-approximated marginal, with nothing further to add. The same
//! derivation applies one level up for the outer `kappa_g` integral.

#[path = "support/nested_group_hub.rs"]
mod support;

use support::{
    generate_population, golden_section, oracle_estimate, subject_data_nll, SubjectData, N_GROUPS,
    TRUE_CL_POP, TRUE_OMEGA_G, TRUE_OMEGA_S,
};

/// Finite-difference second derivative of a scalar function at `x`, central difference of
/// central differences of a nearby step — matches `nested_group_hub_spike.rs::numerical_hessian`
/// exactly, but for a scalar (this module never needs the multi-dimensional case).
fn second_derivative(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
}

/// The inner profile: for a fixed `kappa_g` and `theta`, minimizes
/// `q(eta) = subject_data_nll(cl_pop * exp(kappa_g + eta)) + 0.5*(eta/omega_s)^2 + omega_s.ln()`
/// over `eta`, returning `(eta_hat, q(eta_hat))`.
fn inner_profile(subject: &SubjectData, cl_pop: f64, kappa_g: f64, omega_s: f64) -> (f64, f64) {
    let q = |eta: f64| {
        let cl_i = cl_pop * (kappa_g + eta).exp();
        subject_data_nll(subject, cl_i) + 0.5 * (eta / omega_s).powi(2) + omega_s.ln()
    };
    let eta_hat = golden_section(-3.0, 3.0, q, 80);
    (eta_hat, q(eta_hat))
}

/// A subject's Laplace-approximated `L_i(kappa_g)`: the inner profile's value plus the
/// log-determinant correction from the second derivative of `q` at its own minimizer.
fn subject_laplace_given_kappa(
    subject: &SubjectData,
    cl_pop: f64,
    kappa_g: f64,
    omega_s: f64,
) -> f64 {
    let (eta_hat, q_at_hat) = inner_profile(subject, cl_pop, kappa_g, omega_s);
    let q = |eta: f64| {
        let cl_i = cl_pop * (kappa_g + eta).exp();
        subject_data_nll(subject, cl_i) + 0.5 * (eta / omega_s).powi(2) + omega_s.ln()
    };
    let h_i = second_derivative(q, eta_hat, 1e-3).max(1e-8);
    q_at_hat + 0.5 * h_i.ln()
}

/// The outer profile: for a fixed `theta`, minimizes `G(kappa_g) = sum_i L_i(kappa_g) +
/// 0.5*(kappa_g/omega_g)^2 + omega_g.ln()` over the group's own members, returning the group's
/// Laplace-approximated contribution to the population NLL.
fn group_laplace_contribution(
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
        inner_sum + 0.5 * (kappa_g / omega_g).powi(2) + omega_g.ln()
    };
    let kappa_g_hat = golden_section(-3.0, 3.0, big_g, 80);
    let h_outer = second_derivative(big_g, kappa_g_hat, 1e-2).max(1e-8);
    big_g(kappa_g_hat) + 0.5 * h_outer.ln()
}

/// The doubly-nested profiled-Laplace population NLL(theta), summed over every group.
fn profiled_population_nll(
    subjects: &[SubjectData],
    cl_pop: f64,
    omega_g: f64,
    omega_s: f64,
) -> f64 {
    let mut total = 0.0;
    for group in 0..N_GROUPS {
        let members: Vec<&SubjectData> = subjects.iter().filter(|s| s.group == group).collect();
        total += group_laplace_contribution(&members, cl_pop, omega_g, omega_s);
    }
    total
}

/// Coordinate-wise golden-section refinement of `theta = (cl_pop, omega_g, omega_s)` against the
/// profiled-Laplace population NLL — same refinement pattern `support::oracle_estimate` uses for
/// the exact marginal, applied to this estimator's own (approximate) objective instead.
fn profiled_laplace_estimate(subjects: &[SubjectData]) -> (f64, f64, f64) {
    let mut log_cl = TRUE_CL_POP.ln() + 0.3;
    let mut log_og = TRUE_OMEGA_G.ln() + 0.3;
    let mut log_os = TRUE_OMEGA_S.ln() - 0.3;
    for round in 0..6 {
        let half_width = 0.6 / (round as f64 + 1.0);
        log_cl = golden_section(
            log_cl - half_width,
            log_cl + half_width,
            |x| profiled_population_nll(subjects, x.exp(), log_og.exp(), log_os.exp()),
            40,
        );
        log_og = golden_section(
            log_og - half_width,
            log_og + half_width,
            |x| profiled_population_nll(subjects, log_cl.exp(), x.exp(), log_os.exp()),
            40,
        );
        log_os = golden_section(
            log_os - half_width,
            log_os + half_width,
            |x| profiled_population_nll(subjects, log_cl.exp(), log_og.exp(), x.exp()),
            40,
        );
    }
    (log_cl.exp(), log_og.exp(), log_os.exp())
}

#[test]
fn profiled_nested_laplace_fixes_subject_bias_but_not_group_bias_at_a_small_group_count() {
    let mut rng = support::Rng::new(0x81_0081_0081_0081);
    let subjects = generate_population(&mut rng);

    let (oracle_cl, oracle_og, oracle_os) = oracle_estimate(&subjects);
    let (prof_cl, prof_og, prof_os) = profiled_laplace_estimate(&subjects);

    println!(
        "true:     CL_pop={TRUE_CL_POP:.4} omega_g={TRUE_OMEGA_G:.4} omega_s={TRUE_OMEGA_S:.4}"
    );
    println!("oracle:   CL_pop={oracle_cl:.4} omega_g={oracle_og:.4} omega_s={oracle_os:.4}");
    println!("profiled: CL_pop={prof_cl:.4} omega_g={prof_og:.4} omega_s={prof_os:.4}");

    // Sanity: lands in the same regime as the oracle, not diverging or degenerate. This is a
    // loose bound (matching the RQ2 spike's own loose divergence check) — it exists to catch a
    // broken two-level profile search, not to assert closeness on its own.
    assert!(
        (prof_cl - oracle_cl).abs() / oracle_cl < 0.30,
        "profiled-Laplace CL_pop {prof_cl} diverges from the oracle {oracle_cl} by more than \
         30% — the doubly-nested profile search itself looks unsound, not merely biased"
    );
    assert!(
        prof_og.is_finite() && prof_og > 0.0 && prof_og < 3.0 * oracle_og,
        "profiled-Laplace omega_g {prof_og} is non-finite or wildly outside the oracle's \
         omega_g {oracle_og} regime"
    );
    assert!(
        prof_os.is_finite() && prof_os > 0.0 && prof_os < 3.0 * oracle_os,
        "profiled-Laplace omega_s {prof_os} is non-finite or wildly outside the oracle's \
         omega_s {oracle_os} regime"
    );

    // The measured finding (see the module doc's "asymmetric, not a clean win" note): the
    // profiled two-level Laplace estimator's log-determinant correction pays off cleanly at the
    // *subject* tier (12 subjects, 4 observations each) but barely moves the *group* tier's bias
    // (only 4 groups, 3 subjects each informing its own outer curvature) relative to the
    // joint-MAP's already-documented ~45%/~26% low bias on this same cohort
    // (`nested_group_hub_spike.rs`). Both numbers are recorded and asserted against what was
    // actually measured, not an assumed clean win, per this repo's validation philosophy.
    let profiled_og_rel_err = (prof_og - oracle_og).abs() / oracle_og;
    let profiled_os_rel_err = (prof_os - oracle_os).abs() / oracle_os;
    println!(
        "profiled omega_g relative error vs. oracle: {:.1}%",
        profiled_og_rel_err * 100.0
    );
    println!(
        "profiled omega_s relative error vs. oracle: {:.1}%",
        profiled_os_rel_err * 100.0
    );
    assert!(
        profiled_os_rel_err < 0.10,
        "expected the profiled-Laplace omega_s={prof_os} to recover within 10% of the oracle \
         omega_s={oracle_os} — the subject tier's log-determinant correction should pay off \
         cleanly here (it did, at ~3%, when this test was written); a regression here means the \
         inner Laplace correction stopped working, not merely that its size changed"
    );
    // Deliberately *not* a tight bound: the group tier's bias was found to persist (~41% low,
    // barely better than the joint-MAP's ~45%) rather than resolve the way the subject tier's
    // did. This loose band only catches the outer profile search diverging or flipping sign; it
    // does not assert the bias is small, because it measurably is not at this group count.
    assert!(
        profiled_og_rel_err > 0.20 && profiled_og_rel_err < 0.60,
        "expected the profiled-Laplace omega_g={prof_og} to still show substantial (20-60%) low \
         bias relative to the oracle omega_g={oracle_og} at this small (4-group) count — either \
         a smaller error would mean the outer-tier bias resolved unexpectedly (worth re-checking \
         the finding written up in validation/nested_random_effects/README.md), or a larger one \
         would mean the doubly-nested profile search regressed"
    );
}
