//! Issue #81, Stage 1 (RQ2): does a joint (non-profiled) simultaneous fit extend to a random
//! effect shared **above** subject — one draw per group, several subjects coupled to it — at
//! tractable cost and with the same known bias shape as the existing per-subject-only case?
//!
//! This is a standalone feasibility spike, not a MANTRA model-package capability: it does not
//! touch `mantra.model-package`, `RandomEffectLevel`, `compile()`, or any production fit path
//! (`OptimizerKind::JointSimultaneous`/`crates/mantra-fit/src/joint_simultaneous.rs` is read for
//! precedent, not called from here). The structural model, data generator, both estimators and
//! the group-level Gauss-Hermite oracle are hand-written for this spike alone. See
//! `validation/nested_random_effects/README.md` for how this evidence feeds the Stage 1 decision
//! gate.
//!
//! **Toy scenario.** `G` groups of `SUBJECTS_PER_GROUP` subjects each receive a single IV bolus
//! dose `D` into a one-compartment model with fixed, known `V`; each subject is sampled at four
//! fixed times. Individual clearance is `CL_i = CL_pop * exp(kappa_g(i) + eta_i)`, `kappa_g ~
//! N(0, omega_g^2)` (one shared draw per group), `eta_i ~ N(0, omega_s^2)` (one draw per
//! subject, independent of every other subject's). Residual error is proportional-normal with a
//! **known, fixed** `sigma` — only `(CL_pop, omega_g, omega_s)` are estimated, keeping the toy to
//! exactly the three quantities RQ2 asks about.
//!
//! **Two estimators, compared:**
//! - **Nested Gauss-Hermite oracle** (`marginal_nll`): the *exact* marginal likelihood (up to
//!   quadrature order), reusing the same validated `mantra_model::gauss_hermite::nodes_and_weights`
//!   Golub-Welsch nodes production code already relies on for `gauss_hermite_cohort` (issue
//!   #175). Groups are independent given `(CL_pop, omega_g, omega_s)`, so the population NLL
//!   factors group-by-group; each group's own marginal further factors into an outer integral
//!   over `kappa_g` of the product of each member subject's own inner integral over `eta_i` — no
//!   exponential blowup, since subjects within a group are conditionally independent given
//!   `kappa_g`. This is the ground truth this spike checks the joint estimator against; it is
//!   *not* a production algorithm (it would not scale past a handful of random-effect dimensions
//!   per group) — it exists to check the joint estimator's stationary point, not to propose
//!   itself as Stage 2's production path.
//! - **Joint penalized-MAP** (`joint_map_estimate`): one Levenberg-Marquardt-damped Newton solve
//!   over the *whole* stacked latent vector `[log CL_pop, log omega_g, log omega_s; kappa_1..
//!   kappa_G; eta_1..eta_N]` at once — mirroring `joint_simultaneous.rs`'s
//!   `SimultaneousMerit::JointPenalized` (`J = sum_i Q_i(eta_i; theta)`, no log-determinant
//!   correction), generalized from that module's per-subject-only hub (the population-mixture
//!   weight simplex) to a per-group hub. Dense finite-difference gradient/Hessian, not the
//!   arrow-structured sparse elimination the real module uses for the per-subject-only case —
//!   correctness at this toy's tiny dimension (`3 + G + N` unknowns) is what this spike checks;
//!   whether the sparse arrow+hub elimination generalizes to a group hub at production scale is
//!   left to Stage 2, not re-derived here.
//!
//! **Expected finding, checked below.** Issue #21 Q1 already documented that
//! `SimultaneousMerit::JointPenalized`'s stationary point is the joint MAP, whose variance
//! components are "the textbook-biased ones" (no log-determinant correction). This spike checks
//! that the same bias direction — the joint-MAP `omega_g`/`omega_s` biased low relative to the
//! marginal-likelihood oracle — reappears for a *group*-level variance component, not just the
//! subject-level one #21 measured. That is itself the Stage 1 evidence: the joint-hub
//! *structure* recovers a sane point (bounding how wrong "just add a hub block" would be), but a
//! group-level Stage 2 production path inherits the same log-determinant-correction requirement
//! #21 already found for the subject-only case, rather than needing a new bias mechanism.

use mantra_model::gauss_hermite::nodes_and_weights;

const DOSE: f64 = 100.0;
const VOLUME: f64 = 10.0;
const SAMPLE_TIMES: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
const SIGMA_PROP: f64 = 0.10;

const N_GROUPS: usize = 4;
const SUBJECTS_PER_GROUP: usize = 3;
const N_SUBJECTS: usize = N_GROUPS * SUBJECTS_PER_GROUP;

const TRUE_CL_POP: f64 = 5.0;
const TRUE_OMEGA_G: f64 = 0.30;
const TRUE_OMEGA_S: f64 = 0.20;

const QUAD_ORDER: usize = 21;

/// A plain xorshift + Box-Muller generator, so the draws owe nothing to MANTRA's own simulator —
/// same convention as `crates/mantra-engine/tests/mbma_order_statistic_summary.rs`.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn one_compartment_bolus(cl: f64, t: f64) -> f64 {
    (DOSE / VOLUME) * (-(cl / VOLUME) * t).exp()
}

struct SubjectData {
    group: usize,
    observations: [f64; SAMPLE_TIMES.len()],
}

fn generate_population(rng: &mut Rng) -> Vec<SubjectData> {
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
fn subject_data_nll(subject: &SubjectData, cl_i: f64) -> f64 {
    let mut nll = 0.0;
    for (slot, &t) in SAMPLE_TIMES.iter().enumerate() {
        // Floored, not left to underflow to a hard zero: an absurdly large trial `cl_i` (which
        // the quadrature tails and the joint optimizer's line search both visit transiently)
        // would otherwise drive `pred` to exactly 0.0, making `sd.ln() = -inf` collide with the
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
fn subject_log_marginal_given_kappa(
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

fn log_sum_exp(terms: &[f64]) -> f64 {
    let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return f64::NEG_INFINITY;
    }
    max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln()
}

/// The exact (up to quadrature order) population marginal NLL: `-sum_g ln integral_kappa
/// [prod_i integral_eta p(data_i | ...) p(eta)] p(kappa) d(kappa)`.
fn marginal_nll(subjects: &[SubjectData], cl_pop: f64, omega_g: f64, omega_s: f64) -> f64 {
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
fn golden_section(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64, iterations: usize) -> f64 {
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
fn oracle_estimate(subjects: &[SubjectData]) -> (f64, f64, f64) {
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

/// The joint penalized objective `J(theta, kappa, eta) = sum_i Q_i(eta_i; theta)` —
/// `joint_simultaneous.rs`'s `SimultaneousMerit::JointPenalized`, generalized from a per-subject
/// hub to a per-group hub. `x` layout: `[log cl_pop, log omega_g, log omega_s, kappa_0..kappa_{G-1},
/// eta_0..eta_{N-1}]`.
fn joint_penalized_nll(subjects: &[SubjectData], x: &[f64]) -> f64 {
    let cl_pop = x[0].exp();
    let omega_g = x[1].exp();
    let omega_s = x[2].exp();
    let kappas = &x[3..3 + N_GROUPS];
    let etas = &x[3 + N_GROUPS..3 + N_GROUPS + N_SUBJECTS];

    let mut total = 0.0;
    for &kappa_g in kappas {
        total += 0.5 * (kappa_g / omega_g).powi(2) + omega_g.ln();
    }
    for (index, subject) in subjects.iter().enumerate() {
        let eta_i = etas[index];
        total += 0.5 * (eta_i / omega_s).powi(2) + omega_s.ln();
        let cl_i = cl_pop * (kappas[subject.group] + eta_i).exp();
        total += subject_data_nll(subject, cl_i);
    }
    total
}

fn numerical_gradient(f: impl Fn(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
    let h = 1e-5;
    let mut grad = vec![0.0; x.len()];
    let mut point = x.to_vec();
    for i in 0..x.len() {
        point[i] = x[i] + h;
        let plus = f(&point);
        point[i] = x[i] - h;
        let minus = f(&point);
        point[i] = x[i];
        grad[i] = (plus - minus) / (2.0 * h);
    }
    grad
}

/// Central differences of the (already centrally-differenced) gradient, not a second difference
/// of raw function values: at this objective's scale (function values and gradient components in
/// the hundreds to thousands), double-differencing function values with a single small `h`
/// suffers catastrophic cancellation and returns a numerically garbage, near-indefinite Hessian —
/// found empirically while validating this spike (it drove the Levenberg-Marquardt damping to
/// its ceiling and made no real progress). Differencing the gradient instead only needs one
/// subtraction at the outer step, at a step size an order of magnitude larger than the gradient's
/// own inner `h`, which stays well clear of that cancellation.
fn numerical_hessian(f: impl Fn(&[f64]) -> f64, x: &[f64]) -> Vec<Vec<f64>> {
    let h = 1e-3;
    let n = x.len();
    let mut hess = vec![vec![0.0; n]; n];
    let mut point = x.to_vec();
    for j in 0..n {
        point[j] = x[j] + h;
        let grad_plus = numerical_gradient(&f, &point);
        point[j] = x[j] - h;
        let grad_minus = numerical_gradient(&f, &point);
        point[j] = x[j];
        for i in 0..n {
            hess[i][j] = (grad_plus[i] - grad_minus[i]) / (2.0 * h);
        }
    }
    // Cross-indexes two rows at once (hess[i][j] and hess[j][i]); an iterator rewrite would need
    // split_at_mut and would be less readable than the direct indices for this small dense matrix.
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        for j in (i + 1)..n {
            let symmetrized = 0.5 * (hess[i][j] + hess[j][i]);
            hess[i][j] = symmetrized;
            hess[j][i] = symmetrized;
        }
    }
    hess
}

/// Solves `(A + lambda*I) x = b` via Gaussian elimination with partial pivoting. `A` is modified
/// in place (the caller passes an owned copy).
fn solve_damped(mut a: Vec<Vec<f64>>, b: &[f64], lambda: f64) -> Vec<f64> {
    let n = b.len();
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += lambda;
    }
    let mut aug: Vec<Vec<f64>> = a
        .into_iter()
        .zip(b.iter())
        .map(|(mut row, &rhs)| {
            row.push(rhs);
            row
        })
        .collect();
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if aug[row][col].abs() > aug[pivot][col].abs() {
                pivot = row;
            }
        }
        aug.swap(col, pivot);
        let diag = aug[col][col];
        if diag.abs() < 1e-14 {
            continue;
        }
        for row in (col + 1)..n {
            let factor = aug[row][col] / diag;
            // Cross-indexes two rows (aug[row] and aug[col]); same split_at_mut tradeoff as above.
            #[allow(clippy::needless_range_loop)]
            for k in col..=n {
                aug[row][k] -= factor * aug[col][k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = aug[row][n];
        for col in (row + 1)..n {
            sum -= aug[row][col] * x[col];
        }
        x[row] = if aug[row][row].abs() < 1e-14 {
            0.0
        } else {
            sum / aug[row][row]
        };
    }
    x
}

/// Levenberg-Marquardt-damped Newton descent on the joint penalized objective, over the whole
/// stacked `(theta, kappa, eta)` vector at once.
fn joint_map_estimate(subjects: &[SubjectData]) -> (f64, f64, f64) {
    let dim = 3 + N_GROUPS + N_SUBJECTS;
    let mut x = vec![0.0; dim];
    x[0] = TRUE_CL_POP.ln();
    x[1] = TRUE_OMEGA_G.ln();
    x[2] = TRUE_OMEGA_S.ln();

    let objective = |point: &[f64]| joint_penalized_nll(subjects, point);
    let mut lambda = 1e-2;
    let mut current = objective(&x);
    for _ in 0..200 {
        let grad = numerical_gradient(objective, &x);
        let grad_norm: f64 = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        let hess = numerical_hessian(objective, &x);
        let mut accepted = false;
        for _ in 0..30 {
            let neg_grad: Vec<f64> = grad.iter().map(|g| -g).collect();
            let step = solve_damped(hess.clone(), &neg_grad, lambda);
            let trial: Vec<f64> = x.iter().zip(step.iter()).map(|(xi, si)| xi + si).collect();
            let trial_value = objective(&trial);
            if trial_value.is_finite() && trial_value < current {
                x = trial;
                current = trial_value;
                lambda = (lambda * 0.5).max(1e-8);
                accepted = true;
                break;
            } else {
                lambda *= 4.0;
            }
        }
        if !accepted {
            break;
        }
        if grad_norm < 1e-5 {
            break;
        }
    }
    (x[0].exp(), x[1].exp(), x[2].exp())
}

#[test]
fn nested_group_hub_recovers_reasonably_and_joint_map_is_biased_low_like_the_subject_only_case() {
    let mut rng = Rng::new(0x81_0081_0081_0081);
    let subjects = generate_population(&mut rng);

    let (oracle_cl, oracle_og, oracle_os) = oracle_estimate(&subjects);
    let (map_cl, map_og, map_os) = joint_map_estimate(&subjects);

    println!("true:   CL_pop={TRUE_CL_POP:.4} omega_g={TRUE_OMEGA_G:.4} omega_s={TRUE_OMEGA_S:.4}");
    println!("oracle: CL_pop={oracle_cl:.4} omega_g={oracle_og:.4} omega_s={oracle_os:.4}");
    println!("joint-MAP: CL_pop={map_cl:.4} omega_g={map_og:.4} omega_s={map_os:.4}");

    // The nested-quadrature oracle recovers the generating point reasonably well — the sanity
    // check that the quadrature and its coordinate-wise optimizer are themselves correct, before
    // trusting the oracle as a yardstick for the joint estimator below.
    assert!(
        (oracle_cl - TRUE_CL_POP).abs() / TRUE_CL_POP < 0.30,
        "oracle CL_pop {oracle_cl} too far from truth {TRUE_CL_POP}"
    );
    assert!(
        (oracle_og - TRUE_OMEGA_G).abs() / TRUE_OMEGA_G < 0.60,
        "oracle omega_g {oracle_og} too far from truth {TRUE_OMEGA_G} \
         ({N_GROUPS} groups is a small sample for a variance component)"
    );
    assert!(
        (oracle_os - TRUE_OMEGA_S).abs() / TRUE_OMEGA_S < 0.60,
        "oracle omega_s {oracle_os} too far from truth {TRUE_OMEGA_S}"
    );

    // The joint-hub structure is sound in the sense that matters for Stage 1 — it lands in the
    // same regime as the oracle's fixed effect, not off by an order of magnitude or diverging —
    // but it is *not* close: the observed gap (recorded in the README) is itself an RQ2 finding,
    // consistent with the omega bias below propagating into the fixed effect through the
    // lognormal link between `CL_pop` and the random effects. A tight closeness bound here would
    // misrepresent what this spike actually found; the loose bound below exists only to catch
    // genuine divergence (a sign the group-hub structure itself, not just its bias, is broken).
    assert!(
        (map_cl - oracle_cl).abs() / oracle_cl < 0.50,
        "joint-MAP CL_pop {map_cl} diverges from the oracle {oracle_cl} by more than 50% — the \
         group-hub structure itself looks unsound, not merely biased"
    );

    // The expected finding (issue #21 Q1, generalized to a group hub): the joint penalized-MAP
    // objective has no log-determinant correction, so its variance-component estimates are
    // biased low relative to the marginal-likelihood oracle. This is evidence the group-hub
    // *structure* is representable and tractable, not evidence it is ready to ship as-is — a
    // production path needs the same log-determinant correction #21 already identified for the
    // subject-only case.
    assert!(
        map_og < oracle_og,
        "expected the joint-MAP group variance omega_g={map_og} to be biased low relative to \
         the oracle omega_g={oracle_og}, matching issue #21 Q1's documented joint-MAP bias \
         direction for the subject-only case — if it is not, the group-hub case's bias behaves \
         differently from the precedent this spike set out to check"
    );
    assert!(
        map_os < oracle_os,
        "expected the joint-MAP subject variance omega_s={map_os} to be biased low relative to \
         the oracle omega_s={oracle_os}, matching issue #21 Q1's documented joint-MAP bias \
         direction"
    );
}
