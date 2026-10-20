//! Issue #81, Stage 1 (RQ2): does a joint (non-profiled) simultaneous fit extend to a random
//! effect shared **above** subject — one draw per group, several subjects coupled to it — at
//! tractable cost and with the same known bias shape as the existing per-subject-only case?
//!
//! This is a standalone feasibility spike, not a MANTRA model-package capability: it does not
//! touch `mantra.model-package`, `RandomEffectLevel`, `compile()`, or any production fit path
//! (`OptimizerKind::JointSimultaneous`/`crates/mantra-fit/src/joint_simultaneous.rs` is read for
//! precedent, not called from here). The toy scenario and exact oracle live in
//! `support/nested_group_hub.rs`, shared with `nested_group_hub_profiled_spike.rs`'s phase 4a
//! profiled-Laplace estimator so both spikes check their own estimator against the exact same
//! generated data and ground truth. See `validation/nested_random_effects/README.md` for how this
//! evidence feeds the Stage 1 decision gate.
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
//! - **Nested Gauss-Hermite oracle** (`support::marginal_nll`): the *exact* marginal likelihood
//!   (up to quadrature order), reusing the same validated `mantra_model::gauss_hermite::
//!   nodes_and_weights` Golub-Welsch nodes production code already relies on for
//!   `gauss_hermite_cohort` (issue #175). Groups are independent given `(CL_pop, omega_g,
//!   omega_s)`, so the population NLL factors group-by-group; each group's own marginal further
//!   factors into an outer integral over `kappa_g` of the product of each member subject's own
//!   inner integral over `eta_i` — no exponential blowup, since subjects within a group are
//!   conditionally independent given `kappa_g`. This is the ground truth this spike checks the
//!   joint estimator against; it is *not* a production algorithm (it would not scale past a
//!   handful of random-effect dimensions per group) — it exists to check the joint estimator's
//!   stationary point, not to propose itself as Stage 2's production path.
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
use mantra_types::math;

#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;
#[path = "support/nested_group_hub.rs"]
mod support;

use support::{
    generate_population, oracle_estimate, subject_data_nll, SubjectData, N_GROUPS, N_SUBJECTS,
    TRUE_CL_POP, TRUE_OMEGA_G, TRUE_OMEGA_S,
};

/// The joint penalized objective `J(theta, kappa, eta) = sum_i Q_i(eta_i; theta)` —
/// `joint_simultaneous.rs`'s `SimultaneousMerit::JointPenalized`, generalized from a per-subject
/// hub to a per-group hub. `x` layout: `[log cl_pop, log omega_g, log omega_s, kappa_0..kappa_{G-1},
/// eta_0..eta_{N-1}]`.
fn joint_penalized_nll(subjects: &[SubjectData], x: &[f64]) -> f64 {
    let cl_pop = math::exp(x[0]);
    let omega_g = math::exp(x[1]);
    let omega_s = math::exp(x[2]);
    let kappas = &x[3..3 + N_GROUPS];
    let etas = &x[3 + N_GROUPS..3 + N_GROUPS + N_SUBJECTS];

    let mut total = 0.0;
    for &kappa_g in kappas {
        total += 0.5 * (kappa_g / omega_g).powi(2) + math::ln(omega_g);
    }
    for (index, subject) in subjects.iter().enumerate() {
        let eta_i = etas[index];
        total += 0.5 * (eta_i / omega_s).powi(2) + math::ln(omega_s);
        let cl_i = cl_pop * math::exp(kappas[subject.group] + eta_i);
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
    x[0] = math::ln(TRUE_CL_POP);
    x[1] = math::ln(TRUE_OMEGA_G);
    x[2] = math::ln(TRUE_OMEGA_S);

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
    (math::exp(x[0]), math::exp(x[1]), math::exp(x[2]))
}

#[test]
fn nested_group_hub_recovers_reasonably_and_joint_map_is_biased_low_like_the_subject_only_case() {
    let mut rng = support::Rng::new(0x81_0081_0081_0081);
    let subjects = generate_population(&mut rng);

    let (oracle_cl, oracle_og, oracle_os) = oracle_estimate(&subjects);
    let (map_cl, map_og, map_os) = joint_map_estimate(&subjects);

    println!("true:   CL_pop={TRUE_CL_POP:.4} omega_g={TRUE_OMEGA_G:.4} omega_s={TRUE_OMEGA_S:.4}");
    println!("oracle: CL_pop={oracle_cl:.4} omega_g={oracle_og:.4} omega_s={oracle_os:.4}");
    println!("joint-MAP: CL_pop={map_cl:.4} omega_g={map_og:.4} omega_s={map_os:.4}");

    // Evidence export for `validation/nested_random_effects/README.md` (Study A): with
    // `MANTRA_NESTED_GROUP_HUB_REPORT_DIR` set, the estimates this run printed are written to
    // `group_hub_joint_map_spike.json` there, stamped with the revision. Unset, the test only
    // asserts, as before.
    if let Some(directory) = std::env::var_os("MANTRA_NESTED_GROUP_HUB_REPORT_DIR") {
        let mut report = serde_json::json!({
            "issue": 81,
            "study": "A: joint penalized-MAP on a group hub (RQ2)",
            "n_groups": N_GROUPS,
            "n_subjects": N_SUBJECTS,
            "seed": "0x81_0081_0081_0081",
            "truth": {"cl_pop": TRUE_CL_POP, "omega_g": TRUE_OMEGA_G, "omega_s": TRUE_OMEGA_S},
            "oracle": {"cl_pop": oracle_cl, "omega_g": oracle_og, "omega_s": oracle_os},
            "joint_map": {"cl_pop": map_cl, "omega_g": map_og, "omega_s": map_os},
        });
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        evidence_provenance::stamp(&mut report, &root);
        let directory = std::path::Path::new(&directory);
        std::fs::create_dir_all(directory).unwrap();
        std::fs::write(
            directory.join("group_hub_joint_map_spike.json"),
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .unwrap();
    }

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
