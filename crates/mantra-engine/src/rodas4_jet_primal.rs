//! Linear-algebra formulation 2 (issue #145 phase 2D): "primal-factorization reuse" — factor
//! only the stage matrix's *primal* (`f64`) part once, then propagate every derivative order's
//! right-hand side through repeated back-solves against that *same* cached factorization,
//! instead of [`crate::rodas4_jet::JetLu`]'s formulation 1 (a full jet-valued LU, whose every
//! elimination-step arithmetic operation pays the jet carrier's own `O(dimension^2)` Hessian
//! combinatorics — `O(n_phys^3)` times over, once per matrix entry touched during elimination).
//!
//! # The recursion
//!
//! For stage matrix `W(theta)` and right-hand side `r(theta)` solving `W z = r`, differentiate
//! w.r.t. an ordered index list `idx` of length `k` (**positions**, not a set — a repeated index
//! like `idx = [i, i]` is the ordinary second partial, and the position-based subset enumeration
//! below reproduces its multiplicity automatically, exactly like
//! `higher_order_dual.rs::leibniz_sum` does for scalar products). `W*z = r` gives, at `idx`:
//!
//! ```text
//! r_idx = sum over every subset S of idx's positions:  W_{idx[S]} * z_{idx[not S]}
//! ```
//!
//! The *only* term containing the unknown `z_idx` (full order `k`) is `S = empty` (`W` at empty
//! index = `W0`, the primal matrix): `r_idx = W0*z_idx + sum_{S != empty} W_{idx[S]} * z_{idx\S}`.
//! So:
//!
//! ```text
//! z_idx = W0^-1 * ( r_idx - sum_{S != empty, S subseteq idx} W_{idx[S]} * z_{idx \ S} )
//! ```
//!
//! — solved via the **same cached factorization of `W0`** for every `idx`, ascending order
//! 0 -> 1 -> 2 (each order's sum reads only already-computed lower-order `z` values, same
//! dependency discipline `higher_order_dual.rs::divide_owned` already uses). This is the mirror
//! image of `leibniz_sum`'s own `exclude_full_set` flag: `leibniz_sum` excludes `S = idx` (mask
//! = all-ones) because division isolates a *right*-side unknown; this recursion excludes
//! `S = empty` (mask = all-zeros) because `W` left-multiplies and the unknown is `z`'s full-order
//! term, reached only when *no* position is assigned to `W`.
//!
//! # Scope
//!
//! Implemented fully for order <= 2 ([`SecondOrderDual`]: value/gradient/hessian, read directly
//! off each matrix entry's public fields, no packed-tensor bookkeeping needed) — `SecondOrderDual`
//! is MANTRA's standard eta-Hessian path, so this alone is a complete answer to "is
//! primal-factorization reuse necessary for a useful crossover" at the most common production
//! order. Order 3/4 ([`HigherOrderDual`]'s packed `Tensor3`/`Tensor4` storage) is **not**
//! implemented this phase: the identical recursion applies, but enumerating and reading
//! `W`'s order-3/4 derivative slices through symmetric packed storage (rather than plain
//! `Vec`/`Vec<Vec<_>>` indexing) roughly triples the bookkeeping for the same mathematical
//! content, and `SecondOrderDual`'s result already answers the decision-gate question at
//! MANTRA's standard order — the issue's own escape hatch ("if a complete fourth-order
//! derivation is disproportionate, measure the generic jet-LU path and document the blocked
//! optimization") is invoked here at order 3/4 specifically, not the whole formulation.
//!
//! Not exposed as a second user-facing `GenericOdeSolverMethod` alongside `Rodas4Jet` — that
//! would grow `RuntimePolicy`/schema surface for what is really an internal detail, not a
//! scientifically distinct method the way `Bdf`/`Tsit45`/`Esdirk34`/`Rodas4`/`Rodas4Jet` are.
//! Instead, `PrimalJetLu2` is `crate::rodas4_jet::SecondOrderDual`'s own
//! `StageLinearSolve::factor_stage` implementation's choice above a measured physical-dimension
//! threshold (`PRIMAL_FACTORIZATION_THRESHOLD`, in `rodas4_jet.rs`, set from an earlier reading of this
//! module's own crossover benchmark below, which times the solve only; `validation/rodas4_jet_comparison/README.md`
//! says where the current reading puts the break-even) — an automatic dispatch *within* `Rodas4Jet`, not a separate
//! opt-in.

use crate::rodas4_jet_sparse::SparseRow;
use mantra_model::SecondOrderDual;
use mantra_types::{MantraError, OdeSolverFailureKind, Result};

/// A dense plain-`f64` LU factorization (Doolittle, partial pivoting) of the stage matrix's
/// primal part, reused across every derivative order's back-solve. Thin wrapper around
/// `nalgebra::linalg::LU` rather than a hand-rolled scalar LU: there is no jet-carrier arithmetic
/// here to justify bespoke code the way [`crate::rodas4_jet::JetLu`] needed it (that module's
/// entries are `DualNumber`s with no `nalgebra::Scalar`/`RealField` impl; here every entry
/// really is a plain `f64`, so nalgebra's own battle-tested factorization applies directly).
struct PrimalLu {
    lu: nalgebra::linalg::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    n: usize,
}

impl PrimalLu {
    fn factor(primal: &[Vec<f64>]) -> Result<Self> {
        let n = primal.len();
        let matrix = nalgebra::DMatrix::from_fn(n, n, |row, col| primal[row][col]);
        let lu = nalgebra::linalg::LU::new(matrix);
        // nalgebra's `LU` never fails to construct (it always produces *some* factorization);
        // singularity instead surfaces as `solve` returning `None` — checked at first use below,
        // not here, since a merely near-singular matrix should still be usable at lower orders.
        Ok(Self { lu, n })
    }

    fn solve(&self, b: Vec<f64>) -> Result<Vec<f64>> {
        let rhs = nalgebra::DVector::from_vec(b);
        let solved = self
            .lu
            .solve(&rhs)
            .ok_or_else(|| MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::SingularStageMatrix,
                message: "rodas4_jet_primal: stage matrix primal factorization is singular".into(),
            })?;
        Ok((0..self.n).map(|i| solved[i]).collect())
    }
}

/// Formulation 2 for `SecondOrderDual` (order <= 2): factors the stage matrix's primal part once
/// via [`PrimalLu`], then solves for the value, every first-order (`gradient`), and every
/// second-order (`hessian`) block of the right-hand side through the recursion in this module's
/// own doc comment, each block back-solved against the *same* cached factorization.
pub(crate) struct PrimalJetLu2 {
    lu: PrimalLu,
    /// The full jet-valued stage matrix, kept around to read `W`'s own `.gradient[k]`/
    /// `.hessian[i][j]` slices during the order-1/order-2 recursion: each row its columns that are
    /// not structurally zero, increasing.
    w: Vec<SparseRow<SecondOrderDual>>,
    dimension: usize,
}

impl PrimalJetLu2 {
    pub(crate) fn factor(w: Vec<Vec<SecondOrderDual>>) -> Result<Self> {
        let rows = w
            .into_iter()
            .map(|row| row.into_iter().enumerate().collect());
        Self::factor_rows(rows.collect())
    }

    /// [`Self::factor`] of the matrix whose nonzero columns are `w`'s.
    pub(crate) fn factor_rows(w: Vec<SparseRow<SecondOrderDual>>) -> Result<Self> {
        let dimension = w[0][0].1.gradient.len();
        let mut primal = vec![vec![0.0; w.len()]; w.len()];
        for (row, entries) in primal.iter_mut().zip(&w) {
            for (col, entry) in entries {
                row[*col] = entry.value;
            }
        }
        let lu = PrimalLu::factor(&primal)?;
        Ok(Self { lu, w, dimension })
    }

    pub(crate) fn solve_in_place(&self, r: &mut [SecondOrderDual]) -> Result<()> {
        let n = r.len();
        let dim = self.dimension;

        let z0 = self.lu.solve(r.iter().map(|entry| entry.value).collect())?;

        let mut z1: Vec<Vec<f64>> = Vec::with_capacity(dim);
        for k in 0..dim {
            let rhs: Vec<f64> = (0..n)
                .map(|row| {
                    let coupling: f64 = self.w[row]
                        .iter()
                        .map(|(col, w)| w.gradient[k] * z0[*col])
                        .sum();
                    r[row].gradient[k] - coupling
                })
                .collect();
            z1.push(self.lu.solve(rhs)?);
        }

        // z2[i][j] symmetric; compute i <= j and mirror.
        let mut z2: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); dim]; dim];
        for i in 0..dim {
            for j in i..dim {
                let rhs: Vec<f64> = (0..n)
                    .map(|row| {
                        let coupling: f64 = self.w[row]
                            .iter()
                            .map(|(col, w)| {
                                w.gradient[i] * z1[j][*col]
                                    + w.gradient[j] * z1[i][*col]
                                    + w.hessian[i][j] * z0[*col]
                            })
                            .sum();
                        r[row].hessian[i][j] - coupling
                    })
                    .collect();
                let solved = self.lu.solve(rhs)?;
                z2[i][j] = solved.clone();
                z2[j][i] = solved;
            }
        }

        for (row, entry) in r.iter_mut().enumerate() {
            entry.value = z0[row];
            entry.gradient = (0..dim).map(|k| z1[k][row]).collect();
            entry.hessian = (0..dim)
                .map(|i| (0..dim).map(|j| z2[i][j][row]).collect())
                .collect();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rodas4_jet::JetLu;
    use mantra_model::DualNumber;

    fn dual(value: f64, dimension: usize) -> SecondOrderDual {
        SecondOrderDual {
            value,
            gradient: vec![0.0; dimension],
            hessian: mantra_model::FlatSquare::zeros(dimension),
        }
    }

    fn seed(value: f64, dimension: usize, index: usize) -> SecondOrderDual {
        let mut d = dual(value, dimension);
        d.gradient[index] = 1.0;
        d
    }

    /// `PrimalJetLu2` and `JetLu` (formulation 1, already validated against a closed-form
    /// `dx/dp` in `rodas4_jet.rs`'s own test) solve the *identical* jet-valued linear system —
    /// disagreement beyond floating-point reordering noise means one of the two has a bug.
    #[test]
    fn primal_jet_lu2_matches_generic_jet_lu_on_the_same_system() {
        let dim = 2;
        let p = seed(0.25, dim, 0);
        let q = seed(-0.1, dim, 1);
        let a00 = dual(2.0, dim).add(&p);
        let a01 = dual(1.0, dim).add(&q);
        let a10 = dual(1.0, dim);
        let a11 = dual(3.0, dim).add(&p).add(&q);
        let b0 = dual(1.0, dim).add(&q);
        let b1 = dual(2.0, dim).add(&p);

        let generic = JetLu::factor(vec![
            vec![a00.clone(), a01.clone()],
            vec![a10.clone(), a11.clone()],
        ])
        .expect("non-singular");
        let mut rhs_generic = [b0.clone(), b1.clone()];
        generic.solve_in_place(&mut rhs_generic);

        let primal =
            PrimalJetLu2::factor(vec![vec![a00, a01], vec![a10, a11]]).expect("non-singular");
        let mut rhs_primal = [b0, b1];
        primal
            .solve_in_place(&mut rhs_primal)
            .expect("non-singular");

        for (g, p) in rhs_generic.iter().zip(&rhs_primal) {
            assert!((g.value - p.value).abs() < 1e-9, "value: {g:?} vs {p:?}");
            for k in 0..dim {
                assert!(
                    (g.gradient[k] - p.gradient[k]).abs() < 1e-8,
                    "gradient[{k}]: {g:?} vs {p:?}"
                );
            }
            for i in 0..dim {
                for j in 0..dim {
                    assert!(
                        (g.hessian[i][j] - p.hessian[i][j]).abs() < 1e-7,
                        "hessian[{i}][{j}]: {g:?} vs {p:?}"
                    );
                }
            }
        }
    }

    /// Issue #145 phase 2D's crossover benchmark (decision-gate Q6): wall time of `JetLu`
    /// (formulation 1) vs `PrimalJetLu2` (formulation 2) solving the *same* block-diagonal
    /// system, swept over physical dimension `n_phys`, at fixed jet width. A regular `#[test]`
    /// (not an `#[ignore]`d/criterion benchmark) so it runs under `just check` and prints its
    /// table with `--nocapture` — this reports the comparison, it does not assert a specific
    /// crossover threshold (wall-clock thresholds are too environment-fragile to gate on); the
    /// only assertion is that both formulations keep agreeing as `n_phys` grows, which is what
    /// makes the reported timings trustworthy numbers rather than two different computations.
    #[test]
    fn primal_jet_lu2_vs_generic_jet_lu_wall_time_at_increasing_physical_dimension() {
        let dim = 4;
        println!("n_phys  generic_jet_lu_us  primal_jet_lu2_us");
        let mut rows: Vec<serde_json::Value> = Vec::new();
        for &n_phys in &[1usize, 2, 3, 4, 5, 6, 7, 8, 12, 16] {
            // A block-diagonal stack of the same well-conditioned 2x2-per-block system used by
            // the correctness test above, repeated n_phys/2-ish times to fill an n_phys x n_phys
            // matrix (off-diagonal blocks zero) -- arbitrary but well-conditioned and easy to
            // build at any size, which is all a wall-time comparison needs.
            let n = n_phys.max(2);
            let mut w: Vec<Vec<SecondOrderDual>> = vec![vec![dual(0.0, dim); n]; n];
            for block in (0..n).step_by(2) {
                let p = seed(0.25, dim, 0);
                let q = seed(-0.1, dim, 1);
                w[block][block] = dual(2.0, dim).add(&p);
                if block + 1 < n {
                    w[block][block + 1] = dual(1.0, dim).add(&q);
                    w[block + 1][block] = dual(1.0, dim);
                    w[block + 1][block + 1] = dual(3.0, dim).add(&p).add(&q);
                }
            }
            let rhs: Vec<SecondOrderDual> = (0..n).map(|i| dual(1.0 + i as f64, dim)).collect();

            // Each time is the median of `TRIALS` timings of `REPEATS` solves, so one cold or
            // preempted trial does not decide a row.
            const REPEATS: u32 = 20;
            const TRIALS: usize = 5;
            let median = |mut trials: Vec<f64>| {
                trials.sort_by(f64::total_cmp);
                trials[trials.len() / 2]
            };
            let generic = JetLu::factor(w.clone()).expect("non-singular");
            let mut last_generic = rhs.clone();
            let generic_us = median(
                (0..TRIALS)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        for _ in 0..REPEATS {
                            last_generic = rhs.clone();
                            generic.solve_in_place(&mut last_generic);
                        }
                        started.elapsed().as_secs_f64() * 1e6 / f64::from(REPEATS)
                    })
                    .collect(),
            );

            let primal = PrimalJetLu2::factor(w).expect("non-singular");
            let mut last_primal = rhs.clone();
            let primal_us = median(
                (0..TRIALS)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        for _ in 0..REPEATS {
                            last_primal = rhs.clone();
                            primal
                                .solve_in_place(&mut last_primal)
                                .expect("non-singular");
                        }
                        started.elapsed().as_secs_f64() * 1e6 / f64::from(REPEATS)
                    })
                    .collect(),
            );

            println!("{n_phys:6}  {generic_us:17.2}  {primal_us:17.2}");
            rows.push(serde_json::json!({
                "n_phys": n_phys, "jet_lu_us": generic_us, "primal_jet_lu2_us": primal_us,
            }));

            for (g, p) in last_generic.iter().zip(&last_primal) {
                assert!((g.value - p.value).abs() < 1e-8);
            }
        }

        // `validation/rodas4_jet_comparison/README.md` renders this table from the report
        // (`just rodas4-jet-primal-crossover`, a release build); with the variable unset the test
        // only asserts and prints.
        if let Ok(directory) = std::env::var("MANTRA_RODAS4_JET_REPORT_DIR") {
            let mut report = serde_json::json!({
                "issue": 145,
                "table": "primal_factorization_crossover",
                "jet_width": dim,
                "repeats_per_trial": 20,
                "trials": 5,
                "statistic": "median over trials of the mean time of one solve, microseconds",
                "debug_assertions": cfg!(debug_assertions),
                "rows": rows,
            });
            crate::evidence_provenance::stamp(
                &mut report,
                &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
            );
            let directory = std::path::Path::new(&directory);
            std::fs::create_dir_all(directory).unwrap();
            std::fs::write(
                directory.join("rodas4_jet_primal_crossover.json"),
                serde_json::to_string_pretty(&report).unwrap() + "\n",
            )
            .unwrap();
        }
    }

    #[test]
    fn primal_jet_lu2_rejects_singular_matrix() {
        let dim = 1;
        let zero = dual(0.0, dim);
        let one = dual(1.0, dim);
        let lu = PrimalJetLu2::factor(vec![vec![zero.clone(), zero.clone()], vec![zero, one]])
            .expect("factoring never fails for PrimalLu -- singularity is caught at solve");
        let mut rhs = [dual(1.0, dim), dual(1.0, dim)];
        let err = lu
            .solve_in_place(&mut rhs)
            .expect_err("singular primal matrix should be rejected");
        match err {
            MantraError::OdeSolverFailure { kind, .. } => {
                assert_eq!(kind, OdeSolverFailureKind::SingularStageMatrix);
            }
            other => panic!("expected OdeSolverFailure, got {other:?}"),
        }
    }
}
