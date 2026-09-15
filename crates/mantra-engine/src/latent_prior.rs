//! The occasion-aware latent-effect prior (issue #52 Stage 2): `Ω ⊕ (I_K ⊗ Π)` over a subject's
//! own latent vector `[eta; kappa_group_0; ...; kappa_group_{K-1}]` — `Ω` from the subject-level
//! random-effect block, one `Π`-shaped block per occasion group actually present for *this*
//! subject (`K` can vary by subject, since it comes from that subject's own
//! `SubjectOccasionSchedule`). `K = 0`, i.e. a subject with no occasion block at all, degenerates
//! exactly to today's `eta_prior_nll`/`conditional_nll_gradient_hessian_internal` prior term — see
//! `k_zero_reproduces_the_plain_eta_prior_bit_for_bit` below.
//!
//! `logdet = logdet(Ω) + K·logdet(Π)` — each factor's Cholesky is computed once (in `new`) and its
//! logdet reused `K` times, never a naive dense `(q+Kr)×(q+Kr)` block-diagonal-matrix logdet. This
//! reuse is exactly what `logdet_matches_an_independent_dense_block_diagonal_cholesky` cross-checks
//! against a from-scratch dense computation, so a future edit that regresses back to `K` separate
//! recomputations — or, worse, drops the `K·` multiplier entirely — fails a test, not just a
//! benchmark.
//!
//! This type only holds the prior; it is not yet wired into any engine call site (`eta_prior_nll`
//! and friends are untouched). Wiring happens where Stage 2's later phases actually need it
//! (piecewise kernel execution and the occasion-aware inner conditional-mode search), so there is
//! no speculative edit to a call site with no caller yet.

use mantra_model::{cholesky, ExecutableModelPlan};
use mantra_types::Result;

use crate::{logdet_from_cholesky, solve_cholesky};

// Issue #52 Stage 2 phase 2: this type has no caller yet — wiring lands in the phase that
// actually needs it (piecewise kernel execution and the occasion-aware inner conditional-mode
// search), per the plan's "no speculative call-site edits" discipline. `#[allow(dead_code)]`
// is temporary and must be removed once that wiring lands.
#[allow(dead_code)]
pub(crate) struct LatentPrior {
    omega_lower: Vec<Vec<f64>>,
    pi_lower: Vec<Vec<f64>>,
    q: usize,
    r: usize,
    k: usize,
}

#[allow(dead_code)]
fn quadratic_form(lower: &[Vec<f64>], x: &[f64]) -> Result<f64> {
    let solved = solve_cholesky(lower, x)?;
    Ok(x.iter().zip(solved).map(|(a, b)| a * b).sum())
}

/// Adds `lower`'s implied inverse (`(L Lᵀ)⁻¹`) into the `dim×dim` diagonal block of `hessian`
/// starting at `(offset, offset)`, leaving every other entry untouched — used once for the
/// `Ω⁻¹` block and once per occasion group for its `Π⁻¹` block.
#[allow(dead_code)]
fn add_inverse_block(hessian: &mut [Vec<f64>], lower: &[Vec<f64>], offset: usize) -> Result<()> {
    let dim = lower.len();
    for a in 0..dim {
        let mut basis = vec![0.0; dim];
        basis[a] = 1.0;
        let column = solve_cholesky(lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[offset + b][offset + a] += value;
        }
    }
    Ok(())
}

#[allow(dead_code)]
impl LatentPrior {
    /// Builds the prior for a subject with `k` occasion groups (that subject's own
    /// `SubjectOccasionSchedule::group_count()`). `k` may be `0` regardless of whether
    /// `model.occasion_block` is present — that degenerates to the plain eta-only prior with no
    /// `Π` contribution at all, since there is then no kappa block in the latent vector.
    pub fn new(model: &ExecutableModelPlan, k: usize) -> Result<Self> {
        let omega_lower = cholesky(&model.omega)?;
        let q = model.eta_dimension();
        let (pi_lower, r) = match &model.occasion_block {
            Some(occasion_block) if k > 0 => (
                cholesky(&occasion_block.pi)?,
                occasion_block.kappa_ids.len(),
            ),
            _ => (Vec::new(), 0),
        };
        Ok(Self {
            omega_lower,
            pi_lower,
            q,
            r,
            k,
        })
    }

    pub fn latent_dimension(&self) -> usize {
        self.q + self.r * self.k
    }

    /// `logdet(Ω) + k·logdet(Π)`.
    pub fn logdet(&self) -> f64 {
        logdet_from_cholesky(&self.omega_lower)
            + self.k as f64 * logdet_from_cholesky(&self.pi_lower)
    }

    /// `0.5·latentᵀ·Σ⁻¹·latent + 0.5·logdet(Σ) + 0.5·dim·ln(2π)`, where `Σ = Ω ⊕ (I_K ⊗ Π)` — the
    /// negative log density of `latent ~ N(0, Σ)`, reproducing `eta_prior_nll`'s exact formula
    /// when `k == 0`.
    pub fn nll(&self, latent: &[f64]) -> Result<f64> {
        assert_eq!(latent.len(), self.latent_dimension());
        let mut quad = quadratic_form(&self.omega_lower, &latent[..self.q])?;
        for group in 0..self.k {
            let start = self.q + group * self.r;
            quad += quadratic_form(&self.pi_lower, &latent[start..start + self.r])?;
        }
        let dim = self.latent_dimension() as f64;
        Ok(0.5 * quad + 0.5 * self.logdet() + 0.5 * dim * (2.0 * std::f64::consts::PI).ln())
    }

    /// The gradient of [`Self::nll`] with respect to `latent`: `Σ⁻¹·latent`, block by block.
    pub fn gradient(&self, latent: &[f64]) -> Result<Vec<f64>> {
        assert_eq!(latent.len(), self.latent_dimension());
        let mut gradient = vec![0.0; self.latent_dimension()];
        gradient[..self.q].copy_from_slice(&solve_cholesky(&self.omega_lower, &latent[..self.q])?);
        for group in 0..self.k {
            let start = self.q + group * self.r;
            let block = solve_cholesky(&self.pi_lower, &latent[start..start + self.r])?;
            gradient[start..start + self.r].copy_from_slice(&block);
        }
        Ok(gradient)
    }

    /// Adds this prior's Hessian (`Σ⁻¹`: block-diagonal, `Ω⁻¹` on the eta block, `Π⁻¹` repeated
    /// `k` times on the diagonal, exactly zero cross-block) into `hessian`, which must already be
    /// `latent_dimension() × latent_dimension()`.
    pub fn hessian_add_into(&self, hessian: &mut [Vec<f64>]) -> Result<()> {
        add_inverse_block(hessian, &self.omega_lower, 0)?;
        for group in 0..self.k {
            add_inverse_block(hessian, &self.pi_lower, self.q + group * self.r)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eta_prior_nll;
    use mantra_model::load_model_package;

    fn oral_plan() -> ExecutableModelPlan {
        load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    fn iov_plan() -> ExecutableModelPlan {
        load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap()
    }

    #[test]
    fn k_zero_reproduces_the_plain_eta_prior_bit_for_bit() {
        let plan = oral_plan();
        let prior = LatentPrior::new(&plan, 0).unwrap();
        assert_eq!(prior.latent_dimension(), plan.eta_dimension());
        let eta = [0.1, -0.2, 0.05];
        assert_eq!(
            prior.nll(&eta).unwrap(),
            eta_prior_nll(&eta, &plan.omega).unwrap(),
            "LatentPrior::nll must match eta_prior_nll bit-for-bit at k=0"
        );
        // Same check on the occasion-capable model, evaluated with k=0 (no occasion groups in
        // play) — occasion_block being Some must not change the k=0 behavior at all.
        let occasion_plan = iov_plan();
        let occasion_prior = LatentPrior::new(&occasion_plan, 0).unwrap();
        assert_eq!(
            occasion_prior.latent_dimension(),
            occasion_plan.eta_dimension()
        );
        let occasion_eta = vec![0.3; occasion_plan.eta_dimension()];
        assert_eq!(
            occasion_prior.nll(&occasion_eta).unwrap(),
            eta_prior_nll(&occasion_eta, &occasion_plan.omega).unwrap()
        );
    }

    /// Independent dense block-diagonal logdet, built from scratch (its own Cholesky, not the
    /// production `cholesky`/`logdet_from_cholesky` pair `LatentPrior` itself uses) — this is the
    /// "provably exact" claim in the module doc comment made concrete as a cross-check, and would
    /// fail if `LatentPrior::logdet` forgot the `k·` multiplier or recomputed `logdet(Π)` with a
    /// mismatched sign/scale.
    fn dense_block_diagonal_logdet(omega: &[Vec<f64>], pi: &[Vec<f64>], k: usize) -> f64 {
        let q = omega.len();
        let r = pi.len();
        let dim = q + r * k;
        let mut dense = vec![vec![0.0; dim]; dim];
        for i in 0..q {
            dense[i][..q].copy_from_slice(&omega[i]);
        }
        for group in 0..k {
            for i in 0..r {
                for j in 0..r {
                    dense[q + group * r + i][q + group * r + j] = pi[i][j];
                }
            }
        }
        // Plain from-scratch Cholesky logdet: 2 * sum(ln(diagonal)).
        let mut lower = vec![vec![0.0; dim]; dim];
        for i in 0..dim {
            for j in 0..=i {
                let mut sum = dense[i][j];
                for (left, right) in lower[i][..j].iter().zip(lower[j][..j].iter()) {
                    sum -= left * right;
                }
                if i == j {
                    lower[i][j] = sum.sqrt();
                } else {
                    lower[i][j] = sum / lower[j][j];
                }
            }
        }
        2.0 * (0..dim).map(|i| lower[i][i].ln()).sum::<f64>()
    }

    #[test]
    fn logdet_matches_an_independent_dense_block_diagonal_cholesky() {
        let plan = iov_plan();
        for k in [1usize, 2, 5] {
            let prior = LatentPrior::new(&plan, k).unwrap();
            let expected = dense_block_diagonal_logdet(
                &plan.omega,
                &plan.occasion_block.as_ref().unwrap().pi,
                k,
            );
            assert!(
                (prior.logdet() - expected).abs() < 1e-10,
                "k={k}: {} vs {expected}",
                prior.logdet()
            );
        }
    }

    #[test]
    fn gradient_and_hessian_match_finite_differences() {
        let plan = iov_plan();
        let k = 3;
        let prior = LatentPrior::new(&plan, k).unwrap();
        let dim = prior.latent_dimension();
        let latent: Vec<f64> = (0..dim).map(|i| 0.05 * (i as f64 + 1.0)).collect();
        let gradient = prior.gradient(&latent).unwrap();
        let step = 1e-6;
        for i in 0..dim {
            let mut plus = latent.clone();
            plus[i] += step;
            let mut minus = latent.clone();
            minus[i] -= step;
            let fd = (prior.nll(&plus).unwrap() - prior.nll(&minus).unwrap()) / (2.0 * step);
            assert!(
                (gradient[i] - fd).abs() < 1e-5,
                "gradient[{i}] = {}, fd = {fd}",
                gradient[i]
            );
        }
        let mut hessian = vec![vec![0.0; dim]; dim];
        prior.hessian_add_into(&mut hessian).unwrap();
        for i in 0..dim {
            let mut plus = latent.clone();
            plus[i] += step;
            let mut minus = latent.clone();
            minus[i] -= step;
            let gradient_plus = prior.gradient(&plus).unwrap();
            let gradient_minus = prior.gradient(&minus).unwrap();
            for j in 0..dim {
                let fd = (gradient_plus[j] - gradient_minus[j]) / (2.0 * step);
                assert!(
                    (hessian[j][i] - fd).abs() < 1e-4,
                    "hessian[{j}][{i}] = {}, fd = {fd}",
                    hessian[j][i]
                );
            }
        }
        // Cross-group blocks are exactly zero.
        let r = plan.occasion_block.as_ref().unwrap().kappa_ids.len();
        for gi in 0..k {
            for gj in 0..k {
                if gi == gj {
                    continue;
                }
                let start_i = prior.q + gi * r;
                let start_j = prior.q + gj * r;
                for a in 0..r {
                    for b in 0..r {
                        assert_eq!(hessian[start_i + a][start_j + b], 0.0);
                    }
                }
            }
        }
    }
}
