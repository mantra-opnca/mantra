//! The occasion-aware latent-effect prior (issue #52 Stage 2, extended by issue #81 Stage 2a
//! phase 4): `Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` over a subject's own latent vector `[eta;
//! kappa_group_0; ...; kappa_group_{K-1}; period_group_0; ...; period_group_{M-1}]` — `Ω` from the
//! subject-level random-effect block, one `Π`-shaped block per occasion group actually present for
//! *this* subject (`K` can vary by subject, since it comes from that subject's own
//! `SubjectOccasionSchedule`), and one `Ρ`-shaped block per period group actually present for this
//! subject (`M` likewise varies, from `SubjectPeriodSchedule::group_count()`). `K = 0`, i.e. a
//! subject with no occasion block at all, degenerates exactly to today's `eta_prior_nll`/
//! `conditional_nll_gradient_hessian_internal` prior term — see
//! `k_zero_reproduces_the_plain_eta_prior_bit_for_bit` below. `M = 0` (no period block, or an
//! occasion-only subject) degenerates the same way one tier up: exactly the `K`-only prior this
//! module already had before phase 4.
//!
//! `logdet = logdet(Ω) + K·logdet(Π) + M·logdet(Ρ)` — each factor's Cholesky is computed once (in
//! `new`) and its logdet reused `K`/`M` times, never a naive dense `(q+Kr+Ms)×(q+Kr+Ms)`
//! block-diagonal-matrix logdet. This reuse is exactly what
//! `logdet_matches_an_independent_dense_block_diagonal_cholesky` cross-checks against a
//! from-scratch dense computation, so a future edit that regresses back to `K`/`M` separate
//! recomputations — or, worse, drops a multiplier entirely — fails a test, not just a benchmark.
//!
//! The period tier is appended *after* the entire kappa block, not interleaved per occasion group —
//! the same layout convention `crates/mantra-engine/src/occasions.rs`'s `subject_period_latent_
//! width`/`period_slot_map` and `occasion_execution.rs`'s `split_latent` already fixed in issue #81
//! Stage 2a phase 3b, reused here unchanged.
//!
//! `eta_prior_nll` and friends are deliberately untouched (that "no speculative call-site edits"
//! phase-2 discipline is now satisfied): `mantra_engine::occasion_execution::
//! conditional_nll_occasion_aware_gradient_hessian` is this type's first caller.
use mantra_types::math;

#[cfg(test)]
use mantra_model::cholesky;
use mantra_model::ExecutableModelPlan;
use mantra_types::Result;

use crate::{logdet_from_cholesky, solve_cholesky};

pub(crate) struct LatentPrior {
    omega_lower: Vec<Vec<f64>>,
    pi_lower: Vec<Vec<f64>>,
    rho_lower: Vec<Vec<f64>>,
    q: usize,
    r: usize,
    k: usize,
    s: usize,
    m: usize,
}

fn quadratic_form(lower: &[Vec<f64>], x: &[f64]) -> Result<f64> {
    let solved = solve_cholesky(lower, x)?;
    Ok(x.iter().zip(solved).map(|(a, b)| a * b).sum())
}

/// Adds `lower`'s implied inverse (`(L Lᵀ)⁻¹`) into the `dim×dim` diagonal block of `hessian`
/// starting at `(offset, offset)`, leaving every other entry untouched — used once for the
/// `Ω⁻¹` block and once per occasion group for its `Π⁻¹` block.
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

impl LatentPrior {
    /// Builds the prior for a subject with `k` occasion groups (that subject's own
    /// `SubjectOccasionSchedule::group_count()`) and `m` period groups (that subject's own
    /// `SubjectPeriodSchedule::group_count()`, issue #81 Stage 2a phase 4). `k`/`m` may each be `0`
    /// regardless of whether `model.occasion_block`/`model.period_block` is present — that
    /// degenerates to the tier(s) with count `0` contributing nothing, since there is then no
    /// corresponding block in the latent vector.
    pub fn new(model: &ExecutableModelPlan, k: usize, m: usize) -> Result<Self> {
        let omega_lower = model.omega_lower()?.to_vec();
        let q = model.eta_dimension();
        let (pi_lower, r) = match &model.occasion_block {
            Some(occasion_block) if k > 0 => {
                (model.pi_lower()?.to_vec(), occasion_block.kappa_ids.len())
            }
            _ => (Vec::new(), 0),
        };
        let (rho_lower, s) = match &model.period_block {
            Some(period_block) if m > 0 => {
                (model.rho_lower()?.to_vec(), period_block.kappa_ids.len())
            }
            _ => (Vec::new(), 0),
        };
        Ok(Self {
            omega_lower,
            pi_lower,
            rho_lower,
            q,
            r,
            k,
            s,
            m,
        })
    }

    pub fn latent_dimension(&self) -> usize {
        self.q + self.r * self.k + self.s * self.m
    }

    /// The prior's diagonal blocks as Cholesky factors, in latent order, the first starting at
    /// `offset`: `Omega`, then `Pi` once per occasion group, then `Rho` once per period group
    /// (issue #271). The same factors `nll`, `gradient` and `add_hessian` use.
    pub fn whitening_blocks(
        &self,
        offset: usize,
    ) -> Vec<crate::prior_whitened_curvature::PriorBlock> {
        use crate::prior_whitened_curvature::PriorBlock;
        let mut blocks = Vec::with_capacity(1 + self.k + self.m);
        if self.q > 0 {
            blocks.push(PriorBlock {
                offset,
                covariance_lower: self.omega_lower.clone(),
            });
        }
        // A tier the plan has no block for has no coordinates, whatever its group count.
        for group in 0..if self.r > 0 { self.k } else { 0 } {
            blocks.push(PriorBlock {
                offset: offset + self.q + group * self.r,
                covariance_lower: self.pi_lower.clone(),
            });
        }
        let period_base = offset + self.q + self.r * self.k;
        for group in 0..if self.s > 0 { self.m } else { 0 } {
            blocks.push(PriorBlock {
                offset: period_base + group * self.s,
                covariance_lower: self.rho_lower.clone(),
            });
        }
        blocks
    }

    /// `logdet(Ω) + k·logdet(Π) + m·logdet(Ρ)`.
    pub fn logdet(&self) -> f64 {
        logdet_from_cholesky(&self.omega_lower)
            + self.k as f64 * logdet_from_cholesky(&self.pi_lower)
            + self.m as f64 * logdet_from_cholesky(&self.rho_lower)
    }

    /// `0.5·latentᵀ·Σ⁻¹·latent + 0.5·logdet(Σ) + 0.5·dim·ln(2π)`, where
    /// `Σ = Ω ⊕ (I_K ⊗ Π) ⊕ (I_M ⊗ Ρ)` — the negative log density of `latent ~ N(0, Σ)`,
    /// reproducing `eta_prior_nll`'s exact formula when `k == 0 && m == 0`.
    pub fn nll(&self, latent: &[f64]) -> Result<f64> {
        assert_eq!(latent.len(), self.latent_dimension());
        let mut quad = quadratic_form(&self.omega_lower, &latent[..self.q])?;
        for group in 0..self.k {
            let start = self.q + group * self.r;
            quad += quadratic_form(&self.pi_lower, &latent[start..start + self.r])?;
        }
        let period_base = self.q + self.r * self.k;
        for group in 0..self.m {
            let start = period_base + group * self.s;
            quad += quadratic_form(&self.rho_lower, &latent[start..start + self.s])?;
        }
        let dim = self.latent_dimension() as f64;
        Ok(0.5 * quad + 0.5 * self.logdet() + 0.5 * dim * math::ln(2.0 * std::f64::consts::PI))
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
        let period_base = self.q + self.r * self.k;
        for group in 0..self.m {
            let start = period_base + group * self.s;
            let block = solve_cholesky(&self.rho_lower, &latent[start..start + self.s])?;
            gradient[start..start + self.s].copy_from_slice(&block);
        }
        Ok(gradient)
    }

    /// Adds this prior to an observation-term carrier over `latent`, in the latent basis: its
    /// value to `conditional_nll`, `Σ⁻¹·latent` to the gradient and `Σ⁻¹` to the Hessian (or to a
    /// non-symmetric Jacobian of an estimating equation, whose prior term is the same).
    pub fn add_to_carrier(
        &self,
        latent: &[f64],
        carrier: &mut crate::SubjectModeCarrier,
    ) -> Result<()> {
        let prior_nll = self.nll(latent)?;
        for (g, p) in carrier.gradient.iter_mut().zip(self.gradient(latent)?) {
            *g += p;
        }
        self.hessian_add_into(&mut carrier.hessian)?;
        carrier.conditional_nll += prior_nll;
        Ok(())
    }

    /// Adds this prior's Hessian (`Σ⁻¹`: block-diagonal, `Ω⁻¹` on the eta block, `Π⁻¹` repeated
    /// `k` times and `Ρ⁻¹` repeated `m` times on the diagonal, exactly zero cross-block) into
    /// `hessian`, which must already be `latent_dimension() × latent_dimension()`.
    pub fn hessian_add_into(&self, hessian: &mut [Vec<f64>]) -> Result<()> {
        add_inverse_block(hessian, &self.omega_lower, 0)?;
        for group in 0..self.k {
            add_inverse_block(hessian, &self.pi_lower, self.q + group * self.r)?;
        }
        let period_base = self.q + self.r * self.k;
        for group in 0..self.m {
            add_inverse_block(hessian, &self.rho_lower, period_base + group * self.s)?;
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

    /// A one-compartment IV-bolus model with an occasion-level `Π` block and a period-level `Ρ`
    /// block, both genuinely wired into `CL_i` (not a synthetic no-op effect), for issue #81 Stage
    /// 2a phase 4's own tests. Deliberately minimal/self-contained rather than reusing
    /// `occasion_execution.rs`'s private `period_iov_plan` — `LatentPrior` only reads
    /// `model.omega`/`model.occasion_block`/`model.period_block`, so no kernel/dosing detail
    /// beyond "compiles" matters here.
    fn period_plan() -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "latent-prior-period",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose", "every_nth": 2},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}},
                    {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
                     "level": {"period": {
                         "trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [{"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    #[test]
    fn k_zero_reproduces_the_plain_eta_prior_bit_for_bit() {
        let plan = oral_plan();
        let prior = LatentPrior::new(&plan, 0, 0).unwrap();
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
        let occasion_prior = LatentPrior::new(&occasion_plan, 0, 0).unwrap();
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

    /// `m=0` on a period-capable model (issue #81 Stage 2a phase 4) must reproduce exactly the
    /// `k`-only prior this module had before the Rho tier existed — the period block being
    /// `Some` must not change `m=0` behavior at all, mirroring `k_zero_reproduces_the_plain_eta_
    /// prior_bit_for_bit`'s own argument one tier up.
    #[test]
    fn m_zero_reproduces_the_k_only_prior_bit_for_bit() {
        let plan = period_plan();
        let k = 2;
        let period_prior = LatentPrior::new(&plan, k, 0).unwrap();
        let occasion_only_dim = plan.eta_dimension() + plan.kappa_dimension() * k;
        assert_eq!(period_prior.latent_dimension(), occasion_only_dim);
        let latent: Vec<f64> = (0..occasion_only_dim)
            .map(|i| 0.05 * (i as f64 + 1.0))
            .collect();
        let expected_logdet = logdet_from_cholesky(&cholesky(&plan.omega).unwrap())
            + k as f64
                * logdet_from_cholesky(
                    &cholesky(&plan.occasion_block.as_ref().unwrap().pi).unwrap(),
                );
        assert!((period_prior.logdet() - expected_logdet).abs() < 1e-10);
        // `nll` must equal the plain occasion-only formula (`Ω` block plus `k` copies of the `Π`
        // block, no third term) even though `model.period_block` is `Some` — a period block being
        // present must not perturb `m=0` behavior at all.
        let omega_lower = cholesky(&plan.omega).unwrap();
        let pi_lower = cholesky(&plan.occasion_block.as_ref().unwrap().pi).unwrap();
        let r = plan.kappa_dimension();
        let mut expected_quad =
            quadratic_form(&omega_lower, &latent[..plan.eta_dimension()]).unwrap();
        for group in 0..k {
            let start = plan.eta_dimension() + group * r;
            expected_quad += quadratic_form(&pi_lower, &latent[start..start + r]).unwrap();
        }
        let dim = occasion_only_dim as f64;
        let expected_nll = 0.5 * expected_quad
            + 0.5 * expected_logdet
            + 0.5 * dim * math::ln(2.0 * std::f64::consts::PI);
        assert!((period_prior.nll(&latent).unwrap() - expected_nll).abs() < 1e-10);
    }

    /// Independent dense block-diagonal logdet, built from scratch (its own Cholesky, not the
    /// production `cholesky`/`logdet_from_cholesky` pair `LatentPrior` itself uses) — this is the
    /// "provably exact" claim in the module doc comment made concrete as a cross-check, and would
    /// fail if `LatentPrior::logdet` forgot the `k·`/`m·` multiplier or recomputed `logdet(Π)`/
    /// `logdet(Ρ)` with a mismatched sign/scale. `rho`/`m` are `None`/`0` for the occasion-only
    /// (pre-phase-4) case.
    fn dense_block_diagonal_logdet(
        omega: &[Vec<f64>],
        pi: &[Vec<f64>],
        k: usize,
        rho: Option<&[Vec<f64>]>,
        m: usize,
    ) -> f64 {
        let q = omega.len();
        let r = pi.len();
        let s = rho.map_or(0, <[Vec<f64>]>::len);
        let dim = q + r * k + s * m;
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
        if let Some(rho) = rho {
            let period_base = q + r * k;
            for group in 0..m {
                for i in 0..s {
                    for j in 0..s {
                        dense[period_base + group * s + i][period_base + group * s + j] = rho[i][j];
                    }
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
        2.0 * (0..dim).map(|i| math::ln(lower[i][i])).sum::<f64>()
    }

    #[test]
    fn logdet_matches_an_independent_dense_block_diagonal_cholesky() {
        let plan = iov_plan();
        for k in [1usize, 2, 5] {
            let prior = LatentPrior::new(&plan, k, 0).unwrap();
            let expected = dense_block_diagonal_logdet(
                &plan.omega,
                &plan.occasion_block.as_ref().unwrap().pi,
                k,
                None,
                0,
            );
            assert!(
                (prior.logdet() - expected).abs() < 1e-10,
                "k={k}: {} vs {expected}",
                prior.logdet()
            );
        }
    }

    #[test]
    fn logdet_matches_an_independent_dense_block_diagonal_cholesky_with_a_period_tier() {
        let plan = period_plan();
        for (k, m) in [(1usize, 1usize), (2, 3), (5, 0)] {
            let prior = LatentPrior::new(&plan, k, m).unwrap();
            let expected = dense_block_diagonal_logdet(
                &plan.omega,
                &plan.occasion_block.as_ref().unwrap().pi,
                k,
                Some(&plan.period_block.as_ref().unwrap().rho),
                m,
            );
            assert!(
                (prior.logdet() - expected).abs() < 1e-10,
                "k={k}, m={m}: {} vs {expected}",
                prior.logdet()
            );
        }
    }

    #[test]
    fn gradient_and_hessian_match_finite_differences() {
        let plan = iov_plan();
        let k = 3;
        let prior = LatentPrior::new(&plan, k, 0).unwrap();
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

    #[test]
    fn gradient_and_hessian_with_a_period_tier_match_finite_differences() {
        let plan = period_plan();
        let (k, m) = (3, 2);
        let prior = LatentPrior::new(&plan, k, m).unwrap();
        let dim = prior.latent_dimension();
        let r = plan.occasion_block.as_ref().unwrap().kappa_ids.len();
        let s = plan.period_block.as_ref().unwrap().kappa_ids.len();
        assert_eq!(dim, plan.eta_dimension() + r * k + s * m);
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
        // Period-group cross blocks, and every period-group-vs-occasion-group cross block, are
        // exactly zero — the same block-diagonal claim the occasion-only test above makes, now
        // checked one tier deeper.
        let period_base = prior.q + r * k;
        for gi in 0..m {
            for gj in 0..m {
                if gi == gj {
                    continue;
                }
                let start_i = period_base + gi * s;
                let start_j = period_base + gj * s;
                for a in 0..s {
                    for b in 0..s {
                        assert_eq!(hessian[start_i + a][start_j + b], 0.0);
                    }
                }
            }
        }
        for occasion_group in 0..k {
            for period_group in 0..m {
                let occasion_start = prior.q + occasion_group * r;
                let period_start = period_base + period_group * s;
                for a in 0..r {
                    for b in 0..s {
                        assert_eq!(hessian[occasion_start + a][period_start + b], 0.0);
                        assert_eq!(hessian[period_start + b][occasion_start + a], 0.0);
                    }
                }
            }
        }
    }
}
