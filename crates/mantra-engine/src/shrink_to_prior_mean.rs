//! `shrink_to_prior_mean`: the third Stage 2 occasion-level latent-treatment strategy for issue
//! #52 (inter-occasion variability). It adapts #77's `UnidentifiableEtaPolicy::ShrinkToPriorMean`
//! from subject-level eta to occasion-level kappa.
//!
//! Screening is *numerical*, not structural: a kappa coordinate whose data-only Fisher
//! information at the prior mean (`latent = 0`) falls below `identifiability_threshold` is not
//! searched. It is pinned to its conditional prior mean given the identified coordinates. The
//! prior `Ω ⊕ (I_K ⊗ Π)` has no covariance across blocks, so that conditional mean is computed
//! within each occasion group: `κ_U = Π_UA Π_AA⁻¹ κ_A`, or exactly `0` when a whole group is
//! screened out. Eta is never screened here; that remains #77's own policy.
//!
//! The search runs over the identified coordinates only, on the full objective restricted to that
//! linear subspace. The Laplace value then evaluates the full-width objective and Hessian at the
//! lifted mode, exactly as #77's eta path does. That is this strategy's approximation: the true
//! mode's shrunk coordinates are not exactly at their prior mean, so the full gradient there is
//! not zero (`full_gradient_norm` reports how far off it is).
//!
//! For a `StructurallyNonInformative` group the data information is exactly zero, the true mode
//! *is* at the prior mean, and the result agrees with `joint_laplace` and
//! `structural_marginalization`. For `CarryOverOnly` groups — which `structural_marginalization`
//! cannot touch — it is a genuine approximation whose error falls with the group's information.

use mantra_data::SubjectEvents;
use mantra_model::{cholesky, ExecutableModelPlan};
use mantra_types::Result;

use crate::block_elimination::{ArrowSchur, EstimatingEquationJacobian};
use crate::occasion_execution::{
    conditional_nll_occasion_aware_gradient_hessian, evaluate_subject_occasion_aware_laplace,
    laplace_nll_from, newton_mode_search, subject_occasion_aware_data_fisher_information,
    DenseDampedCholesky, KappaCoordinateProvenance, LineSearchMerit, ModeLinearAlgebra,
    SearchTermination, TrustRegion,
};
use crate::occasions::SubjectOccasionSchedule;
use crate::{solve_cholesky, SubjectModeCarrier};

/// The `shrink_to_prior_mean` strategy's outcome for one subject (issue #52 Stage 2).
#[derive(Debug, Clone)]
pub struct ShrinkToPriorMeanResult {
    /// Full width `[eta; kappa_group_0; ...]`, shrunk coordinates at their conditional prior mean.
    pub mode: Vec<f64>,
    /// Diagonal of the posterior covariance at `mode`, full width, same order as `mode` (issue
    /// #52 Stage 3). A searched coordinate's entry is the diagonal of `(TᵀHT)⁻¹`, `T` the
    /// conditional-prior-mean lift — the exact curvature the Newton search itself inverted for its
    /// step, restricted to the identified subspace. A shrunk (pinned) coordinate's entry is its
    /// conditional prior variance instead (`kappa_coordinate_provenance`'s own value): the dense
    /// Hessian at `mode` is not evaluated at a stationary point in that direction
    /// (`full_gradient_norm` is generally nonzero there), so inverting it would not be a posterior
    /// variance.
    pub posterior_variance: Vec<f64>,
    /// Every kappa coordinate's provenance, full width (eta is never screened here, so its entries
    /// are always [`KappaCoordinateProvenance::Estimated`]); issue #52 Stage 3.
    pub kappa_coordinate_provenance: Vec<KappaCoordinateProvenance>,
    /// Global latent indices that were shrunk rather than searched, ascending.
    pub shrunk_coordinates: Vec<usize>,
    /// `<kappa id>@<group label>` for each shrunk coordinate.
    pub shrunk_coordinate_labels: Vec<String>,
    /// Groups whose every kappa coordinate was shrunk (so their kappa is exactly zero).
    pub fully_shrunk_groups: Vec<usize>,
    /// The data-only Fisher information diagonal at `latent = 0`, full width, that screening used.
    pub data_information_diagonal: Vec<f64>,
    /// Width of the Newton search.
    pub reduced_latent_dimension: usize,
    pub full_latent_dimension: usize,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub iterations: usize,
    pub converged: bool,
    /// Gradient norm in the searched coordinates (the convergence criterion).
    pub reduced_gradient_norm: f64,
    /// Full-width gradient norm at the lifted mode: nonzero exactly when shrinking moved the
    /// point away from the true joint mode.
    pub full_gradient_norm: f64,
}

/// The linear lift `latent = T · searched` from the identified coordinates to the full latent
/// vector: identity rows for identified coordinates, conditional-mean rows for shrunk ones.
///
/// `T` is block diagonal — the eta block is the identity, and each group's kappa block mixes only
/// within that group — so it is stored per block. Projecting an arrow-shaped Hessian therefore
/// yields an arrow-shaped one again, with block sizes [`Self::searched_block_sizes`].
#[derive(Debug, Clone)]
pub(crate) struct KappaShrinkProjection {
    blocks: Vec<LiftBlock>,
}

#[derive(Debug, Clone)]
struct LiftBlock {
    full_offset: usize,
    searched_offset: usize,
    /// `full block size × searched block size`.
    lift: Vec<Vec<f64>>,
    /// Local (within-block) row indices that are searched, in the same order as `lift`'s columns.
    identified: Vec<usize>,
    /// `Some(conditional prior variance)` for a shrunk row, `None` for a searched one; one entry
    /// per local row (issue #52 Stage 3).
    prior_variance: Vec<Option<f64>>,
}

impl LiftBlock {
    fn searched_size(&self) -> usize {
        self.lift.first().map_or(0, Vec::len)
    }
}

impl KappaShrinkProjection {
    /// `shrunk` are global latent indices, all of which must be kappa coordinates.
    pub(crate) fn new(
        model: &ExecutableModelPlan,
        group_count: usize,
        shrunk: &[usize],
    ) -> Result<Self> {
        let q = model.eta_dimension();
        let r = model.kappa_dimension();
        let identity = |size: usize| -> Vec<Vec<f64>> {
            (0..size)
                .map(|i| (0..size).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
                .collect()
        };
        let mut blocks = vec![LiftBlock {
            full_offset: 0,
            searched_offset: 0,
            lift: identity(q),
            identified: (0..q).collect(),
            prior_variance: vec![None; q],
        }];
        let mut searched_offset = q;
        for group in 0..group_count {
            let offset = q + group * r;
            let local_identified: Vec<usize> = (0..r)
                .filter(|local| !shrunk.contains(&(offset + local)))
                .collect();
            let mut lift = vec![vec![0.0; local_identified.len()]; r];
            for (column, &a) in local_identified.iter().enumerate() {
                lift[a][column] = 1.0;
            }
            let local_shrunk: Vec<usize> = (0..r)
                .filter(|local| shrunk.contains(&(offset + local)))
                .collect();
            let mut prior_variance = vec![None; r];
            // Nothing shrunk, or the whole group shrunk (its conditional mean is exactly 0): the
            // lift is already complete. Otherwise shrunk rows get `Π_UA Π_AA⁻¹`.
            if !local_shrunk.is_empty() && !local_identified.is_empty() {
                let pi = &model
                    .occasion_block
                    .as_ref()
                    .expect("r > 0 implies an occasion block")
                    .pi;
                let pi_aa: Vec<Vec<f64>> = local_identified
                    .iter()
                    .map(|&a| local_identified.iter().map(|&b| pi[a][b]).collect())
                    .collect();
                let pi_aa_lower = cholesky(&pi_aa)?;
                for &u in &local_shrunk {
                    let rhs: Vec<f64> = local_identified.iter().map(|&a| pi[u][a]).collect();
                    let x = solve_cholesky(&pi_aa_lower, &rhs)?;
                    // Π_UU - Π_UA Π_AA⁻¹ Π_AU, the conditional variance matching the conditional
                    // mean `lift[u] = Π_UA Π_AA⁻¹` just solved for (issue #52 Stage 3): `x` is
                    // `Π_AA⁻¹ Π_AU` (symmetric `Π_AU = Π_UAᵀ`), so `rhs · x = Π_UA Π_AA⁻¹ Π_AU`.
                    let coupled_variance: f64 =
                        rhs.iter().zip(&x).map(|(pi_ua, x)| pi_ua * x).sum();
                    prior_variance[u] = Some((pi[u][u] - coupled_variance).max(0.0));
                    lift[u] = x;
                }
            } else if !local_shrunk.is_empty() {
                // The whole group is shrunk: no coordinates to condition on, so the conditional
                // variance is exactly the marginal prior variance.
                let pi = &model
                    .occasion_block
                    .as_ref()
                    .expect("r > 0 implies an occasion block")
                    .pi;
                for &u in &local_shrunk {
                    prior_variance[u] = Some(pi[u][u].max(0.0));
                }
            }
            let block = LiftBlock {
                full_offset: offset,
                searched_offset,
                lift,
                identified: local_identified,
                prior_variance,
            };
            searched_offset += block.searched_size();
            blocks.push(block);
        }
        Ok(Self { blocks })
    }

    pub(crate) fn searched_dimension(&self) -> usize {
        self.blocks.iter().map(LiftBlock::searched_size).sum()
    }

    /// Searched width of each kappa group's block, in group order (the eta block excluded).
    pub(crate) fn searched_block_sizes(&self) -> Vec<usize> {
        self.blocks[1..]
            .iter()
            .map(LiftBlock::searched_size)
            .collect()
    }

    /// The full-width latent index every searched coordinate lifts from, in the same order as
    /// [`Self::searched_dimension`]'s columns (issue #52 Stage 3) — the map a reduced-space
    /// posterior variance needs to land back in a full-width report.
    pub(crate) fn searched_full_indices(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .flat_map(|block| block.identified.iter().map(move |&a| block.full_offset + a))
            .collect()
    }

    /// Every full-width coordinate's provenance (issue #52 Stage 3): [`KappaCoordinateProvenance::Pinned`]
    /// with its conditional prior variance for a shrunk row, [`KappaCoordinateProvenance::Estimated`]
    /// otherwise. `structural_marginalization` is this strategy's sibling, not itself, so no
    /// coordinate here is ever [`KappaCoordinateProvenance::Marginalized`].
    pub(crate) fn full_provenance(&self) -> Vec<KappaCoordinateProvenance> {
        self.blocks
            .iter()
            .flat_map(|block| {
                block.prior_variance.iter().map(|entry| match entry {
                    Some(conditional_prior_variance) => KappaCoordinateProvenance::Pinned {
                        conditional_prior_variance: *conditional_prior_variance,
                    },
                    None => KappaCoordinateProvenance::Estimated,
                })
            })
            .collect()
    }

    pub(crate) fn lift(&self, searched: &[f64]) -> Vec<f64> {
        let mut full = Vec::new();
        for block in &self.blocks {
            let x = &searched[block.searched_offset..block.searched_offset + block.searched_size()];
            full.extend(
                block
                    .lift
                    .iter()
                    .map(|row| row.iter().zip(x).map(|(t, x)| t * x).sum::<f64>()),
            );
        }
        full
    }

    /// `Tᵀ g`.
    pub(crate) fn project_gradient(&self, gradient: &[f64]) -> Vec<f64> {
        let mut projected = Vec::with_capacity(self.searched_dimension());
        for block in &self.blocks {
            let g = &gradient[block.full_offset..block.full_offset + block.lift.len()];
            projected.extend((0..block.searched_size()).map(|column| {
                block
                    .lift
                    .iter()
                    .zip(g)
                    .map(|(row, g)| row[column] * g)
                    .sum::<f64>()
            }));
        }
        projected
    }

    /// `Tᵀ H T`, block by block.
    pub(crate) fn project_curvature(&self, hessian: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let m = self.searched_dimension();
        let mut projected = vec![vec![0.0; m]; m];
        for left in &self.blocks {
            for right in &self.blocks {
                // H_lr T_r: left full rows × right searched columns.
                let h_t: Vec<Vec<f64>> = (0..left.lift.len())
                    .map(|i| {
                        let row = &hessian[left.full_offset + i]
                            [right.full_offset..right.full_offset + right.lift.len()];
                        (0..right.searched_size())
                            .map(|column| {
                                row.iter()
                                    .zip(&right.lift)
                                    .map(|(h, t)| h * t[column])
                                    .sum::<f64>()
                            })
                            .collect()
                    })
                    .collect();
                for a in 0..left.searched_size() {
                    for b in 0..right.searched_size() {
                        projected[left.searched_offset + a][right.searched_offset + b] =
                            left.lift.iter().zip(&h_t).map(|(t, ht)| t[a] * ht[b]).sum();
                    }
                }
            }
        }
        projected
    }
}

/// The full-width posterior-variance diagonal and provenance a screened Newton search's dense
/// full-width Hessian at the lifted mode implies (issue #52 Stage 3): the reduced curvature `TᵀHT`
/// inverted for the searched coordinates (the exact curvature the search itself used for its
/// Newton step), and each pinned coordinate's conditional prior variance instead of a value read
/// off a Hessian that was never evaluated at a stationary point in that direction. Shared by
/// `shrink_to_prior_mean`'s own general case and the composed treatment's screened joint/block
/// paths, since all three lift a Newton search over `Π` the same way — `full_hessian` may be dense
/// (`joint_laplace`-style) or arrow-shaped-but-densely-stored (`block_elimination`'s washout-
/// truncated carrier); `project_curvature` does not care which.
pub(crate) fn shrink_posterior_variance(
    model: &ExecutableModelPlan,
    group_count: usize,
    shrunk: &[usize],
    full_hessian: &[Vec<f64>],
) -> Result<(Vec<f64>, Vec<KappaCoordinateProvenance>)> {
    let projection = KappaShrinkProjection::new(model, group_count, shrunk)?;
    let reduced_hessian = projection.project_curvature(full_hessian);
    let reduced_variance =
        crate::posterior_variance::dense_posterior_variance_diagonal(&reduced_hessian)?;
    let provenance = projection.full_provenance();
    let mut posterior_variance = vec![0.0; full_hessian.len()];
    for (reduced_index, full_index) in projection.searched_full_indices().into_iter().enumerate() {
        posterior_variance[full_index] = reduced_variance[reduced_index];
    }
    for (full_index, entry) in provenance.iter().enumerate() {
        if let KappaCoordinateProvenance::Pinned {
            conditional_prior_variance,
        } = entry
        {
            posterior_variance[full_index] = *conditional_prior_variance;
        }
    }
    Ok((posterior_variance, provenance))
}

/// Runs `shrink_to_prior_mean` for one subject (issue #52 Stage 2). A kappa coordinate is kept
/// (searched) when its data-information diagonal is `>= identifiability_threshold`, matching
/// #77's convention. When nothing is shrunk this delegates to `joint_laplace` unmodified, so the
/// result is bit-for-bit identical in that case.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_subject_occasion_aware_shrink_to_prior_mean(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    identifiability_threshold: f64,
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<ShrinkToPriorMeanResult> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let group_count = schedule.group_count();
    let n = q + r * group_count;
    let information = subject_occasion_aware_data_fisher_information(
        model,
        subject,
        schedule,
        &vec![0.0; n],
        generic_ode_solver,
    )?;
    let data_information_diagonal: Vec<f64> = (0..n).map(|i| information[i][i]).collect();
    let shrunk_coordinates: Vec<usize> = (q..n)
        .filter(|&index| data_information_diagonal[index] < identifiability_threshold)
        .collect();

    if shrunk_coordinates.is_empty() {
        let full = evaluate_subject_occasion_aware_laplace(
            model,
            subject,
            schedule,
            tolerance,
            max_iterations,
            generic_ode_solver,
        )?;
        return Ok(ShrinkToPriorMeanResult {
            mode: full.mode,
            posterior_variance: full.posterior_variance,
            kappa_coordinate_provenance: vec![KappaCoordinateProvenance::Estimated; n],
            shrunk_coordinates,
            shrunk_coordinate_labels: Vec::new(),
            fully_shrunk_groups: Vec::new(),
            data_information_diagonal,
            reduced_latent_dimension: n,
            full_latent_dimension: n,
            conditional_nll: full.conditional_nll,
            laplace_nll: full.laplace_nll,
            iterations: full.iterations,
            converged: full.converged,
            reduced_gradient_norm: full.gradient_norm,
            full_gradient_norm: full.gradient_norm,
        });
    }

    let shrunk_coordinate_labels = shrunk_coordinate_labels(model, schedule, &shrunk_coordinates);
    let fully_shrunk_groups = fully_shrunk_groups(model, group_count, &shrunk_coordinates);
    let search = shrunk_mode_search(
        model,
        group_count,
        &shrunk_coordinates,
        |latent| {
            conditional_nll_occasion_aware_gradient_hessian(
                model,
                subject,
                schedule,
                latent,
                generic_ode_solver,
            )
            .map(|carrier| (carrier, ()))
        },
        None,
        ShrinkCurvature::Dense,
        LineSearchMerit::ObjectiveValueWithRoundoffSlack,
        tolerance,
        max_iterations,
        None,
    )?;
    // Rebuilding the projection here (rather than threading it out of `shrunk_mode_search`) is
    // cheap — pure linear algebra over `Π`, no simulation — and keeps that function's signature
    // shared with the composed treatment unchanged.
    let (posterior_variance, kappa_coordinate_provenance) = shrink_posterior_variance(
        model,
        group_count,
        &shrunk_coordinates,
        &search.carrier.hessian,
    )?;
    Ok(ShrinkToPriorMeanResult {
        mode: search.mode,
        posterior_variance,
        kappa_coordinate_provenance,
        shrunk_coordinates,
        shrunk_coordinate_labels,
        fully_shrunk_groups,
        data_information_diagonal,
        reduced_latent_dimension: search.reduced_latent_dimension,
        full_latent_dimension: n,
        conditional_nll: search.carrier.conditional_nll,
        laplace_nll: laplace_nll_from(search.carrier.conditional_nll, search.logdet, n),
        iterations: search.iterations,
        converged: search.converged,
        reduced_gradient_norm: search.reduced_gradient_norm,
        full_gradient_norm: search.full_gradient_norm,
    })
}

/// `<kappa id>@<group label>` for each global kappa coordinate index.
pub(crate) fn shrunk_coordinate_labels(
    model: &ExecutableModelPlan,
    schedule: &SubjectOccasionSchedule,
    shrunk: &[usize],
) -> Vec<String> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let Some(occasion_block) = model.occasion_block.as_ref() else {
        return Vec::new();
    };
    shrunk
        .iter()
        .map(|&index| {
            let group = (index - q) / r;
            let local = (index - q) % r;
            format!(
                "{}@{}",
                occasion_block.kappa_ids[local].0, schedule.groups[group].label
            )
        })
        .collect()
}

/// Groups every one of whose kappa coordinates is in `shrunk`.
pub(crate) fn fully_shrunk_groups(
    model: &ExecutableModelPlan,
    group_count: usize,
    shrunk: &[usize],
) -> Vec<usize> {
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    if shrunk.is_empty() {
        return Vec::new();
    }
    (0..group_count)
        .filter(|group| (0..r).all(|local| shrunk.contains(&(q + group * r + local))))
        .collect()
}

/// Which linear algebra a shrunk search uses: dense for the full-width carrier, arrow-structured
/// for the washout-truncated one (issue #52 Stage 2 composition). `ArrowWithJacobianSearch`
/// searches with [`crate::block_elimination::EstimatingEquationJacobian`] steps on the carrier
/// the caller's `evaluate_search` returns, and keeps the arrow `logdet` at the lifted mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShrinkCurvature {
    Dense,
    Arrow,
    ArrowWithJacobianSearch { structured: bool },
}

/// A Newton search restricted to the identified coordinates, lifted back to full width.
pub(crate) struct ShrunkModeSearch<X> {
    pub mode: Vec<f64>,
    /// The full-width carrier at `mode`, and whatever else the evaluation reported there.
    pub carrier: SubjectModeCarrier,
    pub extra: X,
    /// `logdet` of the full-width curvature at `mode`.
    pub logdet: f64,
    pub reduced_latent_dimension: usize,
    pub iterations: usize,
    pub converged: bool,
    pub termination: SearchTermination,
    pub reduced_gradient_norm: f64,
    pub full_gradient_norm: f64,
}

/// A search-only carrier evaluation for [`shrunk_mode_search`].
pub(crate) type SearchCarrier<'a> = &'a dyn Fn(&[f64]) -> Result<SubjectModeCarrier>;

/// The shared core of `shrink_to_prior_mean` and the composed treatment: builds the conditional-
/// prior-mean lift for `shrunk`, searches the projected objective of `evaluate_full` (a full-width
/// carrier, plus any extra report `X`) — or of `evaluate_search` when given, whose full-width
/// "Hessian" may be a non-symmetric Jacobian — and evaluates `evaluate_full`'s carrier and
/// `logdet` at the lifted mode. The projection `Tᵀ M T` is the chain rule for either.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shrunk_mode_search<F, X>(
    model: &ExecutableModelPlan,
    group_count: usize,
    shrunk: &[usize],
    evaluate_full: F,
    evaluate_search: Option<SearchCarrier>,
    curvature: ShrinkCurvature,
    merit: LineSearchMerit,
    tolerance: f64,
    max_iterations: usize,
    // `trust_region_caps`: per-coordinate step bounds over the *full* latent vector (issue #52
    // Stage 2); the searched step is scaled so that its lift respects them.
    trust_region_caps: Option<Vec<f64>>,
) -> Result<ShrunkModeSearch<X>>
where
    F: Fn(&[f64]) -> Result<(SubjectModeCarrier, X)>,
{
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let projection = KappaShrinkProjection::new(model, group_count, shrunk)?;
    let reduced_latent_dimension = projection.searched_dimension();
    let (searched_algebra, full_algebra): (Box<dyn ModeLinearAlgebra>, Box<dyn ModeLinearAlgebra>) =
        match curvature {
            ShrinkCurvature::Dense => {
                (Box::new(DenseDampedCholesky), Box::new(DenseDampedCholesky))
            }
            ShrinkCurvature::Arrow => (
                Box::new(ArrowSchur {
                    q,
                    block_sizes: projection.searched_block_sizes(),
                }),
                Box::new(ArrowSchur::uniform(q, r, group_count)),
            ),
            ShrinkCurvature::ArrowWithJacobianSearch { structured } => (
                Box::new(EstimatingEquationJacobian {
                    q,
                    block_sizes: projection.searched_block_sizes(),
                    structured,
                }),
                Box::new(ArrowSchur::uniform(q, r, group_count)),
            ),
        };
    let lift_for_trust_region = |searched: &[f64]| projection.lift(searched);
    let trust_region = trust_region_caps.map(|caps| TrustRegion {
        caps,
        lift: Some(&lift_for_trust_region),
    });
    let outcome = newton_mode_search(
        |searched| {
            let lifted = projection.lift(searched);
            let full = match evaluate_search {
                Some(evaluate_search) => evaluate_search(&lifted)?,
                None => evaluate_full(&lifted)?.0,
            };
            Ok(SubjectModeCarrier {
                conditional_nll: full.conditional_nll,
                gradient: projection.project_gradient(&full.gradient),
                hessian: projection.project_curvature(&full.hessian),
                predictions: full.predictions,
            })
        },
        vec![0.0; reduced_latent_dimension],
        tolerance,
        max_iterations,
        searched_algebra.as_ref(),
        merit,
        trust_region.as_ref(),
    )?;
    let mode = projection.lift(&outcome.point);
    let (carrier, extra) = evaluate_full(&mode)?;
    let logdet = full_algebra.log_determinant(&carrier.hessian)?;
    let full_gradient_norm = carrier.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    Ok(ShrunkModeSearch {
        mode,
        carrier,
        extra,
        logdet,
        reduced_latent_dimension,
        iterations: outcome.iterations,
        converged: outcome.converged,
        termination: outcome.termination,
        reduced_gradient_norm: outcome.gradient_norm,
        full_gradient_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iov_test_support::*;
    use crate::occasion_execution::simulate_subject_occasion_aware;
    use crate::occasions::{build_subject_schedule, OccasionInformativeness};
    use crate::structural_marginalization::evaluate_subject_occasion_aware_structural_marginalization;

    fn shrink(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
        threshold: f64,
    ) -> ShrinkToPriorMeanResult {
        let result = evaluate_subject_occasion_aware_shrink_to_prior_mean(
            plan,
            subject,
            schedule,
            threshold,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    fn joint(
        plan: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> crate::occasion_execution::OccasionAwareLaplaceResult {
        let result = evaluate_subject_occasion_aware_laplace(
            plan,
            subject,
            schedule,
            1e-6,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        result
    }

    #[test]
    fn threshold_zero_reproduces_joint_laplace_bit_for_bit() {
        let plan = iv_iov_plan(
            Kernel::Analytical,
            0.2,
            &[vec![0.15 * 0.15]],
            Residual::Proportional(0.1),
        );
        let subject = carry_over_subject(12.0, 6);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let shrunk = shrink(&plan, &subject, &schedule, 0.0);
        let joint = joint(&plan, &subject, &schedule);
        assert!(shrunk.shrunk_coordinates.is_empty());
        assert_eq!(shrunk.mode, joint.mode);
        assert_eq!(shrunk.laplace_nll, joint.laplace_nll);
        assert_eq!(shrunk.conditional_nll, joint.conditional_nll);
    }

    #[test]
    fn structurally_non_informative_groups_are_shrunk_and_match_joint_and_structural() {
        let (omega, pi) = (0.15, 0.2);
        let plan = iv_iov_plan(
            Kernel::Analytical,
            omega,
            &[vec![pi * pi]],
            Residual::Proportional(0.1),
        );
        let rule = every_dose_rule();
        // One sampled occasion, then two dosed-but-never-sampled occasions.
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (3.0, None),
                (6.0, None),
                (48.0, Some(100.0)),
                (96.0, Some(100.0)),
            ],
            1.0,
        );
        let schedule = build_subject_schedule(&rule, &subject).unwrap();
        assert_eq!(
            schedule.groups[1].informativeness,
            OccasionInformativeness::StructurallyNonInformative
        );
        let shrunk = shrink(&plan, &subject, &schedule, 1e-6);
        assert_eq!(shrunk.shrunk_coordinates, vec![2, 3]);
        assert_eq!(shrunk.fully_shrunk_groups, vec![1, 2]);
        // Exactly zero information: no likelihood term depends on these coordinates at all.
        assert_eq!(shrunk.data_information_diagonal[2], 0.0);
        assert_eq!(shrunk.data_information_diagonal[3], 0.0);
        assert_eq!(shrunk.mode[2], 0.0);
        assert_eq!(shrunk.mode[3], 0.0);
        assert!(shrunk.full_gradient_norm < 1e-7, "{shrunk:?}");

        let joint = joint(&plan, &subject, &schedule);
        assert!(relative_error(shrunk.laplace_nll, joint.laplace_nll) < 1e-8);
        let structural = evaluate_subject_occasion_aware_structural_marginalization(
            &plan,
            &subject,
            &rule,
            &schedule,
            1e-8,
            50,
            Default::default(),
        )
        .unwrap();
        assert!(relative_error(shrunk.laplace_nll, structural.laplace_nll) < 1e-8);
    }

    #[test]
    fn carry_over_only_group_error_against_the_oracle_is_bounded_and_falls_with_the_gap() {
        let (omega, pi) = (0.2, 0.3);
        let plan = iv_iov_plan(
            Kernel::Analytical,
            omega,
            &[vec![pi * pi]],
            Residual::Proportional(0.1),
        );
        let mut previous_gap_error = f64::INFINITY;
        for gap in [12.0, 18.0, 24.0, 36.0] {
            let subject = carry_over_subject(gap, 6);
            let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
            assert_eq!(
                schedule.groups[0].informativeness,
                OccasionInformativeness::CarryOverOnly
            );
            // Group 0's information is O(10) at the shortest gap and falls from there; group 1's
            // is O(800). A threshold of 50 separates them at every gap in this sweep.
            let shrunk = shrink(&plan, &subject, &schedule, 50.0);
            assert_eq!(shrunk.shrunk_coordinates, vec![1], "gap={gap}: {shrunk:?}");
            let joint = joint(&plan, &subject, &schedule);
            let oracle = oracle_nll_3d(&plan, &subject, &schedule, omega, pi, 48);
            // Absolute nats: these marginal NLLs sit near zero, where relative error is meaningless.
            let shrink_error = (shrunk.laplace_nll - oracle).abs();
            let joint_error = (joint.laplace_nll - oracle).abs();
            let gap_to_joint = (shrunk.laplace_nll - joint.laplace_nll).abs();
            // At the shortest gap group 0's data information (~24) is about twice its prior
            // precision (1/π² ≈ 11), so shrinking it is a real approximation — a few tenths of a
            // nat at most here, vanishing as the carry-over washes out.
            assert!(
                shrink_error < 0.5,
                "gap={gap}: shrink={} oracle={oracle} error={shrink_error}",
                shrunk.laplace_nll
            );
            assert!(joint_error < 0.1, "gap={gap}: joint error={joint_error}");
            assert!(
                gap_to_joint > 0.0,
                "gap={gap}: shrinking must not be a no-op here"
            );
            assert!(
                gap_to_joint < previous_gap_error,
                "gap={gap}: |shrink - joint|={gap_to_joint} did not fall (previous {previous_gap_error})"
            );
            previous_gap_error = gap_to_joint;
        }
        assert!(
            previous_gap_error < 1e-3,
            "at the longest gap shrinking should be nearly exact, got {previous_gap_error}"
        );
    }

    #[test]
    fn shrinking_an_informative_kappa_is_visibly_worse() {
        let (omega, pi) = (0.2, 0.3);
        let plan = iv_iov_plan(
            Kernel::Analytical,
            omega,
            &[vec![pi * pi]],
            Residual::Proportional(0.1),
        );
        // Both occasions richly sampled and observed values far from typical, so both kappa
        // matter; an absurd threshold shrinks them anyway.
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (4.0, None),
                (8.0, None),
                (72.0, Some(100.0)),
                (73.0, None),
                (76.0, None),
                (80.0, None),
            ],
            1.0,
        );
        let mut subject = subject;
        // Occasion 1's samples decay much faster than occasion 0's: a real kappa difference.
        for (event, value) in subject.events[5..].iter_mut().zip([4.0, 0.9, 0.12]) {
            event.event = mantra_data::EventKind::Observation { value };
        }
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let joint = joint(&plan, &subject, &schedule);
        let shrunk = shrink(&plan, &subject, &schedule, f64::INFINITY);
        assert_eq!(shrunk.shrunk_coordinates, vec![1, 2]);
        assert!(shrunk.full_gradient_norm > 1.0, "{shrunk:?}");
        assert!(
            shrunk.laplace_nll > joint.laplace_nll + 1.0,
            "shrunk={}, joint={}",
            shrunk.laplace_nll,
            joint.laplace_nll
        );
    }

    #[test]
    fn partial_group_shrink_lifts_to_the_correlated_conditional_prior_mean() {
        let omega = 0.2;
        let (pi_cl, pi_v, rho): (f64, f64, f64) = (0.3, 0.2, 0.6);
        let pi = vec![
            vec![pi_cl * pi_cl, rho * pi_cl * pi_v],
            vec![rho * pi_cl * pi_v, pi_v * pi_v],
        ];
        let plan = iv_iov_plan(Kernel::Analytical, omega, &pi, Residual::Proportional(0.1));
        // Occasion 1 is sampled only at 5h, where d ln C / d ln V = -1 + (CL/V)·t = 0 at the
        // typical value: KAPPA_V_1 is nearly uninformed while KAPPA_CL_1 is not.
        let subject = subject_from(
            &[
                (0.0, Some(100.0)),
                (1.0, None),
                (3.0, None),
                (6.0, None),
                (9.0, None),
                (72.0, Some(100.0)),
                (77.0, None),
                (77.0, None),
            ],
            1.0,
        );
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let unscreened = shrink(&plan, &subject, &schedule, 0.0);
        // Latent layout [ETA_CL; KAPPA_CL_0, KAPPA_V_0; KAPPA_CL_1, KAPPA_V_1]. Choose a threshold
        // that screens out exactly group 1's KAPPA_V, whatever the two diagonals happen to be.
        let diagonal = &unscreened.data_information_diagonal;
        let threshold = 1e-3;
        assert!(diagonal[4] < threshold, "{diagonal:?}");
        let others_min = [diagonal[1], diagonal[2], diagonal[3]]
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        assert!(
            threshold < others_min,
            "design must separate KAPPA_V_1 from the rest: {diagonal:?}"
        );
        let shrunk = shrink(&plan, &subject, &schedule, threshold);
        assert_eq!(shrunk.shrunk_coordinates, vec![4]);
        assert!(shrunk.fully_shrunk_groups.is_empty());
        // Independent hand solve of Π_UA Π_AA⁻¹ κ_A for a 2x2 Π.
        let expected = (rho * pi_cl * pi_v) / (pi_cl * pi_cl) * shrunk.mode[3];
        assert!(
            (shrunk.mode[4] - expected).abs() < 1e-14,
            "lifted={}, expected={expected}",
            shrunk.mode[4]
        );
        assert!(shrunk.mode[3] != 0.0);
        assert_eq!(shrunk.reduced_latent_dimension, 4);
    }

    #[test]
    fn data_information_diagonal_matches_finite_difference_sensitivities() {
        let plan = iv_iov_plan(
            Kernel::Analytical,
            0.2,
            &[vec![0.09]],
            Residual::Proportional(0.1),
        );
        let subject = carry_over_subject(8.0, 4);
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let shrunk = shrink(&plan, &subject, &schedule, 0.0);
        let h = 1e-6;
        let base = simulate_subject_occasion_aware(
            &plan,
            &subject,
            &schedule,
            &[0.0; 3],
            Default::default(),
        )
        .unwrap();
        for coordinate in 0..3 {
            let mut plus = [0.0; 3];
            let mut minus = [0.0; 3];
            plus[coordinate] = h;
            minus[coordinate] = -h;
            let up = simulate_subject_occasion_aware(
                &plan,
                &subject,
                &schedule,
                &plus,
                Default::default(),
            )
            .unwrap();
            let down = simulate_subject_occasion_aware(
                &plan,
                &subject,
                &schedule,
                &minus,
                Default::default(),
            )
            .unwrap();
            let expected: f64 = base
                .iter()
                .zip(up.iter().zip(&down))
                .filter(|(prediction, _)| prediction.observation.is_some())
                .map(|(prediction, (u, d))| {
                    let derivative = (u.prediction - d.prediction) / (2.0 * h);
                    // Proportional-normal expected information per unit prediction sensitivity:
                    // (1/σ² + 2σ²/(σ²))/pred² = (1/σ² + 2)/pred², written independently here.
                    let sigma: f64 = 0.1;
                    derivative * derivative * (1.0 / (sigma * sigma) + 2.0)
                        / (prediction.prediction * prediction.prediction)
                })
                .sum();
            let actual = shrunk.data_information_diagonal[coordinate];
            assert!(
                relative_error(actual, expected) < 1e-5,
                "coordinate {coordinate}: actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn generic_ode_matches_the_analytical_kernel() {
        let _guard = crate::telemetry::test_guard();
        let (omega, pi) = (0.2, 0.3);
        let analytical = iv_iov_plan(
            Kernel::Analytical,
            omega,
            &[vec![pi * pi]],
            Residual::Proportional(0.1),
        );
        let ode = iv_iov_plan(
            Kernel::GenericOde,
            omega,
            &[vec![pi * pi]],
            Residual::Proportional(0.1),
        );
        // The ODE kernel predicts the amount, the analytical kernel the concentration (V=20).
        let subject = carry_over_subject(18.0, 6);
        let mut ode_subject = subject.clone();
        for event in &mut ode_subject.events {
            if let mantra_data::EventKind::Observation { value } = &mut event.event {
                *value *= 20.0;
            }
        }
        let schedule = build_subject_schedule(&every_dose_rule(), &subject).unwrap();
        let a = shrink(&analytical, &subject, &schedule, 1.0);
        let o = shrink(&ode, &ode_subject, &schedule, 1.0);
        assert_eq!(a.shrunk_coordinates, o.shrunk_coordinates);
        for (x, y) in a.mode.iter().zip(&o.mode) {
            assert!(
                (x - y).abs() < 1e-4,
                "analytical={:?} ode={:?}",
                a.mode,
                o.mode
            );
        }
        // Amount vs concentration shifts every proportional-normal record NLL by ln(20).
        let observations = 6.0;
        let shifted = o.laplace_nll - observations * 20.0_f64.ln();
        assert!(
            (a.laplace_nll - shifted).abs() < 1e-3,
            "analytical={}, ode(shifted)={shifted}",
            a.laplace_nll
        );
    }
}
