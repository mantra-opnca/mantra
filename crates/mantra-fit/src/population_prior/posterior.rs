//! The local Gaussian approximation of the posterior at a prior-informed fit's mode (issue #202,
//! `docs/population-priors.md` section 12): the inverse of the likelihood's metric plus the
//! population prior's exact Hessian, in the chart, with its own spectrum and ridge under the
//! #106 rules and its delta-method natural pushforward. It is reported beside the likelihood-only
//! covariance, never in its place, and no draw is taken from it.

use super::bound::{BoundPopulationPrior, VectorOrder};
use super::record::PopulationPriorRecord;
use super::resolve::ResolvedPopulationPrior;
use crate::chart_units::ChartUnit;
use crate::uncertainty::{covariance_summary, delta_covariance, inverse_metric, MatrixSummary};
use crate::{CoordinateLayout, MetricRegularizationPolicy, MetricSpectrum};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// What the likelihood-only block of a prior-informed report is (issue #202): the existing
/// provider's covariance, evaluated at the posterior mode, where the likelihood is not
/// stationary. It does not qualify the report.
pub const LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE: &str =
    "likelihood_metric_at_population_prior_mode";

const DESCRIPTION: &str = "local Gaussian approximation of the posterior at its mode: the inverse \
    of the likelihood metric plus the population prior's exact Hessian, in the fit chart; not \
    expected likelihood information, and no draw is taken from it";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorLocalReport {
    pub description: String,
    /// The SHA-256 of the prior it adds, which the fit recorded.
    pub population_prior_digest: String,
    /// What the report's other covariance is under a prior.
    pub likelihood_block: String,
    /// The spectrum of the posterior curvature before any ridge, and the ridge it took.
    pub metric_spectrum: MetricSpectrum,
    pub effective_relative_ridge: f64,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    /// How much of the posterior's local curvature the prior supplies, direction by direction
    /// (`docs/population-priors.md` section 6; issue #383). Every report written since carries
    /// it; it is absent only from a report written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub information_share: Option<InformationShare>,
}

/// The prior's share of the posterior's local curvature at the fitted point
/// (`docs/population-priors.md` section 6): the eigenvalues of `(I_D + P)^-1/2 P (I_D + P)^-1/2`,
/// with `I_D` the report's likelihood metric and `P` the prior's exact Hessian in the same chart,
/// both before any ridge. Its reference is this data set and this metric, by name; it is not an
/// effective sample size, and a direction the prior dominates is not one the data identify.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationShare {
    pub description: String,
    /// What `I_D` is: the likelihood block of this report, at the posterior mode, before any ridge.
    pub likelihood_metric: String,
    /// The data set the shares and the subject-equivalent counts refer to.
    pub reference_design: String,
    pub subjects: usize,
    /// The chart coordinates each direction's entries are over.
    pub coordinates: Vec<String>,
    /// Each share with its direction, largest share first; empty when `unavailable`.
    pub directions: Vec<ShareDirection>,
    /// Shares above one half: where the estimate is held by the prior more than identified by
    /// the data.
    pub prior_dominated: usize,
    /// For each coordinate the prior's curvature reaches, the prior's precision there over the
    /// mean per-subject likelihood information there.
    pub subject_equivalent: Vec<SubjectEquivalent>,
    /// Why no share is reported, by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShareDirection {
    /// The prior's share of the posterior curvature along this direction, in `[0, 1]`.
    pub share: f64,
    pub prior_dominated: bool,
    /// The direction in the chart, over `coordinates`, scaled to a largest entry of one.
    pub direction: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectEquivalent {
    pub coordinate: String,
    /// The prior's curvature on this coordinate, `P_jj`.
    pub prior_precision: f64,
    /// The likelihood metric's entry over the subject count, `I_jj / N`.
    pub mean_subject_information: f64,
    /// `N P_jj / I_jj`: how many subjects of this data set would carry the prior's curvature on
    /// this coordinate; absent where the data carry none there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subjects: Option<f64>,
}

const SHARE_DESCRIPTION: &str = "eigenvalues of (I_D + P)^-1/2 P (I_D + P)^-1/2, with I_D the \
    likelihood metric and P the population prior's exact Hessian at the fitted point, in the fit \
    chart, before any ridge; a share above one half is prior-dominated. Its reference is this data \
    set; it is not an effective sample size";

/// A share outside `[0, 1]` by more than this says one of the two curvatures is indefinite.
const SHARE_TOLERANCE: f64 = 1e-9;

/// The information share of `prior` (`P`) against `likelihood` (`I_D`), in the same chart.
pub fn information_share(
    likelihood: &[Vec<f64>],
    prior: &[Vec<f64>],
    coordinates: &[String],
    subjects: usize,
) -> Result<InformationShare> {
    let n = likelihood.len();
    if prior.len() != n || coordinates.len() != n {
        return Err(MantraError::Validation(format!(
            "information share: a likelihood metric of {n} coordinates, a prior Hessian of {} and \
             {} names",
            prior.len(),
            coordinates.len()
        )));
    }
    let subject_equivalent = (0..n)
        .filter(|&j| prior[j][j] != 0.0)
        .map(|j| {
            let information = likelihood[j][j];
            SubjectEquivalent {
                coordinate: coordinates[j].clone(),
                prior_precision: prior[j][j],
                mean_subject_information: information / subjects.max(1) as f64,
                subjects: (information > 0.0 && subjects > 0)
                    .then(|| subjects as f64 * prior[j][j] / information),
            }
        })
        .collect();
    let mut share = InformationShare {
        description: SHARE_DESCRIPTION.into(),
        likelihood_metric: LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE.into(),
        reference_design: format!("this data set: {subjects} subjects"),
        subjects,
        coordinates: coordinates.to_vec(),
        directions: Vec::new(),
        prior_dominated: 0,
        subject_equivalent,
        unavailable: None,
    };
    let combined: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| likelihood[i][j] + prior[i][j]).collect())
        .collect();
    let Ok(factor) = mantra_model::cholesky(&combined) else {
        share.unavailable = Some(
            "the likelihood metric plus the prior's Hessian is not positive definite at the fitted \
             point"
                .into(),
        );
        return Ok(share);
    };
    // S = L^-1 P L^-T: solve L X = P, then L S = X^T (P symmetric, so X^T = P L^-T).
    let half = lower_solve_columns(&factor, prior);
    let transposed: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| half[j][i]).collect())
        .collect();
    let scaled = lower_solve_columns(&factor, &transposed);
    let system = mantra_model::eigen::symmetric_eigen(&scaled)?;
    if let Some(value) = system
        .values
        .iter()
        .find(|v| **v < -SHARE_TOLERANCE || **v > 1.0 + SHARE_TOLERANCE)
    {
        share.unavailable = Some(format!(
            "a share of {value:.6e} lies outside [0, 1]: {} is indefinite at the fitted point, and \
             a share is defined only for two positive semidefinite curvatures",
            if *value < 0.0 {
                "the prior's Hessian (a natural-measure factor in a nonlinear chart can be)"
            } else {
                "the likelihood metric"
            }
        ));
        return Ok(share);
    }
    for (value, vector) in system.values.iter().zip(&system.vectors) {
        // The chart direction the eigenvector stands for: x = L^-T v.
        let direction = upper_solve(&factor, vector);
        let largest = direction.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let value = value.clamp(0.0, 1.0);
        share.directions.push(ShareDirection {
            share: value,
            prior_dominated: value > 0.5,
            direction: direction
                .iter()
                .map(|x| if largest > 0.0 { x / largest } else { *x })
                .collect(),
        });
    }
    share.prior_dominated = share
        .directions
        .iter()
        .filter(|d| d.prior_dominated)
        .count();
    Ok(share)
}

/// `L^-1 B` for a lower-triangular `L`, column by column.
fn lower_solve_columns(lower: &[Vec<f64>], columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    let mut out = vec![vec![0.0; n]; n];
    for c in 0..n {
        for i in 0..n {
            let mut sum = columns[i][c];
            for k in 0..i {
                sum -= lower[i][k] * out[k][c];
            }
            out[i][c] = sum / lower[i][i];
        }
    }
    out
}

/// `L^-T v` for a lower-triangular `L`.
fn upper_solve(lower: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let n = lower.len();
    let mut out = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = v[i];
        for k in i + 1..n {
            sum -= lower[k][i] * out[k];
        }
        out[i] = sum / lower[i][i];
    }
    out
}

/// A population prior's exact curvature at a plan's own point, in the closures' theta order.
#[derive(Debug, Clone, PartialEq)]
pub struct PriorThetaHessian {
    /// `theta_parameter_names` of the plan: fixed, residual, then Omega's log-Cholesky entries
    /// (and any further block the plan has).
    pub labels: Vec<String>,
    /// The Hessian of `-ln pi` over those coordinates, in the measure each factor declares and
    /// with no Jacobian (the MAP convention, `docs/population-priors.md` section 2).
    pub hessian: Vec<Vec<f64>>,
    /// The digest of the document it was read from.
    pub digest: String,
}

/// The analysis prior's exact Hessian of `-ln pi` at `plan`'s own point over the closures' theta
/// coordinates (issue #383): what an approximate posterior precision `Q = I_L + P_A` adds to a
/// likelihood information stated in the same coordinates. One implementation of the prior's
/// derivatives serves the fit and its readers; a reader never copies them.
pub fn population_prior_theta_hessian(
    document: &super::PopulationPriorDocument,
    plan: &ExecutableModelPlan,
) -> Result<PriorThetaHessian> {
    super::refuse_hierarchical(document, "an approximate posterior precision")?;
    let resolved = Arc::new(ResolvedPopulationPrior::resolve(document, plan)?);
    let point = crate::read_coordinates(plan)?;
    let layout = point.layout();
    let bound = BoundPopulationPrior::bind(Arc::clone(&resolved), layout, VectorOrder::Theta)?;
    let x = point.to_theta_order_vec();
    let n = x.len();
    let mut hessian = vec![vec![0.0; n]; n];
    bound.add_hessian(&x, &mut hessian)?;
    let labels = mantra_information::theta_parameter_names(plan);
    let k = labels.len();
    if (k..n).any(|i| hessian[i].iter().any(|v| *v != 0.0)) {
        return Err(MantraError::Unsupported(
            "a population prior on a coordinate outside the closures' theta coordinates (a \
             network's conditional weights) has no place in an approximate posterior precision"
                .into(),
        ));
    }
    hessian.truncate(k);
    for row in &mut hessian {
        row.truncate(k);
    }
    Ok(PriorThetaHessian {
        labels,
        hessian,
        digest: resolved.digest.clone(),
    })
}

/// Under a population prior, names a report's likelihood-only covariance for what it is (its
/// `method` prefixed by [`LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE`]) and names the same metric
/// as the information share's `I_D`. Nothing changes without a prior.
pub(crate) fn name_likelihood_block(
    posterior: &mut Option<PosteriorLocalReport>,
    coordinate: &mut MatrixSummary,
    natural: &mut MatrixSummary,
) {
    let Some(posterior) = posterior else {
        return;
    };
    for summary in [&mut *coordinate, &mut *natural] {
        summary.method = format!(
            "{LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE}: {}",
            summary.method
        );
    }
    if let Some(share) = &mut posterior.information_share {
        share.likelihood_metric = coordinate.method.clone();
    }
}

impl PosteriorLocalReport {
    /// Whether it factors with full rank and took no ridge.
    pub fn qualified(&self) -> bool {
        self.metric_spectrum.outcome == crate::MetricOutcome::PositiveDefinite
    }
}

/// What a report hands [`posterior_local`].
pub(crate) struct PosteriorInputs<'a> {
    pub(crate) record: &'a PopulationPriorRecord,
    pub(crate) plan: &'a ExecutableModelPlan,
    /// The layout and order the report's coordinates are in.
    pub(crate) layout: &'a CoordinateLayout,
    pub(crate) order: VectorOrder,
    /// The likelihood metric at the fitted point, before any ridge, with its chart units.
    pub(crate) likelihood: &'a [Vec<f64>],
    pub(crate) units: &'a [ChartUnit],
    pub(crate) coordinates: &'a [f64],
    pub(crate) coordinate_names: Vec<String>,
    pub(crate) natural_names: Vec<String>,
    pub(crate) natural_jacobian: &'a [Vec<f64>],
    pub(crate) regularization: &'a MetricRegularizationPolicy,
    /// Parameters the report holds that the fit estimated (issue #103: a network's weights under
    /// `network_weights: conditional`): the prior is read conditional on them.
    pub(crate) conditional_held: &'a [String],
    /// The fit's subjects: the reference design of the information share.
    pub(crate) subjects: usize,
}

/// The posterior's local covariance at a prior-informed fit's point. The prior is resolved
/// again from the fit's own record, against the fitted plan, and refused if its digest moved.
pub(crate) fn posterior_local(inputs: PosteriorInputs<'_>) -> Result<PosteriorLocalReport> {
    let (declaration, expected) = if inputs.conditional_held.is_empty() {
        (
            inputs.record.declaration.clone(),
            inputs.record.digest.clone(),
        )
    } else {
        let recorded = inputs.record.declaration.digest()?;
        if recorded != inputs.record.digest {
            return Err(MantraError::Validation(format!(
                "the fit's population prior record names sha256 {} but its declaration hashes to \
                 {recorded}",
                inputs.record.digest
            )));
        }
        let conditional = inputs
            .record
            .declaration
            .conditional_on(inputs.conditional_held)?;
        let digest = conditional.digest()?;
        (conditional, digest)
    };
    let n = inputs.likelihood.len();
    // The posterior curvature accumulated in place, as before (its bits unchanged), and the
    // prior's Hessian alone for the information share.
    let mut values = inputs.likelihood.to_vec();
    let mut prior_hessian = vec![vec![0.0; n]; n];
    // Conditional on held parameters, a prior whose every factor is over them is a constant: the
    // posterior's local approximation is the likelihood's.
    if !declaration.factors.is_empty() {
        let resolved = ResolvedPopulationPrior::resolve(&declaration, inputs.plan)?;
        if resolved.digest != expected {
            return Err(MantraError::Validation(format!(
                "the fit's population prior record names sha256 {expected} but its declaration \
                 hashes to {}",
                resolved.digest
            )));
        }
        let bound = BoundPopulationPrior::bind(Arc::new(resolved), inputs.layout, inputs.order)?;
        bound.add_hessian(inputs.coordinates, &mut values)?;
        bound.add_hessian(inputs.coordinates, &mut prior_hessian)?;
    }
    let information_share = information_share(
        inputs.likelihood,
        &prior_hessian,
        &inputs.coordinate_names,
        inputs.subjects,
    )?;
    let regularized = crate::metric_spectrum::regularize(
        "posterior_local (likelihood metric + population prior Hessian)",
        inputs.coordinate_names.clone(),
        values,
        inputs.units,
        None,
        inputs.regularization.initial_relative_ridge,
        inputs.regularization.multiplier,
        inputs.regularization.maximum_attempts,
    )?;
    let coordinate = inverse_metric(&regularized.metric)?;
    let natural = delta_covariance(inputs.natural_jacobian, &coordinate);
    Ok(PosteriorLocalReport {
        description: DESCRIPTION.into(),
        population_prior_digest: inputs.record.digest.clone(),
        likelihood_block: LIKELIHOOD_METRIC_AT_POPULATION_PRIOR_MODE.into(),
        metric_spectrum: regularized.spectrum,
        effective_relative_ridge: regularized.ridge,
        coordinate_matrix_summary: covariance_summary(
            inputs.coordinate_names,
            "inverse of the likelihood metric plus the population prior's exact Hessian, in the \
             declared coordinate chart",
            coordinate,
        ),
        natural_matrix_summary: covariance_summary(
            inputs.natural_names,
            "first-order Jacobian delta-method pushforward of the posterior's local covariance",
            natural,
        ),
        information_share: Some(information_share),
    })
}

/// Refuses what a prior-informed fit's uncertainty does not offer: draws and the dOFV check,
/// whose calibration is the likelihood ratio's (issue #202). It reads only whether the fit is under
/// a prior, so a caller can apply it before the fit (issue #323).
pub(crate) fn refuse_frequentist_calibration(
    under_prior: bool,
    draws: bool,
    d_ofv: bool,
    reader: &str,
) -> Result<()> {
    if under_prior && (draws || d_ofv) {
        return Err(MantraError::Validation(format!(
            "{reader}: the fit is a maximum a posteriori fit under a population prior; parameter \
             draws and the dOFV check are calibrated for a likelihood and are not offered for it \
             (issue #202; its local posterior is the report's posterior_local)"
        )));
    }
    Ok(())
}
