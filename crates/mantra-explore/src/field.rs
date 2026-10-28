//! The chart-coordinate field a surface is evaluated through, chosen by the model's random-effect
//! structure. A plain (subject-level eta) plan goes through `PopulationMetricField`; an occasion/
//! period, group or group+occasion plan goes through the sibling field its own fit and uncertainty
//! code already use, so an explored point is scored by the objective that structure is fitted with
//! (`OccasionMetricField` evaluates the joint `[eta; kappa]` Laplace objective, the group fields the
//! group-hub Laplace closure). No second evaluator is written here.
//!
//! Scope: the observed negative log likelihood, the spectral functionals of the structure's own
//! `ExpectedBlockProductWithVarianceComponentCrossTerms` metric, and `#64` derived metrics. The
//! observed-Hessian metric and the adjoint chart gradient exist only for the plain structure, so a
//! structured plan reports them as unavailable rather than substituting another quantity.

use mantra_data::SegmentedPopulation;
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::geometric_uncertainty_group::{GroupExperimentalMetricKind, GroupMetricField};
use mantra_fit::geometric_uncertainty_group_chain::{
    GroupChainExperimentalMetricKind, GroupChainMetricField,
};
use mantra_fit::geometric_uncertainty_group_occasion::{
    GroupOccasionExperimentalMetricKind, GroupOccasionMetricField,
};
use mantra_fit::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField,
};
use mantra_model::{ApproximationKind, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_types::Result;

use crate::request::RadialMetric;

const FD_STEP: f64 = 1e-5;
const LOGDET_STEP: f64 = 1e-4;

pub(crate) enum SurfaceField<'a> {
    Plain(PopulationMetricField<'a>),
    Occasion(OccasionMetricField<'a>),
    Group(GroupMetricField<'a>),
    GroupChain(GroupChainMetricField<'a>),
    GroupOccasion(GroupOccasionMetricField<'a>),
}

impl<'a> SurfaceField<'a> {
    pub(crate) fn new(
        plan: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        approximation: MarginalApproximation,
        metric_kind: RadialMetric,
    ) -> Result<Self> {
        let has_group = !plan.group_chain.is_empty();
        let has_occasion = plan.occasion_block.is_some();
        if !has_group && !has_occasion {
            // A multi-node approximation turns the observed-Hessian metric into the adaptive
            // Gauss-Hermite one inside the field; the request validated the pairing.
            return PopulationMetricField::new_with_approximation(
                plan,
                population,
                policy,
                approximation,
                match metric_kind {
                    RadialMetric::ObservedLaplaceHessian
                    | RadialMetric::ObservedAdaptiveGaussHermiteHessian => {
                        ExperimentalMetricKind::ObservedLaplaceHessian
                    }
                    RadialMetric::ExpectedBlockProduct => {
                        ExperimentalMetricKind::ExpectedBlockProduct
                    }
                },
                FD_STEP,
                0.0,
            )
            .map(Self::Plain);
        }
        match approximation.kind() {
            ApproximationKind::Laplace => {}
            ApproximationKind::AdaptiveGaussHermite(_) => {
                return Err(mantra_types::MantraError::Unsupported(
                    "AdaptiveGaussHermiteContinuous integrates the plain single-level subject \
                     random-effect path only; this plan has occasion/period or group random-effect \
                     levels, which are scored by their own joint Laplace objective (issue #252)"
                        .into(),
                ));
            }
            ApproximationKind::ExpectedCurvature => {
                return Err(mantra_types::MantraError::Unsupported(
                    crate::request::EXPECTED_CURVATURE_REFUSAL.into(),
                ));
            }
        }
        if matches!(
            metric_kind,
            RadialMetric::ObservedLaplaceHessian
                | RadialMetric::ObservedAdaptiveGaussHermiteHessian
        ) {
            return Err(mantra_types::MantraError::Unsupported(
                "the observed Laplace Hessian metric is available only for a plan without \
                 occasion/period or group random-effect levels; this plan's structured metric is \
                 the expected block product with variance-component cross terms"
                    .into(),
            ));
        }
        Ok(match (has_group, has_occasion, plan.group_chain.len()) {
            (false, false, _) => unreachable!("the plain structure returned above"),
            (false, true, _) => Self::Occasion(OccasionMetricField::new(
                plan,
                population,
                policy,
                OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                FD_STEP,
                0.0,
            )?),
            (true, false, 1) => Self::Group(GroupMetricField::new(
                plan,
                population,
                policy,
                GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                FD_STEP,
                LOGDET_STEP,
                0.0,
            )?),
            (true, true, 1) => Self::GroupOccasion(GroupOccasionMetricField::new(
                plan,
                population,
                policy,
                GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                FD_STEP,
                LOGDET_STEP,
                0.0,
            )?),
            (true, false, _) => Self::GroupChain(GroupChainMetricField::new(
                plan,
                population,
                policy,
                GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
                FD_STEP,
                LOGDET_STEP,
                0.0,
            )?),
            (true, true, _) => {
                return Err(mantra_types::MantraError::Unsupported(
                    "surface exploration does not support a multi-tier group chain combined with \
                     an occasion/period block"
                        .into(),
                ))
            }
        })
    }

    pub(crate) fn is_plain(&self) -> bool {
        matches!(self, Self::Plain(_))
    }

    /// What the random-effect levels of the objective are, for the report.
    pub(crate) fn structure_description(&self) -> &'static str {
        match self {
            Self::Plain(_) => "subject-level eta",
            Self::Occasion(_) => {
                "joint Laplace over each subject's [eta; occasion kappa; period kappa] latents"
            }
            Self::Group(_) => {
                "group-hub Laplace over each group's [group effect; member eta] latents"
            }
            Self::GroupChain(_) => {
                "group-chain Laplace over each root unit's tiered group effects and member etas"
            }
            Self::GroupOccasion(_) => {
                "group-hub Laplace over each group's [group effect; member eta, occasion kappa, \
                 period kappa] latents"
            }
        }
    }

    pub(crate) fn parameter_names(&self) -> Result<Vec<String>> {
        match self {
            Self::Plain(f) => f.parameter_names(),
            Self::Occasion(f) => Ok(f.parameter_names()),
            Self::Group(f) => Ok(f.parameter_names()),
            Self::GroupChain(f) => Ok(f.parameter_names()),
            Self::GroupOccasion(f) => Ok(f.parameter_names()),
        }
    }

    pub(crate) fn coordinates(&self) -> Result<Vec<f64>> {
        match self {
            Self::Plain(f) => f.coordinates(),
            Self::Occasion(f) => f.coordinates(),
            Self::Group(f) => f.coordinates(),
            Self::GroupChain(f) => f.coordinates(),
            Self::GroupOccasion(f) => f.coordinates(),
        }
    }

    pub(crate) fn natural_parameter_names(&self) -> Result<Vec<String>> {
        Ok(match self {
            Self::Plain(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.parameter)
                .collect(),
            Self::Occasion(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.parameter)
                .collect(),
            Self::Group(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.parameter)
                .collect(),
            Self::GroupChain(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.parameter)
                .collect(),
            Self::GroupOccasion(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.parameter)
                .collect(),
        })
    }

    /// The chart each coordinate is expressed in, from the structure's own parameter descriptors.
    /// `None` for the plain structure, whose coordinate labels carry their chart. A structured
    /// field names coordinates by the natural parameter they move (`CL`, `pi_variance[..]`) while
    /// the coordinate itself is the log / log-Cholesky chart value, so an axis range is in chart
    /// units and the report must say which chart.
    pub(crate) fn coordinate_charts(&self) -> Result<Option<Vec<String>>> {
        let charts: Vec<String> = match self {
            Self::Plain(_) => return Ok(None),
            Self::Occasion(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.chart)
                .collect(),
            Self::Group(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.chart)
                .collect(),
            Self::GroupChain(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.chart)
                .collect(),
            Self::GroupOccasion(f) => f
                .natural_parameter_descriptors()?
                .into_iter()
                .map(|d| d.chart)
                .collect(),
        };
        if charts.len() != self.coordinates()?.len() {
            return Err(mantra_types::MantraError::Validation(format!(
                "the structure declares {} natural parameters for {} chart coordinates; their \
                 charts cannot be paired one to one",
                charts.len(),
                self.coordinates()?.len()
            )));
        }
        Ok(Some(charts))
    }

    pub(crate) fn natural_values_at(&self, c: &[f64]) -> Result<Vec<f64>> {
        Ok(match self {
            Self::Plain(f) => f.parameter_point_at(c)?.natural_values,
            Self::Occasion(f) => f.parameter_point_at(c)?.natural_values,
            Self::Group(f) => f.parameter_point_at(c)?.natural_values,
            Self::GroupChain(f) => f.parameter_point_at(c)?.natural_values,
            Self::GroupOccasion(f) => f.parameter_point_at(c)?.natural_values,
        })
    }

    pub(crate) fn apply_coordinates(&self, c: &[f64]) -> Result<ExecutableModelPlan> {
        match self {
            Self::Plain(f) => f.apply_coordinates(c),
            Self::Occasion(f) => f.apply_coordinates(c),
            Self::Group(f) => f.apply_coordinates(c),
            Self::GroupChain(f) => f.apply_coordinates(c),
            Self::GroupOccasion(f) => f.apply_coordinates(c),
        }
    }

    /// The objective at `c` and what its evaluation says of each block's mode search (issue
    /// #283).
    pub(crate) fn laplace_evaluation_at(
        &self,
        c: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        match self {
            Self::Plain(f) => f.laplace_evaluation_at(c),
            Self::Occasion(f) => f.laplace_evaluation_at(c),
            Self::Group(f) => f.laplace_evaluation_at(c),
            Self::GroupChain(f) => f.laplace_evaluation_at(c),
            Self::GroupOccasion(f) => f.laplace_evaluation_at(c),
        }
    }

    /// What one of the objective's Laplace blocks is.
    pub(crate) fn block_kind(&self) -> mantra_information::BlockKind {
        match self {
            Self::Plain(f) => f.block_kind(),
            Self::Occasion(f) => f.block_kind(),
            Self::Group(f) => f.block_kind(),
            Self::GroupChain(f) => f.block_kind(),
            Self::GroupOccasion(f) => f.block_kind(),
        }
    }

    /// The metric matrix at `c` for a spectral functional. The plain field returns it unridged and
    /// unchecked (an indefinite observed Hessian is a legitimate value there); a structured field
    /// returns its `metric_at` tensor, which rejects a non-positive-definite block product.
    pub(crate) fn metric_values_at(&self, c: &[f64]) -> Result<Vec<Vec<f64>>> {
        Ok(match self {
            Self::Plain(f) => f.metric_values_at(c)?,
            Self::Occasion(f) => f.metric_at(c)?.values().to_vec(),
            Self::Group(f) => f.metric_at(c)?.values().to_vec(),
            Self::GroupChain(f) => f.metric_at(c)?.values().to_vec(),
            Self::GroupOccasion(f) => f.metric_at(c)?.values().to_vec(),
        })
    }

    pub(crate) fn metric_at_values(&self, c: &[f64]) -> Result<Vec<Vec<f64>>> {
        Ok(match self {
            Self::Plain(f) => f.metric_at(c)?.values().to_vec(),
            _ => self.metric_values_at(c)?,
        })
    }
}
