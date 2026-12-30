//! The first two moments of one record's law at a prediction (issue #488): the one place the
//! weighted residuals (`diagnostics`) and the amortized encoder's standardized inputs
//! (`mantra-fit`'s `variational::encoder`) read them from.
//!
//! The mean is the law's expected observation at the prediction. The variance is the law's own
//! `Var(Y | prediction)`: closed-form for the built-in families, and for a library, mixed, lag or
//! user-defined likelihood the exact variance of its density. Where that density gives no variance
//! (a heavy tail that does not converge, an unsupported support) the inverse Fisher weight stands
//! in, and the result says so by name: a reader that wants a variance and not a working weight
//! refuses it, one that reports residuals notes it. Nothing is clipped and no floor is applied.

use crate::observation_law::ObservationLaw;
use mantra_model::{LikelihoodFamily, LikelihoodRecord, ResidualError};

/// The variance of `Y | prediction`, or what stands in for it.
#[derive(Debug, Clone, PartialEq)]
pub enum ObservationVariance {
    /// The law's own variance.
    Exact(f64),
    /// The inverse Fisher weight: the prediction binds a location parameter of a density whose
    /// variance could not be read, and `reason` says why.
    Working { value: f64, reason: String },
}

impl ObservationVariance {
    /// The number, whichever it is. A caller that must not read a working variance matches
    /// instead.
    pub fn value(&self) -> f64 {
        match self {
            Self::Exact(v) | Self::Working { value: v, .. } => *v,
        }
    }
}

/// One record's mean and variance at a prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationMoments {
    pub mean: f64,
    pub variance: ObservationVariance,
}

/// The law's first two moments at `prediction` for `record` (its lag, time, clocks, summary and
/// record values; never its observation). A log-normal residual's variance is its log-scale
/// `sigma_log^2`, the scale its law is stated on.
pub fn observation_moments(
    residual: &ResidualError,
    prediction: f64,
    record: &LikelihoodRecord<'_>,
) -> ObservationMoments {
    let mean = residual.expected_observation_for_record(prediction, record);
    let variance = match residual {
        ResidualError::Custom(custom)
            if !matches!(
                custom.family,
                LikelihoodFamily::BernoulliLogit
                    | LikelihoodFamily::ExponentialTte
                    | LikelihoodFamily::HiddenMarkovLikelihood
                    | LikelihoodFamily::HiddenMarkovMember
                    | LikelihoodFamily::GeometricDistance
            ) && custom.aggregate.is_none() =>
        {
            match ObservationLaw::at_record(residual, prediction, record).variance() {
                Ok(v) => ObservationVariance::Exact(v),
                Err(reason) => ObservationVariance::Working {
                    value: residual.variance_for_record(prediction, record),
                    reason,
                },
            }
        }
        _ => ObservationVariance::Exact(residual.variance_for_record(prediction, record)),
    };
    ObservationMoments { mean, variance }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::CensoringLimits;

    #[test]
    fn a_built_in_family_s_moments_are_the_closed_form() {
        let record = LikelihoodRecord::new(Some(3.0), CensoringLimits::NONE);
        let combined = ResidualError::Combined {
            sigma_add: 0.5,
            sigma_prop: 0.1,
        };
        let moments = observation_moments(&combined, 4.0, &record);
        assert_eq!(moments.mean, 4.0);
        assert_eq!(
            moments.variance,
            ObservationVariance::Exact(0.25 + 0.01 * 16.0)
        );
        let log_normal = ResidualError::LogNormal { sigma_log: 0.2 };
        let moments = observation_moments(&log_normal, 4.0, &record);
        assert_eq!(moments.variance, ObservationVariance::Exact(0.2 * 0.2));
    }
}
