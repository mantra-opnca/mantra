//! What the selected metric of an uncertainty report is at the fitted point before any ridge
//! (issue #106).
//!
//! A covariance is the inverse of the metric it is read from. A metric that factors as it is
//! gives the data's covariance. One that does not, because it is rank-deficient (a direction the
//! data does not inform) or indefinite (a direction along which the fitted point is not a
//! minimum), has no inverse. A relative ridge then makes it invertible, and the variance along
//! those directions becomes the ridge's, not the data's: at ridge `r` it is about `1 / (r a_ii)`.
//! A relative ridge large enough lifts any metric, so the ridge alone could never fail to
//! produce a covariance. That is why the report states what the metric was before the ridge.
//!
//! The spectrum is that of `D A D`, where `A` is the unregularized metric and `D = diag(s_i)` is
//! the unit of each chart coordinate (`chart_units`, issue #278): an eigenvalue is the
//! information of a unit step along its direction. A coordinate with no unit of its own (the
//! identity chart of a `real` fixed effect) is taken in the unit its own entry gives it,
//! `s_i^2 = 1 / |a_ii|`, as every other rule about it is relative to its own entry.
//!
//! Whether the metric needs a ridge is decided by [`MetricTensor::new`], the factorization the
//! covariance is read from (`mantra_model::cholesky`, relative pivot). That is a test of numerical
//! positive definiteness, never a rank decision (a matrix whose smallest eigenvalue is rounding
//! still factors). The rank decision is the spectrum's: an eigenvalue within
//! [`NULL_EIGENVALUE_RELATIVE_TOLERANCE`] of the largest is numerically zero, one below minus that
//! is negative. A metric that factors with a numerically zero eigenvalue is numerically
//! rank-deficient (its covariance along that direction is rounding); one that does not factor is
//! named by its inertia, indefinite before rank-deficient. Only a metric that factors with full
//! numerical rank gives a qualified covariance.
//!
//! The tolerance is the one the repository already states for a null direction of an information
//! operator (`mantra-geometry`'s default `rank_relative_tolerance`, `mantra-identifiability`'s
//! default null cutoff). `n eps max |lambda|` is not: an observed Laplace Hessian is assembled from
//! conditional modes solved to `eta_tolerance` through the implicit function theorem, and an exact
//! structural null came out of it at `-1e-11` of the largest eigenvalue
//! (`validation/uncertainty_failure`).

use crate::chart_units::ChartUnit;
use crate::metric_assembly::add_relative_ridge;
use mantra_manifolds::{symmetric_eigen, MetricTensor};
use mantra_types::{Diagnostic, MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// An eigenvalue of the unit-scaled metric within this fraction of the largest eigenvalue's
/// magnitude of zero is numerically zero.
pub const NULL_EIGENVALUE_RELATIVE_TOLERANCE: f64 = 1e-10;

/// What became of the selected metric at the fitted point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricOutcome {
    /// The metric factors as it is and has full numerical rank: the covariance is its inverse,
    /// with no ridge.
    PositiveDefinite,
    /// The metric factors as it is but an eigenvalue is numerically zero (or negative) at the
    /// rank tolerance: the covariance is its inverse, with no ridge, and along that direction it
    /// is set by rounding, not by the data.
    NumericallyRankDeficient,
    /// It does not factor and has a numerically zero eigenvalue and no negative one: a direction
    /// the metric carries no information on. The covariance along it is set by the ridge.
    RegularizedRankDeficient,
    /// It does not factor and has an eigenvalue below minus the rank tolerance: along that
    /// direction the metric is negative. The covariance along it is set by the ridge.
    RegularizedIndefinite,
    /// It does not factor although every eigenvalue is above the rank tolerance: the
    /// factorization's own pivot test failed on a positive but ill-conditioned matrix.
    RegularizedIllConditioned,
}

impl MetricOutcome {
    /// The covariance was read from a positive definite metric of full numerical rank, with no
    /// ridge: the one outcome a qualified report can have.
    pub fn qualifies(self) -> bool {
        self == Self::PositiveDefinite
    }

    /// The covariance was read from the metric with no ridge.
    pub fn unregularized(self) -> bool {
        matches!(
            self,
            Self::PositiveDefinite | Self::NumericallyRankDeficient
        )
    }

    fn code(self) -> &'static str {
        match self {
            Self::PositiveDefinite => "metric_positive_definite",
            Self::NumericallyRankDeficient => "metric_numerically_rank_deficient",
            Self::RegularizedRankDeficient => "metric_regularized_rank_deficient",
            Self::RegularizedIndefinite => "metric_regularized_indefinite",
            Self::RegularizedIllConditioned => "metric_regularized_ill_conditioned",
        }
    }
}

/// The unit a coordinate's spectrum is read in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpectrumUnit {
    pub parameter: String,
    /// `chart_unit` for a coordinate with a unit of its own, `own_entry` for one taken in the
    /// unit its own metric entry gives it.
    pub basis: String,
    /// `s_i^2`: the spectrum is that of `s_i s_j a_ij`.
    pub unit_squared: f64,
}

/// The sign class of an eigenvalue at the rank tolerance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EigenvalueSign {
    Negative,
    NumericallyZero,
    Positive,
}

/// One eigenpair of the unit-scaled unregularized metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpectralDirection {
    /// The information of a step of one chart unit along `vector`.
    pub eigenvalue: f64,
    pub sign: EigenvalueSign,
    /// The unit eigenvector, one entry per coordinate in chart units (`units`); the direction in
    /// the chart's own coordinates is `s_i v_i`.
    pub vector: Vec<f64>,
}

/// The selected metric at the fitted point before any ridge, and what the ridge escalation did
/// with it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricSpectrum {
    /// The metric this is the spectrum of, as the report's provenance names it.
    pub operator: String,
    pub parameters: Vec<String>,
    pub units: Vec<SpectrumUnit>,
    /// The metric as its operator produced it, in the chart's own coordinates, before any ridge.
    pub unregularized_values: Vec<Vec<f64>>,
    /// The eigenpairs of `D A D`, by ascending eigenvalue.
    pub directions: Vec<SpectralDirection>,
    /// [`NULL_EIGENVALUE_RELATIVE_TOLERANCE`] times the largest eigenvalue's magnitude: an
    /// eigenvalue within it of zero is numerically zero.
    pub rank_tolerance: f64,
    pub positive: usize,
    pub negative: usize,
    pub numerically_zero: usize,
    /// The count of eigenvalues above the rank tolerance.
    pub numerical_rank: usize,
    /// `lambda_max / lambda_min` of `D A D`; absent where `lambda_min` is not above the rank
    /// tolerance.
    pub condition_number: Option<f64>,
    /// The metric factored with no ridge.
    pub factors_unregularized: bool,
    /// Factorizations attempted, the unregularized one included.
    pub attempts: usize,
    /// The relative ridge of the metric the covariance was read from; zero where it factored
    /// as it is.
    pub effective_relative_ridge: f64,
    pub outcome: MetricOutcome,
}

impl MetricSpectrum {
    /// The weakest direction: the eigenpair of the smallest eigenvalue.
    pub fn weakest(&self) -> &SpectralDirection {
        &self.directions[0]
    }

    /// The coordinates a direction loads on, largest first, as `+0.577 CL` terms down to a tenth
    /// of a unit vector.
    fn loadings(&self, direction: &SpectralDirection) -> String {
        let mut terms: Vec<(f64, &str)> = direction
            .vector
            .iter()
            .zip(&self.parameters)
            .filter(|(value, _)| value.abs() >= 0.1)
            .map(|(value, name)| (*value, name.as_str()))
            .collect();
        terms.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        // A direction and its negative are the same direction: lead with a positive loading.
        let sign = terms.first().map_or(1.0, |(value, _)| value.signum());
        terms
            .iter()
            .map(|(value, name)| format!("{:+.3} {name}", sign * value))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The warning a report whose covariance was not read from a positive definite metric of full
    /// rank carries: which metric, what it is, along which direction, and what now sets the
    /// variance there. `None` for a positive definite metric of full rank.
    pub(crate) fn diagnostic(&self) -> Option<Diagnostic> {
        if self.outcome.qualifies() {
            return None;
        }
        let weakest = self.weakest();
        let mut context = BTreeMap::new();
        context.insert("operator".into(), self.operator.clone());
        context.insert(
            "effective_relative_ridge".into(),
            format!("{:e}", self.effective_relative_ridge),
        );
        context.insert("weakest_direction".into(), self.loadings(weakest));
        if self.outcome == MetricOutcome::NumericallyRankDeficient {
            return Some(Diagnostic {
                code: self.outcome.code().into(),
                status: Status::Warning,
                message: format!(
                    "the {} at the fitted point factors with no ridge but is numerically \
                     rank-deficient: {} eigenvalue(s) within the rank tolerance {:.3e} of zero or \
                     below it (numerical rank {} of {}), the smallest {:.6e} along {} (chart \
                     units). Its covariance along that direction is set by rounding, not by the \
                     data, and the report is not qualified",
                    self.operator,
                    self.numerically_zero + self.negative,
                    self.rank_tolerance,
                    self.numerical_rank,
                    self.directions.len(),
                    weakest.eigenvalue,
                    self.loadings(weakest)
                ),
                context,
            });
        }
        let reason = match self.outcome {
            MetricOutcome::RegularizedIndefinite => format!(
                "it is indefinite: {} eigenvalue(s) below minus the rank tolerance {:.3e}, the \
                 smallest {:.6e}",
                self.negative, self.rank_tolerance, weakest.eigenvalue
            ),
            MetricOutcome::RegularizedRankDeficient => format!(
                "it is rank-deficient: {} eigenvalue(s) within the rank tolerance {:.3e} of zero \
                 (numerical rank {} of {}), the smallest {:.6e}",
                self.numerically_zero,
                self.rank_tolerance,
                self.numerical_rank,
                self.directions.len(),
                weakest.eigenvalue
            ),
            MetricOutcome::RegularizedIllConditioned => format!(
                "its factorization failed although every eigenvalue is above the rank tolerance \
                 {:.3e}; the smallest is {:.6e}",
                self.rank_tolerance, weakest.eigenvalue
            ),
            MetricOutcome::PositiveDefinite | MetricOutcome::NumericallyRankDeficient => {
                unreachable!()
            }
        };
        Some(Diagnostic {
            code: self.outcome.code().into(),
            status: Status::Warning,
            message: format!(
                "the {} at the fitted point does not factor: {reason}, along {} (chart units). \
                 Its covariance is that of the metric with a relative ridge of {:e}, which sets \
                 the variance along that direction, and the report is not qualified",
                self.operator,
                self.loadings(weakest),
                self.effective_relative_ridge
            ),
            context,
        })
    }
}

type Matrix = Vec<Vec<f64>>;

/// The unit-scaled spectrum of `values`, with every field but the escalation's own.
fn spectrum_of(
    operator: &str,
    parameters: Vec<String>,
    values: &[Vec<f64>],
    units: &[ChartUnit],
) -> Result<MetricSpectrum> {
    let n = values.len();
    if n == 0 || units.len() != n || parameters.len() != n {
        return Err(MantraError::Validation(format!(
            "a metric over {n} coordinates was given {} chart units and {} names",
            units.len(),
            parameters.len()
        )));
    }
    if values
        .iter()
        .any(|row| row.len() != n || row.iter().any(|value| !value.is_finite()))
    {
        return Err(MantraError::Validation(format!(
            "the {operator} at the fitted point is not a finite square matrix"
        )));
    }
    let spectrum_units: Vec<SpectrumUnit> = units
        .iter()
        .zip(&parameters)
        .enumerate()
        .map(|(i, (unit, parameter))| {
            let entry = values[i][i].abs();
            let (basis, unit_squared) = match unit {
                ChartUnit::Scale { squared } => ("chart_unit", *squared),
                ChartUnit::OwnEntry if entry.is_finite() && entry > 0.0 => {
                    ("own_entry", 1.0 / entry)
                }
                ChartUnit::OwnEntry => ("own_entry", 1.0),
            };
            SpectrumUnit {
                parameter: parameter.clone(),
                basis: basis.into(),
                unit_squared,
            }
        })
        .collect();
    let scale: Vec<f64> = spectrum_units
        .iter()
        .map(|unit| unit.unit_squared.sqrt())
        .collect();
    let scaled: Matrix = (0..n)
        .map(|i| (0..n).map(|j| scale[i] * values[i][j] * scale[j]).collect())
        .collect();
    let eigen = symmetric_eigen(&scaled)?;
    let largest = eigen
        .values
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let rank_tolerance = NULL_EIGENVALUE_RELATIVE_TOLERANCE * largest;
    let sign = |value: f64| {
        if value < -rank_tolerance {
            EigenvalueSign::Negative
        } else if value <= rank_tolerance {
            EigenvalueSign::NumericallyZero
        } else {
            EigenvalueSign::Positive
        }
    };
    // `symmetric_eigen` returns them by descending value.
    let directions: Vec<SpectralDirection> = eigen
        .values
        .iter()
        .zip(&eigen.vectors)
        .rev()
        .map(|(value, vector)| SpectralDirection {
            eigenvalue: *value,
            sign: sign(*value),
            vector: vector.clone(),
        })
        .collect();
    let count = |wanted: EigenvalueSign| {
        directions
            .iter()
            .filter(|direction| direction.sign == wanted)
            .count()
    };
    let positive = count(EigenvalueSign::Positive);
    let smallest = directions[0].eigenvalue;
    Ok(MetricSpectrum {
        operator: operator.into(),
        parameters,
        units: spectrum_units,
        unregularized_values: values.to_vec(),
        rank_tolerance,
        positive,
        negative: count(EigenvalueSign::Negative),
        numerically_zero: count(EigenvalueSign::NumericallyZero),
        numerical_rank: positive,
        condition_number: (smallest > rank_tolerance).then(|| largest / smallest),
        directions,
        factors_unregularized: false,
        attempts: 0,
        effective_relative_ridge: 0.0,
        outcome: MetricOutcome::PositiveDefinite,
    })
}

/// The metric an uncertainty report reads its covariance from, and its spectrum.
pub(crate) struct RegularizedMatrix {
    pub(crate) metric: MetricTensor,
    pub(crate) ridge: f64,
    pub(crate) spectrum: MetricSpectrum,
}

/// Factors `values` unregularized, then at `initial`, `initial * multiplier`, ... for `attempts`
/// ridged attempts, each applied to the unregularized matrix with the floors of `units`
/// (`metric_assembly::add_relative_ridge`). Only a factorization that fails as not positive
/// definite is retried; a matrix that is not finite or not symmetric is an error at once.
/// When no attempt factors, the error names the operator, the ridges tried and the inertia.
pub(crate) fn regularize(
    operator: &str,
    parameters: Vec<String>,
    values: Matrix,
    units: &[ChartUnit],
    initial: f64,
    multiplier: f64,
    attempts: usize,
) -> Result<RegularizedMatrix> {
    let mut spectrum = spectrum_of(operator, parameters, &values, units)?;
    let floors = crate::chart_units::metric_floors(units, values.len())?;
    let mut ridge = 0.0;
    let mut last_ridge = 0.0;
    for attempt in 0..=attempts {
        last_ridge = ridge;
        let mut candidate = values.clone();
        add_relative_ridge(&mut candidate, ridge, &floors);
        match MetricTensor::new(candidate) {
            Ok(metric) => {
                spectrum.factors_unregularized = attempt == 0;
                spectrum.attempts = attempt + 1;
                spectrum.effective_relative_ridge = ridge;
                spectrum.outcome = if attempt == 0 {
                    if spectrum.numerical_rank == spectrum.directions.len() {
                        MetricOutcome::PositiveDefinite
                    } else {
                        MetricOutcome::NumericallyRankDeficient
                    }
                } else if spectrum.negative > 0 {
                    MetricOutcome::RegularizedIndefinite
                } else if spectrum.numerically_zero > 0 {
                    MetricOutcome::RegularizedRankDeficient
                } else {
                    MetricOutcome::RegularizedIllConditioned
                };
                return Ok(RegularizedMatrix {
                    metric,
                    ridge,
                    spectrum,
                });
            }
            Err(MantraError::Numerical(_)) => {}
            Err(error) => return Err(error),
        }
        ridge = if attempt == 0 {
            initial
        } else {
            ridge * multiplier
        };
    }
    let weakest = spectrum.weakest();
    Err(MantraError::Numerical(format!(
        "the {operator} at the fitted point is not positive definite unregularized nor at any of \
         the {attempts} declared relative ridges from {initial:e} to {:e}: {} negative, {} \
         numerically zero and {} positive eigenvalue(s) at the rank tolerance {:.3e} (chart \
         units), the smallest {:.6e} along {}",
        last_ridge,
        spectrum.negative,
        spectrum.numerically_zero,
        spectrum.positive,
        spectrum.rank_tolerance,
        weakest.eigenvalue,
        spectrum.loadings(weakest)
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("p{i}")).collect()
    }

    fn run(values: Matrix) -> RegularizedMatrix {
        let n = values.len();
        regularize(
            "test metric",
            names(n),
            values,
            &vec![ChartUnit::ONE; n],
            1e-6,
            10.0,
            14,
        )
        .unwrap()
    }

    /// A metric that factors is read with no ridge, and says so.
    #[test]
    fn a_positive_definite_metric_takes_no_ridge() {
        let result = run(vec![vec![4.0, 1.0], vec![1.0, 3.0]]);
        assert_eq!(result.ridge, 0.0);
        assert_eq!(result.spectrum.outcome, MetricOutcome::PositiveDefinite);
        assert!(result.spectrum.factors_unregularized);
        assert_eq!(result.spectrum.attempts, 1);
        assert_eq!(result.metric.values()[0][0], 4.0);
        assert!(result.spectrum.diagnostic().is_none());
        assert_eq!(result.spectrum.numerical_rank, 2);
        assert!(result.spectrum.condition_number.unwrap() > 1.0);
    }

    /// An exactly singular metric is lifted at the first ridge, which used to be the only attempt
    /// and so looked the same as a healthy one; it is now named rank-deficient, along its null
    /// direction.
    #[test]
    fn a_rank_deficient_metric_is_named_with_its_null_direction() {
        let result = run(vec![vec![1.0, 1.0], vec![1.0, 1.0]]);
        assert_eq!(result.ridge, 1e-6);
        assert_eq!(
            result.spectrum.outcome,
            MetricOutcome::RegularizedRankDeficient
        );
        assert_eq!(result.spectrum.numerically_zero, 1);
        assert_eq!(result.spectrum.numerical_rank, 1);
        assert!(result.spectrum.condition_number.is_none());
        let null = &result.spectrum.weakest().vector;
        assert!((null[0] + null[1]).abs() < 1e-12, "{null:?}");
        let diagnostic = result.spectrum.diagnostic().unwrap();
        assert_eq!(diagnostic.code, "metric_regularized_rank_deficient");
        assert!(
            diagnostic.message.contains("+0.707 p0, -0.707 p1"),
            "{}",
            diagnostic.message
        );
    }

    /// A metric whose smallest eigenvalue is rounding still factors, and is named numerically
    /// rank-deficient rather than positive definite: the factorization is not a rank decision.
    #[test]
    fn a_metric_that_factors_with_a_rounding_eigenvalue_is_numerically_rank_deficient() {
        let result = run(vec![vec![1.0, 1.0], vec![1.0, 1.0 + 1e-13]]);
        assert_eq!(result.ridge, 0.0);
        assert!(result.spectrum.factors_unregularized);
        assert_eq!(
            result.spectrum.outcome,
            MetricOutcome::NumericallyRankDeficient
        );
        assert!(result.spectrum.outcome.unregularized());
        assert!(!result.spectrum.outcome.qualifies());
        assert_eq!(
            result.spectrum.diagnostic().unwrap().code,
            "metric_numerically_rank_deficient"
        );
    }

    /// An indefinite metric is lifted only once the ridge outweighs its negative eigenvalue, and
    /// is named indefinite, never rank-deficient.
    #[test]
    fn an_indefinite_metric_is_named_indefinite() {
        let result = run(vec![vec![1.0, 2.0], vec![2.0, 1.0]]);
        assert!(result.ridge >= 1.0, "{}", result.ridge);
        assert_eq!(
            result.spectrum.outcome,
            MetricOutcome::RegularizedIndefinite
        );
        assert_eq!(result.spectrum.negative, 1);
        assert!((result.spectrum.weakest().eigenvalue + 1.0).abs() < 1e-12);
        assert_eq!(
            result.spectrum.diagnostic().unwrap().code,
            "metric_regularized_indefinite"
        );
    }

    /// A metric the ridge cannot lift (a coordinate with no unit of its own and no information)
    /// is a named error that states the inertia, and a non-finite metric is refused at once.
    #[test]
    fn exhaustion_and_a_broken_metric_are_named_errors() {
        let error = regularize(
            "test metric",
            names(2),
            vec![vec![1.0, 0.0], vec![0.0, 0.0]],
            &[ChartUnit::ONE, ChartUnit::OwnEntry],
            1e-6,
            10.0,
            3,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("test metric"), "{error}");
        assert!(error.contains("1 numerically zero"), "{error}");
        assert!(
            error.contains("3 declared relative ridges from 1e-6"),
            "{error}"
        );

        let broken = regularize(
            "test metric",
            names(1),
            vec![vec![f64::NAN]],
            &[ChartUnit::ONE],
            1e-6,
            10.0,
            14,
        );
        assert!(matches!(broken, Err(MantraError::Validation(_))));
    }

    /// The spectrum is read in chart units: a coordinate written in units a thousand times
    /// smaller has a million times the information per own unit and the same per chart unit.
    #[test]
    fn the_spectrum_is_in_chart_units() {
        let n = 2;
        let result = regularize(
            "test metric",
            names(n),
            vec![vec![2.0, 0.0], vec![0.0, 2e6]],
            &[ChartUnit::ONE, ChartUnit::Scale { squared: 1e-6 }],
            1e-6,
            10.0,
            14,
        )
        .unwrap();
        for direction in &result.spectrum.directions {
            assert!((direction.eigenvalue - 2.0).abs() < 1e-9);
        }
    }
}
