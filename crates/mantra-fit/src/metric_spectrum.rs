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
//! Whether the metric factors is decided by [`MetricTensor::new`], the factorization the
//! covariance is read from (`mantra_model::cholesky`, relative pivot). That is a test of numerical
//! positive definiteness, never a rank decision (a matrix whose smallest eigenvalue is rounding
//! still factors). The rank decision is the spectrum's: an eigenvalue within
//! [`NULL_EIGENVALUE_RELATIVE_TOLERANCE`] of the largest is numerically zero, one below minus that
//! is negative. A metric takes no ridge only where it factors with full numerical rank, the one
//! qualified outcome. Any other takes the declared schedule and is named by its inertia,
//! indefinite before indeterminate before rank-deficient, whether or not it factors as it is: a
//! null's eigenvalue is rounding, and whether rounding left it just above zero (the metric factors,
//! and its covariance there would be rounding's) or just below is no property of the data. Under
//! one rounding a platform read S1's null as factoring, under another as not (issue #297).
//!
//! The tolerance is the one the repository already states for a null direction of an information
//! operator (`mantra-geometry`'s default `rank_relative_tolerance`, `mantra-identifiability`'s
//! default null cutoff). `n eps max |lambda|` is not: an observed Laplace Hessian is assembled from
//! conditional modes solved to `eta_tolerance` through the implicit function theorem, and an exact
//! structural null came out of it at `-1e-11` of the largest eigenvalue
//! (`validation/uncertainty_failure`).
//!
//! That tolerance is below what an observed Hessian is accurate to (issue #297). Read at the
//! fitted point, it carries two errors of its own: the conditional modes are solved only to
//! `eta_tolerance`, and the fit stops with a gradient left, which the Hessian of a null that is
//! curved in the chart turns into curvature along it (`-g c''`). Each put S1's exact null at about
//! `6e-10` of the largest eigenvalue, of either sign by platform. So an observed Hessian is
//! measured against a reference: the same operator with its modes solved
//! [`REFERENCE_ETA_TOLERANCE_FACTOR`] tighter, at the stationary point Newton steps over its
//! informed directions reach from the fitted point ([`stationary_reference`]), stepping only where
//! the step's predicted decrease is within the objective's own evaluation error: a correction the
//! fit could not have resolved, never a descent it stopped short of. A direction is
//! classified by the reference's value along it; one the reference resolves as informed or as
//! negative but whose evaluated eigenvalue is no further from the reference's than the
//! reference's own magnitude is `indeterminate`: the metric the covariance is read from does not
//! resolve it, and the report is not qualified. An expected information has no mode search at the
//! fitted point and no term in the gradient, and is classified as it is.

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

/// The reference an observed Hessian is measured against solves its conditional modes to this
/// fraction of the runtime policy's `eta_tolerance`. The Hessian's mode error is first order in the
/// tolerance, so the error it measures is itself measured to five digits.
pub const REFERENCE_ETA_TOLERANCE_FACTOR: f64 = 1e-5;

/// Newton steps toward stationarity the reference takes at most; it stops sooner where a step no
/// longer reduces the gradient (from S1's fitted point, two steps reach `1e-12`).
pub const MAXIMUM_STATIONARY_STEPS: usize = 4;

/// What became of the selected metric at the fitted point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricOutcome {
    /// The metric factors as it is and has full numerical rank: the covariance is its inverse,
    /// with no ridge.
    PositiveDefinite,
    /// It has a numerically zero eigenvalue and no negative one: a direction the metric carries
    /// no information on. The covariance along it is set by the ridge, whether or not the metric
    /// factors as it is: a null's own eigenvalue is rounding, and whether rounding left it just
    /// above zero (the metric factors, and the covariance along it would be rounding's) or just
    /// below (it does not) is no property of the data (issue #297).
    RegularizedRankDeficient,
    /// It has an eigenvalue below minus the rank tolerance: along that direction the metric is
    /// negative. The covariance along it is set by the ridge.
    RegularizedIndefinite,
    /// It does not factor although every eigenvalue is above the rank tolerance: the
    /// factorization's own pivot test failed on a positive but ill-conditioned matrix.
    RegularizedIllConditioned,
    /// It has no negative eigenvalue its reference confirms, and along a direction its reference
    /// resolves it is no closer to the reference than the reference is to zero (issue #297). The
    /// covariance along it is set by the ridge, whether or not the metric factors as it is.
    RegularizedIndeterminate,
}

impl MetricOutcome {
    /// The covariance was read from a positive definite metric of full numerical rank, with no
    /// ridge: the one outcome a qualified report can have.
    pub fn qualifies(self) -> bool {
        self == Self::PositiveDefinite
    }

    /// The covariance was read from the metric with no ridge.
    pub fn unregularized(self) -> bool {
        self == Self::PositiveDefinite
    }

    fn code(self) -> &'static str {
        match self {
            Self::PositiveDefinite => "metric_positive_definite",
            Self::RegularizedRankDeficient => "metric_regularized_rank_deficient",
            Self::RegularizedIndefinite => "metric_regularized_indefinite",
            Self::RegularizedIllConditioned => "metric_regularized_ill_conditioned",
            Self::RegularizedIndeterminate => "metric_regularized_indeterminate",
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
    /// The reference resolves the direction, the evaluated metric does not (issue #297).
    Indeterminate,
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
    /// The reference's value along `vector`, `v^T D R D v`, which `sign` is decided by; absent
    /// for a metric with no reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_eigenvalue: Option<f64>,
}

/// How an observed Hessian's reference was reached (issue #297).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricAccuracy {
    /// The `eta_tolerance` the reference's conditional modes were solved to.
    pub reference_eta_tolerance: f64,
    /// Newton steps from the fitted point to where the reference was read.
    pub stationary_steps: usize,
    /// The gradient's norm in chart units at the fitted point and where the reference was read,
    /// both with the reference's modes.
    pub fitted_gradient_norm: f64,
    pub reference_gradient_norm: f64,
    /// How far the objective at the fitted point moves when its modes are solved to the
    /// reference's tolerance: a Newton step predicted to lower the objective by more is one the fit
    /// could have resolved, a descent it stopped short of rather than an error of its evaluation,
    /// and is not taken.
    pub objective_evaluation_error: f64,
    /// The reference, in the chart's own coordinates, as `unregularized_values` is the metric.
    pub reference_values: Vec<Vec<f64>>,
}

/// The metric an observed Hessian is measured against, and how it was reached.
pub(crate) struct StationaryReference {
    pub(crate) values: Matrix,
    pub(crate) accuracy: MetricAccuracy,
}

impl StationaryReference {
    /// The record of this reference, after any reshaping of its values.
    fn record(&self) -> MetricAccuracy {
        MetricAccuracy {
            reference_values: self.values.clone(),
            ..self.accuracy.clone()
        }
    }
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
    /// Directions the reference resolves and the metric does not (issue #297).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub indeterminate: usize,
    /// The reference the directions were classified by; absent for a metric with none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accuracy: Option<MetricAccuracy>,
    /// The count of eigenvalues above the rank tolerance.
    pub numerical_rank: usize,
    /// `lambda_max / lambda_min` of `D A D`; absent where `lambda_min` is not above the rank
    /// tolerance.
    pub condition_number: Option<f64>,
    /// The metric factored with no ridge. One with a direction it does not resolve (numerically
    /// zero or indeterminate) still takes the ridge (issue #297).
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

    /// The weakest direction the metric does not resolve.
    fn indeterminate_direction(&self) -> &SpectralDirection {
        self.directions
            .iter()
            .find(|direction| direction.sign == EigenvalueSign::Indeterminate)
            .unwrap_or_else(|| self.weakest())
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
        let reason = match self.outcome {
            MetricOutcome::RegularizedIndeterminate => {
                let direction = self.indeterminate_direction();
                format!(
                    "along a direction its reference resolves it is {:.6e} where the reference is \
                     {:.6e}, no closer to it than it is to zero ({} such direction(s))",
                    direction.eigenvalue,
                    direction.reference_eigenvalue.unwrap_or(0.0),
                    self.indeterminate
                )
            }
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
            MetricOutcome::PositiveDefinite => unreachable!(),
        };
        Some(Diagnostic {
            code: self.outcome.code().into(),
            status: Status::Warning,
            message: format!(
                "the {} at the fitted point takes a ridge: {reason}, along {} (chart units). \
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
    reference: Option<&StationaryReference>,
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
    let scale = unit_scale(values, units);
    let scaled = scaled_by(values, &scale);
    let eigen = symmetric_eigen(&scaled)?;
    let reference_scaled = match reference {
        Some(reference)
            if reference.values.len() == n
                && reference
                    .values
                    .iter()
                    .all(|row| row.len() == n && row.iter().all(|v| v.is_finite())) =>
        {
            Some(scaled_by(&reference.values, &scale))
        }
        Some(_) => {
            return Err(MantraError::Numerical(format!(
                "the reference of the {operator} is not a finite {n} x {n} matrix"
            )))
        }
        None => None,
    };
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
        .map(|(value, vector)| {
            let reference_eigenvalue = reference_scaled.as_ref().map(|reference| {
                (0..n)
                    .map(|i| vector[i] * (0..n).map(|j| reference[i][j] * vector[j]).sum::<f64>())
                    .sum::<f64>()
            });
            let sign = match reference_eigenvalue {
                None => sign(*value),
                Some(resolved) => match sign(resolved) {
                    EigenvalueSign::NumericallyZero => EigenvalueSign::NumericallyZero,
                    _ if (value - resolved).abs() >= resolved.abs() => {
                        EigenvalueSign::Indeterminate
                    }
                    class => class,
                },
            };
            SpectralDirection {
                eigenvalue: *value,
                sign,
                vector: vector.clone(),
                reference_eigenvalue,
            }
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
        indeterminate: count(EigenvalueSign::Indeterminate),
        accuracy: reference.map(StationaryReference::record),
        numerical_rank: positive,
        condition_number: (smallest > rank_tolerance).then(|| largest / smallest),
        directions,
        factors_unregularized: false,
        attempts: 0,
        effective_relative_ridge: 0.0,
        outcome: MetricOutcome::PositiveDefinite,
    })
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

/// `s_i s_j a_ij`.
fn scaled_by(values: &[Vec<f64>], scale: &[f64]) -> Matrix {
    let n = values.len();
    (0..n)
        .map(|i| (0..n).map(|j| scale[i] * values[i][j] * scale[j]).collect())
        .collect()
}

/// The unit `s_i` of each coordinate the spectrum of `values` is read in.
pub(crate) fn unit_scale(values: &[Vec<f64>], units: &[ChartUnit]) -> Vec<f64> {
    units
        .iter()
        .enumerate()
        .map(|(i, unit)| match unit {
            ChartUnit::Scale { squared } => squared.sqrt(),
            ChartUnit::OwnEntry => {
                let entry = values[i][i].abs();
                if entry.is_finite() && entry > 0.0 {
                    (1.0 / entry).sqrt()
                } else {
                    1.0
                }
            }
        })
        .collect()
}

/// The observed Hessian an evaluated one is measured against (issue #297): `evaluate` gives the
/// gradient and Hessian at chart coordinates with the reference's modes, and Newton steps (in the
/// units `scale`) go from `coordinates` toward the stationary point while each reduces the
/// gradient, [`MAXIMUM_STATIONARY_STEPS`] at most. A direction is stepped along only where its step
/// is a correction the fit could not have resolved: above the rank tolerance (the gradient has no
/// component along a null of the objective) and with a predicted decrease `g_k^2 / 2|lambda_k|`
/// within `objective_evaluation_error`. A larger one is a descent the fit stopped short of, such
/// as a variance drifting to its boundary along a weak direction (S2, half a chart unit), or the
/// whole way of a fit that did not converge (S4); stepping it would read the Hessian at another
/// point, not the error of this one.
pub(crate) fn stationary_reference(
    mut evaluate: impl FnMut(&[f64]) -> Result<(Vec<f64>, Matrix)>,
    coordinates: &[f64],
    scale: &[f64],
    reference_eta_tolerance: f64,
    objective_evaluation_error: f64,
) -> Result<StationaryReference> {
    let n = coordinates.len();
    let norm = |gradient: &[f64]| -> f64 {
        gradient
            .iter()
            .zip(scale)
            .map(|(g, s)| (g * s).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut point = coordinates.to_vec();
    let (mut gradient, mut hessian) = evaluate(&point)?;
    if gradient.len() != n || hessian.len() != n {
        return Err(MantraError::Numerical(format!(
            "the reference gave a gradient of {} and a Hessian of {} coordinates, expected {n}",
            gradient.len(),
            hessian.len()
        )));
    }
    let fitted_gradient_norm = norm(&gradient);
    let mut gradient_norm = fitted_gradient_norm;
    let mut steps = 0;
    while steps < MAXIMUM_STATIONARY_STEPS && gradient_norm > 0.0 {
        let eigen = symmetric_eigen(&scaled_by(&hessian, scale))?;
        let largest = eigen
            .values
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let scaled_gradient: Vec<f64> = gradient.iter().zip(scale).map(|(g, s)| g * s).collect();
        let mut next = point.clone();
        for (value, vector) in eigen.values.iter().zip(&eigen.vectors) {
            if value.abs() <= NULL_EIGENVALUE_RELATIVE_TOLERANCE * largest {
                continue;
            }
            let along: f64 = vector
                .iter()
                .zip(&scaled_gradient)
                .map(|(v, g)| v * g)
                .sum();
            if along * along / (2.0 * value.abs()) > objective_evaluation_error {
                continue;
            }
            for i in 0..n {
                next[i] -= along / value * vector[i] * scale[i];
            }
        }
        let (next_gradient, next_hessian) = evaluate(&next)?;
        let next_norm = norm(&next_gradient);
        if next_norm.is_nan() || next_norm >= gradient_norm {
            break;
        }
        (point, gradient, hessian, gradient_norm) = (next, next_gradient, next_hessian, next_norm);
        steps += 1;
    }
    Ok(StationaryReference {
        values: hessian,
        accuracy: MetricAccuracy {
            reference_eta_tolerance,
            stationary_steps: steps,
            fitted_gradient_norm,
            reference_gradient_norm: gradient_norm,
            objective_evaluation_error,
            reference_values: Vec::new(),
        },
    })
}

/// The metric an uncertainty report reads its covariance from, and its spectrum.
pub(crate) struct RegularizedMatrix {
    pub(crate) metric: MetricTensor,
    pub(crate) ridge: f64,
    pub(crate) spectrum: MetricSpectrum,
}

/// The unit-scaled spectrum of `values` and its outcome with no ridge ever applied: what a
/// consumer that only reads a metric (the efficient information of a score test) records, by the
/// same inertia and rank tolerance as an uncertainty provider (issue #106). The outcome is
/// `PositiveDefinite` only where the metric factors as it is and has full numerical rank; otherwise
/// it names what a ridge would have had to repair, and no ridge is taken.
pub fn spectrum_without_ridge(
    operator: &str,
    parameters: Vec<String>,
    values: &[Vec<f64>],
    units: &[ChartUnit],
) -> Result<MetricSpectrum> {
    let mut spectrum = spectrum_of(operator, parameters, values, units, None)?;
    spectrum.attempts = 1;
    spectrum.factors_unregularized = match MetricTensor::new(values.to_vec()) {
        Ok(_) => true,
        Err(MantraError::Numerical(_)) => false,
        Err(error) => return Err(error),
    };
    spectrum.outcome = if spectrum.negative > 0 {
        MetricOutcome::RegularizedIndefinite
    } else if spectrum.indeterminate > 0 {
        MetricOutcome::RegularizedIndeterminate
    } else if spectrum.numerically_zero > 0 {
        MetricOutcome::RegularizedRankDeficient
    } else if !spectrum.factors_unregularized {
        MetricOutcome::RegularizedIllConditioned
    } else {
        MetricOutcome::PositiveDefinite
    };
    Ok(spectrum)
}

/// Factors `values` unregularized, then at `initial`, `initial * multiplier`, ... for `attempts`
/// ridged attempts, each applied to the unregularized matrix with the floors of `units`
/// (`metric_assembly::add_relative_ridge`). Only a factorization that fails as not positive
/// definite is retried; a matrix that is not finite or not symmetric is an error at once.
/// When no attempt factors, the error names the operator, the ridges tried and the inertia.
#[allow(clippy::too_many_arguments)]
pub(crate) fn regularize(
    operator: &str,
    parameters: Vec<String>,
    values: Matrix,
    units: &[ChartUnit],
    reference: Option<&StationaryReference>,
    initial: f64,
    multiplier: f64,
    attempts: usize,
) -> Result<RegularizedMatrix> {
    let mut spectrum = spectrum_of(operator, parameters, &values, units, reference)?;
    let floors = crate::chart_units::metric_floors(units, values.len())?;
    let mut ridge = 0.0;
    let mut last_ridge = 0.0;
    for attempt in 0..=attempts {
        last_ridge = ridge;
        let mut candidate = values.clone();
        add_relative_ridge(&mut candidate, ridge, &floors);
        match MetricTensor::new(candidate) {
            Ok(metric) => {
                if attempt == 0 {
                    spectrum.factors_unregularized = true;
                    // A direction the metric does not resolve takes the ridge even where the
                    // metric factors: its covariance there would be rounding's (issue #297).
                    if spectrum.numerical_rank < spectrum.directions.len() {
                        ridge = initial;
                        continue;
                    }
                }
                spectrum.attempts = attempt + 1;
                spectrum.effective_relative_ridge = ridge;
                spectrum.outcome = if attempt == 0 {
                    MetricOutcome::PositiveDefinite
                } else if spectrum.negative > 0 {
                    MetricOutcome::RegularizedIndefinite
                } else if spectrum.indeterminate > 0 {
                    MetricOutcome::RegularizedIndeterminate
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
            None,
            1e-6,
            10.0,
            14,
        )
        .unwrap()
    }

    /// The no-ridge reading names a null without repairing it, and agrees with the escalation on a
    /// metric that factors.
    #[test]
    fn the_no_ridge_spectrum_names_a_null_and_takes_no_ridge() {
        let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let spectrum = spectrum_without_ridge(
            "test metric",
            names(2),
            &singular,
            &[ChartUnit::OwnEntry; 2],
        )
        .unwrap();
        assert_eq!(spectrum.outcome, MetricOutcome::RegularizedRankDeficient);
        assert_eq!(spectrum.effective_relative_ridge, 0.0);
        assert_eq!(spectrum.numerical_rank, 1);
        let fine = vec![vec![2.0, 0.5], vec![0.5, 1.0]];
        let spectrum =
            spectrum_without_ridge("test metric", names(2), &fine, &[ChartUnit::OwnEntry; 2])
                .unwrap();
        assert_eq!(spectrum.outcome, MetricOutcome::PositiveDefinite);
        assert_eq!(spectrum.outcome, run(fine).spectrum.outcome);
        let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        let spectrum =
            spectrum_without_ridge("test metric", names(2), &indefinite, &[ChartUnit::ONE; 2])
                .unwrap();
        assert_eq!(spectrum.outcome, MetricOutcome::RegularizedIndefinite);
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

    /// A metric whose smallest eigenvalue is rounding still factors, but is rank-deficient, not
    /// positive definite: the factorization is not a rank decision. Its null takes the ridge as one
    /// that does not factor does (issue #297), so its covariance there is the ridge's, never
    /// rounding's.
    #[test]
    fn a_metric_that_factors_with_a_rounding_eigenvalue_takes_the_ridge() {
        let result = run(vec![vec![1.0, 1.0], vec![1.0, 1.0 + 1e-13]]);
        assert!(result.spectrum.factors_unregularized);
        assert_eq!(result.ridge, 1e-6);
        assert_eq!(result.spectrum.attempts, 2);
        assert_eq!(
            result.spectrum.outcome,
            MetricOutcome::RegularizedRankDeficient
        );
        assert!(!result.spectrum.outcome.unregularized());
        assert!(!result.spectrum.outcome.qualifies());
        assert_eq!(
            result.spectrum.diagnostic().unwrap().code,
            "metric_regularized_rank_deficient"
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
            None,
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
            None,
            1e-6,
            10.0,
            14,
        );
        assert!(matches!(broken, Err(MantraError::Validation(_))));
    }

    fn reference(values: Matrix) -> StationaryReference {
        StationaryReference {
            values,
            accuracy: MetricAccuracy {
                reference_eta_tolerance: 1e-10,
                stationary_steps: 2,
                fitted_gradient_norm: 1e-5,
                reference_gradient_norm: 1e-12,
                objective_evaluation_error: 1e-8,
                reference_values: Vec::new(),
            },
        }
    }

    fn run_against(values: Matrix, against: Matrix) -> RegularizedMatrix {
        let n = values.len();
        regularize(
            "test metric",
            names(n),
            values,
            &vec![ChartUnit::ONE; n],
            Some(&reference(against)),
            1e-6,
            10.0,
            14,
        )
        .unwrap()
    }

    /// Issue #297: S1's case. An exact null its evaluation put at `+6e-10` of the largest
    /// eigenvalue factors and, read alone, is a qualified positive definite metric; at `-6e-10`
    /// it is indefinite. Its reference puts it at rounding, and both are rank-deficient.
    #[test]
    fn an_evaluation_error_above_the_rank_tolerance_does_not_decide_a_null() {
        let null = vec![vec![1.0, 0.0], vec![0.0, 1e-15]];
        let alone = run(vec![vec![1.0, 0.0], vec![0.0, 6e-10]]);
        assert_eq!(alone.spectrum.outcome, MetricOutcome::PositiveDefinite);

        let above = run_against(vec![vec![1.0, 0.0], vec![0.0, 6e-10]], null.clone());
        assert!(above.spectrum.factors_unregularized);
        assert_eq!(
            above.spectrum.outcome,
            MetricOutcome::RegularizedRankDeficient
        );
        assert!(!above.spectrum.outcome.qualifies());
        assert_eq!(
            above.spectrum.weakest().sign,
            EigenvalueSign::NumericallyZero
        );
        assert_eq!(above.spectrum.weakest().reference_eigenvalue, Some(1e-15));

        let below = run_against(vec![vec![1.0, 0.0], vec![0.0, -6e-10]], null);
        assert_eq!(
            below.spectrum.outcome,
            MetricOutcome::RegularizedRankDeficient
        );
        assert_eq!(below.spectrum.negative, 0);
        assert_eq!(
            below.spectrum.accuracy.as_ref().unwrap().stationary_steps,
            2
        );
    }

    /// Issue #297: a direction the reference resolves is classified by it while the evaluated
    /// value is closer to it than it is to zero, and is indeterminate otherwise, whatever the
    /// evaluated sign.
    #[test]
    fn a_direction_the_evaluation_does_not_resolve_is_indeterminate() {
        let resolved = run_against(
            vec![vec![1.0, 0.0], vec![0.0, 1.5e-3]],
            vec![vec![1.0, 0.0], vec![0.0, 1e-3]],
        );
        assert_eq!(resolved.spectrum.outcome, MetricOutcome::PositiveDefinite);

        let factors = run_against(
            vec![vec![1.0, 0.0], vec![0.0, 2.5e-3]],
            vec![vec![1.0, 0.0], vec![0.0, 1e-3]],
        );
        assert!(factors.spectrum.factors_unregularized);
        assert_eq!(
            factors.spectrum.outcome,
            MetricOutcome::RegularizedIndeterminate
        );
        assert!(!factors.spectrum.outcome.qualifies());
        assert_eq!(factors.spectrum.indeterminate, 1);
        assert_eq!(
            factors.spectrum.diagnostic().unwrap().code,
            "metric_regularized_indeterminate"
        );

        let wrong_sign = run_against(
            vec![vec![1.0, 0.0], vec![0.0, -1e-3]],
            vec![vec![1.0, 0.0], vec![0.0, 1e-3]],
        );
        assert_eq!(
            wrong_sign.spectrum.outcome,
            MetricOutcome::RegularizedIndeterminate
        );
        assert_eq!(wrong_sign.spectrum.negative, 0);
        assert_eq!(
            wrong_sign.spectrum.diagnostic().unwrap().code,
            "metric_regularized_indeterminate"
        );

        let confirmed = run_against(
            vec![vec![1.0, 0.0], vec![0.0, -1.2e-3]],
            vec![vec![1.0, 0.0], vec![0.0, -1e-3]],
        );
        assert_eq!(
            confirmed.spectrum.outcome,
            MetricOutcome::RegularizedIndefinite
        );
    }

    /// Issue #297: the reference's Newton steps reach the stationary point of a quadratic with a
    /// curved null in one step, take no step along the null, and stop once a step no longer
    /// reduces the gradient.
    #[test]
    fn the_stationary_reference_steps_over_informed_directions_only() {
        // f(x) = 2 (x0 - 1)^2 + 0 * x1: x1 is a null.
        let mut evaluations = Vec::new();
        let reference = stationary_reference(
            |x| {
                evaluations.push(x.to_vec());
                Ok((
                    vec![4.0 * (x[0] - 1.0), 0.0],
                    vec![vec![4.0, 0.0], vec![0.0, 0.0]],
                ))
            },
            &[1.5, 7.0],
            &[1.0, 1.0],
            1e-10,
            0.5,
        )
        .unwrap();
        assert_eq!(evaluations[1], vec![1.0, 7.0]);
        assert_eq!(reference.accuracy.stationary_steps, 1);
        assert_eq!(reference.accuracy.fitted_gradient_norm, 2.0);
        assert_eq!(reference.accuracy.reference_gradient_norm, 0.0);
        assert_eq!(
            evaluations.len(),
            2,
            "a step from a zero gradient is not taken"
        );

        // The same step predicts a decrease of 0.5: above an objective error of 0.4 it is a
        // descent the fit stopped short of, and the reference is read where the fit stopped.
        let mut points = Vec::new();
        let unmoved = stationary_reference(
            |x| {
                points.push(x.to_vec());
                Ok((
                    vec![4.0 * (x[0] - 1.0), 0.0],
                    vec![vec![4.0, 0.0], vec![0.0, 0.0]],
                ))
            },
            &[1.5, 7.0],
            &[1.0, 1.0],
            1e-10,
            0.4,
        )
        .unwrap();
        assert_eq!(unmoved.accuracy.stationary_steps, 0);
        assert!(
            points.iter().all(|point| point == &vec![1.5, 7.0]),
            "{points:?}"
        );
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
            None,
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
