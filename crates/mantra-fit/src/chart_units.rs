//! The unit each chart coordinate of a fit is written in (issue #278).
//!
//! A fitter's metric rules compare an information entry with a number: an entry at or below
//! `1e-10` of the block's largest (or of one) is uninformed, and the metric ridge is
//! `ridge * max(|a_ii|, 1)`. An information entry has the units of one over its coordinate
//! squared, so a bare `1`, or a comparison between two entries, means something only between
//! coordinates in the same unit. Most chart coordinates are unit-free and those rules were right
//! for them: a log, logit or shifted-log coordinate, the logged diagonal of a log-Cholesky chart,
//! a log residual scale, a class-weight log-ratio. Two are not:
//!
//! - a strict-lower entry of a covariance's Cholesky factor is in the units of its row's random
//!   effect. Written in units `2^-20` as large, its information is `2^40` times larger, every
//!   logged-diagonal entry beside it fell under `1e-10` of the block's largest, and the block
//!   was declared degenerate at every assembly (a default `Rtr` fit ended unconverged, 4.9 nats
//!   high). Its unit is the effect's prior standard deviation.
//! - a `real`-domain fixed effect is on the identity chart: its coordinate is the number itself.
//!   Written in units `2^30` as large, its information fell under one, the ridge became an
//!   absolute `1e-6` beside an entry of `1e-16`, and the coordinate stopped moving (the same fit
//!   ended 4.1 nats high). It has no unit of its own, so a rule about it is relative to its own
//!   entry: its ridge is `ridge * |a_ii|`, and it is uninformed only where its entry is not
//!   positive.
//!
//! A rule is then applied to `s_i^2 a_ii`, the information of a step of one chart unit. With
//! every `s_i = 1` that is the entry itself, and a fit in unit-free coordinates is unchanged to
//! the bit. `validation/positive_definiteness/README.md` ("A fit does not depend on the units of
//! its parameters") is the evidence.
//!
//! The square chart of a `nonnegative` fixed effect (`p = u^2`) is taken at unit scale, as it
//! always was. Its coordinate has the square root of the parameter's unit, and at the boundary
//! `p = 0` it exists to reach, no scale of its own and no information (the chart's Jacobian is
//! zero there), so the lift of the ridge is what keeps its metric entry positive.

pub(crate) use mantra_model::chart_coordinate::ChartBlock;
use mantra_model::{ExecutableModelPlan, ParameterDomain};
use mantra_types::{MantraError, Result};

/// The unit of one chart coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChartUnit {
    /// The coordinate is written in units whose square is `squared`: one for a unit-free
    /// coordinate, a random effect's prior variance for a strict-lower entry of its row of a
    /// log-Cholesky chart.
    Scale {
        /// The square of the unit.
        squared: f64,
    },
    /// The coordinate has no unit of its own (the identity chart of a `real`-domain fixed
    /// effect): a rule about its information entry is relative to that entry.
    OwnEntry,
}

impl ChartUnit {
    /// A unit-free coordinate.
    pub const ONE: Self = Self::Scale { squared: 1.0 };

    /// The information of a step of one chart unit along this coordinate, `s^2 a_ii`; `None`
    /// for a coordinate with no unit of its own.
    pub(crate) fn in_chart_units(self, information: f64) -> Option<f64> {
        match self {
            Self::Scale { squared } => Some(information * squared),
            Self::OwnEntry => None,
        }
    }

    /// What a unit of information is in this coordinate's own units, `1 / s^2`: the floor of
    /// the metric ridge. Zero for a coordinate with no unit of its own.
    pub(crate) fn information_floor(self) -> f64 {
        match self {
            Self::Scale { squared } => 1.0 / squared,
            Self::OwnEntry => 0.0,
        }
    }
}

/// `count` unit-free coordinates.
pub fn unit_free(count: usize) -> Vec<ChartUnit> {
    vec![ChartUnit::ONE; count]
}

/// The units of the plan's free fixed-effect coordinates, each in its declared domain's chart.
pub fn fixed_chart_units(plan: &ExecutableModelPlan) -> Vec<ChartUnit> {
    // A categorical FREM level's shift of a response effect (issue #302) is a fixed effect of
    // the compiled model in the units of the effect it shifts: its prior standard deviation.
    let response_shift = |id: &mantra_types::SemanticId| {
        let categories = plan.frem()?.categories.as_ref()?;
        let shift = categories
            .shifts
            .iter()
            .find(|shift| shift.parameter == *id)?;
        match shift.target {
            mantra_model::frem_categorical::ShiftTarget::Response(effect) => {
                Some(ChartUnit::Scale {
                    squared: plan.omega[effect][effect],
                })
            }
            mantra_model::frem_categorical::ShiftTarget::Coordinate(_) => None,
        }
    };
    plan.free_fixed_parameter_ids()
        .iter()
        .map(|id| {
            if let Some(unit) = response_shift(id) {
                return unit;
            }
            let domain = plan
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .map(|parameter| &parameter.domain);
            match domain {
                Some(ParameterDomain::Real) => ChartUnit::OwnEntry,
                _ => ChartUnit::ONE,
            }
        })
        .collect()
}

/// The units of a covariance's log-Cholesky coordinates (row-major lower triangle): one for a
/// logged diagonal, the row effect's prior variance, squared root taken, for a strict-lower
/// entry.
pub fn covariance_chart_units(covariance: &[Vec<f64>]) -> Vec<ChartUnit> {
    let mut units = Vec::with_capacity(covariance.len() * (covariance.len() + 1) / 2);
    for (i, row) in covariance.iter().enumerate() {
        for j in 0..=i {
            units.push(if i == j {
                ChartUnit::ONE
            } else {
                ChartUnit::Scale { squared: row[i] }
            });
        }
    }
    units
}

/// The units of a covariance's chart coordinates over `entries` (a held cell has none, issue
/// #325): [`covariance_chart_units`] restricted to them.
pub(crate) fn tier_chart_units(
    covariance: &[Vec<f64>],
    entries: Vec<(usize, usize)>,
) -> Vec<ChartUnit> {
    entries
        .into_iter()
        .map(|(i, j)| {
            if i == j {
                ChartUnit::ONE
            } else {
                ChartUnit::Scale {
                    squared: covariance[i][i],
                }
            }
        })
        .collect()
}

/// The units of Omega's chart coordinates ([`covariance_chart_units`] of its free sub-block),
/// restricted to the cells its declared structure leaves free (issue #34).
pub fn omega_chart_units(plan: &ExecutableModelPlan) -> Vec<ChartUnit> {
    let free = plan.free_omega_matrix();
    plan.omega_free_coordinate_entries()
        .into_iter()
        .map(|(i, j)| {
            if i == j {
                ChartUnit::ONE
            } else {
                ChartUnit::Scale {
                    squared: free[i][i],
                }
            }
        })
        .collect()
}

/// The units of a FREM plan's covariate-block coordinates (issue #212): a mean and a strict-lower
/// entry of a covariate row are in the units of that covariate's coordinate, whose marginal
/// variance `Omega_ZZ,kk` is the squared length of the joint factor's row; a logged diagonal is
/// unit-free. Empty for a plan without FREM.
pub fn frem_chart_units(plan: &ExecutableModelPlan) -> Vec<ChartUnit> {
    let Some(block) = plan.frem() else {
        return Vec::new();
    };
    let q = block.response_dimension;
    let variance = |k: usize| block.rows[k].iter().map(|v| v * v).sum::<f64>();
    let mut units: Vec<ChartUnit> = block
        .free_means()
        .into_iter()
        .map(|k| ChartUnit::Scale {
            squared: variance(k),
        })
        .collect();
    // A categorical level's shift of a coordinate (issue #302) is in that coordinate's units.
    if let Some(categories) = &block.categories {
        units.extend(block.free_shifts().into_iter().map(|index| {
            match categories.shifts[index].target {
                mantra_model::frem_categorical::ShiftTarget::Coordinate(row) => ChartUnit::Scale {
                    squared: variance(row),
                },
                mantra_model::frem_categorical::ShiftTarget::Response(_) => {
                    unreachable!("a free coordinate shift targets a coordinate")
                }
            }
        }));
    }
    // An ordinal covariate's first threshold is in its latent coordinate's units; a log gap is
    // unit-free (issue #302).
    for k in block.free_thresholds() {
        let count = block.covariates[k]
            .ordinal
            .as_ref()
            .expect("ordinal")
            .values
            .len();
        units.push(ChartUnit::Scale {
            squared: variance(k),
        });
        units.extend(std::iter::repeat_n(ChartUnit::ONE, count - 1));
    }
    units.extend(block.factor_entries.iter().map(|&(i, j)| {
        if i == j {
            ChartUnit::ONE
        } else {
            ChartUnit::Scale {
                squared: variance(i - q),
            }
        }
    }));
    units
}

/// The units of a Laplace closure's coordinates, in the order of its gradient and Hessian:
/// `[fixed; residual; omega; pi; rho; sigma_group per tier]`, then a fitted mixture's weights. For
/// a single-level plan the occasion and group blocks are empty.
pub fn laplace_closure_chart_units(plan: &ExecutableModelPlan) -> Result<Vec<ChartUnit>> {
    let mut blocks = plan.theta_blocks();
    blocks.push(ChartBlock::MixtureWeights);
    chart_units_in(plan, &blocks)
}

/// The blocks of the group- and occasion-level fitter's chart: `[fixed; omega; pi; rho; sigma_group
/// per tier; residual]`.
pub(crate) fn group_occasion_chart_blocks(plan: &ExecutableModelPlan) -> Vec<ChartBlock> {
    let mut blocks = vec![
        ChartBlock::Fixed,
        ChartBlock::Omega,
        ChartBlock::Pi,
        ChartBlock::Rho,
    ];
    blocks.extend((0..plan.group_chain.len()).map(|tier| ChartBlock::GroupSigma { tier }));
    blocks.push(ChartBlock::Residual);
    blocks
}

/// The units of a whole chart whose blocks are `blocks`, in that order, at `plan`.
pub(crate) fn chart_units_in(
    plan: &ExecutableModelPlan,
    blocks: &[ChartBlock],
) -> Result<Vec<ChartUnit>> {
    let mut units = Vec::new();
    for block in blocks {
        match *block {
            ChartBlock::Fixed => units.extend(fixed_chart_units(plan)),
            ChartBlock::Omega => units.extend(omega_chart_units(plan)),
            ChartBlock::Frem => units.extend(frem_chart_units(plan)),
            ChartBlock::Pi => units.extend(tier_chart_units(
                &plan.free_pi_matrix(),
                plan.pi_free_coordinate_entries(),
            )),
            ChartBlock::Rho => units.extend(tier_chart_units(
                &plan.free_rho_matrix(),
                plan.rho_free_coordinate_entries(),
            )),
            ChartBlock::GroupSigma { tier } => {
                if tier >= plan.group_chain.len() {
                    return Err(MantraError::Validation(
                        "the plan has no such group tier".into(),
                    ));
                }
                // The tier's free sub-block (issue #325): a held group or cell is no coordinate.
                units.extend(tier_chart_units(
                    &plan.free_group_matrix(tier),
                    plan.group_free_coordinate_entries(tier),
                ));
            }
            ChartBlock::Residual => {
                units.extend(unit_free(plan.free_residual_log_coordinates().len()))
            }
            ChartBlock::MixtureWeights => {
                let classes = plan
                    .population_mixture
                    .as_ref()
                    .filter(|mixture| {
                        matches!(mixture.weights, mantra_model::MixtureWeights::Fit { .. })
                    })
                    .map_or(0, |mixture| mixture.classes.len().saturating_sub(1));
                units.extend(unit_free(classes));
            }
        }
    }
    Ok(units)
}

/// A metric over `plan`'s free fixed-effect coordinates, regularized as every fitter
/// regularizes its own (issues #278, #314): an uninformed real-domain coordinate refused by
/// name, then the fit ridge schedule (`metric_ridge`, then ten times more on each of four
/// retries) in each coordinate's chart unit, `ridge * max(|a_ii|, 1 / s_i^2)`. For a caller
/// outside this crate that steps a trust region in its own metric (issue #329's
/// `WeightedResidualCost`, whose `J'WJ` vanishes along a direction the data do not see, where
/// a step of one metric unit is unbounded in the chart). What a covariance is read from is the
/// unridged matrix, never this one.
pub fn regularize_fixed_effect_metric(
    metric: Vec<Vec<f64>>,
    plan: &ExecutableModelPlan,
    metric_ridge: f64,
    what: &str,
) -> Result<Vec<Vec<f64>>> {
    let units = fixed_chart_units(plan);
    crate::metric_assembly::factor_fit_metric(metric, &units, plan, None, metric_ridge, what)
        .map(|(regularized, _)| regularized)
}

/// [`information_floors`] of a metric over `dimension` coordinates, refusing a chart of another
/// length: a floor read for the wrong coordinate would be in the wrong unit.
pub(crate) fn metric_floors(units: &[ChartUnit], dimension: usize) -> Result<Vec<f64>> {
    if units.len() != dimension {
        return Err(MantraError::Validation(format!(
            "a metric over {dimension} coordinates was given the chart units of {}",
            units.len()
        )));
    }
    Ok(information_floors(units))
}

/// The ridge floors of `units`: [`ChartUnit::information_floor`] of each.
pub(crate) fn information_floors(units: &[ChartUnit]) -> Vec<f64> {
    units.iter().map(|unit| unit.information_floor()).collect()
}

/// An error naming the first coordinate of `block` that has no unit of its own and no
/// information: the metric cannot lift it (a lift is a number in the coordinate's units, and it
/// has none), and a fit that moved it on an arbitrary one would be moving it on nothing.
pub(crate) fn require_informed_own_entries(
    block: &[Vec<f64>],
    units: &[ChartUnit],
    names: &[String],
    metric: &str,
) -> Result<()> {
    for (i, unit) in units.iter().enumerate() {
        if *unit == ChartUnit::OwnEntry && !(block[i][i].is_finite() && block[i][i] > 0.0) {
            return Err(MantraError::Numerical(format!(
                "the {metric} carries no information on `{}` (its entry is {:e}); the coordinate \
                 is on the identity chart of a real-domain parameter, which has no unit a metric \
                 ridge could lift it in. Hold the parameter, or choose a metric that informs it \
                 (fixed_effect_metric = conditional-gauss-newton or auto)",
                names.get(i).map_or("?", String::as_str),
                block[i][i]
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_covariance_chart_has_the_row_effects_variance_under_its_strict_lower_entries() {
        let covariance = vec![vec![4.0, 0.3], vec![0.3, 0.25]];
        assert_eq!(
            covariance_chart_units(&covariance),
            vec![
                ChartUnit::ONE,
                ChartUnit::Scale { squared: 0.25 },
                ChartUnit::ONE
            ]
        );
        // An entry of 12 per squared unit of a coordinate whose unit is 0.5 is 3 per chart unit,
        // and a unit of information there is 4.
        let unit = ChartUnit::Scale { squared: 0.25 };
        assert_eq!(unit.in_chart_units(12.0), Some(3.0));
        assert_eq!(unit.information_floor(), 4.0);
        assert_eq!(ChartUnit::OwnEntry.in_chart_units(12.0), None);
        assert_eq!(ChartUnit::OwnEntry.information_floor(), 0.0);
    }

    /// A group tier's units are its `Sigma_group`'s covariance units; a tier the plan does not
    /// have is refused by name, never read as an empty block.
    #[test]
    fn a_group_tier_the_plan_does_not_have_is_refused() {
        let plan = mantra_model::load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert!(plan.group_chain.is_empty());
        let error = chart_units_in(
            &plan,
            &[ChartBlock::Omega, ChartBlock::GroupSigma { tier: 0 }],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("the plan has no such group tier"), "{error}");
        // Omega's units alone are its covariance chart's.
        assert_eq!(
            chart_units_in(&plan, &[ChartBlock::Omega]).unwrap(),
            covariance_chart_units(&plan.omega)
        );
    }
}
