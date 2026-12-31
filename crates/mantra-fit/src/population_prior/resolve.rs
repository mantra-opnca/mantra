//! A population prior resolved against a compiled plan, once per fit: every factor addressed by
//! the chart block and the offset within it of each coordinate it reads, every refusal of
//! `docs/population-priors.md` sections 4, 5, 7 and 8 applied by name.

use super::document::{
    InverseWishartInput, PopulationPriorDocument, PopulationPriorFactor, PriorMeasure,
    PriorSupport, ScalarFamily,
};
use super::families::{ScalarDensity, ScalarKind};
use super::inverse_wishart::{lower_entries, InverseWishartDensity};
use crate::ParameterBlockKind;
use mantra_model::{ExecutableModelPlan, ParameterDomain, SemanticId};
use mantra_types::{math, MantraError, Result};
use std::collections::BTreeMap;

fn refused(message: String) -> MantraError {
    MantraError::Validation(format!("population prior: {message}"))
}

/// Where a factor's coordinate sits: the chart block and the offset within its free coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PriorAddress {
    pub(crate) block: BlockKey,
    pub(crate) offset: usize,
}

/// [`ParameterBlockKind`] with an order, so addresses can key a map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BlockKey {
    Fixed,
    Residual,
    Omega,
    Pi,
    Rho,
    GroupSigma(usize),
}

impl BlockKey {
    pub(crate) fn kind(self) -> ParameterBlockKind {
        match self {
            Self::Fixed => ParameterBlockKind::Fixed,
            Self::Residual => ParameterBlockKind::Residual,
            Self::Omega => ParameterBlockKind::Omega,
            Self::Pi => ParameterBlockKind::Pi,
            Self::Rho => ParameterBlockKind::Rho,
            Self::GroupSigma(tier) => ParameterBlockKind::GroupSigma { tier },
        }
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::Fixed => "fixed".into(),
            Self::Residual => "residual".into(),
            Self::Omega => "Omega".into(),
            Self::Pi => "Pi".into(),
            Self::Rho => "Rho".into(),
            Self::GroupSigma(tier) => format!("group tier {tier} covariance"),
        }
    }
}

/// The variable a scalar or Gaussian coordinate's density is written in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PriorVariable {
    /// The chart coordinate itself.
    Chart,
    /// The natural value `p(c)` of the chart `chart` (the fit's chart of the parameter).
    Natural { chart: ParameterDomain },
}

impl PriorVariable {
    /// `(v, dv/dc, d2v/dc2)` at chart coordinate `c`.
    pub(crate) fn at(&self, c: f64) -> Result<(f64, f64, f64)> {
        match self {
            Self::Chart => Ok((c, 1.0, 0.0)),
            Self::Natural { chart } => {
                let value = chart.from_coordinate(c)?;
                let (first, second, _, _) = chart.coordinate_derivatives(value);
                Ok((value, first, second))
            }
        }
    }
}

/// One factor, resolved.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResolvedFactor {
    Scalar {
        address: PriorAddress,
        variable: PriorVariable,
        density: ScalarDensity,
    },
    Gaussian {
        addresses: Vec<PriorAddress>,
        variables: Vec<PriorVariable>,
        mean: Vec<f64>,
        /// The effective precision (any precision multiplier applied).
        precision: Vec<Vec<f64>>,
        /// `1/2 ln|2 pi C|` plus a one-dimensional truncation's `ln Z`.
        log_normalizer: f64,
        /// `false` for a truncated block of two or more parameters, whose orthant probability is
        /// a constant this release does not compute (it moves no estimate and no derivative).
        normalized: bool,
    },
    InverseWishart {
        addresses: Vec<PriorAddress>,
        /// The unit's level and its effects' positions among that level's free effects,
        /// ascending (the plan order `density` is in).
        level: BlockKey,
        positions: Vec<usize>,
        /// The unit's effects in that order, by id.
        effects: Vec<String>,
        density: InverseWishartDensity,
    },
    Flat {
        addresses: Vec<PriorAddress>,
        /// The declared measure (issue #304): a MAP fit reads none (the factor is zero), a
        /// sampler writes a natural-measure flat on the chart with its Jacobian.
        measure: PriorMeasure,
        target: FlatTarget,
    },
    NetworkRoughness {
        addresses: Vec<PriorAddress>,
        roughness: Box<super::roughness::ResolvedRoughness>,
    },
    /// A grouped shrinkage prior (issue #379): the coefficients' addresses in the prior's own
    /// order, and the hyperparameters' labels. Its hyperparameters are no coordinate of the plan:
    /// a sampler carries them beside the population coordinates.
    Shrinkage {
        addresses: Vec<PriorAddress>,
        prior: Box<super::shrinkage::ShrinkagePrior>,
        auxiliary_labels: Vec<String>,
    },
}

/// What a `flat` factor covers.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FlatTarget {
    /// Fixed-effect or residual coordinates, each on its fit chart.
    Parameters(Vec<ParameterDomain>),
    /// One covariance unit of `q` effects on its log-Cholesky chart, with `held` cells held
    /// inside it (issue #325).
    Unit { q: usize, held: usize },
}

impl ResolvedFactor {
    pub(crate) fn addresses(&self) -> Vec<PriorAddress> {
        match self {
            Self::Scalar { address, .. } => vec![*address],
            Self::Gaussian { addresses, .. }
            | Self::InverseWishart { addresses, .. }
            | Self::Flat { addresses, .. }
            | Self::NetworkRoughness { addresses, .. }
            | Self::Shrinkage { addresses, .. } => addresses.clone(),
        }
    }

    /// The factor's own sampled hyperparameters' labels; empty for every closed-form factor.
    pub(crate) fn auxiliary_labels(&self) -> &[String] {
        match self {
            Self::Shrinkage {
                auxiliary_labels, ..
            } => auxiliary_labels,
            _ => &[],
        }
    }
}

/// A population prior resolved against a plan.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedPopulationPrior {
    pub(crate) document: PopulationPriorDocument,
    pub(crate) digest: String,
    pub(crate) factors: Vec<ResolvedFactor>,
    /// One label per factor, naming what it targets (`normal(CL, natural)`).
    pub(crate) labels: Vec<String>,
    /// The chart label of each coordinate each factor reads.
    pub(crate) coordinate_labels: Vec<Vec<String>>,
    pub(crate) improper: bool,
}

/// A fixed-effect or residual parameter's coordinate, its domain and its fit chart.
struct ParameterSlot {
    address: PriorAddress,
    /// The fit chart, whose reachable values are what a support is checked against.
    chart: ParameterDomain,
    label: String,
}

fn parameter_slot(plan: &ExecutableModelPlan, id: &str) -> Result<ParameterSlot> {
    let sid = SemanticId(id.to_string());
    let domain_of = |id: &SemanticId| {
        plan.model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .map(|parameter| parameter.domain)
    };
    if let Some(offset) = plan
        .free_fixed_parameter_ids()
        .iter()
        .position(|p| *p == sid)
    {
        let domain = domain_of(&sid).expect("compiled parameter");
        return Ok(ParameterSlot {
            address: PriorAddress {
                block: BlockKey::Fixed,
                offset,
            },
            chart: domain,
            label: domain.coordinate_label(id),
        });
    }
    if let Some(offset) = plan
        .free_residual_parameter_ids()
        .iter()
        .position(|p| *p == sid)
    {
        let chart = plan.residual_coordinate_domain(&sid);
        return Ok(ParameterSlot {
            address: PriorAddress {
                block: BlockKey::Residual,
                offset,
            },
            chart,
            label: chart.coordinate_label(id),
        });
    }
    if plan.held_fixed_parameter_ids.contains(&sid)
        || plan.held_residual_parameter_ids.contains(&sid)
    {
        return Err(refused(format!(
            "`{id}` is held: it has no coordinate for a prior to act on, and fixing is the held \
             request, never a prior"
        )));
    }
    if let Some(relation) = plan.relation_of(&sid) {
        return Err(refused(format!(
            "`{id}` is the dependent of parameter relation {} (issue #98): it has no coordinate, \
             and a density on it would need its relation's Jacobian; place the prior on its \
             source{}",
            relation.id.0,
            relation
                .auxiliary
                .as_ref()
                .map(|auxiliary| format!(" or its auxiliary {}", auxiliary.0))
                .unwrap_or_default()
        )));
    }
    if domain_of(&sid).is_some() {
        return Err(refused(format!(
            "`{id}` is not a fixed-effect or residual coordinate of this fit (a FREM covariate \
             parameter is a coordinate of the FREM chart, which a population prior does not \
             target in v1alpha1)"
        )));
    }
    Err(refused(format!(
        "`{id}` is not a parameter of the compiled model"
    )))
}

/// The bounds a natural-measure density is truncated to for `domain`.
fn domain_bounds(domain: ParameterDomain) -> (Option<f64>, Option<f64>) {
    match domain {
        ParameterDomain::Real => (None, None),
        ParameterDomain::Positive | ParameterDomain::Nonnegative => (Some(0.0), None),
        ParameterDomain::Bounded { lower, upper } => (Some(lower), Some(upper)),
        ParameterDomain::GreaterThan { lower } => (Some(lower), None),
        ParameterDomain::LessThan { upper } => (None, Some(upper)),
    }
}

/// Whether `domain` lies within `(lower, upper)`.
fn domain_within(domain: ParameterDomain, lower: f64, upper: f64) -> bool {
    match domain {
        ParameterDomain::Real | ParameterDomain::LessThan { .. } => false,
        ParameterDomain::Nonnegative => false,
        ParameterDomain::Positive => lower <= 0.0 && upper == f64::INFINITY,
        ParameterDomain::GreaterThan { lower: l } => lower <= l && upper == f64::INFINITY,
        ParameterDomain::Bounded { lower: l, upper: u } => lower <= l && u <= upper,
    }
}

fn check_chart(slot: &ParameterSlot, declared: &str, id: &str) -> Result<()> {
    let name = slot.chart.chart_name();
    if declared != name {
        return Err(refused(format!(
            "`{id}` is fitted on the `{name}` chart; a chart-measure factor on it must name that \
             chart, not `{declared}`"
        )));
    }
    Ok(())
}

/// The chart variable and truncation of a scalar coordinate.
fn scalar_density(
    slot: &ParameterSlot,
    id: &str,
    measure: PriorMeasure,
    family: &ScalarFamily,
    support: Option<PriorSupport>,
) -> Result<(PriorVariable, ScalarDensity)> {
    let kind = ScalarKind::from_family(family)?;
    if measure == PriorMeasure::Chart {
        return Ok((
            PriorVariable::Chart,
            ScalarDensity {
                kind,
                log_truncation: 0.0,
                truncation: None,
            },
        ));
    }
    let variable = PriorVariable::Natural { chart: slot.chart };
    let positive = (0.0, f64::INFINITY);
    let required = match family {
        ScalarFamily::Lognormal { .. } | ScalarFamily::InverseGamma { .. } => Some(positive),
        ScalarFamily::Beta { .. } => Some((0.0, 1.0)),
        ScalarFamily::Normal { .. } | ScalarFamily::StudentT { .. } => None,
    };
    if let Some((lower, upper)) = required {
        if !domain_within(slot.chart, lower, upper) {
            return Err(refused(format!(
                "a {} factor's support is ({lower}, {upper}); the values `{id}` can take on its \
                 fit chart ({:?}) are not within it",
                family.name(),
                slot.chart
            )));
        }
        if support.is_some() {
            return Err(refused(format!(
                "a {} factor already lies within `{id}`'s domain; it is not truncated",
                family.name()
            )));
        }
        return Ok((
            variable,
            ScalarDensity {
                kind,
                log_truncation: 0.0,
                truncation: None,
            },
        ));
    }
    // The values the fit chart can reach: a residual declared `nonnegative` is log-charted, so
    // its value is never 0.
    let (lower, upper) = domain_bounds(slot.chart);
    match (lower.is_some() || upper.is_some(), support) {
        (false, None) => Ok((
            variable,
            ScalarDensity {
                kind,
                log_truncation: 0.0,
                truncation: None,
            },
        )),
        (false, Some(_)) => Err(refused(format!(
            "`{id}`'s domain is the real line: there is nothing to truncate to"
        ))),
        (true, None) => Err(refused(format!(
            "`{id}`'s domain {:?} is not the real line: a natural-measure {} factor on it must \
             declare `support: truncate_to_parameter_domain`",
            slot.chart,
            family.name()
        ))),
        (true, Some(PriorSupport::TruncateToParameterDomain)) => Ok((
            variable,
            ScalarDensity {
                kind,
                log_truncation: kind.log_truncation(lower, upper)?,
                truncation: Some((lower, upper)),
            },
        )),
    }
}

/// One random-effect level: its block, every effect id, its free indices, its free units (as
/// positions among the free indices) and its chart's coordinate entries over the free indices.
type Level = (
    BlockKey,
    Vec<String>,
    Vec<usize>,
    Vec<Vec<usize>>,
    Vec<(usize, usize)>,
);

/// The level, plan order and chart addresses of a covariance unit's effects.
struct Unit {
    level: BlockKey,
    /// Positions among the level's free effects, ascending.
    positions: Vec<usize>,
    /// The unit's effects in the plan's order, as indices into the declared `effects`.
    declared_order: Vec<usize>,
    addresses: Vec<PriorAddress>,
    labels: Vec<String>,
    /// The cells the request holds inside the unit, in the unit's own indices (issue #325).
    held: Vec<mantra_manifolds::HeldCell>,
}

fn covariance_unit(
    plan: &ExecutableModelPlan,
    effects: &[String],
    block: Option<&str>,
) -> Result<Unit> {
    let mut seen = std::collections::BTreeSet::new();
    for effect in effects {
        if !seen.insert(effect) {
            return Err(refused(format!("effect `{effect}` is listed twice")));
        }
    }
    let ids = |list: &[SemanticId]| -> Vec<String> { list.iter().map(|id| id.0.clone()).collect() };
    // (block key, every effect id of the level, its free indices, its free units, its
    // coordinate entries over the free indices).
    let mut levels: Vec<Level> = Vec::new();
    {
        let free = plan.omega_free_indices();
        let units = plan
            .free_omega_structure()
            .unwrap_or_else(|| vec![(0..free.len()).collect()]);
        levels.push((
            BlockKey::Omega,
            ids(&plan.eta_ids),
            free,
            units,
            plan.omega_free_coordinate_entries(),
        ));
    }
    if let Some(occasion) = &plan.occasion_block {
        let free = plan.pi_free_indices();
        let n = free.len();
        levels.push((
            BlockKey::Pi,
            ids(&occasion.kappa_ids),
            free,
            vec![(0..n).collect()],
            plan.pi_free_coordinate_entries(),
        ));
    }
    if let Some(period) = &plan.period_block {
        let free = plan.rho_free_indices();
        let n = free.len();
        levels.push((
            BlockKey::Rho,
            ids(&period.kappa_ids),
            free,
            vec![(0..n).collect()],
            plan.rho_free_coordinate_entries(),
        ));
    }
    for (tier, group) in plan.group_chain.iter().enumerate() {
        // The tier's free sub-block (issue #325): a held group is no part of a unit, a held cell no
        // coordinate.
        let free = plan.group_free_indices(tier);
        let n = free.len();
        levels.push((
            BlockKey::GroupSigma(tier),
            ids(&group.group_effect_ids),
            free,
            vec![(0..n).collect()],
            plan.group_free_coordinate_entries(tier),
        ));
    }
    let first = effects.first().expect("validated non-empty");
    let Some((key, all, free, units, entries)) =
        levels.iter().find(|(_, all, _, _, _)| all.contains(first))
    else {
        return Err(refused(format!(
            "`{first}` is not a random effect of the compiled model"
        )));
    };
    if let Some(block) = block {
        let found = plan.model.random_effects.iter().find(|b| b.id.0 == block);
        match found {
            None => {
                return Err(refused(format!(
                    "`{block}` is not a random-effect block of the model"
                )))
            }
            Some(b) => {
                if let Some(effect) = effects
                    .iter()
                    .find(|effect| !b.effects.iter().any(|id| id.0 == **effect))
                {
                    return Err(refused(format!(
                        "effect `{effect}` is not in block `{block}`"
                    )));
                }
            }
        }
    }
    let mut positions = Vec::with_capacity(effects.len());
    for effect in effects {
        let Some(index) = all.iter().position(|id| id == effect) else {
            return Err(refused(format!(
                "effects `{first}` and `{effect}` are not effects of one level ({}); an \
                 inverse-Wishart covers one covariance unit",
                key.label()
            )));
        };
        let Some(position) = free.iter().position(|&i| i == index) else {
            return Err(refused(format!(
                "effect `{effect}` has no covariance coordinate of its own: it is held, or a \
                 `same` replica whose source's prior is counted once"
            )));
        };
        positions.push(position);
    }
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    let Some(unit) = units.iter().find(|unit| {
        let mut members = (*unit).clone();
        members.sort_unstable();
        members == sorted
    }) else {
        return Err(refused(format!(
            "effects {effects:?} are not one covariance unit of {}: an inverse-Wishart covers \
             exactly the free effects of a block or one group of its block-diagonal structure, \
             because the inverse-Wishart on a sub-block of a dense unit is a different prior from \
             the sub-block of the unit's (its marginal has df - (q - p) degrees of freedom)",
            key.label()
        )));
    };
    let _ = unit;
    // Plan order of the unit: ascending free positions; the declared index of each.
    let declared_order: Vec<usize> = sorted
        .iter()
        .map(|position| {
            positions
                .iter()
                .position(|p| p == position)
                .expect("present")
        })
        .collect();
    // Coordinates: the block's entries (a, b) with both in the unit, row-major, which is
    // `lower_entries` over the unit's own order.
    let mut addresses = Vec::new();
    let mut labels = Vec::new();
    let mut held = Vec::new();
    let held_cells = match key {
        BlockKey::Omega => plan.free_omega_held_cells(),
        BlockKey::Pi => plan.free_pi_held_cells(),
        BlockKey::Rho => plan.free_rho_held_cells(),
        BlockKey::GroupSigma(tier) => plan.free_group_held_cells(*tier),
        _ => Vec::new(),
    };
    for (i, j) in lower_entries(sorted.len()) {
        let (a, b) = (sorted[i], sorted[j]);
        let Some(offset) = entries.iter().position(|&entry| entry == (a, b)) else {
            // A held cell is no coordinate: the unit's factor solves it, and the density reads the
            // slice through the chart's free coordinates (issue #325).
            if let Some(cell) = held_cells
                .iter()
                .find(|cell| (cell.i, cell.j) == (a.max(b), a.min(b)))
            {
                held.push(if cell.correlation {
                    mantra_manifolds::HeldCell::correlation(i, j, cell.value)
                } else {
                    mantra_manifolds::HeldCell::covariance(i, j, cell.value)
                });
                continue;
            }
            return Err(refused(format!(
                "the {} chart has no coordinate for entry ({a}, {b})",
                key.label()
            )));
        };
        addresses.push(PriorAddress {
            block: *key,
            offset,
        });
        let (ea, eb) = (&effects[declared_order[i]], &effects[declared_order[j]]);
        labels.push(if i == j {
            format!("log_cholesky_diagonal[{ea}]")
        } else {
            format!("cholesky[{ea},{eb}]")
        });
    }
    Ok(Unit {
        level: *key,
        positions: sorted.clone(),
        declared_order,
        addresses,
        labels,
        held,
    })
}

impl ResolvedPopulationPrior {
    /// Whether proper inverse-Wishart factors cover every one of Omega's `dimension` chart
    /// coordinates: then the posterior over Omega is proper whatever the subject count.
    pub(crate) fn covers_omega_properly(&self, dimension: usize) -> bool {
        let covered: usize = self
            .factors
            .iter()
            .map(|factor| match factor {
                ResolvedFactor::InverseWishart {
                    level: BlockKey::Omega,
                    addresses,
                    ..
                } => addresses.len(),
                _ => 0,
            })
            .sum();
        dimension > 0 && covered == dimension
    }

    /// Resolves `document` against `plan`: every id, domain, chart and covariance unit checked,
    /// and no coordinate covered twice.
    pub(crate) fn resolve(
        document: &PopulationPriorDocument,
        plan: &ExecutableModelPlan,
    ) -> Result<Self> {
        document.validate()?;
        if plan.chart_scale.is_some() {
            return Err(refused(
                "this plan carries a research chart scale (issue #146), whose derivatives are not \
                 in the fit chart's own coordinates; a population prior is not bound to it"
                    .into(),
            ));
        }
        let mut factors = Vec::new();
        let mut labels = Vec::new();
        let mut coordinate_labels = Vec::new();
        let mut covered: BTreeMap<PriorAddress, usize> = BTreeMap::new();
        let mut improper = false;
        for (index, factor) in document.factors.iter().enumerate() {
            let (resolved, label, coordinates) =
                Self::resolve_factor(plan, factor).map_err(|error| match error {
                    MantraError::Validation(message) => MantraError::Validation(format!(
                        "{message} (factor {index}, {} over {:?})",
                        factor.kind_label(),
                        factor.targets()
                    )),
                    other => other,
                })?;
            for address in resolved.addresses() {
                if let Some(other) = covered.insert(address, index) {
                    return Err(refused(format!(
                        "factors {other} and {index} both cover the {} coordinate {}: one \
                         coordinate, at most one factor (a scalar and a block, or two \
                         overlapping blocks, are refused rather than multiplied)",
                        address.block.label(),
                        address.offset
                    )));
                }
            }
            improper |= match &resolved {
                ResolvedFactor::Flat { .. } => true,
                ResolvedFactor::NetworkRoughness { roughness, .. } => roughness.weight_sd.is_none(),
                _ => false,
            };
            factors.push(resolved);
            labels.push(label);
            coordinate_labels.push(coordinates);
        }
        Ok(Self {
            digest: document.digest()?,
            document: document.clone(),
            factors,
            labels,
            coordinate_labels,
            improper,
        })
    }

    fn resolve_factor(
        plan: &ExecutableModelPlan,
        factor: &PopulationPriorFactor,
    ) -> Result<(ResolvedFactor, String, Vec<String>)> {
        match factor {
            PopulationPriorFactor::Scalar {
                parameter,
                measure,
                chart,
                family,
                support,
            } => {
                let slot = parameter_slot(plan, parameter)?;
                if let Some(chart) = chart {
                    check_chart(&slot, chart, parameter)?;
                }
                let (variable, density) =
                    scalar_density(&slot, parameter, *measure, family, *support)?;
                Ok((
                    ResolvedFactor::Scalar {
                        address: slot.address,
                        variable,
                        density,
                    },
                    format!("{}({parameter}, {})", family.name(), measure.label()),
                    vec![slot.label],
                ))
            }
            PopulationPriorFactor::MultivariateNormal {
                parameters,
                measure,
                charts,
                mean,
                covariance,
                precision,
                precision_multiplier,
                support,
            } => {
                let mut seen = std::collections::BTreeSet::new();
                let mut slots = Vec::new();
                for (k, parameter) in parameters.iter().enumerate() {
                    if !seen.insert(parameter) {
                        return Err(refused(format!("`{parameter}` is listed twice")));
                    }
                    let slot = parameter_slot(plan, parameter)?;
                    if let Some(charts) = charts {
                        check_chart(&slot, &charts[k], parameter)?;
                    }
                    slots.push(slot);
                }
                let k = parameters.len();
                let w = precision_multiplier.unwrap_or(1.0);
                // The precision and ln|C| from whichever matrix was declared.
                let (mut q_matrix, ln_det_covariance) = match (covariance, precision) {
                    (Some(c), None) => {
                        let lower = mantra_model::cholesky(c)?;
                        let inverse = super::linear::inverse_from_lower(&lower);
                        let ln_det: f64 = (0..k).map(|i| 2.0 * math::ln(lower[i][i])).sum();
                        (inverse, ln_det)
                    }
                    (None, Some(p)) => {
                        let lower = mantra_model::cholesky(p)?;
                        let ln_det: f64 = (0..k).map(|i| 2.0 * math::ln(lower[i][i])).sum();
                        (p.clone(), -ln_det)
                    }
                    _ => unreachable!("validated"),
                };
                for row in &mut q_matrix {
                    for value in row.iter_mut() {
                        *value *= w;
                    }
                }
                let ln_det_effective = ln_det_covariance - k as f64 * math::ln(w);
                let mut log_normalizer =
                    0.5 * (k as f64 * 1.837_877_066_409_345_5 + ln_det_effective);
                let mut normalized = true;
                let variables: Vec<PriorVariable> =
                    match measure {
                        PriorMeasure::Chart => vec![PriorVariable::Chart; k],
                        PriorMeasure::Natural => {
                            let bounded: Vec<bool> = slots
                                .iter()
                                .map(|slot| {
                                    let (lower, upper) = domain_bounds(slot.chart);
                                    lower.is_some() || upper.is_some()
                                })
                                .collect();
                            let any_bounded = bounded.iter().any(|b| *b);
                            match (any_bounded, support) {
                                (false, Some(_)) => return Err(refused(
                                    "every parameter's domain is the real line: there is nothing \
                                     to truncate to"
                                        .into(),
                                )),
                                (true, None) => return Err(refused(
                                    "a parameter's domain is not the real line: a natural-measure \
                                     block on it must declare `support: \
                                     truncate_to_parameter_domain`"
                                        .into(),
                                )),
                                (true, Some(PriorSupport::TruncateToParameterDomain)) => {
                                    if k == 1 {
                                        let sd = (1.0 / q_matrix[0][0]).sqrt();
                                        let (lower, upper) = domain_bounds(slots[0].chart);
                                        log_normalizer += ScalarKind::Normal { mean: mean[0], sd }
                                            .log_truncation(lower, upper)?;
                                    } else {
                                        normalized = false;
                                    }
                                }
                                (false, None) => {}
                            }
                            slots
                                .iter()
                                .map(|slot| PriorVariable::Natural { chart: slot.chart })
                                .collect()
                        }
                    };
                Ok((
                    ResolvedFactor::Gaussian {
                        addresses: slots.iter().map(|slot| slot.address).collect(),
                        variables,
                        mean: mean.clone(),
                        precision: q_matrix,
                        log_normalizer,
                        normalized,
                    },
                    format!(
                        "multivariate_normal({}, {})",
                        parameters.join(", "),
                        measure.label()
                    ),
                    slots.into_iter().map(|slot| slot.label).collect(),
                ))
            }
            PopulationPriorFactor::InverseWishart {
                block,
                effects,
                input,
            } => {
                let unit = covariance_unit(plan, effects, block.as_deref())?;
                let declared = input.scale();
                let scale: Vec<Vec<f64>> = unit
                    .declared_order
                    .iter()
                    .map(|&i| {
                        unit.declared_order
                            .iter()
                            .map(|&j| declared[i][j])
                            .collect()
                    })
                    .collect();
                let density =
                    InverseWishartDensity::new(input.df(), scale)?.with_held_cells(unit.held);
                Ok((
                    ResolvedFactor::InverseWishart {
                        addresses: unit.addresses,
                        level: unit.level,
                        positions: unit.positions,
                        effects: unit
                            .declared_order
                            .iter()
                            .map(|&i| effects[i].clone())
                            .collect(),
                        density,
                    },
                    format!(
                        "inverse_wishart({}; {}, df {})",
                        effects.join(", "),
                        match input {
                            InverseWishartInput::Nwpri { .. } => "nwpri",
                            InverseWishartInput::Mode { .. } => "mode",
                        },
                        input.df()
                    ),
                    unit.labels,
                ))
            }
            PopulationPriorFactor::Flat {
                parameters,
                effects,
                measure,
            } => {
                let (addresses, coordinates, target) = if effects.is_empty() {
                    let mut addresses = Vec::new();
                    let mut coordinates = Vec::new();
                    let mut charts = Vec::new();
                    for parameter in parameters {
                        let slot = parameter_slot(plan, parameter)?;
                        addresses.push(slot.address);
                        coordinates.push(slot.label);
                        charts.push(slot.chart);
                    }
                    (addresses, coordinates, FlatTarget::Parameters(charts))
                } else {
                    let unit = covariance_unit(plan, effects, None)?;
                    let target = FlatTarget::Unit {
                        q: unit.positions.len(),
                        held: unit.held.len(),
                    };
                    (unit.addresses, unit.labels, target)
                };
                Ok((
                    ResolvedFactor::Flat {
                        addresses,
                        measure: *measure,
                        target,
                    },
                    format!(
                        "flat({}, {})",
                        parameters
                            .iter()
                            .chain(effects)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", "),
                        measure.label()
                    ),
                    coordinates,
                ))
            }
            PopulationPriorFactor::NetworkRoughness {
                network,
                output,
                lines,
                tau,
                weight_sd,
            } => network_roughness(plan, network, output, lines, *tau, *weight_sd),
            PopulationPriorFactor::RegularizedHorseshoe {
                groups,
                units,
                global,
                local,
                slab,
            } => shrinkage(
                plan,
                groups,
                units,
                super::shrinkage::ShrinkageFamily::RegularizedHorseshoe {
                    global: *global,
                    local: *local,
                    slab: *slab,
                },
            ),
            PopulationPriorFactor::BayesianGroupLasso {
                groups,
                units,
                rate,
            } => shrinkage(
                plan,
                groups,
                units,
                super::shrinkage::ShrinkageFamily::BayesianGroupLasso { rate: *rate },
            ),
        }
    }

    /// Every factor's sampled hyperparameters' labels, in document order: the auxiliary block a
    /// posterior sampler carries (issue #379). Empty for a prior of closed-form factors.
    pub(crate) fn auxiliary_labels(&self) -> Vec<String> {
        self.factors
            .iter()
            .flat_map(|factor| factor.auxiliary_labels().iter().cloned())
            .collect()
    }
}

/// A shrinkage factor against `plan`: every coefficient a free real-domain fixed effect, whose
/// chart coordinate is its value.
fn shrinkage(
    plan: &ExecutableModelPlan,
    groups: &[super::shrinkage::CoefficientGroup],
    units: &BTreeMap<String, f64>,
    family: super::shrinkage::ShrinkageFamily,
) -> Result<(ResolvedFactor, String, Vec<String>)> {
    let mut addresses = Vec::new();
    let mut labels = Vec::new();
    let mut group_of = Vec::new();
    let mut coefficient_units = Vec::new();
    for (g, group) in groups.iter().enumerate() {
        for parameter in &group.parameters {
            let slot = parameter_slot(plan, parameter)?;
            if slot.address.block != BlockKey::Fixed || slot.chart != ParameterDomain::Real {
                return Err(refused(format!(
                    "`{parameter}` is not a real-domain fixed effect: a {} is a prior on \
                     regression coefficients, whose chart coordinate is their value",
                    family.name()
                )));
            }
            addresses.push(slot.address);
            labels.push(slot.label);
            group_of.push(g);
            coefficient_units.push(units.get(parameter).copied().unwrap_or(1.0));
        }
    }
    let weights = match family {
        super::shrinkage::ShrinkageFamily::RegularizedHorseshoe { .. } => None,
        super::shrinkage::ShrinkageFamily::BayesianGroupLasso { .. } => Some(
            groups
                .iter()
                .map(|group| {
                    group
                        .weight
                        .unwrap_or((group.parameters.len() as f64).sqrt())
                })
                .collect(),
        ),
    };
    let prior =
        super::shrinkage::ShrinkagePrior::new(family, group_of, coefficient_units, weights)?;
    let ids: Vec<String> = groups.iter().map(|group| group.id.clone()).collect();
    let auxiliary_labels = prior.auxiliary_labels(&ids);
    Ok((
        ResolvedFactor::Shrinkage {
            addresses,
            prior: Box::new(prior),
            auxiliary_labels,
        },
        format!("{}({})", family.name(), ids.join(", ")),
        labels,
    ))
}

/// A roughness factor against `plan`: the network, output and inputs named, every slot read from
/// a free coordinate, a held weight's value or a constant, and each line's Simpson nodes in the
/// network's own input coordinates.
fn network_roughness(
    plan: &ExecutableModelPlan,
    network: &str,
    output: &str,
    lines: &[super::document::RoughnessLine],
    tau: f64,
    weight_sd: Option<f64>,
) -> Result<(ResolvedFactor, String, Vec<String>)> {
    use super::roughness::{simpson, ResolvedRoughness, RoughnessNode, SlotSource};
    use mantra_model::networks::WeightSlot;
    let declaration = plan
        .model
        .networks
        .iter()
        .find(|declared| declared.id.0 == network)
        .ok_or_else(|| refused(format!("the model declares no network `{network}`")))?;
    let output_index = declaration
        .outputs
        .iter()
        .position(|declared| declared.id.0 == output)
        .ok_or_else(|| refused(format!("network `{network}` has no output `{output}`")))?;
    if declaration.parameters().is_empty() {
        return Err(refused(format!(
            "every slot of network `{network}` is a constant: a roughness factor has no weight \
             to act on"
        )));
    }
    let input_index = |name: &str| {
        declaration
            .inputs
            .iter()
            .position(|input| input.id.0 == name)
            .ok_or_else(|| refused(format!("network `{network}` has no input `{name}`")))
    };
    let mut addresses = Vec::new();
    let mut labels = Vec::new();
    let mut coordinate_of: BTreeMap<String, usize> = BTreeMap::new();
    let mut held = 0usize;
    let mut held_value: BTreeMap<String, f64> = BTreeMap::new();
    for id in declaration.parameters() {
        if plan.held_fixed_parameter_ids.contains(&id) {
            let value = plan
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == id)
                .map(|parameter| parameter.value)
                .expect("a held weight is a parameter");
            held_value.insert(id.0.clone(), value);
            held += 1;
            continue;
        }
        let slot = parameter_slot(plan, &id.0)?;
        if slot.chart != ParameterDomain::Real {
            return Err(refused(format!(
                "weight `{}` is not on the identity chart of the real line",
                id.0
            )));
        }
        coordinate_of.insert(id.0.clone(), addresses.len());
        addresses.push(slot.address);
        labels.push(slot.label);
    }
    let slots: Vec<SlotSource> = declaration
        .layers
        .iter()
        .flat_map(|layer| layer.weights.iter().chain(&layer.bias))
        .map(|slot| match slot {
            WeightSlot::Constant(value) => SlotSource::Value(*value),
            WeightSlot::Parameter(id) => match coordinate_of.get(&id.0) {
                Some(&index) => SlotSource::Coordinate(index),
                None => SlotSource::Value(held_value[&id.0]),
            },
        })
        .collect();
    let mut nodes = Vec::new();
    for line in lines {
        let along = input_index(&line.input)?;
        let mut base = vec![0.0; declaration.inputs.len()];
        for (name, value) in &line.at {
            let index = input_index(name)?;
            let input = &declaration.inputs[index];
            base[index] = (value - input.center) / input.scale;
        }
        let input = &declaration.inputs[along];
        let (a, b) = (
            (line.from - input.center) / input.scale,
            (line.to - input.center) / input.scale,
        );
        // A negative input scale reverses the interval in `u`; the integral is over its length.
        let (a, b) = (a.min(b), a.max(b));
        for (u, weight) in simpson(a, b, line.points) {
            let mut coordinates = base.clone();
            coordinates[along] = u;
            nodes.push(RoughnessNode {
                coordinates,
                along,
                weight,
            });
        }
    }
    Ok((
        ResolvedFactor::NetworkRoughness {
            addresses,
            roughness: Box::new(ResolvedRoughness {
                network: declaration.clone(),
                output: output_index,
                slots,
                nodes,
                lines: lines.len(),
                held,
                tau,
                weight_sd,
            }),
        },
        format!(
            "network_roughness({network}.{output}, tau {tau}{})",
            weight_sd
                .map(|sd| format!(", weight_sd {sd}"))
                .unwrap_or_default()
        ),
        labels,
    ))
}
