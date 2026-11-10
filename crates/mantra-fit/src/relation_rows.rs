//! The reported rows of a parameter relation's dependents (issue #98).
//!
//! A dependent is no coordinate, but it is a reported parameter: its natural value is what its
//! relation gives, and its row of the coordinate-to-natural Jacobian is the chain rule through the
//! relation, `dB/dc = (dB/dA) dA/dc + (dB/dx) dx/dc`, evaluated with the relation's exact partials
//! in relation order, so a dependent of a dependent chains through both. The delta-method variance
//! a report gives it then follows from the same covariance every coordinate's does.

use std::collections::BTreeMap;

use mantra_model::parameter_relations::RelationTarget;
use mantra_model::{ExecutableModelPlan, ParameterDomain};
use mantra_types::SemanticId;

use crate::geometric_uncertainty::ParameterDerivation;

/// The value and Jacobian row of every theta relation's dependent, given `rows`, the Jacobian
/// rows (over the report's coordinates) of the structural parameters that are not dependents.
/// Each dependent's row is added to `rows` as it is computed, in relation order.
pub(crate) fn fill_dependent_rows(
    plan: &ExecutableModelPlan,
    rows: &mut BTreeMap<SemanticId, Vec<f64>>,
    width: usize,
) {
    fill_dependent_rows_of(plan, RelationTarget::Structural, rows, width);
}

/// [`fill_dependent_rows`] for the relations of one target: the structural ones, or those between
/// residual parameters, whose rows are keyed by residual id.
pub(crate) fn fill_dependent_rows_of(
    plan: &ExecutableModelPlan,
    target: RelationTarget,
    rows: &mut BTreeMap<SemanticId, Vec<f64>>,
    width: usize,
) {
    let value = |id: &SemanticId| {
        plan.model
            .parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| p.value)
            .expect("resolved relation member")
    };
    for relation in plan
        .parameter_relations
        .iter()
        .filter(|relation| relation.target == target)
    {
        let x = relation.auxiliary.as_ref().map_or(0.0, &value);
        let auxiliary_row = relation
            .auxiliary
            .as_ref()
            .and_then(|id| rows.get(id).cloned())
            .unwrap_or_else(|| vec![0.0; width]);
        for (dependent, source) in &relation.pairs {
            let (d_source, d_auxiliary) = relation.map.partials(value(source), x);
            let source_row = rows
                .get(source)
                .cloned()
                .unwrap_or_else(|| vec![0.0; width]);
            let row = source_row
                .iter()
                .zip(&auxiliary_row)
                .map(|(s, a)| d_source * s + d_auxiliary * a)
                .collect();
            rows.insert(dependent.clone(), row);
        }
    }
}

/// How a report names a theta relation's dependent: a `same` dependent is tied to its source, any
/// other kind derived through its relation.
pub(crate) fn dependent_derivation(
    plan: &ExecutableModelPlan,
    id: &SemanticId,
) -> Option<ParameterDerivation> {
    let relation = plan.relation_of(id)?;
    let source = relation
        .pairs
        .iter()
        .find(|(dependent, _)| dependent == id)
        .map(|(_, source)| source.0.clone())
        .expect("the relation of a dependent pairs it");
    Some(match &relation.auxiliary {
        None => ParameterDerivation::TiedTo {
            source_parameter: source,
        },
        Some(auxiliary) => ParameterDerivation::Derived {
            relation: relation.id.0.clone(),
            relation_kind: relation.kind,
            source_parameter: source,
            auxiliary_parameter: auxiliary.0.clone(),
        },
    })
}

/// Every theta relation's dependent, in declaration order (a residual relation's is listed among
/// the residual parameters).
pub(crate) fn dependent_ids(plan: &ExecutableModelPlan) -> Vec<SemanticId> {
    plan.model
        .parameters
        .iter()
        .filter(|p| {
            plan.is_relation_dependent(&p.id) && !plan.is_residual_relation_dependent(&p.id)
        })
        .map(|p| p.id.clone())
        .collect()
}

/// The structural parameters a report lists before a relation's dependents (issue #325): every
/// declared one, a held one too (`fixed_parameter_ids` has none of those since #320), in
/// declaration order, a theta relation's dependent left for `append_dependents`.
pub(crate) fn natural_fixed_ids(plan: &ExecutableModelPlan) -> Vec<SemanticId> {
    plan.declared_fixed_parameter_ids()
        .into_iter()
        .filter(|id| !plan.is_relation_dependent(id))
        .collect()
}

/// Appends every theta relation's dependent to a report whose natural values and Jacobian are
/// laid over `natural_fixed_ids` (its `k`-th row the `k`-th of them; each one's row zero where it
/// is held and owns no coordinate): the dependents follow every coordinate's natural entry, so the
/// square block (and its determinant) is the coordinates' alone, and each dependent's row chains
/// through its relation.
pub(crate) fn append_dependents(
    plan: &ExecutableModelPlan,
    natural_values: &mut Vec<f64>,
    jacobian: &mut Vec<Vec<f64>>,
) {
    let dependents = dependent_ids(plan);
    if dependents.is_empty() {
        return;
    }
    let width = jacobian.first().map_or(0, Vec::len);
    let mut rows: BTreeMap<SemanticId, Vec<f64>> = natural_fixed_ids(plan)
        .iter()
        .enumerate()
        .map(|(k, id)| (id.clone(), jacobian[k].clone()))
        .collect();
    fill_dependent_rows(plan, &mut rows, width);
    for id in dependents {
        let value = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id == id)
            .map(|p| p.value)
            .expect("declared dependent");
        natural_values.push(value);
        jacobian.push(rows.remove(&id).expect("every dependent's row is filled"));
    }
}

/// The domain class of a structural parameter's natural entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FixedDomainKind {
    Real,
    Positive,
    Bounded,
    GreaterThan,
    LessThan,
    Nonnegative,
}

/// A structural parameter's descriptor fields by its domain: `(kind, chart, lower, upper,
/// percent RSE meaningful)`, as every report writes them.
pub(crate) fn fixed_domain_fields(
    domain: ParameterDomain,
) -> (FixedDomainKind, String, Option<f64>, Option<f64>, bool) {
    match domain {
        ParameterDomain::Real => (
            FixedDomainKind::Real,
            "identity_euclidean".into(),
            None,
            None,
            false,
        ),
        ParameterDomain::Positive => (
            FixedDomainKind::Positive,
            "log_positive".into(),
            Some(0.0),
            None,
            true,
        ),
        ParameterDomain::Bounded { lower, upper } => (
            FixedDomainKind::Bounded,
            "scaled_logit_bounded".into(),
            Some(lower),
            Some(upper),
            false,
        ),
        ParameterDomain::GreaterThan { lower } => (
            FixedDomainKind::GreaterThan,
            "shifted_log_greater_than".into(),
            Some(lower),
            None,
            false,
        ),
        ParameterDomain::LessThan { upper } => (
            FixedDomainKind::LessThan,
            "reflected_log_less_than".into(),
            None,
            Some(upper),
            false,
        ),
        ParameterDomain::Nonnegative => (
            FixedDomainKind::Nonnegative,
            "square_nonnegative".into(),
            Some(0.0),
            None,
            false,
        ),
    }
}

/// The descriptor fields of every dependent, in declaration order: `(id, kind, chart, lower,
/// upper, percent RSE meaningful, derivation)`.
pub(crate) type DependentFields = (
    SemanticId,
    FixedDomainKind,
    String,
    Option<f64>,
    Option<f64>,
    bool,
    ParameterDerivation,
);

pub(crate) fn dependent_descriptor_fields(plan: &ExecutableModelPlan) -> Vec<DependentFields> {
    dependent_ids(plan)
        .into_iter()
        .map(|id| {
            let domain = plan
                .model
                .parameters
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.domain)
                .expect("declared dependent");
            let (kind, chart, lower, upper, meaningful) = fixed_domain_fields(domain);
            let derivation = dependent_derivation(plan, &id).expect("a dependent has a relation");
            (id, kind, chart, lower, upper, meaningful, derivation)
        })
        .collect()
}

/// Where both effects `i` and `j` are dependents of one relation between effects (issue #98): that
/// relation, the variance multiplier `s` and `ds/dx` at the auxiliary's value. A dependent cell's
/// declared value is `s` times the latent one the plan holds.
pub(crate) fn effect_cell_relation(
    plan: &ExecutableModelPlan,
    i: usize,
    j: usize,
) -> Option<(
    &mantra_model::parameter_relations::CompiledParameterRelation,
    f64,
    f64,
)> {
    let (a, b) = (&plan.eta_ids[i], &plan.eta_ids[j]);
    let relation = plan.parameter_relations.iter().find(|relation| {
        matches!(relation.target, RelationTarget::Effects { .. })
            && relation.dependents().any(|d| d == a)
            && relation.dependents().any(|d| d == b)
    })?;
    let auxiliary = relation.auxiliary.as_ref()?;
    let x = plan
        .model
        .parameters
        .iter()
        .find(|p| p.id == *auxiliary)
        .map(|p| p.value)?;
    let (scale, derivative) = mantra_model::parameter_relations::effect_variance_scale(relation, x);
    Some((relation, scale, derivative))
}

/// The information a relation between effects' auxiliary (issue #98) is given on the fixed block of
/// an eta-zero expected information, added to its diagonal in place. The auxiliary scales a
/// covariance (`Omega_BB = s Omega_AA`) but sits among the fixed coordinates, and the eta-zero
/// linearization, which reads the mean, carries none on it. It takes the random-effect information
/// an Omega coordinate the expected information does not inform takes (issue #272): the dependent
/// effects' as if observed, `(N/2) tr((Omega_BB^-1 dOmega_BB)^2) = (N q_B / 2) (d log s / dc)^2`.
pub(crate) fn add_effect_scale_information(
    plan: &ExecutableModelPlan,
    subjects: usize,
    fixed_block: &mut [Vec<f64>],
) {
    for relation in plan
        .parameter_relations
        .iter()
        .filter(|relation| matches!(relation.target, RelationTarget::Effects { .. }))
    {
        let Some(auxiliary) = relation.auxiliary.as_ref() else {
            continue;
        };
        let Some(index) = plan
            .fixed_parameter_ids
            .iter()
            .position(|id| id == auxiliary)
        else {
            continue;
        };
        let Some(parameter) = plan.model.parameters.iter().find(|p| p.id == *auxiliary) else {
            continue;
        };
        let (scale, derivative) =
            mantra_model::parameter_relations::effect_variance_scale(relation, parameter.value);
        let chart = parameter.domain.coordinate_derivatives(parameter.value).0;
        let d_log_scale = derivative * chart / scale;
        let effects = relation.pairs.len() as f64;
        fixed_block[index][index] += 0.5 * subjects as f64 * effects * d_log_scale * d_log_scale;
    }
}
