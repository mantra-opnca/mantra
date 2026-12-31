//! The natural-scale spread each random effect gives the individual parameters that read it (issue
//! #508). Which parameter an effect acts on is read from the model's declarations and expressions;
//! an effect's id is provenance and nothing is inferred from its spelling.
//!
//! One row per individual parameter whose own expression reads the effect, by the first of:
//!
//! 1. a `bounded_variability` declaration (issue #109): the declared population parameter's law on
//!    its declared chart;
//! 2. a proof that the expression is a population parameter with the effect added on its chart, and
//!    otherwise covariate terms or other effects ([`spread_population`]): that parameter's law, the
//!    covariate terms at zero;
//! 3. the expression itself, where it reads no data: the individual parameter's own law, by
//!    quadrature over its value.
//!
//! Every other effect is held at zero. Where none applies the effect and its standard deviation are
//! reported with the reason, and no value is made up.

use std::collections::{BTreeMap, BTreeSet};

use mantra_model::mu_reference::spread_population;
use mantra_model::{
    expression_leaf_ids, DualNumber, ExecutableModelPlan, Expression, ForwardValue,
    IndividualParameter,
};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::variability::{
    compute_parameter_variability, percent_of, GaussHermiteRule, ParameterVariabilityDiagnostic,
    VariabilityBasis, VariabilityProvenance,
};

/// The nodes of the one-dimensional rule every row is integrated by.
const NODES: usize = 32;

/// An effect whose spread on a parameter's natural scale is not reported, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnavailableParameterVariability {
    pub eta_id: String,
    /// The effect's own standard deviation, which holds whatever it acts on.
    pub omega: f64,
    /// The individual parameter that reads the effect, where one does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub individual_parameter: Option<String>,
    pub reason: String,
}

/// What each subject-level effect does to the parameters that read it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParameterVariabilities {
    pub reported: Vec<ParameterVariabilityDiagnostic>,
    pub unavailable: Vec<UnavailableParameterVariability>,
}

/// The variability of every individual parameter each subject-level effect of `plan` reaches, in the
/// order of the effects and then of the model's individual parameters.
pub fn extract_parameter_variabilities(plan: &ExecutableModelPlan) -> ParameterVariabilities {
    let mut out = ParameterVariabilities::default();
    for (index, effect) in plan.eta_ids.iter().enumerate() {
        let omega = plan.omega[index][index].sqrt();
        let mut read = false;
        for parameter in &plan.model.individual_parameters {
            let declared = plan
                .model
                .bounded_variability
                .iter()
                .any(|d| d.parameter == parameter.id && d.effects.contains(effect));
            let written = expression_leaf_ids(&parameter.expression, "random_effect");
            if !declared && !written.contains(effect) {
                continue;
            }
            read = true;
            match one(plan, parameter, declared, index, omega) {
                Ok(row) => out.reported.push(row),
                Err(error) => out.unavailable.push(UnavailableParameterVariability {
                    eta_id: effect.0.clone(),
                    omega,
                    individual_parameter: Some(parameter.id.0.clone()),
                    reason: error.to_string(),
                }),
            }
        }
        if !read {
            out.unavailable.push(UnavailableParameterVariability {
                eta_id: effect.0.clone(),
                omega,
                individual_parameter: None,
                reason: "no individual parameter's own expression reads the effect".into(),
            });
        }
    }
    out
}

fn one(
    plan: &ExecutableModelPlan,
    parameter: &IndividualParameter,
    declared: bool,
    index: usize,
    omega: f64,
) -> Result<ParameterVariabilityDiagnostic> {
    let effect = &plan.eta_ids[index];
    let on_chart = if declared {
        // The declaration's own form: the parameter's expression is the bare population leaf.
        match &parameter.expression {
            Expression::Fixed { id } => Some((id.clone(), VariabilityBasis::DeclaredChart)),
            _ => None,
        }
    } else {
        spread_population(&plan.model, &parameter.expression, effect)
            .map(|id| (id, VariabilityBasis::PopulationParameterChart))
    };
    let Some((population, basis)) = on_chart else {
        return by_expression(plan, parameter, index, omega);
    };
    let population = plan
        .model
        .parameters
        .iter()
        .find(|p| p.id == population)
        .ok_or_else(|| {
            MantraError::Validation(format!("parameter {} is not declared", population.0))
        })?;
    let values: BTreeMap<SemanticId, f64> = plan
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    let transform = plan
        .model
        .random_effect_transforms
        .iter()
        .find(|t| t.effect == *effect)
        .map(|t| (&t.transform, &values));
    let mut row = compute_parameter_variability(
        &population.id.0,
        &effect.0,
        &population.domain,
        population.value,
        omega,
        NODES,
        transform,
    )?;
    row.individual_parameter = Some(parameter.id.0.clone());
    row.basis = Some(basis);
    Ok(row)
}

/// What `expression`, or an individual parameter it reads, reads that no summary over one effect
/// can hold.
fn reads_beyond_parameters(
    plan: &ExecutableModelPlan,
    expression: &Expression,
    seen: &mut BTreeSet<SemanticId>,
) -> Option<String> {
    for (op, what) in [
        ("covariate", "the covariate"),
        ("categorical_covariate_equals", "the covariate"),
        ("has_covariate_occurred", "the marker series"),
        ("state", "the state"),
        ("mixture_class_equals", "the class of the mixture"),
    ] {
        if let Some(id) = expression_leaf_ids(expression, op).into_iter().next() {
            return Some(format!("{what} {}", id.0));
        }
    }
    for id in expression_leaf_ids(expression, "individual") {
        if !seen.insert(id.clone()) {
            continue;
        }
        let inner = plan
            .model
            .individual_parameters
            .iter()
            .find(|p| p.id == id)
            .and_then(|p| reads_beyond_parameters(plan, &p.expression, seen));
        if inner.is_some() {
            return inner;
        }
    }
    None
}

/// The law of the individual parameter's own expression over the effect alone.
fn by_expression(
    plan: &ExecutableModelPlan,
    parameter: &IndividualParameter,
    index: usize,
    omega: f64,
) -> Result<ParameterVariabilityDiagnostic> {
    if let Some(what) = reads_beyond_parameters(plan, &parameter.expression, &mut BTreeSet::new()) {
        return Err(MantraError::Validation(format!(
            "{} is not a population parameter with the effect added on its chart, and it reads \
             {what}, so it has no one law over the effect",
            parameter.id.0
        )));
    }
    // The effect is the one differentiated coordinate, and every other effect is zero.
    let kappa = plan
        .occasion_block
        .as_ref()
        .map(|b| vec![0.0; b.kappa_ids.len()]);
    let period = plan
        .period_block
        .as_ref()
        .map(|b| vec![0.0; b.kappa_ids.len()]);
    let group = vec![
        0.0;
        plan.group_chain
            .iter()
            .map(|tier| tier.group_effect_ids.len())
            .sum()
    ];
    let (fixed, random) = plan.seed_value(
        &vec![0.0; plan.eta_ids.len()],
        kappa.as_deref(),
        period.as_deref(),
        Some(&group),
        &[],
    );
    let lifted = |values: BTreeMap<SemanticId, ForwardValue>| -> BTreeMap<_, _> {
        values
            .into_iter()
            .map(|(id, v)| (id, ForwardValue::constant(v.value, 1)))
            .collect()
    };
    let (fixed, mut random) = (lifted(fixed), lifted(random));
    let mut at = |eta: f64| -> Result<ForwardValue> {
        random.insert(
            plan.eta_ids[index].clone(),
            ForwardValue {
                value: eta,
                derivatives: vec![1.0],
            },
        );
        let value =
            plan.evaluate_individual_with_state(&parameter.id, &fixed, &random, &BTreeMap::new())?;
        if !value.value.is_finite() {
            return Err(MantraError::Validation(format!(
                "{} is not finite at an effect of {eta}",
                parameter.id.0
            )));
        }
        Ok(value)
    };
    let typical = at(0.0)?;
    let rule = GaussHermiteRule::new(NODES);
    let (mut shift, mut square) = (0.0, 0.0);
    for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
        // About the typical value, so a small spread keeps its digits.
        let moved = at(omega * node)?.value - typical.value;
        shift += weight * moved;
        square += weight * moved * moved;
    }
    let variance = (square - shift * shift).max(0.0);
    let mean = typical.value + shift;
    let sd = variance.sqrt();
    let slope = typical.derivatives.first().copied().unwrap_or(0.0);
    Ok(ParameterVariabilityDiagnostic {
        parameter_id: parameter.id.0.clone(),
        eta_id: plan.eta_ids[index].0.clone(),
        individual_parameter: Some(parameter.id.0.clone()),
        basis: Some(VariabilityBasis::IndividualParameterExpression),
        domain: None,
        typical_value: typical.value,
        omega,
        intrinsic_riemannian_dispersion: omega,
        conventional_integration_cv_percent: percent_of(sd, mean),
        conventional_delta_cv_percent: percent_of(slope.abs() * omega, typical.value),
        natural_mean: mean,
        natural_variance: variance,
        natural_standard_deviation: sd,
        provenance: VariabilityProvenance::by_quadrature(
            "the individual parameter's own expression",
            rule.nodes.len(),
        ),
    })
}
