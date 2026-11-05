//! The worlds a design criterion is evaluated in, and how their values combine (issue #49).
//!
//! A world is a parameter point: the local point itself, a declared scenario, a node of a
//! Gauss-Hermite rule on a declared prior, or a draw of a versioned weighted draw set. A Bayesian
//! criterion is the weighted mean of the base utility over the worlds, `E_pi[Phi]` (and, named and
//! only when requested, `Phi(E_pi[G])`); a robust criterion is the worst world's efficiency or the
//! mean of the worst `alpha` share. A world that cannot be evaluated makes the aggregate not
//! evaluable: it is never dropped, and the declared weights are never renormalized (they must sum
//! to one as declared).

use mantra_model::{ExecutableModelPlan, ModelPackage};
use mantra_types::{math, MantraError, Result};
use nalgebra::DMatrix;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::request::{
    BayesianFormulation, RobustRule, RobustSurrogate, UncertaintySpec, WorldScenario, WorldSource,
    DEFAULT_SURROGATE_TEMPERATURE,
};

/// One world.
#[derive(Debug, Clone)]
pub(crate) struct World {
    pub id: String,
    pub weight: f64,
    pub package: ModelPackage,
    pub plan: ExecutableModelPlan,
}

/// What a report says about one world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldDescription {
    pub id: String,
    pub weight: f64,
    /// The world's natural parameter values that differ from the local point's.
    pub parameters: std::collections::BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega: Option<Vec<Vec<f64>>>,
    pub model_hash: String,
}

pub(crate) fn apply_scenario(
    package: &ModelPackage,
    scenario: &WorldScenario,
) -> Result<ModelPackage> {
    let mut out = package.clone();
    for (id, value) in &scenario.parameters {
        let parameter = out
            .scientific_model
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == *id)
            .ok_or_else(|| {
                MantraError::Validation(format!("world {}: no parameter {id}", scenario.id))
            })?;
        if !value.is_finite() {
            return Err(MantraError::Validation(format!(
                "world {}: parameter {id} is {value}",
                scenario.id
            )));
        }
        parameter.value = *value;
    }
    // A world's values complete the package's parameter relations (issue #98) as a transfer's do:
    // an auxiliary it does not name is derived, a dependent it does not name is written.
    let supplied = scenario
        .parameters
        .keys()
        .map(|id| mantra_types::SemanticId(id.clone()))
        .collect();
    mantra_model::parameter_relations::complete_after_transfer(
        &mut out.scientific_model,
        &supplied,
    )
    .map_err(|error| MantraError::Validation(format!("world {}: {error}", scenario.id)))?;
    if let Some(omega) = &scenario.omega {
        // The blocks in declaration order own consecutive rows of the full matrix.
        let mut at = 0;
        let total: usize = out
            .scientific_model
            .random_effects
            .iter()
            .filter(|b| b.level.is_subject())
            .map(|b| b.effects.len())
            .sum();
        if omega.len() != total || omega.iter().any(|r| r.len() != total) {
            return Err(MantraError::Validation(format!(
                "world {}: omega must be {total} x {total} (the subject-level effects in declaration \
                 order)",
                scenario.id
            )));
        }
        let mut owner = vec![usize::MAX; total];
        for (index, block) in out
            .scientific_model
            .random_effects
            .iter_mut()
            .filter(|b| b.level.is_subject())
            .enumerate()
        {
            let n = block.effects.len();
            block.covariance = (0..n)
                .map(|i| (0..n).map(|j| omega[at + i][at + j]).collect())
                .collect();
            block.covariance_cholesky = None;
            for row in owner.iter_mut().skip(at).take(n) {
                *row = index;
            }
            at += n;
        }
        for i in 0..total {
            for j in 0..total {
                if owner[i] != owner[j] && omega[i][j] != 0.0 {
                    return Err(MantraError::Validation(format!(
                        "world {}: omega has a covariance between two declared blocks",
                        scenario.id
                    )));
                }
            }
        }
    }
    Ok(out)
}

/// Probabilists' Gauss-Hermite nodes and weights (Golub-Welsch), weights summing to one.
pub(crate) fn gauss_hermite(n: usize) -> (Vec<f64>, Vec<f64>) {
    let jacobi = DMatrix::from_fn(n, n, |i, j| {
        if i + 1 == j || j + 1 == i {
            (i.max(j) as f64).sqrt()
        } else {
            0.0
        }
    });
    let eigen = jacobi.symmetric_eigen();
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|i| (eigen.eigenvalues[i], eigen.eigenvectors[(0, i)].powi(2)))
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let total: f64 = pairs.iter().map(|p| p.1).sum();
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1 / total).collect(),
    )
}

fn scenarios_of(source: &WorldSource, package: &ModelPackage) -> Result<Vec<WorldScenario>> {
    match source {
        WorldSource::Scenarios { scenarios } => Ok(scenarios.clone()),
        WorldSource::DrawSet {
            draws,
            version,
            provenance,
        } => {
            if version.trim().is_empty() || provenance.trim().is_empty() {
                return Err(MantraError::Validation(
                    "a draw set needs its version and provenance".into(),
                ));
            }
            Ok(draws.clone())
        }
        WorldSource::Quadrature {
            coordinates,
            nodes_per_dimension,
        } => {
            if coordinates.is_empty() || *nodes_per_dimension == 0 {
                return Err(MantraError::Validation(
                    "a quadrature rule needs coordinates and at least one node".into(),
                ));
            }
            let (nodes, weights) = gauss_hermite(*nodes_per_dimension);
            let mut out = Vec::new();
            let count = nodes_per_dimension.pow(coordinates.len() as u32);
            for code in 0..count {
                let mut c = code;
                let mut weight = 1.0;
                let mut parameters = std::collections::BTreeMap::new();
                let mut id = Vec::new();
                for q in coordinates {
                    let k = c % nodes_per_dimension;
                    c /= nodes_per_dimension;
                    let parameter = package
                        .scientific_model
                        .parameters
                        .iter()
                        .find(|p| p.id.0 == q.parameter)
                        .ok_or_else(|| {
                            MantraError::Validation(format!(
                                "quadrature: no parameter {}",
                                q.parameter
                            ))
                        })?;
                    if !(q.sd.is_finite() && q.sd > 0.0) {
                        return Err(MantraError::Validation(format!(
                            "quadrature: {} needs a positive sd",
                            q.parameter
                        )));
                    }
                    let centre = parameter.domain.to_coordinate(parameter.value)?;
                    let value = parameter.domain.from_coordinate(centre + q.sd * nodes[k])?;
                    parameters.insert(q.parameter.clone(), value);
                    weight *= weights[k];
                    id.push(format!("{}{}", q.parameter, k + 1));
                }
                out.push(WorldScenario {
                    id: format!("gh:{}", id.join(",")),
                    weight,
                    parameters,
                    omega: None,
                });
            }
            Ok(out)
        }
    }
}

/// The worlds of `spec`, each with its compiled plan (`bind` binds the template's series-backed
/// covariates, as the local plan's are).
pub(crate) fn worlds(
    package: &ModelPackage,
    spec: &UncertaintySpec,
    bind: &dyn Fn(ExecutableModelPlan) -> Result<ExecutableModelPlan>,
) -> Result<Vec<World>> {
    let local = || -> Result<Vec<World>> {
        Ok(vec![World {
            id: "local".into(),
            weight: 1.0,
            package: package.clone(),
            plan: bind(package.compile()?)?,
        }])
    };
    let source = match spec {
        UncertaintySpec::Local => return local(),
        UncertaintySpec::Bayesian { worlds, .. } | UncertaintySpec::Robust { worlds, .. } => worlds,
    };
    let scenarios = scenarios_of(source, package)?;
    if scenarios.is_empty() {
        return Err(MantraError::Validation("the world set is empty".into()));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut out = Vec::with_capacity(scenarios.len());
    for scenario in &scenarios {
        if !ids.insert(scenario.id.clone()) {
            return Err(MantraError::Validation(format!(
                "world id {} is repeated",
                scenario.id
            )));
        }
        if !(scenario.weight.is_finite() && scenario.weight >= 0.0) {
            return Err(MantraError::Validation(format!(
                "world {} has weight {}",
                scenario.id, scenario.weight
            )));
        }
        let world_package = apply_scenario(package, scenario)?;
        out.push(World {
            id: scenario.id.clone(),
            weight: scenario.weight,
            plan: bind(world_package.compile()?)?,
            package: world_package,
        });
    }
    let total: f64 = out.iter().map(|w| w.weight).sum();
    if (total - 1.0).abs() > 1e-9 {
        return Err(MantraError::Validation(format!(
            "the worlds' weights sum to {total}, not one; declare normalized weights (they are never \
             renormalized)"
        )));
    }
    Ok(out)
}

pub(crate) fn describe(package: &ModelPackage, worlds: &[World]) -> Result<Vec<WorldDescription>> {
    let base: std::collections::BTreeMap<String, f64> = package
        .scientific_model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.value))
        .collect();
    worlds
        .iter()
        .map(|w| {
            let parameters = w
                .package
                .scientific_model
                .parameters
                .iter()
                .filter(|p| base.get(&p.id.0) != Some(&p.value))
                .map(|p| (p.id.0.clone(), p.value))
                .collect();
            let omega = (w.package.scientific_model.random_effects
                != package.scientific_model.random_effects)
                .then(|| w.plan.omega.clone());
            Ok(WorldDescription {
                id: w.id.clone(),
                weight: w.weight,
                parameters,
                omega,
                model_hash: w.package.semantic_hash()?,
            })
        })
        .collect()
}

/// How the worlds' values combine.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Rule {
    /// The local point (one world).
    Local,
    /// `sum_s w_s Phi_s`.
    Expected,
    /// `Phi(sum_s w_s G_s)`, evaluated on the averaged information.
    CriterionOfExpectedInformation,
    /// `min_s Eff_s`, searched through the soft minimum at `temperature`.
    Minimax { temperature: f64 },
    /// The weighted mean of the worst `alpha` share.
    Cvar { alpha: f64, temperature: f64 },
}

impl Rule {
    pub fn of(spec: &UncertaintySpec) -> Result<Self> {
        Ok(match spec {
            UncertaintySpec::Local => Self::Local,
            UncertaintySpec::Bayesian { formulation, .. } => match formulation {
                BayesianFormulation::ExpectedUtility => Self::Expected,
                BayesianFormulation::CriterionOfExpectedInformation => {
                    Self::CriterionOfExpectedInformation
                }
            },
            UncertaintySpec::Robust {
                rule, surrogate, ..
            } => {
                let temperature = |t: f64| -> Result<f64> {
                    if t.is_finite() && t > 0.0 {
                        Ok(t)
                    } else {
                        Err(MantraError::Validation(
                            "a surrogate's temperature must be positive".into(),
                        ))
                    }
                };
                match (rule, surrogate) {
                    (RobustRule::MinimaxEfficiency { .. }, None) => Self::Minimax {
                        temperature: DEFAULT_SURROGATE_TEMPERATURE,
                    },
                    (
                        RobustRule::MinimaxEfficiency { .. },
                        Some(RobustSurrogate::SoftMinimum { temperature: t }),
                    ) => Self::Minimax {
                        temperature: temperature(*t)?,
                    },
                    (RobustRule::Cvar { alpha }, surrogate) => {
                        if !(*alpha > 0.0 && *alpha <= 1.0) {
                            return Err(MantraError::Validation(
                                "CVaR alpha must be in (0, 1]".into(),
                            ));
                        }
                        let t = match surrogate {
                            None => DEFAULT_SURROGATE_TEMPERATURE,
                            Some(RobustSurrogate::SmoothedTail { temperature: t }) => temperature(*t)?,
                            Some(other) => {
                                return Err(MantraError::Validation(format!(
                                    "the CVaR rule's surrogate is `smoothed_tail`, not {other:?}"
                                )))
                            }
                        };
                        Self::Cvar {
                            alpha: *alpha,
                            temperature: t,
                        }
                    }
                    (RobustRule::MinimaxEfficiency { .. }, Some(other)) => {
                        return Err(MantraError::Validation(format!(
                            "the minimax-efficiency rule's surrogate is `soft_minimum`, not {other:?}"
                        )))
                    }
                }
            }
        })
    }

    pub fn name(&self) -> String {
        match self {
            Self::Local => "local".into(),
            Self::Expected => "bayesian_expected_utility".into(),
            Self::CriterionOfExpectedInformation => {
                "bayesian_criterion_of_expected_information".into()
            }
            Self::Minimax { .. } => "robust_minimax_efficiency".into(),
            Self::Cvar { alpha, .. } => format!("robust_cvar_{alpha}"),
        }
    }
}

/// The aggregate of the worlds' values: the criterion, the value the search climbs, and the
/// coefficient of each world's derivative in the search value's.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Aggregate {
    pub value: f64,
    pub search_value: f64,
    pub coefficients: Vec<f64>,
    /// The worlds that set the value (the minimum's, the tail's).
    pub members: Vec<usize>,
    /// The value's derivative is not defined (a tie at the minimum or the tail boundary).
    pub tie: bool,
}

pub(crate) fn aggregate(rule: &Rule, weights: &[f64], values: &[f64]) -> Aggregate {
    let n = values.len();
    match rule {
        Rule::Local | Rule::CriterionOfExpectedInformation => Aggregate {
            value: values[0],
            search_value: values[0],
            coefficients: vec![1.0],
            members: vec![0],
            tie: false,
        },
        Rule::Expected => Aggregate {
            value: weights.iter().zip(values).map(|(w, v)| w * v).sum(),
            search_value: weights.iter().zip(values).map(|(w, v)| w * v).sum(),
            coefficients: weights.to_vec(),
            members: (0..n).collect(),
            tie: false,
        },
        Rule::Minimax { temperature } => {
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let members: Vec<usize> = (0..n).filter(|&i| values[i] == min).collect();
            // The soft minimum `-tau ln sum_s exp(-x_s / tau)` (a minimax rule does not weigh the
            // worlds): below the minimum by at most `tau ln n`.
            let shifted: Vec<f64> = values
                .iter()
                .map(|v| math::exp(-(v - min) / temperature))
                .collect();
            let total: f64 = shifted.iter().sum();
            let search_value = min - temperature * math::ln(total);
            Aggregate {
                value: min,
                search_value,
                coefficients: shifted.iter().map(|s| s / total).collect(),
                tie: members.len() > 1,
                members,
            }
        }
        Rule::Cvar { alpha, temperature } => {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap().then(a.cmp(&b)));
            let mut remaining = *alpha;
            let mut members = Vec::new();
            let mut tie = false;
            let mut value = 0.0;
            for &i in &order {
                if remaining <= 0.0 {
                    if members
                        .last()
                        .is_some_and(|&m: &usize| values[m] == values[i])
                    {
                        tie = true;
                    }
                    break;
                }
                let take = weights[i].min(remaining);
                value += take / alpha * values[i];
                remaining -= take;
                members.push(i);
            }
            let (search_value, coefficients) = smoothed_tail(*alpha, *temperature, weights, values);
            Aggregate {
                value,
                search_value,
                coefficients,
                members,
                tie,
            }
        }
    }
}

/// The smoothed CVaR the search climbs: `max_eta eta - (1/alpha) sum_s w_s tau sp((eta - x_s)/tau)`
/// with `sp(z) = ln(1 + e^z)`, and its derivative in each world's value,
/// `w_s sigma((eta* - x_s)/tau) / alpha` (the envelope theorem at the maximizing `eta*`, where those
/// coefficients sum to one). Since `max(0, z) <= tau sp(z/tau) <= max(0, z) + tau ln 2`, it is at most
/// `tau ln 2 / alpha` below the CVaR. At `alpha = 1` the supremum is the weighted mean.
fn smoothed_tail(alpha: f64, tau: f64, weights: &[f64], values: &[f64]) -> (f64, Vec<f64>) {
    let sigma = |z: f64| {
        if z >= 0.0 {
            1.0 / (1.0 + math::exp(-z))
        } else {
            let e = math::exp(z);
            e / (1.0 + e)
        }
    };
    let softplus = |z: f64| z.max(0.0) + math::ln_1p(math::exp(-z.abs()));
    let mass = |eta: f64| -> f64 {
        weights
            .iter()
            .zip(values)
            .map(|(w, x)| w * sigma((eta - x) / tau))
            .sum()
    };
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min) - 60.0 * tau;
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 60.0 * tau;
    // `mass` rises from about 0 to about the total weight (one): no finite maximizer where alpha
    // reaches it.
    if alpha >= mass(hi) {
        let mean = weights.iter().zip(values).map(|(w, x)| w * x).sum();
        return (mean, weights.to_vec());
    }
    let (mut a, mut b) = (lo, hi);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if m <= a || m >= b {
            break;
        }
        if mass(m) < alpha {
            a = m;
        } else {
            b = m;
        }
    }
    let eta = 0.5 * (a + b);
    let value = eta
        - weights
            .iter()
            .zip(values)
            .map(|(w, x)| w * tau * softplus((eta - x) / tau))
            .sum::<f64>()
            / alpha;
    let coefficients = weights
        .iter()
        .zip(values)
        .map(|(w, x)| w * sigma((eta - x) / tau) / alpha)
        .collect();
    (value, coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_hermite_integrates_polynomials_exactly() {
        let (x, w) = gauss_hermite(5);
        let moment = |k: i32| x.iter().zip(&w).map(|(x, w)| w * x.powi(k)).sum::<f64>();
        assert!((moment(0) - 1.0).abs() < 1e-14);
        assert!(moment(1).abs() < 1e-14);
        assert!((moment(2) - 1.0).abs() < 1e-13);
        assert!((moment(4) - 3.0).abs() < 1e-12);
        assert!((moment(8) - 105.0).abs() < 1e-9);
    }

    #[test]
    fn weighted_cvar_takes_a_fractional_boundary_weight() {
        let values = [3.0, 1.0, 2.0, 4.0];
        let weights = [0.1, 0.2, 0.3, 0.4];
        let a = aggregate(
            &Rule::Cvar {
                alpha: 0.35,
                temperature: 1e-3,
            },
            &weights,
            &values,
        );
        // The surrogate is below the CVaR by at most tau ln 2 / alpha.
        assert!(a.search_value <= a.value + 1e-15);
        assert!(a.search_value >= a.value - 1e-3 * math::ln(2.0) / 0.35);
        assert!((a.coefficients.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // Worst first: 1.0 (0.2), then 2.0 (0.15 of its 0.3).
        assert!((a.value - (0.2 * 1.0 + 0.15 * 2.0) / 0.35).abs() < 1e-14);
        // A count-based tail (the worst ceil(0.35 * 4) = 2 worlds equally) would give 1.5.
        assert!((a.value - 1.5).abs() > 1e-3);
    }

    #[test]
    fn the_minimax_value_is_the_exact_minimum_and_the_surrogate_bounds_it_below() {
        let a = aggregate(
            &Rule::Minimax { temperature: 0.01 },
            &[0.5, 0.5],
            &[0.8, 0.9],
        );
        assert_eq!(a.value, 0.8);
        assert!(a.search_value <= a.value && a.search_value >= a.value - 0.01 * math::ln(2.0));
    }
}
