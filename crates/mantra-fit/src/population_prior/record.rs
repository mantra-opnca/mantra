//! What a prior-informed fit records (`FitResult::population_prior`, `docs/population-priors.md`
//! section 2): the declaration and its digest, the objective it minimized, its components and
//! each factor's value. Absent on a fit with no prior, whose result is unchanged.

use super::document::{PopulationPriorDocument, POPULATION_PRIOR_SCHEMA};
use super::resolve::{ResolvedFactor, ResolvedPopulationPrior};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorRecord {
    /// Always `mantra.population-prior/v1alpha1`: the schema of `declaration`.
    pub schema_version: String,
    /// The canonical SHA-256 of `declaration`.
    pub digest: String,
    pub declaration: PopulationPriorDocument,
    /// The function the fit minimized, e.g. `map(LaplaceContinuous)`: the declared objective's
    /// negative log-likelihood plus the prior's negative log density.
    pub objective: String,
    pub components: PopulationPriorComponents,
    pub factors: Vec<PopulationPriorFactorValue>,
    /// True when any factor is `flat`: the posterior's normalizing constant may not exist.
    pub improper: bool,
}

/// A declared prior a stage estimated under without evaluating the objective it is added to: the
/// declaration and the prior's own terms at the reported point, and no likelihood beside them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorAlone {
    /// Always `mantra.population-prior/v1alpha1`: the schema of `declaration`.
    pub schema_version: String,
    /// The canonical SHA-256 of `declaration`.
    pub digest: String,
    pub declaration: PopulationPriorDocument,
    /// `-log pi(psi)` at the reported point.
    pub population_prior: f64,
    pub factors: Vec<PopulationPriorFactorValue>,
    /// True when any factor is `flat`.
    pub improper: bool,
}

/// The parts of the minimized objective at the reported point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorComponents {
    /// `-log L~(D | psi)`, the declared objective's own value.
    pub likelihood: f64,
    /// `-log pi(psi)`.
    pub population_prior: f64,
    /// Their sum, which is the result's `objective`.
    pub total: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorFactorValue {
    /// What the factor is over, e.g. `normal(CL, natural)`.
    pub label: String,
    pub kind: String,
    /// The chart coordinates the factor reads.
    pub coordinates: Vec<String>,
    /// Its `-log pi` at the reported point.
    pub value: f64,
    /// `false` for a truncated Gaussian block of two or more parameters, whose orthant
    /// probability (a constant) is not included in `value`.
    pub normalized: bool,
}

impl ResolvedPopulationPrior {
    /// The record of this prior at a point whose likelihood and per-factor values are given.
    pub(crate) fn record(
        &self,
        objective_name: &str,
        likelihood: f64,
        factor_values: &[f64],
    ) -> PopulationPriorRecord {
        let population_prior = factor_values.iter().fold(0.0, |sum, value| sum + value);
        PopulationPriorRecord {
            schema_version: POPULATION_PRIOR_SCHEMA.to_string(),
            digest: self.digest.clone(),
            declaration: self.document.clone(),
            objective: super::map_objective_name(objective_name),
            components: PopulationPriorComponents {
                likelihood,
                population_prior,
                total: likelihood + population_prior,
            },
            factors: self.factor_records(factor_values),
            improper: self.improper,
        }
    }

    /// The record of this prior at a point whose stage evaluated no objective to add it to.
    pub(crate) fn record_alone(&self, factor_values: &[f64]) -> PopulationPriorAlone {
        PopulationPriorAlone {
            schema_version: POPULATION_PRIOR_SCHEMA.to_string(),
            digest: self.digest.clone(),
            declaration: self.document.clone(),
            population_prior: factor_values.iter().fold(0.0, |sum, value| sum + value),
            factors: self.factor_records(factor_values),
            improper: self.improper,
        }
    }

    fn factor_records(&self, factor_values: &[f64]) -> Vec<PopulationPriorFactorValue> {
        self.factors
            .iter()
            .zip(&self.document.factors)
            .zip(&self.labels)
            .zip(&self.coordinate_labels)
            .zip(factor_values)
            .map(
                |((((factor, declared), label), coordinates), value)| PopulationPriorFactorValue {
                    label: label.clone(),
                    kind: declared.kind_label().to_string(),
                    coordinates: coordinates.clone(),
                    value: *value,
                    normalized: !matches!(
                        factor,
                        ResolvedFactor::Gaussian {
                            normalized: false,
                            ..
                        } | ResolvedFactor::NetworkRoughness { .. }
                    ),
                },
            )
            .collect()
    }
}

/// The schema id of a population prior's resolution report (`mantra prior check`).
pub const POPULATION_PRIOR_CHECK_SCHEMA: &str = "mantra.population-prior-check/v1alpha1";

/// What a prior means against one model, before any fit (`mantra prior check`): each factor's
/// coordinates, measure, effective numbers and value at the model's own point, and for an
/// inverse-Wishart the mode, mean and `E[Omega^-1]^-1` of its matrix under its convention.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorCheck {
    /// Always [`POPULATION_PRIOR_CHECK_SCHEMA`].
    pub schema_version: String,
    /// The canonical SHA-256 of the prior document.
    pub digest: String,
    pub model_id: String,
    pub improper: bool,
    /// `-log pi` at the model's own parameter values.
    pub value_at_model: f64,
    pub factors: Vec<PopulationPriorFactorCheck>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorFactorCheck {
    pub label: String,
    pub kind: String,
    /// `natural` or `chart`; an inverse-Wishart is a density on its unit's covariance entries.
    pub measure: String,
    pub coordinates: Vec<String>,
    pub value_at_model: f64,
    pub details: PopulationPriorFactorDetails,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PopulationPriorFactorDetails {
    Scalar {
        family: String,
        /// The family's parameters as resolved (`mean`/`sd`, `mu`/`sigma`, `nu`/`location`/
        /// `scale`, `alpha`/`beta`), every dispersion converted to the family's own.
        parameters: std::collections::BTreeMap<String, f64>,
        /// How the dispersion was declared (`sd`, `historical_se_as_prior_sd`, ...).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dispersion: Option<String>,
        /// The interval the density is truncated to, when it is.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        truncation: Option<(Option<f64>, Option<f64>)>,
    },
    Gaussian {
        mean: Vec<f64>,
        /// The effective covariance (any precision multiplier applied).
        covariance: Vec<Vec<f64>>,
        normalized: bool,
    },
    InverseWishart {
        convention: String,
        df: f64,
        /// The scale `Psi`, in the plan's order of the unit's effects.
        scale: Vec<Vec<f64>>,
        effects_in_plan_order: Vec<String>,
        summaries: super::inverse_wishart::InverseWishartSummaries,
    },
    Flat {},
    /// A Dirichlet over class weights (issue #494): the concentrations by class.
    Dirichlet {
        concentration: std::collections::BTreeMap<String, f64>,
    },
    /// Normals on an ordinal covariate's thresholds restricted to their order (issue #494);
    /// normalized for one threshold alone.
    OrderedNormal {
        mean: Vec<f64>,
        sd: Vec<f64>,
        normalized: bool,
    },
    /// A network roughness (issue #103): its `tau`, ridge, line and node counts, and how many of
    /// the network's weights are held (read at their values). Never normalized.
    NetworkRoughness {
        tau: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_sd: Option<f64>,
        lines: usize,
        nodes: usize,
        held_weights: usize,
        normalized: bool,
    },
    /// A grouped shrinkage prior (issue #379): its family, the groups in the factor's order with
    /// each one's size and weight, each coefficient's unit and the hyperparameters a sampler
    /// carries for it. `value_at_model` is its centred density at the model's coefficients and
    /// `reference_auxiliary` (the horseshoe's scales at their medians, the group LASSO's at their
    /// means): a description of the declaration, never a term of a fit.
    Shrinkage {
        family: String,
        groups: Vec<ShrinkageGroupCheck>,
        units: Vec<f64>,
        auxiliary: Vec<String>,
        reference_auxiliary: Vec<f64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShrinkageGroupCheck {
    pub id: String,
    pub size: usize,
    /// The group LASSO's weight; absent for a horseshoe, which reads none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

impl ResolvedPopulationPrior {
    pub(crate) fn check(
        self: &std::sync::Arc<Self>,
        plan: &mantra_model::ExecutableModelPlan,
    ) -> mantra_types::Result<PopulationPriorCheck> {
        use super::document::{PopulationPriorFactor, ScalarFamily};
        use super::families::ScalarKind;
        let values = self.check_values_at_plan(plan)?;
        let mut factors = Vec::new();
        for (index, (factor, declared)) in
            self.factors.iter().zip(&self.document.factors).enumerate()
        {
            let measure = match declared {
                PopulationPriorFactor::Scalar { measure, .. }
                | PopulationPriorFactor::MultivariateNormal { measure, .. }
                | PopulationPriorFactor::Flat { measure, .. } => measure.label().to_string(),
                PopulationPriorFactor::InverseWishart { .. } => "covariance_entries".into(),
                PopulationPriorFactor::Dirichlet { .. }
                | PopulationPriorFactor::OrderedNormal { .. } => "natural".into(),
                // The weights' identity charts, where the two measures coincide.
                PopulationPriorFactor::NetworkRoughness { .. }
                | PopulationPriorFactor::LatentLoadings { .. }
                | PopulationPriorFactor::RegularizedHorseshoe { .. }
                | PopulationPriorFactor::BayesianGroupLasso { .. } => "chart".into(),
            };
            let details = match (factor, declared) {
                (
                    ResolvedFactor::Scalar { density, .. },
                    PopulationPriorFactor::Scalar { family, .. },
                ) => {
                    let mut parameters = std::collections::BTreeMap::new();
                    let mut put = |name: &str, value: f64| {
                        parameters.insert(name.to_string(), value);
                    };
                    match density.kind {
                        ScalarKind::Normal { mean, sd } => {
                            put("mean", mean);
                            put("sd", sd);
                        }
                        ScalarKind::Lognormal { mu, sigma } => {
                            put("mu", mu);
                            put("sigma", sigma);
                        }
                        ScalarKind::StudentT {
                            nu,
                            location,
                            scale,
                        } => {
                            put("nu", nu);
                            put("location", location);
                            put("scale", scale);
                        }
                        ScalarKind::Beta { alpha, beta }
                        | ScalarKind::InverseGamma { alpha, beta } => {
                            put("alpha", alpha);
                            put("beta", beta);
                        }
                    }
                    let dispersion = match family {
                        ScalarFamily::Normal { dispersion, .. } => Some(dispersion.label().into()),
                        _ => None,
                    };
                    PopulationPriorFactorDetails::Scalar {
                        family: family.name().into(),
                        parameters,
                        dispersion,
                        truncation: density.truncation,
                    }
                }
                (
                    ResolvedFactor::Gaussian {
                        mean,
                        precision,
                        normalized,
                        ..
                    },
                    _,
                ) => PopulationPriorFactorDetails::Gaussian {
                    mean: mean.clone(),
                    covariance: super::linear::inverse_from_lower(&mantra_model::cholesky(
                        precision,
                    )?),
                    normalized: *normalized,
                },
                (
                    ResolvedFactor::InverseWishart {
                        density, effects, ..
                    },
                    PopulationPriorFactor::InverseWishart { input, .. },
                ) => PopulationPriorFactorDetails::InverseWishart {
                    convention: input.label().into(),
                    df: density.nu,
                    scale: density.scale.clone(),
                    effects_in_plan_order: effects.clone(),
                    summaries: density.summaries(),
                },
                (ResolvedFactor::Flat { .. }, _) => PopulationPriorFactorDetails::Flat {},
                (_, PopulationPriorFactor::Dirichlet { concentration }) => {
                    PopulationPriorFactorDetails::Dirichlet {
                        concentration: concentration.clone(),
                    }
                }
                (ResolvedFactor::OrderedNormal { density, .. }, _) => {
                    PopulationPriorFactorDetails::OrderedNormal {
                        mean: density.mean.clone(),
                        sd: density.sd.clone(),
                        normalized: density.mean.len() == 1,
                    }
                }
                (ResolvedFactor::NetworkRoughness { roughness, .. }, _) => {
                    PopulationPriorFactorDetails::NetworkRoughness {
                        tau: roughness.tau,
                        weight_sd: roughness.weight_sd,
                        lines: roughness.lines,
                        nodes: roughness.nodes.len(),
                        held_weights: roughness.held,
                        normalized: false,
                    }
                }
                (
                    ResolvedFactor::Shrinkage {
                        prior,
                        auxiliary_labels,
                        ..
                    },
                    PopulationPriorFactor::RegularizedHorseshoe { groups, .. }
                    | PopulationPriorFactor::BayesianGroupLasso { groups, .. },
                ) => {
                    let weighted = matches!(
                        prior.family(),
                        super::shrinkage::ShrinkageFamily::BayesianGroupLasso { .. }
                    );
                    PopulationPriorFactorDetails::Shrinkage {
                        family: prior.family().name().into(),
                        groups: groups
                            .iter()
                            .zip(prior.weights())
                            .map(|(group, weight)| ShrinkageGroupCheck {
                                id: group.id.clone(),
                                size: group.parameters.len(),
                                weight: weighted.then_some(*weight),
                            })
                            .collect(),
                        units: prior.units().to_vec(),
                        auxiliary: auxiliary_labels.clone(),
                        reference_auxiliary: prior.reference_auxiliary(),
                    }
                }
                _ => unreachable!("a resolved factor has its declaration's kind"),
            };
            factors.push(PopulationPriorFactorCheck {
                label: self.labels[index].clone(),
                kind: declared.kind_label().into(),
                measure,
                coordinates: self.coordinate_labels[index].clone(),
                value_at_model: values[index],
                details,
            });
        }
        Ok(PopulationPriorCheck {
            schema_version: POPULATION_PRIOR_CHECK_SCHEMA.into(),
            digest: self.digest.clone(),
            model_id: plan.model.id.0.clone(),
            improper: self.improper,
            value_at_model: values.iter().fold(0.0, |sum, value| sum + value),
            factors,
        })
    }
}

impl ResolvedPopulationPrior {
    /// Each factor's `-log pi` at a plan's own point for `mantra prior check`: a hierarchical
    /// factor (issue #379) at its reference hyperparameters, every other as a fit reads it.
    fn check_values_at_plan(
        self: &std::sync::Arc<Self>,
        plan: &mantra_model::ExecutableModelPlan,
    ) -> mantra_types::Result<Vec<f64>> {
        use super::bound::{BoundPopulationPrior, VectorOrder};
        let point = crate::read_coordinates(plan)?;
        let bound = BoundPopulationPrior::bind(
            std::sync::Arc::clone(self),
            point.layout(),
            VectorOrder::Chart,
        )?;
        let x = point.to_vec();
        let mut values = Vec::with_capacity(self.factors.len());
        for (f, factor) in self.factors.iter().enumerate() {
            values.push(match factor {
                ResolvedFactor::Shrinkage { prior, .. } => {
                    let beta: Vec<f64> = bound.factor_indices(f).iter().map(|&i| x[i]).collect();
                    prior.centred(&beta, &prior.reference_auxiliary())?.value
                }
                _ => bound.factor_value(f, &x)?,
            });
        }
        Ok(values)
    }
}
