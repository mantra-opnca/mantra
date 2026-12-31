//! The population-prior document (`mantra.population-prior/v1alpha1`, issue #202,
//! `docs/population-priors.md`): an analysis request, never part of a model package.
//!
//! What a factor *says* is checked here, without a model: one dispersion, admissible
//! hyperparameters, a measure and its charts. What a factor *targets* (ids, domains, covariance
//! units, overlaps) is checked against the compiled plan by [`super::resolve`].

use super::shrinkage::{CoefficientGroup, HorseshoeSlab, LassoRate, ScaleDistribution};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The schema id of a population-prior document.
pub const POPULATION_PRIOR_SCHEMA: &str = "mantra.population-prior/v1alpha1";

/// A declared population prior: an ordered list of independent factors, each over its own
/// parameters or covariance unit. The prior is the product of the factors; a parameter no factor
/// names is unpenalized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationPriorDocument {
    /// Always [`POPULATION_PRIOR_SCHEMA`].
    pub schema_version: String,
    /// Free text for a reader; never interpreted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The factors, in the order their values are summed and reported.
    pub factors: Vec<PopulationPriorFactor>,
    /// Where this prior came from: declared by hand (omitted) or made from an earlier fit by
    /// `mantra prior from-fit` (`docs/population-priors.md` section 9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<crate::population_prior::conversion::PriorConversionRecord>,
    /// Where this prior was derived from another by a declared prior policy (issue #383,
    /// `mantra prior policy`, section 17): the base's digest and every step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<crate::population_prior::policy::PriorPolicyRecord>,
}

/// The reference measure a factor's density is written on (`docs/population-priors.md`
/// section 2). Never defaulted: the two give different maximum a posteriori estimates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PriorMeasure {
    /// A density on the parameter's own value.
    Natural,
    /// A density on the parameter's fit-chart coordinate, whose chart the factor names.
    Chart,
}

impl PriorMeasure {
    pub fn label(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Chart => "chart",
        }
    }
}

/// How a natural-measure factor meets a parameter domain that is not the whole real line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PriorSupport {
    /// The factor is the declared density renormalized to the parameter's domain.
    TruncateToParameterDomain,
}

/// One factor of a population prior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PopulationPriorFactor {
    /// A one-parameter density on a fixed-effect or residual parameter.
    Scalar {
        parameter: String,
        measure: PriorMeasure,
        /// The chart a `chart`-measure factor is written on (`log`, `logit`, `identity`, ...);
        /// it must be the parameter's fit chart. Absent under the `natural` measure.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        chart: Option<String>,
        family: ScalarFamily,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        support: Option<PriorSupport>,
    },
    /// A Gaussian over an ordered subset of fixed-effect and residual parameters.
    MultivariateNormal {
        parameters: Vec<String>,
        measure: PriorMeasure,
        /// One chart per parameter under the `chart` measure; absent under `natural`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        charts: Option<Vec<String>>,
        mean: Vec<f64>,
        /// The covariance; exactly one of `covariance` and `precision`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        covariance: Option<Vec<Vec<f64>>>,
        /// The precision (inverse covariance); exactly one of `covariance` and `precision`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        precision: Option<Vec<Vec<f64>>>,
        /// Multiplies the precision (divides the covariance); `> 0`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        precision_multiplier: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        support: Option<PriorSupport>,
    },
    /// An inverse-Wishart on one random-effect covariance unit (`docs/population-priors.md`
    /// section 8): a density on the unit's distinct covariance entries.
    InverseWishart {
        /// The random-effect block the effects belong to; checked when given.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block: Option<String>,
        /// The unit's effects, in the order of `input`'s matrix rows.
        effects: Vec<String>,
        input: InverseWishartInput,
    },
    /// An explicitly improper uniform factor: contributes zero and marks the prior improper.
    Flat {
        /// Fixed-effect or residual parameters; or empty when `effects` is given.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        parameters: Vec<String>,
        /// The effects of one covariance unit (flat in its entries); or empty.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        effects: Vec<String>,
        measure: PriorMeasure,
    },
    /// A Dirichlet over a population mixture's fitted class weights (issue #494,
    /// `docs/population-priors.md` section 19): a density on the weights themselves, with one
    /// concentration per class.
    Dirichlet {
        /// Each class's concentration, by its declared id: every class of the mixture, each `> 0`.
        concentration: std::collections::BTreeMap<String, f64>,
    },
    /// Normals on an ordinal FREM covariate's thresholds, restricted to their order (issue #494,
    /// `docs/population-priors.md` section 19): the density on the thresholds is proportional to
    /// the product of the normals where `tau_1 < tau_2 < ...` and zero elsewhere.
    OrderedNormal {
        /// Every threshold of one covariate, in order.
        parameters: Vec<String>,
        mean: Vec<f64>,
        sd: Vec<f64>,
    },
    /// Independent `normal(0, sd)` on the loadings of ordinal FREM covariates' latent coordinates
    /// (issue #494, `docs/population-priors.md` section 19): the entries of each one's row of the
    /// joint factor left of its diagonal, which is one. They are the latent coordinate's regression
    /// coefficients on the standardized effects and the covariates before it.
    LatentLoadings {
        /// The ordinal covariates' effects in the FREM block.
        effects: Vec<String>,
        sd: f64,
    },
    /// A roughness penalty on one network output (issue #103, `docs/population-priors.md`
    /// section 15): `(1 / (2 tau^2))` times the integral of `(d2t/du2)^2` along each declared
    /// line, `u` the network's own input coordinate `(x - center) / scale` and `t` the output's
    /// transform value (the output is `offset + scale * t`), so `tau` is dimensionless. Its
    /// coordinates are the network's free weights (identity charts, where the natural and chart
    /// measures coincide). A roughness has no known normalizer: the factor is a value up to a
    /// constant. `weight_sd` adds `normal(0, weight_sd)` on every free weight inside the same
    /// factor; without it the prior is improper (a saturated unit has no roughness).
    NetworkRoughness {
        network: String,
        /// The output's id.
        output: String,
        /// The lines the curvature is integrated along; at least one.
        lines: Vec<RoughnessLine>,
        /// Finite and positive.
        tau: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_sd: Option<f64>,
    },
    /// A grouped regularized horseshoe over regression coefficients (issue #379,
    /// `docs/population-priors.md` section 16; Piironen and Vehtari 2017): `beta_k ~ N(0, (tau
    /// lambda~_g / u_k)^2)` with a global scale `tau`, one local scale `lambda_g` per group and
    /// the declared slab. The scales' laws are declared: `half_cauchy` for both is the horseshoe
    /// proper, `half_student_t`, `half_normal` and `exponential` are lighter-tailed, and `fixed`
    /// local scales under a sampled global one are a Gaussian (hierarchical ridge) prior. Its coordinates are real-domain fixed effects on the identity chart
    /// (the natural and chart measures coincide) and it carries its own sampled hyperparameters,
    /// so only a posterior sampler reads it: it has no mode for a fit to report. It applies no
    /// group-size scaling, and a group's `weight` is refused.
    RegularizedHorseshoe {
        groups: Vec<CoefficientGroup>,
        /// The unit `u` each coefficient's prior is written in; omitted, one.
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        units: std::collections::BTreeMap<String, f64>,
        /// The global scale's law; its scale is the declared sparsity.
        global: ScaleDistribution,
        /// Each group's local scale's law.
        local: ScaleDistribution,
        slab: HorseshoeSlab,
    },
    /// A Bayesian group LASSO over regression coefficients (issue #379; Park and Casella 2008,
    /// Kyung et al. 2010): `beta_g | tau_g^2 ~ N(0, tau_g^2 / u^2)`, `tau_g^2 ~ Gamma((m_g + 1)/2,
    /// (w_g lambda)^2 / 2)`, whose marginal is the normalized group prior proportional to
    /// `exp(-w_g lambda ||u_g beta_g||)`; `w_g` is the group's `weight`, the root of its size
    /// unless declared. Read by a posterior sampler only, as the horseshoe is. It is not the
    /// penalized group LASSO (`mantra fit --optimizer group-lasso`), whose estimate is a mode of
    /// the marginal density with the scales integrated out.
    BayesianGroupLasso {
        groups: Vec<CoefficientGroup>,
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        units: std::collections::BTreeMap<String, f64>,
        rate: LassoRate,
    },
}

/// One line of a roughness factor: input `input` from `from` to `to` (in the input's unit), every
/// other input at its `at` value or, absent there, its center. The integral is composite Simpson
/// on `points` equally spaced nodes (odd, at least 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoughnessLine {
    pub input: String,
    pub from: f64,
    pub to: f64,
    pub points: usize,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub at: std::collections::BTreeMap<String, f64>,
}

/// The two readings of an inverse-Wishart's matrix (`docs/population-priors.md` section 8).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "convention", rename_all = "snake_case", deny_unknown_fields)]
pub enum InverseWishartInput {
    /// NONMEM's `$OMEGAP`/`$OMEGAPD` arithmetic as derived from its own guide: `Psi = df *
    /// omega_p`, so `omega_p` is the inverse of the prior's mean precision, not its mode.
    Nwpri { omega_p: Vec<Vec<f64>>, df: f64 },
    /// `Psi = (df + q + 1) * matrix`: the declared matrix is the prior's mode.
    Mode { matrix: Vec<Vec<f64>>, df: f64 },
}

impl InverseWishartInput {
    pub fn df(&self) -> f64 {
        match self {
            Self::Nwpri { df, .. } | Self::Mode { df, .. } => *df,
        }
    }

    pub fn matrix(&self) -> &[Vec<f64>] {
        match self {
            Self::Nwpri { omega_p, .. } => omega_p,
            Self::Mode { matrix, .. } => matrix,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Nwpri { .. } => "nwpri",
            Self::Mode { .. } => "mode",
        }
    }

    /// The canonical scale `Psi` for a `q x q` unit.
    pub fn scale(&self) -> Vec<Vec<f64>> {
        let q = self.matrix().len() as f64;
        let factor = match self {
            Self::Nwpri { df, .. } => *df,
            Self::Mode { df, .. } => *df + q + 1.0,
        };
        self.matrix()
            .iter()
            .map(|row| row.iter().map(|value| factor * value).collect())
            .collect()
    }
}

/// A scalar factor's family, with Stan's parameter names (`docs/likelihood-library.md`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScalarFamily {
    Normal {
        mean: f64,
        dispersion: NormalDispersion,
    },
    /// Log-scale `mu` and `sigma`, or `median` and geometric SD `gsd`; never natural moments.
    Lognormal {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mu: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sigma: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        median: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gsd: Option<f64>,
    },
    StudentT {
        nu: f64,
        location: f64,
        dispersion: StudentTDispersion,
    },
    Beta {
        alpha: f64,
        beta: f64,
    },
    InverseGamma {
        alpha: f64,
        beta: f64,
    },
}

impl ScalarFamily {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Normal { .. } => "normal",
            Self::Lognormal { .. } => "lognormal",
            Self::StudentT { .. } => "student_t",
            Self::Beta { .. } => "beta",
            Self::InverseGamma { .. } => "inverse_gamma",
        }
    }
}

/// Exactly one dispersion of a normal factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum NormalDispersion {
    Sd(f64),
    Variance(f64),
    Precision(f64),
    /// An earlier estimate's standard error used as this prior's SD: an explicit approximation,
    /// recorded as such.
    HistoricalSe(HistoricalSe),
    /// A central interval of the stated probability, symmetric about the mean.
    Interval(PriorInterval),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistoricalSe {
    pub value: f64,
    /// The one supported reading: `prior_sd`.
    #[serde(rename = "as")]
    pub reading: HistoricalSeReading,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HistoricalSeReading {
    PriorSd,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorInterval {
    pub lower: f64,
    pub upper: f64,
    pub probability: f64,
}

/// Exactly one dispersion of a Student-t factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum StudentTDispersion {
    /// The family's scale (not its SD).
    Scale(f64),
    /// The SD, converted to the scale by `sd sqrt((nu - 2)/nu)`; refused for `nu <= 2`.
    Sd(f64),
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(format!("population prior: {message}"))
}

fn positive_finite(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

impl NormalDispersion {
    /// The standard deviation this dispersion declares, about `mean`.
    pub fn sd(&self, mean: f64) -> Result<f64> {
        let sd = match self {
            Self::Sd(sd) => *sd,
            Self::Variance(variance) => {
                positive_finite("normal variance", *variance)?;
                variance.sqrt()
            }
            Self::Precision(precision) => {
                positive_finite("normal precision", *precision)?;
                1.0 / precision.sqrt()
            }
            Self::HistoricalSe(HistoricalSe { value, .. }) => *value,
            Self::Interval(interval) => interval.sd_about(mean)?,
        };
        positive_finite("normal sd", sd)?;
        Ok(sd)
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Sd(_) => "sd",
            Self::Variance(_) => "variance",
            Self::Precision(_) => "precision",
            Self::HistoricalSe(_) => "historical_se_as_prior_sd",
            Self::Interval(_) => "central_interval",
        }
    }
}

impl PriorInterval {
    /// The SD of a normal whose central `probability` interval is `[lower, upper]`, refused
    /// unless the interval is symmetric about `center` (to a relative `1e-9`).
    pub fn sd_about(&self, center: f64) -> Result<f64> {
        let Self {
            lower,
            upper,
            probability,
        } = *self;
        if !(lower.is_finite() && upper.is_finite() && lower < upper) {
            return Err(invalid(format!(
                "an interval needs finite lower < upper, got [{lower}, {upper}]"
            )));
        }
        if !(probability > 0.0 && probability < 1.0) {
            return Err(invalid(format!(
                "an interval's probability must be in (0, 1), got {probability}"
            )));
        }
        let half = 0.5 * (upper - lower);
        let midpoint = 0.5 * (upper + lower);
        if (midpoint - center).abs() > 1e-9 * half.max(center.abs()).max(1.0) {
            return Err(invalid(format!(
                "an interval must be central about the factor's centre {center}; [{lower}, \
                 {upper}] is centred at {midpoint}"
            )));
        }
        Ok(half
            / mantra_engine::diagnostics::refined_standard_normal_quantile(
                0.5 * (1.0 + probability),
            ))
    }
}

impl PopulationPriorDocument {
    /// Checks the document on its own: the schema, each factor's hyperparameters, and that every
    /// factor declares what it must. Targets are checked by `ResolvedPopulationPrior::resolve`.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != POPULATION_PRIOR_SCHEMA {
            return Err(invalid(format!(
                "schema_version must be {POPULATION_PRIOR_SCHEMA}, got {}",
                self.schema_version
            )));
        }
        if self.factors.is_empty() {
            return Err(invalid(
                "a prior has at least one factor; a fit with no prior declares none".into(),
            ));
        }
        for (index, factor) in self.factors.iter().enumerate() {
            factor
                .validate()
                .map_err(|error| invalid(format!("factor {index}: {error}")))?;
        }
        Ok(())
    }

    /// The prior conditional on `held` parameters held at their values (issue #103): a factor
    /// over held parameters alone is a constant there and is dropped, a flat factor loses its held
    /// parameters, and a factor coupling a held parameter with another (a multivariate normal) is
    /// refused by name, its conditional density not being a factor of this vocabulary.
    pub(crate) fn conditional_on(&self, held: &[String]) -> Result<Self> {
        let is_held = |name: &String| held.contains(name);
        let mut factors = Vec::with_capacity(self.factors.len());
        for (index, factor) in self.factors.iter().enumerate() {
            match factor {
                PopulationPriorFactor::Scalar { parameter, .. } => {
                    if !is_held(parameter) {
                        factors.push(factor.clone());
                    }
                }
                PopulationPriorFactor::MultivariateNormal { parameters, .. } => {
                    let count = parameters.iter().filter(|name| is_held(name)).count();
                    if count == 0 {
                        factors.push(factor.clone());
                    } else if count < parameters.len() {
                        return Err(invalid(format!(
                            "factor {index}: a multivariate normal over held and estimated \
                             parameters has no conditional density in this vocabulary; a report \
                             conditional on the held ones cannot read it"
                        )));
                    }
                }
                PopulationPriorFactor::Flat {
                    parameters,
                    effects,
                    measure,
                } => {
                    let kept: Vec<String> = parameters
                        .iter()
                        .filter(|name| !is_held(name))
                        .cloned()
                        .collect();
                    if !kept.is_empty() || !effects.is_empty() {
                        factors.push(PopulationPriorFactor::Flat {
                            parameters: kept,
                            effects: effects.clone(),
                            measure: *measure,
                        });
                    }
                }
                PopulationPriorFactor::OrderedNormal { parameters, .. } => {
                    let count = parameters.iter().filter(|name| is_held(name)).count();
                    if count == 0 {
                        factors.push(factor.clone());
                    } else if count < parameters.len() {
                        return Err(invalid(format!(
                            "factor {index}: a covariate's thresholds are held together, not some \
                             of them"
                        )));
                    }
                }
                // A held weight is read at its value by the resolved factor, which is then the
                // roughness conditional on it.
                PopulationPriorFactor::InverseWishart { .. }
                | PopulationPriorFactor::Dirichlet { .. }
                | PopulationPriorFactor::LatentLoadings { .. }
                | PopulationPriorFactor::NetworkRoughness { .. } => factors.push(factor.clone()),
                PopulationPriorFactor::RegularizedHorseshoe { groups, .. }
                | PopulationPriorFactor::BayesianGroupLasso { groups, .. } => {
                    if let Some(name) = groups
                        .iter()
                        .flat_map(|group| &group.parameters)
                        .find(|name| is_held(name))
                    {
                        return Err(invalid(format!(
                            "factor {index}: `{name}` is held, and a {} given one of its \
                             coefficients is not a factor of this vocabulary (the group's scale \
                             is shared with the others)",
                            factor.kind_label()
                        )));
                    }
                    factors.push(factor.clone());
                }
            }
        }
        Ok(Self {
            factors,
            ..self.clone()
        })
    }

    /// The first factor that carries sampled hyperparameters of its own, by index and kind.
    pub fn hierarchical_factor(&self) -> Option<(usize, &'static str)> {
        self.factors
            .iter()
            .enumerate()
            .find(|(_, factor)| factor.is_hierarchical())
            .map(|(index, factor)| (index, factor.kind_label()))
    }

    /// The canonical (JCS) SHA-256 of the document, hex.
    pub fn digest(&self) -> Result<String> {
        let value = serde_json::to_value(self).map_err(|error| invalid(error.to_string()))?;
        let bytes =
            serde_json_canonicalizer::to_vec(&value).map_err(|error| invalid(error.to_string()))?;
        Ok(format!("{:x}", Sha256::digest(&bytes)))
    }
}

fn check_matrix(name: &str, matrix: &[Vec<f64>], dimension: usize) -> Result<()> {
    if matrix.len() != dimension || matrix.iter().any(|row| row.len() != dimension) {
        return Err(invalid(format!(
            "{name} must be a complete {dimension} x {dimension} matrix (no cell is left to a \
             completion rule)"
        )));
    }
    for (i, row) in matrix.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(invalid(format!("{name}[{i}][{j}] is not finite")));
            }
            let mirror = matrix[j][i];
            if (value - mirror).abs() > 1e-12 * (value.abs() + mirror.abs()).max(f64::MIN_POSITIVE)
            {
                return Err(invalid(format!(
                    "{name} is not symmetric: [{i}][{j}] = {value}, [{j}][{i}] = {mirror}"
                )));
            }
        }
    }
    mantra_model::cholesky(matrix).map_err(|error| {
        invalid(format!(
            "{name} is not numerically positive definite ({error}); a singular prior is an \
             exact constraint, which is a held parameter or a model rewrite, never a prior"
        ))
    })?;
    Ok(())
}

impl PopulationPriorFactor {
    /// What the factor targets, for messages.
    pub fn targets(&self) -> Vec<String> {
        match self {
            Self::Scalar { parameter, .. } => vec![parameter.clone()],
            Self::MultivariateNormal { parameters, .. } => parameters.clone(),
            Self::InverseWishart { effects, .. } | Self::LatentLoadings { effects, .. } => {
                effects.clone()
            }
            Self::Dirichlet { concentration } => concentration.keys().cloned().collect(),
            Self::OrderedNormal { parameters, .. } => parameters.clone(),
            Self::Flat {
                parameters,
                effects,
                ..
            } => parameters.iter().chain(effects).cloned().collect(),
            Self::NetworkRoughness {
                network, output, ..
            } => vec![format!("{network}.{output}")],
            Self::RegularizedHorseshoe { groups, .. } | Self::BayesianGroupLasso { groups, .. } => {
                groups
                    .iter()
                    .flat_map(|group| group.parameters.iter().cloned())
                    .collect()
            }
        }
    }

    /// Whether the factor carries sampled hyperparameters of its own (issue #379): a density of
    /// its coefficients and their scales together, which only a posterior sampler reads.
    pub fn is_hierarchical(&self) -> bool {
        matches!(
            self,
            Self::RegularizedHorseshoe { .. } | Self::BayesianGroupLasso { .. }
        )
    }

    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::Scalar { .. } => "scalar",
            Self::MultivariateNormal { .. } => "multivariate_normal",
            Self::InverseWishart { .. } => "inverse_wishart",
            Self::Flat { .. } => "flat",
            Self::Dirichlet { .. } => "dirichlet",
            Self::OrderedNormal { .. } => "ordered_normal",
            Self::LatentLoadings { .. } => "latent_loadings",
            Self::NetworkRoughness { .. } => "network_roughness",
            Self::RegularizedHorseshoe { .. } => "regularized_horseshoe",
            Self::BayesianGroupLasso { .. } => "bayesian_group_lasso",
        }
    }

    fn validate(&self) -> Result<()> {
        match self {
            Self::Scalar {
                parameter: _,
                measure,
                chart,
                family,
                support,
            } => {
                match (measure, chart) {
                    (PriorMeasure::Chart, None) => {
                        return Err(invalid(
                            "a chart-measure factor names its chart (`chart`)".into(),
                        ))
                    }
                    (PriorMeasure::Natural, Some(_)) => {
                        return Err(invalid(
                            "a natural-measure factor names no chart; `chart` is for the chart \
                             measure"
                                .into(),
                        ))
                    }
                    _ => {}
                }
                if *measure == PriorMeasure::Chart && support.is_some() {
                    return Err(invalid(
                        "a chart coordinate is real; a chart-measure factor is never truncated"
                            .into(),
                    ));
                }
                family.validate(*measure)
            }
            Self::MultivariateNormal {
                parameters,
                measure,
                charts,
                mean,
                covariance,
                precision,
                precision_multiplier,
                support,
            } => {
                let k = parameters.len();
                if k == 0 {
                    return Err(invalid("a block names at least one parameter".into()));
                }
                if mean.len() != k || mean.iter().any(|value| !value.is_finite()) {
                    return Err(invalid(format!(
                        "mean must have {k} finite entries, one per parameter"
                    )));
                }
                match (measure, charts) {
                    (PriorMeasure::Chart, Some(charts)) if charts.len() == k => {}
                    (PriorMeasure::Chart, _) => {
                        return Err(invalid(format!(
                            "a chart-measure block names one chart per parameter ({k})"
                        )))
                    }
                    (PriorMeasure::Natural, Some(_)) => {
                        return Err(invalid("a natural-measure block names no charts".into()))
                    }
                    (PriorMeasure::Natural, None) => {}
                }
                if *measure == PriorMeasure::Chart && support.is_some() {
                    return Err(invalid(
                        "a chart coordinate is real; a chart-measure block is never truncated"
                            .into(),
                    ));
                }
                match (covariance, precision) {
                    (Some(matrix), None) => check_matrix("covariance", matrix, k)?,
                    (None, Some(matrix)) => check_matrix("precision", matrix, k)?,
                    _ => {
                        return Err(invalid(
                            "give exactly one of `covariance` and `precision`; which one a \
                             matrix is, is never inferred from its numbers"
                                .into(),
                        ))
                    }
                }
                if let Some(w) = precision_multiplier {
                    if !(w.is_finite() && *w > 0.0) {
                        return Err(invalid(format!(
                            "precision_multiplier must be finite and positive, got {w}; no \
                             factor is the declared form of no information"
                        )));
                    }
                }
                Ok(())
            }
            Self::InverseWishart { effects, input, .. } => {
                let q = effects.len();
                if q == 0 {
                    return Err(invalid(
                        "an inverse-Wishart names its unit's effects".into(),
                    ));
                }
                check_matrix(
                    match input {
                        InverseWishartInput::Nwpri { .. } => "omega_p",
                        InverseWishartInput::Mode { .. } => "matrix",
                    },
                    input.matrix(),
                    q,
                )?;
                let df = input.df();
                let qf = q as f64;
                if !df.is_finite() || df <= qf - 1.0 {
                    return Err(invalid(format!(
                        "an inverse-Wishart on a {q} x {q} unit is proper only for df > {}; got \
                         {df}. NONMEM's flat sentinel df = -(q + 1) is not a distribution: \
                         declare a `flat` factor for an improper uniform prior",
                        qf - 1.0
                    )));
                }
                Ok(())
            }
            Self::Flat {
                parameters,
                effects,
                ..
            } => match (parameters.is_empty(), effects.is_empty()) {
                (false, true) | (true, false) => Ok(()),
                _ => Err(invalid(
                    "a flat factor names either `parameters` or one unit's `effects`".into(),
                )),
            },
            Self::Dirichlet { concentration } => {
                if concentration.len() < 2 {
                    return Err(invalid(
                        "a dirichlet names every class of the mixture, at least two".into(),
                    ));
                }
                for (class, alpha) in concentration {
                    positive_finite(&format!("class `{class}`'s concentration"), *alpha)?;
                }
                Ok(())
            }
            Self::OrderedNormal {
                parameters,
                mean,
                sd,
            } => {
                let k = parameters.len();
                if k == 0 {
                    return Err(invalid(
                        "an ordered normal names every threshold of one covariate, in order".into(),
                    ));
                }
                if mean.len() != k || sd.len() != k || mean.iter().any(|m| !m.is_finite()) {
                    return Err(invalid(format!(
                        "an ordered normal over {k} thresholds has {k} finite means and {k} sds"
                    )));
                }
                sd.iter()
                    .try_for_each(|sd| positive_finite("ordered normal sd", *sd))
            }
            Self::LatentLoadings { effects, sd } => {
                if effects.is_empty() {
                    return Err(invalid(
                        "latent loadings name at least one ordinal covariate's effect".into(),
                    ));
                }
                positive_finite("latent loadings sd", *sd)
            }
            Self::NetworkRoughness {
                lines,
                tau,
                weight_sd,
                ..
            } => {
                positive_finite("tau", *tau)?;
                if let Some(sd) = weight_sd {
                    positive_finite("weight_sd", *sd)?;
                }
                if lines.is_empty() {
                    return Err(invalid(
                        "a roughness factor integrates along at least one line".into(),
                    ));
                }
                for (index, line) in lines.iter().enumerate() {
                    if !(line.from.is_finite() && line.to.is_finite() && line.from < line.to) {
                        return Err(invalid(format!(
                            "line {index}: needs finite from < to, got [{}, {}]",
                            line.from, line.to
                        )));
                    }
                    if line.points < 5 || line.points % 2 == 0 {
                        return Err(invalid(format!(
                            "line {index}: composite Simpson needs an odd number of points, at \
                             least 5; got {}",
                            line.points
                        )));
                    }
                    if line.at.contains_key(&line.input) {
                        return Err(invalid(format!(
                            "line {index}: `at` names `{}`, the input the line varies",
                            line.input
                        )));
                    }
                    if let Some((name, value)) = line.at.iter().find(|(_, v)| !v.is_finite()) {
                        return Err(invalid(format!(
                            "line {index}: `at` value of `{name}` is not finite ({value})"
                        )));
                    }
                }
                Ok(())
            }
            Self::RegularizedHorseshoe {
                groups,
                units,
                global,
                local,
                slab,
            } => {
                global.validate("the global scale")?;
                local.validate("the local scale")?;
                slab.validate()?;
                check_groups(groups, units)?;
                if let Some(group) = groups.iter().find(|group| group.weight.is_some()) {
                    return Err(invalid(format!(
                        "group `{}` declares a weight: a regularized horseshoe gives each group \
                         its own local scale and applies no group-size scaling",
                        group.id
                    )));
                }
                Ok(())
            }
            Self::BayesianGroupLasso {
                groups,
                units,
                rate,
            } => {
                rate.validate()?;
                check_groups(groups, units)?;
                for group in groups {
                    if let Some(weight) = group.weight {
                        positive_finite(&format!("group `{}`'s weight", group.id), weight)?;
                    }
                }
                Ok(())
            }
        }
    }
}

/// A shrinkage factor's groups and units, checked without a model: every group named once and
/// non-empty, no coefficient in two groups, every unit positive and of a grouped coefficient.
fn check_groups(
    groups: &[CoefficientGroup],
    units: &std::collections::BTreeMap<String, f64>,
) -> Result<()> {
    if groups.is_empty() {
        return Err(invalid(
            "a shrinkage factor names at least one group".into(),
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut members = std::collections::BTreeSet::new();
    for group in groups {
        if !ids.insert(&group.id) {
            return Err(invalid(format!("group `{}` is declared twice", group.id)));
        }
        if group.parameters.is_empty() {
            return Err(invalid(format!("group `{}` names no parameter", group.id)));
        }
        for parameter in &group.parameters {
            if !members.insert(parameter) {
                return Err(invalid(format!("`{parameter}` is in two groups")));
            }
        }
    }
    for (parameter, unit) in units {
        if !members.contains(parameter) {
            return Err(invalid(format!(
                "a unit is declared for `{parameter}`, which no group names"
            )));
        }
        positive_finite(&format!("`{parameter}`'s unit"), *unit)?;
    }
    Ok(())
}

impl ScalarFamily {
    fn validate(&self, measure: PriorMeasure) -> Result<()> {
        match self {
            Self::Normal { mean, dispersion } => {
                if !mean.is_finite() {
                    return Err(invalid(format!("normal mean must be finite, got {mean}")));
                }
                dispersion.sd(*mean).map(|_| ())
            }
            Self::Lognormal {
                mu,
                sigma,
                median,
                gsd,
            } => {
                if measure == PriorMeasure::Chart {
                    return Err(invalid(
                        "a lognormal is a density on a positive value: natural measure only (on \
                         the log chart it is the normal)"
                            .into(),
                    ));
                }
                self.lognormal_parameters()?;
                let _ = (mu, sigma, median, gsd);
                Ok(())
            }
            Self::StudentT {
                nu,
                location,
                dispersion,
            } => {
                positive_finite("student_t nu", *nu)?;
                if !location.is_finite() {
                    return Err(invalid(format!(
                        "student_t location must be finite, got {location}"
                    )));
                }
                student_t_scale(*nu, dispersion).map(|_| ())
            }
            Self::Beta { alpha, beta } => {
                if measure == PriorMeasure::Chart {
                    return Err(invalid(
                        "a beta is a density on (0, 1): natural measure only".into(),
                    ));
                }
                positive_finite("beta alpha", *alpha)?;
                positive_finite("beta beta", *beta)
            }
            Self::InverseGamma { alpha, beta } => {
                if measure == PriorMeasure::Chart {
                    return Err(invalid(
                        "an inverse-gamma is a density on a positive value: natural measure only"
                            .into(),
                    ));
                }
                positive_finite("inverse_gamma alpha", *alpha)?;
                positive_finite("inverse_gamma beta", *beta)
            }
        }
    }

    /// `(mu, sigma)` of a lognormal on the log scale.
    pub fn lognormal_parameters(&self) -> Result<(f64, f64)> {
        let Self::Lognormal {
            mu,
            sigma,
            median,
            gsd,
        } = self
        else {
            return Err(invalid("not a lognormal".into()));
        };
        match (mu, sigma, median, gsd) {
            (Some(mu), Some(sigma), None, None) => {
                if !mu.is_finite() {
                    return Err(invalid(format!("lognormal mu must be finite, got {mu}")));
                }
                positive_finite("lognormal sigma", *sigma)?;
                Ok((*mu, *sigma))
            }
            (None, None, Some(median), Some(gsd)) => {
                positive_finite("lognormal median", *median)?;
                if !(gsd.is_finite() && *gsd > 1.0) {
                    return Err(invalid(format!(
                        "lognormal gsd (a geometric SD) must be finite and above 1, got {gsd}"
                    )));
                }
                Ok((math::ln(*median), math::ln(*gsd)))
            }
            _ => Err(invalid(
                "a lognormal declares either `mu` and `sigma` (log scale) or `median` and `gsd`, \
                 never natural-scale moments"
                    .into(),
            )),
        }
    }
}

/// A Student-t's scale from its declared dispersion.
pub(crate) fn student_t_scale(nu: f64, dispersion: &StudentTDispersion) -> Result<f64> {
    let scale = match dispersion {
        StudentTDispersion::Scale(scale) => *scale,
        StudentTDispersion::Sd(sd) => {
            if nu <= 2.0 {
                return Err(invalid(format!(
                    "a Student-t with nu = {nu} <= 2 has no standard deviation; declare its \
                     `scale`"
                )));
            }
            sd * ((nu - 2.0) / nu).sqrt()
        }
    };
    positive_finite("student_t scale", scale)?;
    Ok(scale)
}
