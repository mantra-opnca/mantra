//! The two analysis-side artifacts of an aggregation (issue #207,
//! `docs/aggregate-integration.md`): the population description and the request. Neither is part
//! of a model package or of the events, and nothing that changes the estimand is defaulted.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const POPULATION_DESCRIPTION_SCHEMA: &str = "mantra.population-description/v1alpha1";
pub const AGGREGATION_REQUEST_SCHEMA: &str = "mantra.aggregation-request/v1alpha1";

/// The declared population of every arm whose data are reported means.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationDescription {
    pub schema_version: String,
    pub arms: Vec<ArmPopulation>,
}

/// One arm: a subject of the events whose records are aggregate observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArmPopulation {
    /// The arm's subject id in the events. Its dose records and record times are the arm's fixed
    /// design; a covariate the law does not give is read from its own covariate records.
    pub subject: String,
    pub law: CovariateLaw,
    pub provenance: Provenance,
    pub sampling: Sampling,
    /// Required where the arm has more than one record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeated: Option<Repeated>,
    /// Records whose individuals were observed over a window of times.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<ObservationWindow>,
    /// Subjects of the events with individual records who are also counted in this arm's means.
    /// Any entry is refused: the records and the summaries would be counted twice.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_from: Vec<String>,
}

/// The joint law of an arm's covariates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CovariateLaw {
    /// The model reads no covariate the population varies in.
    None,
    MultivariateNormal(NormalLaw),
    /// Rows of covariate values with weights that sum to one.
    Empirical {
        covariates: Vec<String>,
        rows: Vec<EmpiricalRow>,
    },
    /// Weighted components, each a law of its own.
    Mixture {
        components: Vec<MixtureComponent>,
    },
    /// Cells of one categorical covariate, each with a law of the remaining covariates. Cells
    /// are enumerated, never sampled.
    Categorical {
        covariate: String,
        cells: Vec<Cell>,
    },
}

/// A multivariate normal on declared per-covariate scales.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalLaw {
    pub covariates: Vec<ScaledCovariate>,
    /// On each covariate's scale.
    pub mean: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_cholesky: Option<Vec<Vec<f64>>>,
    /// The reported sample mean of the covariates on their scales, for an `estimated` law whose
    /// parameters are coordinates of the fit: scored as `N(mean, covariance / n)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_mean: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScaledCovariate {
    pub id: String,
    pub scale: CovariateScale,
}

/// The scale a covariate is normal on. Never defaulted: moments on one scale say nothing of the
/// other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovariateScale {
    Identity,
    Log,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EmpiricalRow {
    pub values: Vec<f64>,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureComponent {
    pub weight: f64,
    pub law: CovariateLaw,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub level: String,
    pub probability: f64,
    pub law: CovariateLaw,
}

/// Whether the law is the population's or was fitted from a sample of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Provenance {
    Known,
    /// Fitted from `from` (a table, a publication's summary). The request says how its
    /// parameters are then treated.
    Estimated {
        from: String,
    },
}

/// What the arm's sampling variance conditions on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    /// Individuals are draws of the law: their covariates vary between replications of the arm.
    RandomPopulation,
    /// The enrolled individuals' covariates are the law (`empirical`) and are not redrawn.
    FixedRoster,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Repeated {
    /// Every record summarizes the same `n` individuals.
    SameCohort,
}

/// One record's observation times with weights that sum to one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationWindow {
    pub source_row: usize,
    pub times: Vec<f64>,
    pub weights: Vec<f64>,
}

/// How the moments are computed, and how the result is audited and fitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AggregationRequest {
    pub schema_version: String,
    pub method: Method,
    /// The declared summary statistic that holds each record's `n`.
    pub sample_size: String,
    /// The seed of the `rqmc` and `control_variate` scrambles; ignored by every other method.
    #[serde(default)]
    pub seed: u64,
    /// Required where an arm's law is `estimated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_law: Option<EstimatedLaw>,
    /// Required where the plan has a group tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_rule: Option<SharedRule>,
    /// Required where the events hold subjects with individual records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub individual_rule: Option<IndividualRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<Audit>,
    #[serde(default)]
    pub fit: FitSettings,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Method {
    PlugIn,
    TaylorFirst,
    TaylorSecond,
    Analytical,
    /// A tensor rule of `order` nodes in each continuous dimension, refused past `node_budget`
    /// nodes per component.
    GaussHermite {
        order: usize,
        node_budget: usize,
    },
    /// `points` scrambled Sobol' points per component.
    Rqmc {
        points: usize,
    },
    /// The second-order Taylor polynomial in closed form plus the `rqmc` mean of the remainder.
    ControlVariate {
        points: usize,
    },
}

impl Method {
    pub fn name(&self) -> &'static str {
        match self {
            Method::PlugIn => "plug_in",
            Method::TaylorFirst => "taylor_first",
            Method::TaylorSecond => "taylor_second",
            Method::Analytical => "analytical",
            Method::GaussHermite { .. } => "gauss_hermite",
            Method::Rqmc { .. } => "rqmc",
            Method::ControlVariate { .. } => "control_variate",
        }
    }
}

/// How an `estimated` law's parameters are treated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EstimatedLaw {
    /// Held at their declared values: a declared approximation, not population truth.
    PlugIn,
    /// Coordinates of the fit (a single `multivariate_normal` law only).
    Coordinates,
}

/// The rule over each tier's shared effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedRule {
    pub kind: SharedRuleKind,
    /// Gauss-Hermite nodes per shared effect.
    pub order: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SharedRuleKind {
    /// Centred at the integrand's mode and scaled by its curvature there.
    Centred,
    /// Centred on the prior: for the comparison only.
    PriorCentred,
}

/// The rule over an individual subject's own effects: Gauss-Hermite nodes per effect, centred at
/// the subject's conditional mode and scaled by its curvature, at least three. The
/// gradient holds centre and scale, so the one-node Laplace term is not offered: its gradient is
/// the moving centre's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualRule {
    pub order: usize,
}

/// The integration-error audit of the numerical methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Audit {
    /// Independent scrambles (`rqmc`, `control_variate`); at least two.
    #[serde(default)]
    pub replicates: usize,
    /// Read `gauss_hermite`'s error against twice its order.
    #[serde(default)]
    pub doubled_order: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FitSettings {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    /// A stop the trust region does not call converged is one where the Newton decrement is
    /// within this many nats: the gradient holds each rule's scale, so near the optimum it can
    /// differ from the value's by the rule's own error.
    pub decrement_tolerance: f64,
    /// Coordinates held at the package's values, by the names `mantra aggregate check` lists.
    /// Arm means alone do not separate every variance; what a fit holds, it says.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<String>,
}

impl Default for FitSettings {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            gradient_tolerance: 1e-6,
            decrement_tolerance: 1e-5,
            held: Vec::new(),
        }
    }
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

fn unit_sum(weights: &[f64], what: &str) -> Result<()> {
    if weights.is_empty() || weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return Err(invalid(format!("{what}: every weight must be positive")));
    }
    let total: f64 = weights.iter().sum();
    if (total - 1.0).abs() > 1e-9 {
        return Err(invalid(format!("{what}: weights sum to {total}, not one")));
    }
    Ok(())
}

impl NormalLaw {
    /// The lower factor of the law's covariance, from whichever form was declared.
    pub fn lower(&self) -> Result<Vec<Vec<f64>>> {
        let d = self.covariates.len();
        match (&self.covariance, &self.covariance_cholesky) {
            (Some(matrix), None) => {
                if matrix.len() != d || matrix.iter().any(|row| row.len() != d) {
                    return Err(invalid(
                        "multivariate_normal: covariance is not square in its covariates".into(),
                    ));
                }
                mantra_model::cholesky(matrix).map_err(|error| {
                    invalid(format!(
                        "multivariate_normal: covariance is not positive definite ({error})"
                    ))
                })
            }
            (None, Some(lower)) => {
                if lower.len() != d || lower.iter().any(|row| row.len() != d) {
                    return Err(invalid(
                        "multivariate_normal: covariance_cholesky is not square in its covariates"
                            .into(),
                    ));
                }
                for (i, row) in lower.iter().enumerate() {
                    if row[i] <= 0.0 || row[i + 1..].iter().any(|x| *x != 0.0) {
                        return Err(invalid(
                            "multivariate_normal: covariance_cholesky must be lower triangular \
                             with a positive diagonal"
                                .into(),
                        ));
                    }
                }
                Ok(lower.clone())
            }
            _ => Err(invalid(
                "multivariate_normal: give exactly one of covariance and covariance_cholesky"
                    .into(),
            )),
        }
    }
}

impl CovariateLaw {
    /// Every covariate the law gives, refusing one given twice along a path.
    pub fn validate(&self, seen: &BTreeSet<String>) -> Result<BTreeSet<String>> {
        let mut own = BTreeSet::new();
        let take = |id: &String, own: &mut BTreeSet<String>| -> Result<()> {
            if seen.contains(id) || !own.insert(id.clone()) {
                return Err(invalid(format!("covariate '{id}' is given twice by a law")));
            }
            Ok(())
        };
        match self {
            CovariateLaw::None => {}
            CovariateLaw::MultivariateNormal(law) => {
                if law.covariates.is_empty() || law.mean.len() != law.covariates.len() {
                    return Err(invalid(
                        "multivariate_normal: one mean per covariate, at least one covariate"
                            .into(),
                    ));
                }
                for covariate in &law.covariates {
                    take(&covariate.id, &mut own)?;
                }
                law.lower()?;
                if let Some(reported) = &law.reported_mean {
                    if reported.len() != law.covariates.len() {
                        return Err(invalid(
                            "multivariate_normal: one reported_mean per covariate".into(),
                        ));
                    }
                }
            }
            CovariateLaw::Empirical { covariates, rows } => {
                for id in covariates {
                    take(id, &mut own)?;
                }
                if rows.iter().any(|row| row.values.len() != covariates.len()) {
                    return Err(invalid(
                        "empirical: one value per covariate in every row".into(),
                    ));
                }
                let weights: Vec<f64> = rows.iter().map(|row| row.weight).collect();
                unit_sum(&weights, "empirical")?;
            }
            CovariateLaw::Mixture { components } => {
                let weights: Vec<f64> = components.iter().map(|c| c.weight).collect();
                unit_sum(&weights, "mixture")?;
                let mut given: Option<BTreeSet<String>> = None;
                for component in components {
                    let ids = component.law.validate(seen)?;
                    if given.as_ref().is_some_and(|first| *first != ids) {
                        return Err(invalid(
                            "mixture: every component must give the same covariates".into(),
                        ));
                    }
                    given = Some(ids);
                }
                own = given.unwrap_or_default();
            }
            CovariateLaw::Categorical { covariate, cells } => {
                take(covariate, &mut own)?;
                let probabilities: Vec<f64> = cells.iter().map(|c| c.probability).collect();
                unit_sum(&probabilities, "categorical")?;
                let mut levels = BTreeSet::new();
                let mut path = seen.clone();
                path.insert(covariate.clone());
                let mut given: Option<BTreeSet<String>> = None;
                for cell in cells {
                    if !levels.insert(cell.level.clone()) {
                        return Err(invalid(format!(
                            "categorical: level '{}' is given twice",
                            cell.level
                        )));
                    }
                    let ids = cell.law.validate(&path)?;
                    if given.as_ref().is_some_and(|first| *first != ids) {
                        return Err(invalid(
                            "categorical: every cell must give the same covariates".into(),
                        ));
                    }
                    given = Some(ids);
                }
                own.extend(given.unwrap_or_default());
            }
        }
        Ok(own)
    }
}

impl PopulationDescription {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != POPULATION_DESCRIPTION_SCHEMA {
            return Err(invalid(format!(
                "population description: schema_version must be {POPULATION_DESCRIPTION_SCHEMA}"
            )));
        }
        let mut subjects = BTreeSet::new();
        for arm in &self.arms {
            if !subjects.insert(arm.subject.clone()) {
                return Err(invalid(format!("arm '{}' is described twice", arm.subject)));
            }
            let context = |error: MantraError| invalid(format!("arm '{}': {error}", arm.subject));
            arm.law.validate(&BTreeSet::new()).map_err(context)?;
            if arm.sampling == Sampling::FixedRoster
                && !matches!(arm.law, CovariateLaw::Empirical { .. })
            {
                return Err(invalid(format!(
                    "arm '{}': sampling fixed_roster needs an empirical law, the roster itself",
                    arm.subject
                )));
            }
            if !arm.derived_from.is_empty() {
                return Err(invalid(format!(
                    "arm '{}': its means are derived from subjects with individual records ({}); \
                     scoring both would count those participants twice",
                    arm.subject,
                    arm.derived_from.join(", ")
                )));
            }
            let mut rows = BTreeSet::new();
            for window in &arm.windows {
                if !rows.insert(window.source_row) {
                    return Err(invalid(format!(
                        "arm '{}': two windows for source row {}",
                        arm.subject, window.source_row
                    )));
                }
                if window.times.len() != window.weights.len() {
                    return Err(invalid(format!(
                        "arm '{}': a window needs one weight per time",
                        arm.subject
                    )));
                }
                unit_sum(&window.weights, "window").map_err(context)?;
            }
        }
        Ok(())
    }

    pub fn arm(&self, subject: &str) -> Option<&ArmPopulation> {
        self.arms.iter().find(|arm| arm.subject == subject)
    }
}

impl AggregationRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != AGGREGATION_REQUEST_SCHEMA {
            return Err(invalid(format!(
                "aggregation request: schema_version must be {AGGREGATION_REQUEST_SCHEMA}"
            )));
        }
        match self.method {
            Method::GaussHermite { order, node_budget } => {
                if order == 0 || node_budget == 0 {
                    return Err(invalid(
                        "gauss_hermite: order and node_budget must be positive".into(),
                    ));
                }
            }
            Method::Rqmc { points } | Method::ControlVariate { points } => {
                if points < 2 {
                    return Err(invalid(format!(
                        "{}: at least two points",
                        self.method.name()
                    )));
                }
            }
            Method::PlugIn | Method::TaylorFirst | Method::TaylorSecond | Method::Analytical => {}
        }
        if let Some(rule) = self.shared_rule {
            if rule.order < 3 {
                return Err(invalid(
                    "shared_rule: order must be at least 3; the gradient holds each rule at its \
                     centre, which is the integral's gradient only where the rule resolves the \
                     integrand"
                        .into(),
                ));
            }
        }
        if let Some(rule) = self.individual_rule {
            if rule.order < 3 {
                return Err(invalid(
                    "individual_rule: order must be at least 3; one node held at its centre is \
                     not the Laplace term, whose gradient moves the centre"
                        .into(),
                ));
            }
        }
        if let Some(audit) = self.audit {
            let randomized = matches!(
                self.method,
                Method::Rqmc { .. } | Method::ControlVariate { .. }
            );
            if randomized && audit.replicates < 2 {
                return Err(invalid(
                    "audit: at least two replicates to read a randomized method's error".into(),
                ));
            }
        }
        Ok(())
    }
}
