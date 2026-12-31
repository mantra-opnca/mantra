//! The subject-surface bank (`mantra.postre-bank/v1alpha1`, `docs/postre.md` section 5).
//!
//! Every design point is one plan with the bank's axes moved and everything else held at the base
//! fit, evaluated through the production population evaluator with each subject's search seeded
//! from its base-fit mode. A point never reads another point, so the bank is the same bit for bit
//! at every thread count. Every `(design id, subject)` has exactly one entry: a value, a named
//! failure, or a value whose search stopped short (kept and marked, never interpolated as if it
//! had converged).

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{canonical_hash, scenario_fingerprint, SegmentedPopulation};
use mantra_engine::occasion_population::{OccasionPopulationEvaluation, OccasionSubjectOutcome};
use mantra_engine::prior_whitened_curvature::{
    occasion_block_curvatures, single_level_block_curvatures, BlockAuditVerdict,
};
use mantra_engine::{
    evaluate_population_with_predicted_seed, PopulationEvaluation, SubjectEvaluation,
};
use mantra_exec::reduce::Accumulator;
use mantra_fit::fitted_modes::FittedModes;
use mantra_model::chart_coordinate::{
    find_coordinate, labels_of, ChartBlock, ChartCoordinate, ChartLaw, CoordinateTarget,
};
use mantra_model::{ExecutableModelPlan, ModelPackage, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::base_fit::{evaluate, BaseFit, Evaluation, Seeds};
use crate::request::{BankDesign, PointSequence, PostreRequest};
use crate::MATURITY;

pub const POSTRE_BANK_SCHEMA: &str = "mantra.postre-bank/v1alpha1";

/// The approximation every subject term of this release is.
pub const BANK_APPROXIMATION: &str = mantra_model::quadrature::LAPLACE_CONTINUOUS_NAME;

/// What a bank is a bank of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankPins {
    /// The semantic hash of the package with the base fit's estimates written in.
    pub fitted_package_semantic_hash: String,
    /// The fingerprint of the compiled population (`mantra_data::scenario_fingerprint`).
    pub population_fingerprint: String,
    /// The canonical SHA-256 of the base fit result.
    pub fit_digest: String,
    /// The canonical SHA-256 of the runtime policy with its thread and lane counts removed,
    /// which never change a value.
    pub runtime_policy_digest: String,
    /// The canonical SHA-256 of the request's bank section, augmentation removed.
    pub design_digest: String,
    pub approximation: String,
}

/// What a bank axis moves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AxisKind {
    /// An individual parameter's population location: what a covariate term moves per subject.
    #[default]
    Location,
    /// A coordinate every subject shares (a fixed effect that is not a location axis, a residual
    /// parameter, an Omega log-Cholesky entry): moved for all subjects at once.
    Shared,
}

impl AxisKind {
    pub fn is_location(&self) -> bool {
        *self == AxisKind::Location
    }
}

/// One bank axis: a population chart coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankAxis {
    #[serde(default, skip_serializing_if = "AxisKind::is_location")]
    pub kind: AxisKind,
    /// The parameter (a shared Omega entry: its coordinate label).
    pub population: String,
    /// What the axis moves, by the id the model declares; none in a bank written before issue
    /// #507.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<CoordinateTarget>,
    /// How the coordinate stands to a natural value: its parameter's domain, with its limits, or
    /// its part of a covariance factor. None in a bank written before issue #511.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub law: Option<ChartLaw>,
    /// The individual parameter whose population location it is; none for a shared axis.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub individual_parameter: String,
    /// Its random effect; none for a parameter that carries none (a fixed location, proved by
    /// `mantra_model::mu_reference::fixed_location`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    /// On a population mixture (issue #367): the other classes' population parameters of the same
    /// individual parameter, which this axis moves by the same step on the chart. A covariate map
    /// moves the individual parameter whichever class the subject is in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub moves_with: Vec<String>,
    /// The chart coordinate's label (`log_CL`, ...).
    pub coordinate: String,
    /// The chart the effect enters on, from the mu-reference (`identity`, `log`, `shifted_log`,
    /// `logit`, `reflected_log`); a shared axis's coordinate chart (`log_cholesky_diagonal`,
    /// `log_cholesky_lower`, or its domain's).
    pub chart: String,
    /// The base fit's value of the coordinate.
    pub base: f64,
}

impl BankAxis {
    /// The shared axis of a fixed effect, a residual parameter or an Omega entry.
    pub fn shared(coordinate: &ChartCoordinate, base: f64) -> Self {
        let chart = match coordinate.law {
            ChartLaw::Domain(ParameterDomain::Real) => "identity",
            ChartLaw::Domain(ParameterDomain::Positive) => "log",
            ChartLaw::Domain(ParameterDomain::Nonnegative) => "sqrt",
            ChartLaw::Domain(ParameterDomain::Bounded { .. }) => "logit",
            ChartLaw::Domain(ParameterDomain::GreaterThan { .. }) => "log_shifted",
            ChartLaw::Domain(ParameterDomain::LessThan { .. }) => "log_reflected",
            ChartLaw::LogStandardDeviation | ChartLaw::LogFactorDiagonal => "log_cholesky_diagonal",
            ChartLaw::FactorEntry => "log_cholesky_lower",
            ChartLaw::LogGap | ChartLaw::LogWeightRatio => coordinate.chart_name(),
        };
        Self {
            kind: AxisKind::Shared,
            population: match &coordinate.target {
                CoordinateTarget::Parameter { id } => id.0.clone(),
                _ => coordinate.label.clone(),
            },
            target: Some(coordinate.target.clone()),
            law: Some(coordinate.law),
            individual_parameter: String::new(),
            effect: None,
            moves_with: Vec::new(),
            coordinate: coordinate.label.clone(),
            chart: chart.into(),
            base,
        }
    }

    /// The axis as a coordinate of the base fit's chart; none in a bank whose axes do not say
    /// what they move.
    pub fn chart_coordinate(&self) -> Option<ChartCoordinate> {
        Some(ChartCoordinate {
            target: self.target.clone()?,
            law: self.law?,
            label: self.coordinate.clone(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointRole {
    /// The base fit's estimate: always design id 0.
    Anchor,
    /// A training scramble's point.
    Core,
    /// A diagnostic scramble's point, held out of every surface's tuning.
    Diagnostic,
    /// An appended point (`augmentation`).
    Augmentation,
}

/// A subject whose search at a point did not end on its gradient criterion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowSearch {
    pub subject: usize,
    pub iterations: usize,
    /// `unconverged` or `noise_floor`.
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowFailure {
    pub subject: usize,
    pub reason: String,
}

/// A subject whose conditional Hessian the audit names at a point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowFlag {
    pub subject: usize,
    /// `nearly_singular`, `not_positive_definite` or `not_audited`.
    pub verdict: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_eigenvalue: Option<f64>,
    /// The mixture class whose conditional Hessian it is; none on a plan with no mixture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
}

/// The population mixture a bank's subject terms are marginalized over (issue #367): each term is
/// `-ln sum_k w_k exp(-nll_ik)`, the weights held at the base fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankMixture {
    pub mixture: String,
    pub classes: Vec<String>,
    /// Each class's mixing weight, in the classes' order.
    pub weights: Vec<f64>,
}

/// One design point and every subject's term at it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankPoint {
    pub design_id: usize,
    pub role: PointRole,
    /// The scramble (a Sobol' replicate key) the point is from; none for the anchor and declared
    /// augmentation points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scramble: Option<usize>,
    /// Its index in its scramble's sequence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence_index: Option<u64>,
    /// Chart coordinates, one per axis.
    pub coordinates: Vec<f64>,
    /// Why no subject could be evaluated here (the plan would not compile at this point, say);
    /// every subject then counts as failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    /// Each subject's Laplace negative log-likelihood, in bank subject order; `null` for a failed
    /// subject. The subject term is `D_i = 2 nll_i`.
    pub nll: Vec<Option<f64>>,
    /// On a population mixture, each class's own Laplace term of each subject: a row per class in
    /// the bank's `mixture` order, `null` for a failed subject or a class it cannot be in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_nll: Vec<Vec<Option<f64>>>,
    /// The population evaluator's own objective here, when every subject was evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<RowFailure>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stopped_short: Vec<RowSearch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<RowFlag>,
    /// Mode-search iterations over every subject here.
    pub iterations: usize,
}

/// The checks every bank carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankChecks {
    pub fit_objective: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_difference: Option<f64>,
    pub anchor_tolerance: f64,
    /// The largest relative difference between a point's canonical sum of subject terms and its
    /// population objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciliation_max_relative: Option<f64>,
    pub reconciliation_tolerance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_start: Option<ColdStartControl>,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
}

/// The first points evaluated again with no warm start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColdStartControl {
    pub points: usize,
    /// The largest `|nll_seeded - nll_cold|` over the subjects both evaluated.
    pub max_nll_difference: f64,
    /// Subjects evaluated one way and failed the other.
    pub status_disagreements: usize,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankTotals {
    pub points: usize,
    pub failed_points: usize,
    pub subject_evaluations: usize,
    pub failed_rows: usize,
    pub stopped_short_rows: usize,
    pub flagged_rows: usize,
    pub iterations: usize,
}

/// What building the bank cost. Machine fields, outside the digest.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankCost {
    pub wall_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurfaceBank {
    pub schema_version: String,
    pub maturity: String,
    pub pins: BankPins,
    pub axes: Vec<BankAxis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture: Option<BankMixture>,
    /// Every free fixed-effect coordinate of the base fit, axes included, by label: what each
    /// point holds where it does not move an axis.
    pub held_fixed_coordinates: Vec<(String, f64)>,
    /// What is held at the base fit at every point, stated with every bank.
    pub limitations: Vec<String>,
    pub subjects: Vec<String>,
    /// Records by state over the population.
    pub record_states: BTreeMap<String, usize>,
    pub design: BankDesign,
    pub seed: u64,
    /// The lower-triangular scaling of the covariance design (rows by axis), or the box's widths
    /// on the diagonal.
    pub scaling: Vec<Vec<f64>>,
    /// The box a `sobol_mode_box` design resolved to from the base fit's conditional modes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub design_box: Option<DesignBox>,
    /// The parent bank's digest, for an augmented bank: its points are this bank's first points,
    /// unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    pub points: Vec<BankPoint>,
    pub totals: BankTotals,
    pub checks: BankChecks,
    /// The canonical SHA-256 of this document with `digest` and `cost` removed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    #[serde(default)]
    pub cost: BankCost,
}

/// A box of chart coordinates, one limit per axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignBox {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl SurfaceBank {
    /// The box a box design places its points on (declared, or resolved from the modes); `None`
    /// for the covariance design.
    pub fn declared_box(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        // A resolved box (a mode box, or a box with shared axes appended) is the one placed.
        if let Some(resolved) = &self.design_box {
            return Some((resolved.lower.clone(), resolved.upper.clone()));
        }
        match &self.design {
            BankDesign::SobolBox { lower, upper, .. } => Some((lower.clone(), upper.clone())),
            BankDesign::SobolModeBox { .. } => self
                .design_box
                .as_ref()
                .map(|b| (b.lower.clone(), b.upper.clone())),
            BankDesign::SobolCovariance { .. } | BankDesign::ImportanceDraws { .. } => None,
        }
    }
}

/// What a bank is built from.
pub struct BankInputs<'a> {
    /// The package the base fit was fitted from.
    pub package: &'a ModelPackage,
    /// The qualified base fit: single-level, or with occasion-level effects for a surface bank.
    pub fit: BaseFit<'a>,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    /// The bank an augmentation appends to.
    pub parent: Option<&'a SurfaceBank>,
}

/// The base plan, its axes and the base fit's modes.
struct Base {
    plan: ExecutableModelPlan,
    free_ids: Vec<String>,
    free_labels: Vec<String>,
    free_coordinates: Vec<f64>,
    /// Each location axis's positions among the free fixed coordinates: its own, then those it
    /// moves by the same step (`BankAxis::moves_with`).
    axis_positions: Vec<Vec<usize>>,
    /// The plan's whole population chart (`mantra_fit::geometric_uncertainty::coordinates_of`)
    /// and each axis's position in it, where the bank has shared axes.
    chart: Option<(Vec<f64>, Vec<usize>)>,
    axes: Vec<BankAxis>,
    seeds: Seeds,
    /// The plan has occasion-level effects, and takes the occasion-aware evaluator.
    occasion: bool,
    fitted_hash: String,
}

fn refuse<T>(message: impl Into<String>) -> Result<T> {
    Err(MantraError::Validation(message.into()))
}

/// The base fit must be a qualified `LaplaceContinuous` fit with no prior.
pub(crate) fn qualify(fit: BaseFit<'_>) -> Result<()> {
    let problems = fit.problems();
    if problems.is_empty() {
        Ok(())
    } else {
        refuse(format!(
            "a bank needs a qualified base fit (docs/postre.md section 5): {}",
            problems.join("; ")
        ))
    }
}

/// The base fit's plan, refused unless the fit is qualified and the plan single-level or with
/// occasion effects, and no FREM block, with the fitted package's semantic hash.
pub(crate) fn fitted_plan(inputs: &BankInputs<'_>) -> Result<(ExecutableModelPlan, String)> {
    qualify(inputs.fit)?;
    fitted_plan_of(inputs)
}

/// Refuses a population mixture where a bank of draws or the exact backend is asked for: `what`
/// reads one conditional distribution a subject, and a mixture has one a class (issue #367).
pub(crate) fn refuse_mixture(plan: &ExecutableModelPlan, what: &str) -> Result<()> {
    if plan.population_mixture.is_some() {
        return refuse(format!(
            "{what} does not read a population mixture, whose subjects have one conditional \
             distribution a class; a subject-surface bank does (docs/postre.md section 5, issue \
             #367)"
        ));
    }
    Ok(())
}

/// The same plan of a fit that need not be qualified: what a structure read from the fit alone
/// needs (its axes and subjects), where no subject term is banked.
pub(crate) fn fitted_plan_of(inputs: &BankInputs<'_>) -> Result<(ExecutableModelPlan, String)> {
    let fit = inputs.fit;
    mantra_fit::uncertainty::validate_fit_structure(
        &inputs.package.scientific_model,
        fit.model(),
        fit.held(),
    )?;
    let mut fitted = inputs.package.clone();
    fitted.scientific_model = fit.model().clone();
    let fitted_hash = fitted.semantic_hash()?;
    let plan = mantra_fit::uncertainty::compile_with_held(&fitted, fit.held(), inputs.population)?;
    let structure = mantra_engine::latent_structure(&plan, "mantra postre bank")?;
    use mantra_engine::LatentStructure as Structure;
    match (structure, fit) {
        (Structure::SingleLevel, BaseFit::SingleLevel(_))
        | (Structure::Occasion, BaseFit::Occasion(_)) => {}
        (Structure::SingleLevel | Structure::Occasion, _) => {
            return refuse(format!(
                "the base fit is not a fit of this plan's latent structure, {structure:?}"
            ))
        }
        (Structure::Group | Structure::GroupChain | Structure::GroupOccasion, _) => {
            return refuse(format!(
                "a bank reads single-level and occasion-level plans; this plan is {structure:?}: \
                 the subjects of a group share its effects, so the likelihood has a term a group \
                 and none a subject, and a covariate map would need the group's term at every \
                 combination of its subjects' locations (docs/postre.md section 5, issue #367)"
            ))
        }
        (Structure::SegmentedOccasion, _) => {
            return refuse(
                "a bank does not read a segmented plan, whose subject term is a sum over the \
                 segmentations its request admits, each with its own number of occasion effects \
                 (docs/postre.md section 5, issue #367)",
            )
        }
    }
    if plan.frem().is_some() {
        return refuse(
            "a bank does not read a FREM plan, whose covariates already move the individual \
             parameters through the joint covariance: a covariate map beside it would count them \
             twice (docs/postre.md section 5, issue #367)",
        );
    }
    Ok((plan, fitted_hash))
}

/// What a location axis is: the individual parameter whose population location `axis` is, its
/// random effect (none for a fixed location) and the chart the effect enters on (the shared
/// `covariate_search::axes::locate_axis`).
pub(crate) fn locate_axis(
    plan: &ExecutableModelPlan,
    axis: &str,
) -> Result<(String, Option<String>, String)> {
    let located = mantra_screening::covariate_search::axes::locate_axis(plan, axis)?;
    let chart = located.chart_name();
    Ok((located.individual_parameter, located.effect, chart))
}

fn json_error(error: serde_json::Error) -> MantraError {
    MantraError::Validation(format!(
        "the fitted model could not be read by class: {error}"
    ))
}

/// `expression` (as written) with every choice between mixture classes made for `class`.
fn in_class(expression: &mut serde_json::Value, class: &str) {
    if let serde_json::Value::Object(node) = expression {
        let names = |node: &serde_json::Map<String, serde_json::Value>, key: &str| {
            node.get(key).and_then(|v| v.as_str()).map(|v| v == class)
        };
        let holds = match node.get("op").and_then(|op| op.as_str()) {
            Some("mixture_select") => names(node, "class"),
            Some("mixture_condition") => {
                names(node, "equal_to").or_else(|| names(node, "not_equal_to").map(|is| !is))
            }
            _ => None,
        };
        if let Some(holds) = holds {
            let mut taken = node
                .remove(if holds { "then" } else { "otherwise" })
                .unwrap_or_default();
            in_class(&mut taken, class);
            *expression = taken;
            return;
        }
    }
    match expression {
        serde_json::Value::Object(node) => node.values_mut().for_each(|v| in_class(v, class)),
        serde_json::Value::Array(items) => items.iter_mut().for_each(|v| in_class(v, class)),
        _ => {}
    }
}

/// Each class's own plan: the package with every choice between classes made for it. What a class
/// proves about its individual parameters' locations is read from it, and nothing is evaluated.
fn class_plans(
    inputs: &BankInputs<'_>,
    plan: &ExecutableModelPlan,
) -> Result<Vec<ExecutableModelPlan>> {
    let Some(mixture) = &plan.population_mixture else {
        return Ok(Vec::new());
    };
    if inputs.fit.model().population_mixture.is_none() {
        return refuse(
            "a bank does not read a Gauss-Hermite cohort, whose classes are quadrature nodes of a \
             random effect: bank the model with that effect continuous (docs/postre.md section 5)",
        );
    }
    let written = serde_json::to_value(inputs.fit.model()).map_err(json_error)?;
    mixture
        .classes
        .iter()
        .map(|class| {
            let mut model = written.clone();
            in_class(&mut model, &class.id.0);
            if let Some(model) = model.as_object_mut() {
                model.remove("population_mixture");
            }
            let mut package = inputs.package.clone();
            package.scientific_model = serde_json::from_value(model).map_err(json_error)?;
            package.compile()
        })
        .collect()
}

/// What an axis is on a mixture: the individual parameter it locates in the classes that read
/// it, and the population parameters that locate the same one in the other classes. Refused by
/// name where some class has no such location on the same effect and chart.
fn locate_in_classes(
    classes: &[ExecutableModelPlan],
    axis: &str,
) -> Result<(String, Option<String>, String, Vec<String>)> {
    let mut found = None;
    let mut first_error = None;
    for class in classes {
        match locate_axis(class, axis) {
            Ok(located) => {
                found = Some(located);
                break;
            }
            Err(error) => first_error = first_error.or(Some(error)),
        }
    }
    let Some((parameter, effect, chart)) = found else {
        return Err(first_error.expect("a mixture has classes"));
    };
    let mut moves_with: Vec<String> = Vec::new();
    for class in classes {
        let here = mantra_screening::covariate_search::axes::located_axes(class)
            .into_iter()
            .find(|l| l.individual_parameter == parameter)
            .filter(|l| l.effect == effect && l.chart_name() == chart);
        let Some(here) = here else {
            return refuse(format!(
                "axis_not_in_every_class: `{axis}` locates `{parameter}` in one class of the \
                 mixture, and another class has no population location of it on the same effect \
                 and chart, so a covariate map does not move every class alike"
            ));
        };
        if here.population != axis && !moves_with.contains(&here.population) {
            moves_with.push(here.population);
        }
    }
    Ok((parameter, effect, chart, moves_with))
}

fn base(inputs: &BankInputs<'_>, request: &PostreRequest) -> Result<Base> {
    let fit = inputs.fit;
    let (plan, fitted_hash) = fitted_plan(inputs)?;
    let classes = class_plans(inputs, &plan)?;
    if !classes.is_empty() && request.bank.shared.is_some() {
        return refuse(
            "a bank of a population mixture has no shared axes: the mixing weights are nuisance \
             coordinates too, and no method on a bank estimates them (docs/postre.md section 5)",
        );
    }
    let occasion = matches!(fit, BaseFit::Occasion(_));
    if occasion && request.bank.shared.is_some() {
        return refuse(
            "a bank of an occasion-level fit has no shared axes: the chart they are placed on \
             holds no occasion covariance, which would stay at the base fit unsaid \
             (docs/postre.md section 5, issue #367)",
        );
    }
    // Where occasion effects are, an axis's location is proved with them at zero.
    let located = if occasion {
        Some(crate::base_fit::without_occasion_effects(
            inputs.package,
            fit.model(),
        )?)
    } else {
        None
    };
    let free_ids: Vec<String> = plan
        .free_fixed_parameter_ids()
        .into_iter()
        .map(|id| id.0)
        .collect();
    let free_chart = plan.chart_coordinates(&[ChartBlock::Fixed]);
    let free_labels = labels_of(&free_chart);
    let free_coordinates = plan.free_fixed_coordinates();
    let mut axis_positions = Vec::new();
    let mut axes = Vec::new();
    for axis in &request.bank.axes {
        let (individual_parameter, effect, chart, moves_with) = if classes.is_empty() {
            let (parameter, effect, chart) = locate_axis(located.as_ref().unwrap_or(&plan), axis)?;
            (parameter, effect, chart, Vec::new())
        } else {
            locate_in_classes(&classes, axis)?
        };
        let positions = std::iter::once(axis)
            .chain(&moves_with)
            .map(|id| {
                free_ids.iter().position(|free| free == id).ok_or_else(|| {
                    MantraError::Validation(format!(
                        "axis_held: `{id}` is not a free fixed effect of the base fit"
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        if let Some(taken) = axis_positions
            .iter()
            .position(|other: &Vec<usize>| other.iter().any(|p| positions.contains(p)))
        {
            return refuse(format!(
                "axis_moves_another: `{axis}` and `{}` move the same individual parameter",
                request.bank.axes[taken]
            ));
        }
        let position = positions[0];
        axis_positions.push(positions);
        axes.push(BankAxis {
            kind: AxisKind::Location,
            population: axis.clone(),
            individual_parameter,
            effect,
            moves_with,
            target: Some(free_chart[position].target.clone()),
            law: Some(free_chart[position].law),
            coordinate: free_labels[position].clone(),
            chart,
            base: free_coordinates[position],
        });
    }
    let chart = match &request.bank.shared {
        None => None,
        Some(shared) => Some(shared_axes(&plan, shared, &mut axes)?),
    };
    let seeds = fit.seeds(inputs.population);
    Ok(Base {
        plan,
        free_ids,
        free_labels,
        free_coordinates,
        axis_positions,
        chart,
        axes,
        seeds,
        occasion,
        fitted_hash,
    })
}

/// Appends the shared axes to `axes` and returns the plan's whole chart with every axis's
/// position in it.
fn shared_axes(
    plan: &ExecutableModelPlan,
    shared: &crate::request::SharedAxes,
    axes: &mut Vec<BankAxis>,
) -> Result<(Vec<f64>, Vec<usize>)> {
    let chart = mantra_fit::geometric_uncertainty::chart_coordinates_of(plan);
    let values = mantra_fit::geometric_uncertainty::coordinates_of(plan)?;
    if chart.len() != values.len() {
        return refuse(format!(
            "the plan's chart has {} coordinates and {} values",
            chart.len(),
            values.len()
        ));
    }
    let find = |target: &CoordinateTarget| find_coordinate(SHARED, &chart, Some(plan), target);
    let mut positions = Vec::new();
    for axis in axes.iter() {
        let target = axis.target.as_ref().expect("an axis this build placed");
        positions.push(find(target)?);
    }
    let chosen: Vec<usize> = match &shared.coordinates {
        crate::request::SharedSelection::All => (0..chart.len())
            .filter(|k| !positions.contains(k))
            .collect(),
        crate::request::SharedSelection::Named { targets } => {
            let mut chosen = Vec::new();
            for target in targets {
                let k = find(target)?;
                if positions.contains(&k) {
                    return refuse(format!(
                        "shared_axis_is_location: {} is already a location axis",
                        chart[k].target
                    ));
                }
                if chosen.contains(&k) {
                    return refuse(format!("shared axis {} is named twice", chart[k].target));
                }
                chosen.push(k);
            }
            chosen
        }
    };
    for limit in &shared.limits {
        let k = find(&limit.target)?;
        if !chosen.contains(&k) {
            return refuse(format!(
                "the shared axes declare limits for {}, which is not a shared axis",
                chart[k].target
            ));
        }
    }
    let supported = plan.free_fixed_parameter_ids().len()
        + plan.free_residual_parameter_ids().len()
        + plan.omega_free_coordinate_entries().len();
    for k in chosen {
        if k >= supported {
            return refuse(format!(
                "shared_axis_unsupported: {} is neither a fixed effect, a residual parameter nor \
                 an Omega entry",
                chart[k].target
            ));
        }
        axes.push(BankAxis::shared(&chart[k], values[k]));
        positions.push(k);
    }
    Ok((values, positions))
}

/// The reader a refusal of a shared axis names.
const SHARED: &str = "bank.shared";

/// `plan` with the population chart coordinates in `coordinates` moved and every other one where
/// it is: how a shared axis is written into any plan of the base fit's chart, a candidate's
/// included (its extra coefficients are further fixed effects).
pub fn with_chart_coordinates(
    plan: &ExecutableModelPlan,
    coordinates: &[(CoordinateTarget, f64)],
) -> Result<ExecutableModelPlan> {
    let chart = mantra_fit::geometric_uncertainty::chart_coordinates_of(plan);
    let mut values = mantra_fit::geometric_uncertainty::coordinates_of(plan)?;
    for (target, value) in coordinates {
        let Some(k) = chart.iter().position(|c| c.is_same_place(target)) else {
            return refuse(format!(
                "{target} is not a coordinate of the plan's chart ({})",
                labels_of(&chart).join(", ")
            ));
        };
        values[k] = *value;
    }
    mantra_fit::geometric_uncertainty::apply_coordinates_of(plan, &values)
}

/// Where `axis` stands in the base fit's coordinate summary, whose entries are the plan's chart
/// in order.
fn summary_index(base: &Base, reported: &[String], axis: &BankAxis) -> Result<usize> {
    let chart = mantra_fit::geometric_uncertainty::chart_coordinates_of(&base.plan);
    if labels_of(&chart) != reported {
        return refuse(format!(
            "the base fit's coordinate covariance is of other coordinates than the plan's chart: \
             {reported:?}"
        ));
    }
    let target = axis.target.as_ref().expect("an axis this build placed");
    find_coordinate(
        "the base fit's covariance",
        &chart,
        Some(&base.plan),
        target,
    )
}

/// The covariance design's scaling: the Cholesky factor of the base fit's coordinate covariance
/// restricted to the axes.
fn covariance_scaling(fit: BaseFit<'_>, base: &Base) -> Result<Vec<Vec<f64>>> {
    let summary = fit
        .coordinate_summary()
        .expect("qualified fit has a report");
    let Some(covariance) = &summary.covariance else {
        return refuse("the base fit's uncertainty report has no coordinate covariance");
    };
    let mut indices = Vec::new();
    for axis in &base.axes {
        indices.push(summary_index(base, &summary.parameters, axis)?);
    }
    let restricted: Vec<Vec<f64>> = indices
        .iter()
        .map(|&i| indices.iter().map(|&j| covariance[i][j]).collect())
        .collect();
    mantra_model::cholesky(&restricted).map_err(|error| {
        MantraError::Validation(format!(
            "the base fit's covariance over the axes is not positive definite: {error}"
        ))
    })
}

/// The mode box: on each axis, the range of `base + eta_i` over the base fit's conditional modes,
/// each side widened by `margin` times its width. A covariate map moves a subject's location by
/// what its mode absorbed at the base fit, so this is where the subjects' surfaces are read; the
/// coordinate covariance only measures the population location's uncertainty.
fn mode_box(
    fit: BaseFit<'_>,
    base: &Base,
    margin: f64,
    fixed_half_widths: &BTreeMap<String, f64>,
) -> Result<DesignBox> {
    let effects: Vec<&str> = base.plan.eta_ids.iter().map(|id| id.0.as_str()).collect();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for axis in base.axes.iter().filter(|axis| axis.kind.is_location()) {
        // A parameter with no random effect has no modes: its declared half-width about the base.
        let Some(effect) = &axis.effect else {
            let Some(width) = fixed_half_widths.get(&axis.population) else {
                return refuse(format!(
                    "the mode box needs `fixed_axis_half_widths` for `{}`, whose parameter `{}` \
                     carries no subject-level random effect and so no modes to span",
                    axis.population, axis.individual_parameter
                ));
            };
            lower.push(axis.base - width);
            upper.push(axis.base + width);
            continue;
        };
        let Some(k) = effects.iter().position(|e| e == effect) else {
            return refuse(format!(
                "the mode box needs the axis `{}`'s effect `{effect}` among the plan's effects \
                 {effects:?}",
                axis.population
            ));
        };
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (subject, mode) in fit.subject_modes() {
            let Some(eta) = mode.get(k) else {
                return refuse(format!(
                    "subject {} has no conditional mode for `{effect}` in the base fit",
                    subject.0
                ));
            };
            lo = lo.min(axis.base + eta);
            hi = hi.max(axis.base + eta);
        }
        let width = hi - lo;
        if !(width.is_finite() && width > 0.0) {
            return refuse(format!(
                "the base fit's conditional modes do not spread along `{}`'s effect `{effect}`, \
                 so a mode box has no width there",
                axis.population
            ));
        }
        lower.push(lo - margin * width);
        upper.push(hi + margin * width);
    }
    Ok(DesignBox { lower, upper })
}

/// The shared axes' limits for a box design: declared, or the base value plus and minus the
/// declared multiple of the base fit's standard error, an Omega diagonal coordinate reaching down
/// at least as far as the declared share of explained variance takes it.
fn shared_limits(
    fit: BaseFit<'_>,
    base: &Base,
    shared: &crate::request::SharedAxes,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let summary = fit
        .coordinate_summary()
        .expect("qualified fit has a report");
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for axis in base.axes.iter().filter(|axis| !axis.kind.is_location()) {
        let coordinate = axis.chart_coordinate().expect("an axis this build placed");
        let declared = shared
            .limits
            .iter()
            .find(|limit| coordinate.is_named_by(&limit.target));
        if let Some(limit) = declared {
            let [lo, hi] = limit.range.both_sides(&coordinate, axis.base)?;
            if !(lo < axis.base && axis.base < hi) {
                return refuse(format!(
                    "the shared axis {}'s declared limits [{lo}, {hi}] do not contain its base \
                     value {}",
                    coordinate.describe(),
                    axis.base
                ));
            }
            lower.push(lo);
            upper.push(hi);
            continue;
        }
        let k = summary_index(base, &summary.parameters, axis)?;
        let se = summary
            .covariance
            .as_ref()
            .map(|c| c[k][k].sqrt())
            .filter(|se| se.is_finite() && *se > 0.0);
        let Some(se) = se else {
            return refuse(format!(
                "the base fit has no positive standard error for {}, so the shared axis needs \
                 declared limits",
                coordinate.describe()
            ));
        };
        let half = shared.standard_errors * se;
        let mut lo = axis.base - half;
        if matches!(
            coordinate.law,
            ChartLaw::LogStandardDeviation | ChartLaw::LogFactorDiagonal
        ) {
            lo = lo.min(axis.base + 0.5 * mantra_types::math::ln(1.0 - shared.explained_variance));
        }
        lower.push(lo);
        upper.push(axis.base + half);
    }
    Ok((lower, upper))
}

/// A planned point before it is evaluated.
#[derive(Clone)]
struct Planned {
    role: PointRole,
    scramble: Option<usize>,
    sequence_index: Option<u64>,
    coordinates: Vec<f64>,
}

/// `n` points of the unit cube `[0, 1)^dims` from `sequence`, keyed by `(seed, scramble)`.
pub fn unit_points(
    sequence: PointSequence,
    dims: usize,
    seed: u64,
    scramble: u64,
    n: usize,
) -> Result<Vec<Vec<f64>>> {
    match sequence {
        PointSequence::Sobol => {
            let sobol = mantra_engine::sobol::ScrambledSobol::new(dims, seed, scramble, true)
                .map_err(MantraError::Validation)?;
            Ok((0..n as u64).map(|k| sobol.point(k)).collect())
        }
        PointSequence::LatinHypercube => {
            let mut points = vec![vec![0.0; dims]; n];
            for a in 0..dims {
                let mut rng = mantra_engine::KeyedRng::new(
                    seed,
                    Some("postre-latin-hypercube"),
                    scramble as usize,
                    "axis",
                    &a.to_string(),
                );
                let mut strata: Vec<usize> = (0..n).collect();
                for k in (1..n).rev() {
                    let j = ((rng.sample_uniform() * (k + 1) as f64) as usize).min(k);
                    strata.swap(k, j);
                }
                for (k, point) in points.iter_mut().enumerate() {
                    // Strictly inside the stratum, so a normal quantile of it is finite.
                    let u = rng.sample_uniform().clamp(1e-12, 1.0 - 1e-12);
                    point[a] = (strata[k] as f64 + u) / n as f64;
                }
            }
            Ok(points)
        }
    }
}

fn sobol_points(
    design: &BankDesign,
    seed: u64,
    scramble_range: std::ops::Range<usize>,
    training_scrambles: usize,
    anchor: &[f64],
    scaling: &[Vec<f64>],
    role_override: Option<PointRole>,
) -> Result<Vec<Planned>> {
    let dims = anchor.len();
    let per = design.points_per_scramble();
    let mut points = Vec::new();
    for scramble in scramble_range {
        let units = unit_points(design.sequence(), dims, seed, scramble as u64, per)?;
        for (index, u) in units.into_iter().enumerate() {
            let index = index as u64;
            let coordinates = match design {
                BankDesign::SobolCovariance { inflation, .. } => {
                    let normal: Vec<f64> = u
                        .iter()
                        .map(|p| mantra_engine::diagnostics::refined_standard_normal_quantile(*p))
                        .collect();
                    (0..dims)
                        .map(|a| {
                            let shift: f64 =
                                (0..=a).map(|b| scaling[a][b] * normal[b]).sum::<f64>();
                            anchor[a] + inflation * shift
                        })
                        .collect()
                }
                BankDesign::SobolBox { lower, upper, .. } => (0..dims)
                    .map(|a| lower[a] + u[a] * (upper[a] - lower[a]))
                    .collect(),
                BankDesign::SobolModeBox { .. } => {
                    return refuse("a mode box is resolved to a box before its points are placed")
                }
                BankDesign::ImportanceDraws { .. } => {
                    return refuse("a draw bank places its draws per subject")
                }
            };
            let role = role_override.unwrap_or(if scramble < training_scrambles {
                PointRole::Core
            } else {
                PointRole::Diagnostic
            });
            points.push(Planned {
                role,
                scramble: Some(scramble),
                sequence_index: Some(index),
                coordinates,
            });
        }
    }
    Ok(points)
}

fn subject_index(subjects: &[SubjectId]) -> BTreeMap<&SubjectId, usize> {
    subjects.iter().enumerate().map(|(i, s)| (s, i)).collect()
}

/// What every point of one bank is evaluated against.
struct PointContext<'a> {
    base: &'a Base,
    subjects: &'a [SubjectId],
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    flag_below: f64,
}

/// The population's terms under `plan`, each search started from the base fit's mode of its
/// subject, or of each of its classes under a mixture.
pub(crate) fn evaluate_from_modes(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    seeds: Option<&FittedModes>,
) -> Result<PopulationEvaluation> {
    policy.generic_ode_solver.tolerances.validate()?;
    evaluate_population_with_predicted_seed(
        plan,
        population,
        policy,
        seeds.map(|s| &s.subjects),
        None,
        seeds.map(|s| &s.classes),
    )
}

/// The points planned, in order; the first takes `first_id`. Where a back end is installed their
/// mode searches run together, over every point's subjects (issue #480).
fn evaluate_points(
    context: &PointContext<'_>,
    planned: &[Planned],
    first_id: usize,
    seeded: bool,
) -> Result<Vec<BankPoint>> {
    let seeds = seeded.then_some(&context.base.seeds);
    let (population, policy) = (context.population, context.policy);
    let axis = mantra_exec::Axis::Point;
    // A mixture's classes and a subject's occasions are searched one by one, whatever is installed.
    let alone = context.base.occasion || context.base.plan.population_mixture.is_some();
    if alone || !mantra_engine::ode_batch::is_installed() {
        return mantra_exec::map_outer(axis, policy.num_threads, planned.len(), |k| {
            let evaluation = moved(context.base, &planned[k]).and_then(|plan| {
                evaluate(&plan, population, policy, context.base.occasion, seeds)
                    .map(|evaluation| (plan, evaluation))
            });
            point_of(context, &planned[k], first_id + k, evaluation)
        });
    }
    let mut points = Vec::with_capacity(planned.len());
    // A turn's plans are held at once.
    for turn in planned.chunks(1 << 8) {
        let plans: Vec<_> = turn.iter().map(|of| moved(context.base, of)).collect();
        let placed: Vec<_> = plans
            .iter()
            .flatten()
            .map(|plan| {
                (
                    plan,
                    seeds.and_then(Seeds::single_level).map(|s| &s.subjects),
                )
            })
            .collect();
        let evaluations =
            mantra_engine::evaluate_populations_together(&placed, population, policy)?;
        let mut evaluations = evaluations.into_iter();
        let evaluated: Vec<_> = plans
            .into_iter()
            .map(|plan| {
                let evaluation = plan.and_then(|plan| {
                    let evaluation = evaluations.next().expect("one evaluation a plan")?;
                    Ok((plan, Evaluation::SingleLevel(evaluation)))
                });
                std::sync::Mutex::new(Some(evaluation))
            })
            .collect();
        let first = first_id + points.len();
        points.extend(mantra_exec::map_outer(
            axis,
            policy.num_threads,
            turn.len(),
            |k| {
                let evaluation = evaluated[k].lock().expect("a point").take();
                point_of(
                    context,
                    &turn[k],
                    first + k,
                    evaluation.expect("one a point"),
                )
            },
        )?);
    }
    Ok(points)
}

/// The plan at a planned point.
fn moved(base: &Base, planned: &Planned) -> Result<ExecutableModelPlan> {
    match &base.chart {
        // Shared axes: the whole population chart, every axis written at its position.
        Some((chart, positions)) => {
            let mut coordinates = chart.clone();
            for (axis, position) in positions.iter().enumerate() {
                coordinates[*position] = planned.coordinates[axis];
            }
            mantra_fit::geometric_uncertainty::apply_coordinates_of(&base.plan, &coordinates)
        }
        None => {
            let mut coordinates = base.free_coordinates.clone();
            for (axis, positions) in base.axis_positions.iter().enumerate() {
                let step = planned.coordinates[axis] - base.axes[axis].base;
                for &position in &positions[1..] {
                    coordinates[position] += step;
                }
                coordinates[positions[0]] = planned.coordinates[axis];
            }
            base.plan.with_free_fixed_coordinates(&coordinates)
        }
    }
}

/// One point's evaluation, in bank subject order.
fn point_of(
    context: &PointContext<'_>,
    planned: &Planned,
    design_id: usize,
    evaluation: Result<(ExecutableModelPlan, Evaluation)>,
) -> BankPoint {
    let PointContext {
        subjects,
        population,
        policy,
        flag_below,
        ..
    } = *context;
    let mut point = BankPoint {
        design_id,
        role: planned.role,
        scramble: planned.scramble,
        sequence_index: planned.sequence_index,
        coordinates: planned.coordinates.clone(),
        failure: None,
        nll: vec![None; subjects.len()],
        class_nll: Vec::new(),
        population_objective: None,
        failures: Vec::new(),
        stopped_short: Vec::new(),
        flags: Vec::new(),
        iterations: 0,
    };
    let (plan, evaluation) = match evaluation {
        Ok(pair) => pair,
        Err(error) => {
            point.failure = Some(error.to_string());
            point.failures = (0..subjects.len())
                .map(|subject| RowFailure {
                    subject,
                    reason: "the point could not be evaluated".into(),
                })
                .collect();
            return point;
        }
    };
    fill_point(
        &mut point,
        &plan,
        &evaluation,
        subjects,
        population,
        policy,
        flag_below,
    );
    point
}

/// A single-level evaluation's terms, searches and failures, by class where there is a mixture.
fn fill_single_level(
    point: &mut BankPoint,
    plan: &ExecutableModelPlan,
    evaluation: &PopulationEvaluation,
    index: &BTreeMap<&SubjectId, usize>,
) {
    let classes = plan.population_mixture.as_ref().map(|m| &m.classes);
    point.class_nll = vec![vec![None; index.len()]; classes.map_or(0, Vec::len)];
    for subject in &evaluation.subjects {
        let i = index[&subject.subject];
        point.nll[i] = Some(subject.laplace_nll);
        // A mixture's subject is as many searches as it has classes, and its term reads them all.
        let searches: Vec<&SubjectEvaluation> = match &subject.mixture {
            Some(mixture) => mixture.classes.iter().map(|c| &c.evaluation).collect(),
            None => vec![subject],
        };
        for class in subject.mixture.iter().flat_map(|m| &m.classes) {
            let k = classes.and_then(|all| all.iter().position(|c| c.id == class.class));
            if let Some(k) = k {
                point.class_nll[k][i] = Some(class.evaluation.laplace_nll);
            }
        }
        let iterations: usize = searches.iter().map(|search| search.iterations).sum();
        point.iterations += iterations;
        let unconverged = searches.iter().any(|search| !search.converged);
        if unconverged || searches.iter().any(|search| search.stopped_at_noise_floor) {
            point.stopped_short.push(RowSearch {
                subject: i,
                iterations,
                status: if unconverged {
                    "unconverged".into()
                } else {
                    "noise_floor".into()
                },
            });
        }
    }
    for failure in &evaluation.failures {
        point.failures.push(RowFailure {
            subject: index[&failure.subject],
            reason: failure.message.clone(),
        });
    }
}

/// The same of an evaluation with occasions, whose search is one over all a subject's effects.
fn fill_occasion(
    point: &mut BankPoint,
    evaluation: &OccasionPopulationEvaluation,
    index: &BTreeMap<&SubjectId, usize>,
) {
    for outcome in &evaluation.subjects {
        match outcome {
            OccasionSubjectOutcome::Evaluated(subject) => {
                let i = index[&subject.subject];
                point.nll[i] = Some(subject.laplace_nll);
                point.iterations += subject.iterations;
                if !subject.converged {
                    point.stopped_short.push(RowSearch {
                        subject: i,
                        iterations: subject.iterations,
                        status: "unconverged".into(),
                    });
                }
            }
            OccasionSubjectOutcome::Failed(failure) => point.failures.push(RowFailure {
                subject: index[&failure.subject],
                reason: failure.message.clone(),
            }),
        }
    }
}

fn fill_point(
    point: &mut BankPoint,
    plan: &ExecutableModelPlan,
    evaluation: &Evaluation,
    subjects: &[SubjectId],
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    flag_below: f64,
) {
    let index = subject_index(subjects);
    let (objective, blocks) = match evaluation {
        Evaluation::SingleLevel(evaluation) => {
            fill_single_level(point, plan, evaluation, &index);
            (
                evaluation.objective,
                single_level_block_curvatures(plan, population, policy, evaluation),
            )
        }
        Evaluation::Occasion(evaluation) => {
            fill_occasion(point, evaluation, &index);
            (
                evaluation.objective,
                occasion_block_curvatures(plan, population, evaluation, policy.generic_ode_solver),
            )
        }
    };
    // A subject the evaluator neither evaluated nor named is a failure too.
    let named: BTreeSet<usize> = point
        .failures
        .iter()
        .map(|failure| failure.subject)
        .collect();
    for (i, value) in point.nll.iter().enumerate() {
        if value.is_none() && !named.contains(&i) {
            point.failures.push(RowFailure {
                subject: i,
                reason: "the evaluation did not report this subject".into(),
            });
        }
    }
    point.failures.sort_by_key(|failure| failure.subject);
    point.stopped_short.sort_by_key(|row| row.subject);
    if point.failures.is_empty() {
        point.population_objective = objective;
    }
    for block in blocks {
        let Some(&i) = index.get(&SubjectId(block.block.clone())) else {
            continue;
        };
        let (verdict, smallest) = match block.verdict(flag_below) {
            BlockAuditVerdict::Clear(_) => continue,
            BlockAuditVerdict::NearlySingular(curvature) => (
                "nearly_singular",
                curvature.curvature.eigenvalues.first().copied(),
            ),
            BlockAuditVerdict::NotPositiveDefinite(_) => ("not_positive_definite", None),
            BlockAuditVerdict::NotAudited { .. } => ("not_audited", None),
        };
        point.flags.push(RowFlag {
            subject: i,
            verdict: verdict.into(),
            smallest_eigenvalue: smallest,
            class: block.class.as_ref().map(|label| label.class.clone()),
        });
    }
    point.flags.sort_by_key(|flag| flag.subject);
}

fn policy_digest(policy: &RuntimePolicy) -> Result<String> {
    let mut stripped = policy.clone();
    stripped.num_threads = None;
    stripped.lanes = None;
    canonical_hash(&stripped)
}

/// The canonical digest of a bank: the document with `digest` and `cost` removed.
pub fn bank_digest(bank: &SurfaceBank) -> Result<String> {
    let mut stripped = bank.clone();
    stripped.digest = None;
    stripped.cost = BankCost::default();
    canonical_hash(&stripped)
}

/// The canonical sum of a point's subject terms, in bank subject order, as the evaluator sums
/// them.
fn canonical_sum(point: &BankPoint, policy: &RuntimePolicy) -> Option<f64> {
    let mut accumulator = Accumulator::scalar(policy.execution.reduction());
    for value in &point.nll {
        accumulator.add(&(*value)?);
    }
    Some(accumulator.finish())
}

/// Builds a bank (or appends to `inputs.parent`) under `request`.
pub fn build_bank(inputs: &BankInputs<'_>, request: &PostreRequest) -> Result<SurfaceBank> {
    request.validate()?;
    if request.bank.is_individual() {
        return refuse(
            "an `importance_draws` design is a draw bank \
             (`mantra_postre::individual::build_individual_bank`)",
        );
    }
    let started = std::time::Instant::now();
    let bank_request = &request.bank;
    let base = base(inputs, request)?;
    let fit = inputs.fit;
    // A failed subject stays in the bank as a named failure, never aborts the point.
    let mut policy = inputs.policy.clone();
    policy.capture_subject_failures = true;
    let subjects: Vec<SubjectId> = {
        let mut ids: Vec<SubjectId> = inputs
            .population
            .subjects
            .iter()
            .map(|subject| subject.subject.clone())
            .collect();
        ids.sort();
        ids
    };
    let anchor: Vec<f64> = base.axes.iter().map(|axis| axis.base).collect();
    // A mode box resolves to a box once, from the base fit, and places its points as one.
    // A box design's shared axes take the shared rule's limits after the location axes'.
    let mut design_box = match &bank_request.design {
        BankDesign::SobolModeBox {
            margin,
            fixed_axis_half_widths,
            ..
        } => Some(mode_box(fit, &base, *margin, fixed_axis_half_widths)?),
        BankDesign::SobolBox { lower, upper, .. } if bank_request.shared.is_some() => {
            Some(DesignBox {
                lower: lower.clone(),
                upper: upper.clone(),
            })
        }
        _ => None,
    };
    if let (Some(shared), Some(resolved)) = (&bank_request.shared, design_box.as_mut()) {
        let (lower, upper) = shared_limits(fit, &base, shared)?;
        resolved.lower.extend(lower);
        resolved.upper.extend(upper);
    }
    let dimension = base.axes.len();
    bank_request.check_trend_over(dimension)?;
    if let Some(augmentation) = &bank_request.augmentation {
        if augmentation.points.iter().any(|p| p.len() != dimension) {
            return refuse(format!(
                "an augmentation point gives one chart coordinate per axis: {dimension} here \
                 (location axes, then shared ones)"
            ));
        }
    }
    let placement = match (&bank_request.design, &design_box) {
        (
            BankDesign::SobolModeBox {
                points_per_scramble,
                scrambles,
                diagnostic_scrambles,
                sequence,
                ..
            }
            | BankDesign::SobolBox {
                points_per_scramble,
                scrambles,
                diagnostic_scrambles,
                sequence,
                ..
            },
            Some(resolved),
        ) => BankDesign::SobolBox {
            points_per_scramble: *points_per_scramble,
            scrambles: *scrambles,
            diagnostic_scrambles: *diagnostic_scrambles,
            lower: resolved.lower.clone(),
            upper: resolved.upper.clone(),
            sequence: *sequence,
        },
        (design, _) => design.clone(),
    };
    let scaling = match &placement {
        BankDesign::SobolCovariance { .. } => covariance_scaling(fit, &base)?,
        BankDesign::SobolModeBox { .. } => unreachable!("a mode box is placed as a box"),
        BankDesign::ImportanceDraws { .. } => unreachable!("refused above"),
        BankDesign::SobolBox { lower, upper, .. } => (0..anchor.len())
            .map(|a| {
                (0..anchor.len())
                    .map(|b| if a == b { upper[a] - lower[a] } else { 0.0 })
                    .collect()
            })
            .collect(),
    };
    let mut design_request = bank_request.clone();
    design_request.augmentation = None;
    let pins = BankPins {
        fitted_package_semantic_hash: base.fitted_hash.clone(),
        population_fingerprint: scenario_fingerprint(inputs.population)?,
        fit_digest: fit.digest()?,
        runtime_policy_digest: policy_digest(inputs.policy)?,
        design_digest: canonical_hash(&design_request)?,
        approximation: BANK_APPROXIMATION.into(),
    };
    let (training, diagnostic) = bank_request.design.scrambles();
    let (mut points, planned): (Vec<BankPoint>, Vec<Planned>) = match inputs.parent {
        None => {
            if bank_request.augmentation.is_some() {
                return refuse("an augmentation needs a parent bank (`--parent`)");
            }
            let mut planned = vec![Planned {
                role: PointRole::Anchor,
                scramble: None,
                sequence_index: None,
                coordinates: anchor.clone(),
            }];
            planned.extend(sobol_points(
                &placement,
                bank_request.seed,
                0..training + diagnostic,
                training,
                &anchor,
                &scaling,
                None,
            )?);
            (Vec::new(), planned)
        }
        Some(parent) => {
            if parent.pins != pins {
                return refuse(
                    "an augmentation appends to a bank of the same fitted package, population, \
                     fit, runtime policy and design; the parent's pins differ",
                );
            }
            if parent.digest.as_deref() != Some(bank_digest(parent)?.as_str()) {
                return refuse("the parent bank's digest does not match its content");
            }
            let Some(augmentation) = &bank_request.augmentation else {
                return refuse("a bank with a parent needs an `augmentation`");
            };
            let first_scramble = parent
                .points
                .iter()
                .filter_map(|point| point.scramble)
                .max()
                .map_or(0, |max| max + 1);
            let mut planned = sobol_points(
                &placement,
                bank_request.seed,
                first_scramble..first_scramble + augmentation.scrambles,
                usize::MAX,
                &anchor,
                &scaling,
                Some(PointRole::Augmentation),
            )?;
            planned.extend(augmentation.points.iter().map(|coordinates| Planned {
                role: PointRole::Augmentation,
                scramble: None,
                sequence_index: None,
                coordinates: coordinates.clone(),
            }));
            (parent.points.clone(), planned)
        }
    };
    let first_id = points.len();
    let context = PointContext {
        base: &base,
        subjects: &subjects,
        population: inputs.population,
        policy: &policy,
        flag_below: bank_request.conditional_hessian_flag_below,
    };
    let evaluated = evaluate_points(&context, &planned, first_id, true)?;
    points.extend(evaluated);

    // Cold-start control: the first points again with no seed.
    let cold_count = bank_request.cold_start_control_points.min(planned.len());
    let cold_start = if cold_count > 0 {
        let cold = evaluate_points(&context, &planned[..cold_count], first_id, false)?;
        let mut max_difference = 0.0_f64;
        let mut disagreements = 0;
        for (seeded, cold) in points[first_id..first_id + cold_count].iter().zip(&cold) {
            for (a, b) in seeded.nll.iter().zip(&cold.nll) {
                match (a, b) {
                    (Some(a), Some(b)) => max_difference = max_difference.max((a - b).abs()),
                    (None, None) => {}
                    _ => disagreements += 1,
                }
            }
        }
        Some(ColdStartControl {
            points: cold_count,
            max_nll_difference: max_difference,
            status_disagreements: disagreements,
        })
    } else {
        None
    };

    let mut record_states = BTreeMap::new();
    if let BaseFit::Occasion(_) = fit {
        // An occasion-level evaluation keeps no predictions: the events' own states, dose and
        // covariate records apart.
        for event in inputs.population.subjects.iter().flat_map(|s| &s.events) {
            let state = mantra_data::event_state(&event.event);
            if ["observed", "censored", "aggregate", "missing", "excluded"].contains(&state) {
                *record_states.entry(state.to_owned()).or_insert(0) += 1;
            }
        }
    }
    let single_level = match fit {
        BaseFit::SingleLevel(fit) => fit.population_evaluation.subjects.as_slice(),
        BaseFit::Occasion(_) => &[],
    };
    for subject in single_level {
        for prediction in &subject.predictions {
            let state = serde_json::to_value(prediction.record_state)
                .ok()
                .and_then(|value| {
                    value.as_str().map(str::to_owned).or_else(|| {
                        value
                            .get("kind")
                            .and_then(|k| k.as_str())
                            .map(str::to_owned)
                    })
                })
                .unwrap_or_else(|| "unknown".into());
            *record_states.entry(state).or_insert(0) += 1;
        }
    }
    let mut bank = SurfaceBank {
        schema_version: POSTRE_BANK_SCHEMA.into(),
        maturity: MATURITY.into(),
        pins,
        axes: base.axes.clone(),
        mixture: base.plan.population_mixture.as_ref().map(|m| BankMixture {
            mixture: m.id.0.clone(),
            classes: m.classes.iter().map(|c| c.id.0.clone()).collect(),
            weights: m.weights.values().to_vec(),
        }),
        held_fixed_coordinates: base
            .free_labels
            .iter()
            .cloned()
            .zip(base.free_coordinates.iter().copied())
            .collect(),
        limitations: vec![
            if base.chart.is_some() {
                format!(
                    "Every population coordinate that is not an axis is held at the base fit at \
                     every point; the shared axes ({}) move for every subject at once and are \
                     re-estimated beside the covariate effects (docs/postre.md section 4).",
                    base.axes
                        .iter()
                        .filter(|axis| !axis.kind.is_location())
                        .map(|axis| axis.coordinate.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                "Omega, Sigma and every fixed effect that is not an axis are held at the base fit \
                 at every point: a candidate's reduced unexplained variability is not represented \
                 (docs/postre.md section 4)."
                    .into()
            },
            format!(
                "Each subject term is {BANK_APPROXIMATION} at the point; a sum of them is the \
                 base model's Laplace objective with only the axes moved."
            ),
        ]
        .into_iter()
        .chain(base.occasion.then(|| {
            "The occasion covariance is held at the base fit too, and an axis moves its individual \
             parameter on every occasion of a subject alike: a covariate that changes between \
             occasions has no axis (docs/postre.md section 5)."
                .to_owned()
        }))
        .chain(base.plan.population_mixture.as_ref().map(|_| {
            "Each subject term is marginalized over the mixture's classes at the base fit's mixing \
             weights, held like Omega and Sigma, and an axis moves its individual parameter in \
             every class (docs/postre.md section 5)."
                .to_owned()
        }))
        .collect(),
        subjects: subjects.iter().map(|subject| subject.0.clone()).collect(),
        record_states,
        design: bank_request.design.clone(),
        seed: bank_request.seed,
        scaling,
        design_box,
        parent: inputs.parent.and_then(|parent| parent.digest.clone()),
        points,
        totals: BankTotals::default(),
        checks: BankChecks {
            fit_objective: fit.objective(),
            anchor_objective: None,
            anchor_difference: None,
            anchor_tolerance: bank_request.tolerances.anchor_abs,
            reconciliation_max_relative: None,
            reconciliation_tolerance: bank_request.tolerances.reconciliation_rel,
            cold_start,
            passed: false,
            problems: Vec::new(),
        },
        digest: None,
        cost: BankCost::default(),
    };
    let _ = &base.free_ids;
    bank.totals = totals(&bank);
    bank.checks = checks(&bank, &policy);
    bank.digest = Some(bank_digest(&bank)?);
    bank.cost.wall_seconds = started.elapsed().as_secs_f64();
    Ok(bank)
}

pub(crate) fn totals(bank: &SurfaceBank) -> BankTotals {
    let mut totals = BankTotals {
        points: bank.points.len(),
        ..BankTotals::default()
    };
    for point in &bank.points {
        totals.failed_points += usize::from(point.failure.is_some());
        totals.subject_evaluations += bank.subjects.len();
        totals.failed_rows += point.failures.len();
        totals.stopped_short_rows += point.stopped_short.len();
        // A subject flagged in two classes is one row.
        let flagged: BTreeSet<usize> = point.flags.iter().map(|flag| flag.subject).collect();
        totals.flagged_rows += flagged.len();
        totals.iterations += point.iterations;
    }
    totals
}

/// Rebuilds a bank's checks from its points alone.
fn checks(bank: &SurfaceBank, policy: &RuntimePolicy) -> BankChecks {
    let mut checks = bank.checks.clone();
    checks.problems.clear();
    let anchor = bank
        .points
        .first()
        .filter(|point| point.role == PointRole::Anchor);
    checks.anchor_objective = anchor.and_then(|point| point.population_objective);
    checks.anchor_difference = checks
        .anchor_objective
        .map(|objective| objective - checks.fit_objective);
    match checks.anchor_difference {
        None => checks
            .problems
            .push("the anchor has no population objective".into()),
        Some(difference) if difference.abs() > checks.anchor_tolerance => {
            checks.problems.push(format!(
                "the anchor's objective differs from the base fit's by {difference:e} nats, \
                 beyond {:e}",
                checks.anchor_tolerance
            ))
        }
        Some(_) => {}
    }
    let mut worst: Option<f64> = None;
    for point in &bank.points {
        let (Some(objective), Some(sum)) =
            (point.population_objective, canonical_sum(point, policy))
        else {
            continue;
        };
        let relative = (sum - objective).abs() / objective.abs().max(1.0);
        worst = Some(worst.map_or(relative, |w: f64| w.max(relative)));
    }
    checks.reconciliation_max_relative = worst;
    if worst.is_some_and(|w| w > checks.reconciliation_tolerance) {
        checks.problems.push(format!(
            "a point's canonical sum of subject terms differs from its population objective by \
             {:e} relative, beyond {:e}",
            worst.unwrap(),
            checks.reconciliation_tolerance
        ));
    }
    if let Some(cold) = &checks.cold_start {
        if cold.status_disagreements > 0 {
            checks.problems.push(format!(
                "{} subject(s) were evaluated with a warm start and failed without one, or the \
                 reverse",
                cold.status_disagreements
            ));
        }
    }
    checks.passed = checks.problems.is_empty();
    checks
}

/// Where a point's subject terms are not its class terms marginalized at the bank's weights.
fn mixture_problems(bank: &SurfaceBank, k: usize, point: &BankPoint) -> Vec<String> {
    let Some(mixture) = &bank.mixture else {
        return if point.class_nll.is_empty() {
            Vec::new()
        } else {
            vec![format!("point {k} has class terms and the bank no mixture")]
        };
    };
    if point.failure.is_some() && point.class_nll.is_empty() {
        return Vec::new();
    }
    if point.class_nll.len() != mixture.classes.len()
        || mixture.weights.len() != mixture.classes.len()
        || point
            .class_nll
            .iter()
            .any(|row| row.len() != point.nll.len())
    {
        return vec![format!(
            "point {k} does not have one term per class and subject"
        )];
    }
    let mut problems = Vec::new();
    for (i, value) in point.nll.iter().enumerate() {
        let terms: Vec<f64> = point
            .class_nll
            .iter()
            .zip(&mixture.weights)
            .filter_map(|(row, weight)| Some(mantra_types::math::ln(*weight) - row[i]?))
            .collect();
        let agrees = match value {
            None => terms.is_empty(),
            Some(value) => {
                let marginal = -mantra_types::math::log_sum_exp(&terms);
                (marginal - value).abs()
                    <= bank.checks.reconciliation_tolerance * value.abs().max(1.0)
            }
        };
        if !agrees {
            problems.push(format!(
                "point {k}, subject {i}: the term is not its class terms marginalized at the \
                 mixing weights"
            ));
        }
    }
    problems
}

/// What `mantra postre check` finds in a bank file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BankCheckReport {
    pub schema_version: String,
    pub digest_matches: bool,
    pub structure_problems: Vec<String>,
    pub checks: BankChecks,
    pub totals: BankTotals,
    pub passed: bool,
}

pub const POSTRE_BANK_CHECK_SCHEMA: &str = "mantra.postre-bank-check/v1alpha1";

/// Re-derives every check of a bank from its file: the digest, one entry per `(design id,
/// subject)`, contiguous design ids from an anchor, the totals, the anchor and reconciliation
/// checks, and, with `parent`, that the parent's points are this bank's first points unchanged.
pub fn check_bank(
    bank: &SurfaceBank,
    parent: Option<&SurfaceBank>,
    policy: &RuntimePolicy,
) -> Result<BankCheckReport> {
    let mut problems = Vec::new();
    if bank.schema_version != POSTRE_BANK_SCHEMA {
        problems.push(format!(
            "schema {} is not {POSTRE_BANK_SCHEMA}",
            bank.schema_version
        ));
    }
    let digest_matches = bank.digest.as_deref() == Some(bank_digest(bank)?.as_str());
    if !digest_matches {
        problems.push("the digest does not match the content".into());
    }
    match bank.points.first() {
        Some(point) if point.role == PointRole::Anchor => {
            let base: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
            if point.coordinates != base {
                problems.push("the anchor is not at the axes' base values".into());
            }
        }
        _ => problems.push("design id 0 is not the anchor".into()),
    }
    for (k, point) in bank.points.iter().enumerate() {
        if point.design_id != k {
            problems.push(format!("design ids are not contiguous at position {k}"));
        }
        if point.coordinates.len() != bank.axes.len() {
            problems.push(format!("point {k} has the wrong dimension"));
        }
        if point.nll.len() != bank.subjects.len() {
            problems.push(format!("point {k} does not have one entry per subject"));
            continue;
        }
        let failed: BTreeSet<usize> = point.failures.iter().map(|f| f.subject).collect();
        if failed.len() != point.failures.len() {
            problems.push(format!("point {k} names a failed subject twice"));
        }
        for (i, value) in point.nll.iter().enumerate() {
            match (value, failed.contains(&i)) {
                (Some(v), false) if v.is_finite() => {}
                (None, true) => {}
                _ => problems.push(format!(
                    "point {k}, subject {i}: not exactly one of a finite value or a named failure"
                )),
            }
        }
        problems.extend(mixture_problems(bank, k, point));
    }
    if let Some(parent) = parent {
        if bank.parent.as_deref() != parent.digest.as_deref() {
            problems.push("the bank does not name this parent".into());
        }
        if bank.points.len() < parent.points.len()
            || bank.points[..parent.points.len()] != parent.points[..]
        {
            problems.push("the parent's points are not this bank's first points unchanged".into());
        }
    }
    let totals = totals(bank);
    if totals != bank.totals {
        problems.push("the recorded totals are not the points' totals".into());
    }
    let checks = checks(bank, policy);
    if checks != bank.checks {
        problems.push("the recorded checks are not what the points give".into());
    }
    let passed = problems.is_empty() && checks.passed;
    Ok(BankCheckReport {
        schema_version: POSTRE_BANK_CHECK_SCHEMA.into(),
        digest_matches,
        structure_problems: problems,
        checks,
        totals,
        passed,
    })
}
