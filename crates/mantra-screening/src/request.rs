//! The `mantra.screening-request/v1alpha1` contract (issue #50): what a screening enumerates,
//! which evidence it gathers, under which named objective and operators, and by which versioned
//! policy it decides. It is an analysis request: separate from the model package, the data
//! binding, the decision policy's own thresholds (declared here, never defaulted) and the runtime
//! policy (referenced, never embedded in the request's identity).

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::TransformOperation;
use mantra_data::DoseAdministration;
use mantra_fit::{
    FitConfig, FixedEffectMetric, LatentCoordinates, OptimizerKind, ParameterUncertaintyRequest,
    StoppingPolicy,
};
use mantra_geometry::GeometryRequest;
use mantra_identifiability::{AssessmentMode, IdentifiabilityRequest, OperatorSpec};
use mantra_model::composition::document::ModelComposition;
use mantra_model::{MarginalApproximation, ModelPackage};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::catalog::{Catalog, BASE_MECHANISM};

pub const SCREENING_REQUEST_SCHEMA: &str = "mantra.screening-request/v1alpha1";
/// The id of the decision policy; `PolicySpec::version` selects one of `POLICY_VERSIONS`
/// (`docs/model-screening.md`, "The policy").
pub const POLICY_ID: &str = "population_screening_policy";
/// The policy versions this build implements: 1 (gates, margin, separation), 2 (the same with
/// the nested-parsimony, uninformed-extension and whole-class rules) and 3 (version 2 with the
/// first-order marginal-law separation in place of the eta-zero one, and an extension within the
/// margin of its subset that the marginal laws separate from it kept as a competitor), 4
/// (version 3 with its stability arms read by a declared rule, `StabilityArmRule`) and 5 (version
/// 4 with an extension ahead of its subset by a declared band, short of the margin, kept as a
/// competitor, `PolicySpec::nested_extension_band`, and a gated extension separated from its
/// subset never read as uninformed support) and 6 (version 5 with a subset preferred over a
/// nested extension only where the parameters the extension adds are shown negligible,
/// `PolicySpec::extension_equivalence`).
pub const POLICY_VERSIONS: [u32; 6] = [1, 2, 3, 4, 5, 6];
/// The newest implemented version.
pub const LATEST_POLICY_VERSION: u32 = 6;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScreeningRequest {
    pub schema_version: String,
    /// The package and data binding the screening starts from, pinned by hash.
    pub base: BaseDeclaration,
    /// The mechanism catalog the proposals are drawn from, pinned by id and version.
    pub catalog: CatalogReference,
    /// The proposals, per axis. The declared order is the enumeration order.
    pub proposals: Proposals,
    pub search: SearchPlan,
    pub local_geometry: LocalGeometrySpec,
    pub population_geometry: PopulationGeometrySpec,
    pub objective: ObjectiveSpec,
    pub predictive: PredictiveProtocol,
    pub stability: StabilitySpec,
    pub policy: PolicySpec,
    /// The maturity the report may claim. v1 admits `research_fixture` only.
    pub maturity: Maturity,
    /// Runtime policy and resource limits, referenced apart from the request's identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeReference>,
    /// The use the screened models are for: the summary a downstream decision reads and the
    /// ratio within which two models are equivalent for it. Reported beside the decisions; no
    /// decision reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intended_use: Option<crate::intended_use::IntendedUseDeclaration>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BaseDeclaration {
    /// `ModelPackage::semantic_hash` of the base package.
    pub model_semantic_hash: String,
    /// Where the base is itself a flattened composition: its document hash and children.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composition: Option<CompositionPin>,
    pub data_binding: DataBindingIdentity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompositionPin {
    pub document_hash: String,
    /// Namespace to child semantic hash.
    pub children: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataBindingIdentity {
    /// `mantra_data::semantic_fingerprint` of the canonical event document.
    pub event_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogReference {
    pub id: String,
    pub version: u32,
    /// Where given, must equal the SHA-256 of the shipped catalog file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// The mechanism axes, in enumeration order.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    Administration,
    InputAbsorption,
    Disposition,
    Elimination,
    Recirculation,
    Residual,
    Iiv,
    Iov,
    /// A covariate effect on an individual parameter (catalog v2).
    Covariate,
}

impl Axis {
    pub const ALL: [Axis; 9] = [
        Axis::Administration,
        Axis::InputAbsorption,
        Axis::Disposition,
        Axis::Elimination,
        Axis::Recirculation,
        Axis::Residual,
        Axis::Iiv,
        Axis::Iov,
        Axis::Covariate,
    ];

    /// The first catalog version that lists this axis; a catalog lists every axis of its version
    /// or earlier, and a proposal on an axis its catalog does not list is refused by name.
    pub fn first_catalog_version(&self) -> u32 {
        match self {
            Self::Covariate => 2,
            _ => 1,
        }
    }

    pub fn word(&self) -> &'static str {
        match self {
            Self::Administration => "administration",
            Self::InputAbsorption => "input_absorption",
            Self::Disposition => "disposition",
            Self::Elimination => "elimination",
            Self::Recirculation => "recirculation",
            Self::Residual => "residual",
            Self::Iiv => "iiv",
            Self::Iov => "iov",
            Self::Covariate => "covariate",
        }
    }
}

/// The proposals per axis. An axis with no proposal is the base package on that axis.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Proposals {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub administration: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_absorption: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disposition: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elimination: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recirculation: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residual: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iiv: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iov: Vec<Proposal>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariate: Vec<Proposal>,
}

impl Proposals {
    pub fn on(&self, axis: Axis) -> &[Proposal] {
        match axis {
            Axis::Administration => &self.administration,
            Axis::InputAbsorption => &self.input_absorption,
            Axis::Disposition => &self.disposition,
            Axis::Elimination => &self.elimination,
            Axis::Recirculation => &self.recirculation,
            Axis::Residual => &self.residual,
            Axis::Iiv => &self.iiv,
            Axis::Iov => &self.iov,
            Axis::Covariate => &self.covariate,
        }
    }

    pub fn is_empty(&self) -> bool {
        Axis::ALL.iter().all(|axis| self.on(*axis).is_empty())
    }

    /// The proposal `id` on `axis`.
    pub fn find(&self, axis: Axis, id: &str) -> Option<&Proposal> {
        self.on(axis).iter().find(|p| p.id == id)
    }

    /// Every proposal with its axis, in enumeration order.
    pub fn all(&self) -> Vec<(Axis, &Proposal)> {
        Axis::ALL
            .iter()
            .flat_map(|axis| self.on(*axis).iter().map(move |p| (*axis, p)))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    /// Unique across every axis.
    pub id: String,
    /// A catalog mechanism id on this axis.
    pub mechanism: String,
    pub rationale: String,
    /// Prespecified before the data were seen, or exploratory.
    pub prespecified: bool,
    pub construct: Construct,
    /// Every constraint must hold for the proposal to be feasible in a tuple.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<Constraint>,
    /// No constraint may hold for the proposal to be feasible in a tuple.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excludes: Vec<Constraint>,
    /// Data support the candidate's feasibility stage checks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_data_support: Vec<DataSupport>,
    /// On a `base` construct only: the catalog mechanism the base package has on this axis, as
    /// the author declares it (`one_compartment`, `combined_normal`). It changes nothing about
    /// enumeration or materialization; `population_screening_policy/2` reads it to place the
    /// base tuple in the declared nesting (`nesting.rs`), since the `base` mechanism itself
    /// nests in nothing but what the catalog declares against it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_mechanism: Option<String>,
}

/// How a proposal is materialized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Construct {
    /// The base package unchanged on this axis.
    Base,
    /// Typed authoring operations applied in order (`json_patch` is refused).
    Operations { operations: Vec<TransformOperation> },
    /// A model composition flattened into the working package, with the child packages inline
    /// by namespace; each must hash to what the composition pins.
    Composition {
        document: ModelComposition,
        children: BTreeMap<String, ModelPackage>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Constraint {
    /// The tuple holds proposal `id` (on any axis).
    Proposal { id: String },
    /// The tuple's mechanism on `axis` is one of `any_of`.
    Mechanism { axis: Axis, any_of: Vec<String> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DataSupport {
    /// The data carry a dose of this route.
    Route {
        administration: DoseAdministration,
    },
    MinSubjects {
        n: u64,
    },
    MinObservedPerSubject {
        n: u64,
    },
    Endpoint {
        id: String,
    },
    Covariate {
        id: String,
    },
    NoCensoredRecords,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SearchPlan {
    /// The complete Cartesian product of the axes.
    Cartesian,
    /// The complete product, refused by name where it exceeds `max_candidates`; with `beam`,
    /// only the first `beam` feasible candidates in canonical order are evaluated and the rest
    /// stay in the ledger as `not_run`. Canonical-order truncation, not an evidence-driven search.
    Bounded {
        max_candidates: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        beam: Option<usize>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalGeometrySpec {
    /// A `pre_fit_design` assessment of the individual-law expected information at the initial
    /// point. Local individual information; never called population information.
    pub identifiability: IdentifiabilityRequest,
    pub finite_difference_step: f64,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum PopulationPoint {
    Initial,
    Fitted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGeometrySpec {
    /// Where the population operators are evaluated; must contain `fitted`.
    pub evaluation_points: Vec<PopulationPoint>,
    /// A `post_fit` assessment whose operator is an expected-information one; its state at the
    /// fitted point is the policy's rank gate.
    pub identifiability: IdentifiabilityRequest,
    pub geometry: GeometryRequest,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveSpec {
    /// The named population objective every candidate is fitted and compared under.
    #[serde(default, skip_serializing_if = "MarginalApproximation::is_default")]
    pub marginal_approximation: MarginalApproximation,
    pub optimizer: OptimizerKind,
    pub fit: FitRequest,
    pub uncertainty: ParameterUncertaintyRequest,
    /// How a candidate with an occasion-level random-effect block (catalog v2's
    /// `occasion_kappa`) is fitted: the occasion-aware trust-region fitter (`mantra
    /// fit-occasion`) under `LaplaceContinuous` with the joint subject and occasion effects, the
    /// fit request's budget, stopping and audit, and its own uncertainty request. Absent, such a
    /// candidate is `unsupported` by name (`occasion_fitter_not_declared`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion: Option<OccasionObjectiveSpec>,
}

/// The occasion-aware fitter's declared settings (`mantra fit-occasion`'s own).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionObjectiveSpec {
    /// Each subject's `[eta; kappa]` mode search inside the outer loop.
    pub inner: OccasionInner,
    /// The step of the Laplace log-determinant's gradient along the linearized mode path.
    pub logdet_finite_difference_step: f64,
    pub uncertainty: mantra_fit::occasion_uncertainty::OccasionParameterUncertaintyRequest,
}

/// `mantra_fit::occasion_fit::OccasionInnerTreatment`, as a request names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionInner {
    ColdStart,
    WarmStart,
    WarmStartWithPredictor,
}

impl OccasionObjectiveSpec {
    /// The fitter's configuration under the request's fit settings.
    pub fn config(&self, fit: FitConfig) -> mantra_fit::occasion_fit::OccasionFitConfig {
        use mantra_fit::occasion_fit::OccasionInnerTreatment as T;
        mantra_fit::occasion_fit::OccasionFitConfig {
            fit,
            inner: match self.inner {
                OccasionInner::ColdStart => T::ColdStart,
                OccasionInner::WarmStart => T::WarmStart,
                OccasionInner::WarmStartWithPredictor => T::WarmStartWithPredictor,
            },
            logdet_gradient:
                mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                    step: self.logdet_finite_difference_step,
                },
        }
    }
}

/// The analysis-request fields of a `FitConfig`; the numerical ones keep the fitter's defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitRequest {
    pub max_iterations: usize,
    #[serde(default, skip_serializing_if = "FixedEffectMetric::is_default")]
    pub fixed_effect_metric: FixedEffectMetric,
    #[serde(default, skip_serializing_if = "LatentCoordinates::is_default")]
    pub latent_coordinates: LatentCoordinates,
    #[serde(default, skip_serializing_if = "StoppingPolicy::is_default")]
    pub stopping: StoppingPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_flag_below: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariance_pivot_floor: Option<f64>,
}

impl FitRequest {
    pub fn config(&self, marginal_approximation: MarginalApproximation) -> FitConfig {
        FitConfig {
            max_iterations: self.max_iterations,
            fixed_effect_metric: self.fixed_effect_metric,
            latent_coordinates: self.latent_coordinates,
            stopping: self.stopping.clone(),
            conditional_hessian_flag_below: self.conditional_hessian_flag_below,
            covariance_pivot_floor: self.covariance_pivot_floor,
            marginal_approximation,
            ..FitConfig::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PredictiveProtocol {
    pub held_out: HeldOutSpec,
    pub in_sample_npde: NpdeSpec,
}

/// Leave-subjects-out: `folds` folds assigned by a keyed draw from `seed` over the sorted subject
/// ids; each candidate is refitted without a fold and the fold's marginal objective is evaluated
/// under that fit. Reported as `held_out_leave_subjects_out`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldOutSpec {
    pub folds: usize,
    pub seed: u64,
}

/// In-sample normalized prediction distribution errors at the fitted point. Reported as
/// `in_sample_npde`; never held-out evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NpdeSpec {
    pub replicates: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StabilitySpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multistart: Option<MultistartSpec>,
    /// Re-decide on each held-out fold's refits.
    #[serde(default)]
    pub subject_folds: bool,
    /// Re-decide within each residual stratum of the ledger.
    #[serde(default)]
    pub residual_marginalization: bool,
    /// Re-decide with each proposal left out of the pool.
    #[serde(default)]
    pub leave_one_proposal_out: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_window_thinning: Option<ThinningSpec>,
}

/// Perturbed starts drawn in the model-declared product chart within `chart_radius`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultistartSpec {
    pub starts: usize,
    pub seed: u64,
    pub chart_radius: f64,
}

/// Every candidate refitted on the population keeping every `keep_every`-th observation of each
/// subject, counted from a keyed offset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThinningSpec {
    pub keep_every: usize,
    pub seed: u64,
}

/// How a version 4 policy reads its stability arms. Under versions 1 to 3 an arm moves a
/// `preferred` decision where it changes the leader, the retained set or the outcome, each arm
/// decided at the request's own margin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StabilityArmRule {
    /// An arm that keeps a fraction `f` of the information (a subject fold its training subjects,
    /// time-window thinning its observation records) is decided with the objective margin times
    /// `f`: the objective is a sum over subjects and records, so a difference that clears the
    /// margin on all of them is expected to clear `f` of it on the fraction. The separations the
    /// arm reads are the full data's, at their own thresholds.
    ScaledMargin,
    /// An arm moves the decision only where it contradicts it: it leads with another unit, or it
    /// retains candidates and none of them is a member of the main leader. An arm that only
    /// loses certainty (its leader within the margin of another, or nothing retained) is
    /// reported, never counted.
    ContradictionOnly,
    /// Both.
    ScaledMarginAndContradictionOnly,
}

impl StabilityArmRule {
    pub fn scales_margin(self) -> bool {
        matches!(
            self,
            StabilityArmRule::ScaledMargin | StabilityArmRule::ScaledMarginAndContradictionOnly
        )
    }

    pub fn contradiction_only(self) -> bool {
        matches!(
            self,
            StabilityArmRule::ContradictionOnly
                | StabilityArmRule::ScaledMarginAndContradictionOnly
        )
    }

    pub fn word(self) -> &'static str {
        match self {
            StabilityArmRule::ScaledMargin => "scaled_margin",
            StabilityArmRule::ContradictionOnly => "contradiction_only",
            StabilityArmRule::ScaledMarginAndContradictionOnly => {
                "scaled_margin_and_contradiction_only"
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolicySpec {
    pub id: String,
    pub version: u32,
    pub reference: ReferenceChoice,
    /// In objective units; a candidate is ahead of another when its objective is lower by at
    /// least this. Declared, never defaulted.
    pub objective_margin: f64,
    /// In the separation's own units: the sum over observed records of squared standardized mean
    /// differences between two candidates' predicted laws at eta = 0. Declared, never defaulted.
    pub separation_threshold: f64,
    /// Versions 3 and 4, and required by them: in the first-order marginal-law separation's own units
    /// (`separation::PopulationSeparationDeclaration`), the threshold its separation is compared
    /// with. A version 1 or 2 request that declares it is refused, so a threshold is never
    /// declared for a quantity the policy does not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_separation_threshold: Option<f64>,
    /// Version 4 only, and required by it: how a stability arm moves the decision
    /// (`docs/model-screening.md`, "Version 4"). A version 1 to 3 request that declares it is
    /// refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability_arm_rule: Option<StabilityArmRule>,
    /// Version 5 only, and required by it: in objective units, at least zero and at most
    /// `objective_margin`. A passing extension ahead of its passing subset by at least this but
    /// not by the margin, and not separated from it, stays a competitor
    /// (`NestedRole::LeaningExtension`) where versions 2 to 4 call it unsupported and prefer the
    /// subset. At `objective_margin` version 5 decides passing extensions as version 4 does (it
    /// still reads the separation of a gated one, `NestedRole::UninformedExtension`). A stability
    /// arm that scales the margin scales the band with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nested_extension_band: Option<f64>,
    /// Version 6 only, and required by it: when the parameters a nested extension adds count as
    /// shown negligible, so that its subset may be preferred over it (`ExtensionEquivalence`). A
    /// version 1 to 5 request that declares it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extension_equivalence: Option<ExtensionEquivalence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equivalence_classes: Vec<EquivalenceClass>,
    /// The baselines reported beside the main decision.
    pub baselines: Vec<BaselinePolicy>,
}

/// Version 6: the margins within which the parameters a nested extension adds are negligible.
/// A parameter is shown negligible where its two-sided 95% normal interval on the natural scale
/// (estimate plus or minus 1.96 standard deviations, from the extension's uncertainty report) lies
/// within its margin. Both margins are in the model's own units, so they are declared, never
/// defaulted; a parameter of any other kind (a positive or bounded fixed effect, a residual scale,
/// a covariance) is not tested, and an extension that adds only such parameters is read as
/// version 5 reads it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExtensionEquivalence {
    /// For a coefficient the extension adds (a fixed effect on the real line, such as a covariate
    /// exponent): its interval must lie within plus or minus this.
    pub coefficient_margin: f64,
    /// For a random-effect variance the extension adds: the square root of its interval's upper
    /// end must be at most this (a standard deviation; for a log-normal effect, about a
    /// coefficient of variation).
    pub standard_deviation_margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReferenceChoice {
    /// The all-base tuple.
    Base,
    /// The candidate of this axis tuple (axes left out are base).
    Candidate { axes: BTreeMap<Axis, String> },
}

/// A predeclared set of candidates treated as one unit by the policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EquivalenceClass {
    pub id: String,
    pub rationale: String,
    /// Each member an axis tuple; axes left out are base.
    pub members: Vec<BTreeMap<Axis, String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BaselinePolicy {
    /// Gates and the objective margin only.
    ObjectiveOnly,
    /// The rank gate of the named expected-information operator only.
    ConditionEigenvalueOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Maturity {
    /// A research implementation: the dependency gates for calibrated population screening have
    /// not been passed, and nothing in the report is a calibrated operating characteristic.
    ResearchFixture,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuntimeReference {
    /// A path or name of the runtime policy document, for the reader; the policy itself is a
    /// separate artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_policy: Option<String>,
    #[serde(default)]
    pub limits: ResourceLimits,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResourceLimits {
    /// A run that would fit more candidates than this is refused by name before any fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fitted_candidates: Option<usize>,
}

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

impl ScreeningRequest {
    /// The request without its runtime reference: what its hash covers.
    pub fn scientific_part(&self) -> ScreeningRequest {
        let mut part = self.clone();
        part.runtime = None;
        part
    }

    /// SHA-256 of the canonical JSON of the scientific part.
    pub fn hash(&self) -> Result<String> {
        mantra_data::canonical_hash(&self.scientific_part())
    }

    /// The proposal `id` and its axis, wherever it is declared.
    pub fn proposal(&self, id: &str) -> Option<(Axis, &Proposal)> {
        self.proposals.all().into_iter().find(|(_, p)| p.id == id)
    }

    pub fn validate(&self, catalog: &Catalog) -> Result<()> {
        if self.schema_version != SCREENING_REQUEST_SCHEMA {
            return Err(invalid(format!(
                "screening request schema_version must be {SCREENING_REQUEST_SCHEMA}, got {}",
                self.schema_version
            )));
        }
        if self.catalog.id != catalog.id || self.catalog.version != catalog.version {
            return Err(invalid(format!(
                "screening request pins catalog {} version {}; this build ships {} version {}",
                self.catalog.id, self.catalog.version, catalog.id, catalog.version
            )));
        }
        if let Some(sha) = &self.catalog.sha256 {
            let shipped = catalog.sha256();
            if *sha != shipped {
                return Err(invalid(format!(
                    "screening request pins catalog sha256 {sha}; the shipped catalog is {shipped}"
                )));
            }
        }
        if let Some(intended) = &self.intended_use {
            intended.validate().map_err(invalid)?;
        }
        if let Some(occasion) = &self.objective.occasion {
            if !(occasion.logdet_finite_difference_step.is_finite()
                && occasion.logdet_finite_difference_step > 0.0)
            {
                return Err(invalid(
                    "objective.occasion.logdet_finite_difference_step must be finite and positive",
                ));
            }
            if !self.objective.marginal_approximation.is_default() {
                return Err(invalid(
                    "objective.occasion fits under LaplaceContinuous only; an adaptive \
                     Gauss-Hermite objective has no occasion-aware fitter, so the two could not \
                     be compared",
                ));
            }
            occasion
                .uncertainty
                .validate()
                .map_err(|e| invalid(e.to_string()))?;
        }
        if self.proposals.is_empty() {
            return Err(invalid(
                "screening request proposes nothing on any axis; a screening of the base package \
                 alone is a fit",
            ));
        }
        let mut ids = BTreeSet::new();
        let mut compositions = 0usize;
        for (axis, proposal) in self.proposals.all() {
            if !ids.insert(proposal.id.as_str()) {
                return Err(invalid(format!(
                    "proposal id {} is declared twice",
                    proposal.id
                )));
            }
            let Some(mechanism) = catalog.mechanism(axis, &proposal.mechanism) else {
                return Err(invalid(format!(
                    "proposal {} names mechanism {} on axis {}, which the catalog does not list",
                    proposal.id,
                    proposal.mechanism,
                    axis.word()
                )));
            };
            if let Some(base_mechanism) = &proposal.base_mechanism {
                if !matches!(proposal.construct, Construct::Base) {
                    return Err(invalid(format!(
                        "proposal {} declares base_mechanism {base_mechanism} but is not the base \
                         construct",
                        proposal.id
                    )));
                }
                if base_mechanism == BASE_MECHANISM
                    || catalog.mechanism(axis, base_mechanism).is_none()
                {
                    return Err(invalid(format!(
                        "proposal {} declares base_mechanism {base_mechanism}, which is not a \
                         mechanism of axis {} other than base",
                        proposal.id,
                        axis.word()
                    )));
                }
            }
            match &proposal.construct {
                Construct::Base => {
                    if proposal.mechanism != BASE_MECHANISM {
                        return Err(invalid(format!(
                            "proposal {} is the base construct but names mechanism {}",
                            proposal.id, proposal.mechanism
                        )));
                    }
                }
                Construct::Operations { operations } => {
                    if proposal.mechanism == BASE_MECHANISM {
                        return Err(invalid(format!(
                            "proposal {} names the base mechanism but carries operations",
                            proposal.id
                        )));
                    }
                    if operations.is_empty() {
                        return Err(invalid(format!(
                            "proposal {} carries no operation",
                            proposal.id
                        )));
                    }
                    for (index, operation) in operations.iter().enumerate() {
                        if matches!(operation, TransformOperation::JsonPatch { .. }) {
                            return Err(invalid(format!(
                                "proposal {} operation {index}: json_patch is not a screening \
                                 operation; the model space is typed",
                                proposal.id
                            )));
                        }
                        let word = operation.word();
                        if !mechanism.operations_allowed.iter().any(|w| w == word) {
                            return Err(invalid(format!(
                                "proposal {} operation {index}: {word} is not an operation of \
                                 mechanism {} on axis {}",
                                proposal.id,
                                proposal.mechanism,
                                axis.word()
                            )));
                        }
                    }
                }
                Construct::Composition { document, children } => {
                    compositions += 1;
                    if axis != Axis::Disposition {
                        return Err(invalid(format!(
                            "proposal {} is a composition on axis {}; a composition replaces the \
                             structural component and is a disposition proposal",
                            proposal.id,
                            axis.word()
                        )));
                    }
                    document.validate()?;
                    if let Some(extra) = children
                        .keys()
                        .find(|k| !document.children.iter().any(|c| &c.namespace == *k))
                    {
                        return Err(invalid(format!(
                            "proposal {} carries a package for {extra}, which its composition declares \
                             no child for",
                            proposal.id
                        )));
                    }
                    for child in &document.children {
                        let Some(package) = children.get(&child.namespace) else {
                            return Err(invalid(format!(
                                "proposal {} carries no package for child {}",
                                proposal.id, child.namespace
                            )));
                        };
                        let hash = package.semantic_hash()?;
                        if hash != child.semantic_hash {
                            return Err(invalid(format!(
                                "proposal {} child {} hashes to {hash}; the composition pins {}",
                                proposal.id, child.namespace, child.semantic_hash
                            )));
                        }
                    }
                }
            }
            if proposal.mechanism == BASE_MECHANISM
                && !matches!(proposal.construct, Construct::Base)
            {
                return Err(invalid(format!(
                    "proposal {} names the base mechanism with a non-base construct",
                    proposal.id
                )));
            }
        }
        if compositions > 1 {
            return Err(invalid(
                "more than one composition proposal; the package compiler executes one structural \
                 component, and a screening composes at most one per candidate",
            ));
        }
        for axis in Axis::ALL {
            let bases = self
                .proposals
                .on(axis)
                .iter()
                .filter(|p| matches!(p.construct, Construct::Base))
                .count();
            if bases > 1 {
                return Err(invalid(format!(
                    "axis {} declares the base construct {bases} times",
                    axis.word()
                )));
            }
        }
        for (_, proposal) in self.proposals.all() {
            for constraint in proposal.requires.iter().chain(&proposal.excludes) {
                self.validate_constraint(&proposal.id, constraint, catalog)?;
            }
        }
        match &self.search {
            SearchPlan::Cartesian => {}
            SearchPlan::Bounded {
                max_candidates,
                beam,
            } => {
                if *max_candidates == 0 {
                    return Err(invalid("search.max_candidates must be positive"));
                }
                if beam == &Some(0) {
                    return Err(invalid("search.beam must be positive"));
                }
            }
        }
        self.local_geometry.identifiability.validate()?;
        if self.local_geometry.identifiability.mode != AssessmentMode::PreFitDesign {
            return Err(invalid(
                "local_geometry.identifiability.mode must be pre_fit_design: local geometry is \
                 evaluated at the initial point",
            ));
        }
        if self.local_geometry.finite_difference_step <= 0.0
            || !self.local_geometry.finite_difference_step.is_finite()
        {
            return Err(invalid(
                "local_geometry.finite_difference_step must be positive and finite",
            ));
        }
        self.population_geometry.identifiability.validate()?;
        if self.population_geometry.identifiability.mode != AssessmentMode::PostFit {
            return Err(invalid(
                "population_geometry.identifiability.mode must be post_fit: population geometry \
                 is evaluated at the fitted point",
            ));
        }
        if !matches!(
            self.population_geometry.identifiability.operator,
            OperatorSpec::EtaZeroExpectedFim
                | OperatorSpec::LatentZeroExpectedFim
                | OperatorSpec::MonteCarloExpectedFim { .. }
        ) {
            return Err(invalid(
                "population_geometry.identifiability.operator must be an expected-information \
                 operator (eta_zero_expected_fim, latent_zero_expected_fim, or \
                 monte_carlo_expected_fim, which scores censored records through the likelihood's \
                 tail): its rank at the fitted point is the policy's gate, and an observed Hessian \
                 is not expected Fisher \
                 geometry",
            ));
        }
        if !self
            .population_geometry
            .evaluation_points
            .contains(&PopulationPoint::Fitted)
        {
            return Err(invalid(
                "population_geometry.evaluation_points must contain fitted",
            ));
        }
        self.population_geometry.geometry.validate()?;
        self.objective.uncertainty.validate()?;
        if self.objective.fit.max_iterations == 0 {
            return Err(invalid("objective.fit.max_iterations must be positive"));
        }
        if self.predictive.held_out.folds < 2 {
            return Err(invalid(
                "predictive.held_out.folds must be at least 2: one fold holds nothing out",
            ));
        }
        if self.predictive.in_sample_npde.replicates == 0 {
            return Err(invalid(
                "predictive.in_sample_npde.replicates must be positive",
            ));
        }
        if let Some(multistart) = &self.stability.multistart {
            if multistart.starts == 0 {
                return Err(invalid("stability.multistart.starts must be positive"));
            }
            if multistart.chart_radius <= 0.0 || !multistart.chart_radius.is_finite() {
                return Err(invalid(
                    "stability.multistart.chart_radius must be positive and finite",
                ));
            }
        }
        if let Some(thinning) = &self.stability.time_window_thinning {
            if thinning.keep_every < 2 {
                return Err(invalid(
                    "stability.time_window_thinning.keep_every must be at least 2",
                ));
            }
        }
        if self.policy.id != POLICY_ID || !POLICY_VERSIONS.contains(&self.policy.version) {
            return Err(invalid(format!(
                "policy {} version {} is not implemented; this build implements {POLICY_ID} \
                 versions {}",
                self.policy.id,
                self.policy.version,
                POLICY_VERSIONS
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        if self.policy.objective_margin < 0.0 || !self.policy.objective_margin.is_finite() {
            return Err(invalid(
                "policy.objective_margin must be finite and not negative",
            ));
        }
        if self.policy.separation_threshold < 0.0 || !self.policy.separation_threshold.is_finite() {
            return Err(invalid(
                "policy.separation_threshold must be finite and not negative",
            ));
        }
        match (
            self.policy.version,
            self.policy.population_separation_threshold,
        ) {
            (v, None) if v >= 3 => {
                return Err(invalid(format!(
                    "policy version {v} compares the first-order marginal-law separation with \
                     policy.population_separation_threshold, which the request must declare"
                )))
            }
            (v, Some(t)) if v >= 3 && (t < 0.0 || !t.is_finite()) => {
                return Err(invalid(
                    "policy.population_separation_threshold must be finite and not negative",
                ))
            }
            (v, Some(_)) if v < 3 => {
                return Err(invalid(format!(
                    "policy.population_separation_threshold is read from version 3 on; version \
                     {v} does not read it"
                )))
            }
            _ => {}
        }
        match (self.policy.version, self.policy.stability_arm_rule) {
            (v, None) if v >= 4 => {
                return Err(invalid(format!(
                    "policy version {v} reads its stability arms by policy.stability_arm_rule, \
                     which the request must declare"
                )))
            }
            (v, Some(_)) if v < 4 => {
                return Err(invalid(format!(
                    "policy.stability_arm_rule is read from version 4 on; version {v} does not \
                     read it"
                )))
            }
            _ => {}
        }
        match (self.policy.version, self.policy.nested_extension_band) {
            (v, None) if v >= 5 => {
                return Err(invalid(format!(
                    "policy version {v} reads policy.nested_extension_band, which the request \
                     must declare"
                )))
            }
            (v, Some(_)) if v < 5 => {
                return Err(invalid(format!(
                    "policy.nested_extension_band is read from version 5 on; version {v} does \
                     not read it"
                )))
            }
            (_, Some(band))
                if !band.is_finite() || band < 0.0 || band > self.policy.objective_margin =>
            {
                return Err(invalid(
                    "policy.nested_extension_band must be finite, not negative and at most \
                     policy.objective_margin",
                ))
            }
            _ => {}
        }
        match (self.policy.version, self.policy.extension_equivalence) {
            (v, None) if v >= 6 => {
                return Err(invalid(format!(
                    "policy version {v} reads policy.extension_equivalence, which the request \
                     must declare"
                )))
            }
            (v, Some(_)) if v < 6 => {
                return Err(invalid(format!(
                    "policy.extension_equivalence is read from version 6 on; version {v} does \
                     not read it"
                )))
            }
            (_, Some(e))
                if !(e.coefficient_margin.is_finite() && e.coefficient_margin > 0.0)
                    || !(e.standard_deviation_margin.is_finite()
                        && e.standard_deviation_margin > 0.0) =>
            {
                return Err(invalid(
                    "policy.extension_equivalence margins must be finite and positive",
                ))
            }
            _ => {}
        }
        match &self.policy.reference {
            ReferenceChoice::Candidate { axes } => self.validate_tuple("policy.reference", axes)?,
            ReferenceChoice::Base => {
                for axis in Axis::ALL {
                    let on = self.proposals.on(axis);
                    if !on.is_empty() && !on.iter().any(|p| matches!(p.construct, Construct::Base))
                    {
                        return Err(invalid(format!(
                            "policy.reference is the base package, but axis {} declares no base \
                             proposal, so the base package is not a candidate",
                            axis.word()
                        )));
                    }
                }
            }
        }
        let mut class_ids = BTreeSet::new();
        for class in &self.policy.equivalence_classes {
            if !class_ids.insert(class.id.as_str()) {
                return Err(invalid(format!(
                    "equivalence class {} is declared twice",
                    class.id
                )));
            }
            if class.members.len() < 2 {
                return Err(invalid(format!(
                    "equivalence class {} names fewer than two members",
                    class.id
                )));
            }
            for member in &class.members {
                self.validate_tuple(&format!("equivalence class {}", class.id), member)?;
            }
        }
        let mut baselines = BTreeSet::new();
        for baseline in &self.policy.baselines {
            if !baselines.insert(format!("{baseline:?}")) {
                return Err(invalid(format!("baseline {baseline:?} is named twice")));
            }
        }
        for required in [
            BaselinePolicy::ObjectiveOnly,
            BaselinePolicy::ConditionEigenvalueOnly,
        ] {
            if !self.policy.baselines.contains(&required) {
                return Err(invalid(format!(
                    "policy.baselines must name {required:?}: the geometric policy is compared \
                     against it"
                )));
            }
        }
        Ok(())
    }

    fn validate_constraint(
        &self,
        owner: &str,
        constraint: &Constraint,
        catalog: &Catalog,
    ) -> Result<()> {
        match constraint {
            Constraint::Proposal { id } => {
                if self.proposal(id).is_none() {
                    return Err(invalid(format!(
                        "proposal {owner} constrains on proposal {id}, which is not declared"
                    )));
                }
            }
            Constraint::Mechanism { axis, any_of } => {
                if any_of.is_empty() {
                    return Err(invalid(format!(
                        "proposal {owner} constrains on no mechanism of axis {}",
                        axis.word()
                    )));
                }
                for mechanism in any_of {
                    if catalog.mechanism(*axis, mechanism).is_none() {
                        return Err(invalid(format!(
                            "proposal {owner} constrains on mechanism {mechanism} of axis {}, \
                             which the catalog does not list",
                            axis.word()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// A tuple names, per axis, a declared proposal of that axis.
    fn validate_tuple(&self, owner: &str, axes: &BTreeMap<Axis, String>) -> Result<()> {
        for (axis, id) in axes {
            if self.proposals.find(*axis, id).is_none() {
                return Err(invalid(format!(
                    "{owner} names proposal {id} on axis {}, which is not declared there",
                    axis.word()
                )));
            }
        }
        Ok(())
    }
}
