//! The `mantra.screening-request/v1alpha1` contract (issue #50): what a screening enumerates,
//! which evidence it gathers, under which named objective and operators, and by which declared
//! policy it decides. It is an analysis request: separate from the model package, the data
//! binding, the decision policy's own thresholds (declared here, never defaulted) and the runtime
//! policy (referenced, never embedded in the request's identity).

use std::collections::{BTreeMap, BTreeSet};

use mantra_authoring::TransformOperation;
use mantra_data::DoseAdministration;
use mantra_fit::{
    FitConfig, FixedEffectMetric, LatentCoordinates, OptimizerKind, ParameterUncertaintyRequest,
    SaddleAuditRequest, StoppingPolicy,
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
/// The id of the decision policy. What it decides by is a set of levers the request declares
/// (`PolicySpec`): switches, resolved into `PolicyLevers`, and quantities in objective or model
/// units. A `PolicyPreset` names a configuration of the switches (`docs/model-screening.md`,
/// "Levers and presets").
pub const POLICY_ID: &str = "population_screening_policy";

/// A named configuration of the policy's switches: the configurations the screening campaign
/// evaluated in turn (issue #50), named after the order it evaluated them in. A preset fills
/// every switch the request leaves undeclared, and a switch the request declares takes its place.
/// A preset never supplies a quantity: one whose switches read a quantity (`V5`'s nested
/// extension band, `V6`'s extension equivalence margins as well) requires the request to declare
/// it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub enum PolicyPreset {
    /// Gates, the objective margin and the eta-zero separation of the predicted laws.
    #[serde(rename = "v1")]
    V1,
    /// `V1` with nested parsimony and whole-class blocking.
    #[serde(rename = "v2")]
    V2,
    /// `V2` reading the first-order marginal-law separation, with a separated extension kept
    /// competing.
    #[serde(rename = "v3")]
    V3,
    /// `V3` with its stability arms read by contradiction only.
    #[serde(rename = "v4")]
    V4,
    /// `V4` with a gated extension separated from its subset never read as uninformed support,
    /// and an extension ahead of its subset by the declared `nested_extension_band` competing.
    #[serde(rename = "v5")]
    V5,
    /// `V5` with a subset preferred over an extension only where the declared
    /// `extension_equivalence` shows the extension's added parameters negligible.
    #[serde(rename = "v6")]
    V6,
}

impl PolicyPreset {
    pub const ALL: [PolicyPreset; 6] = [
        PolicyPreset::V1,
        PolicyPreset::V2,
        PolicyPreset::V3,
        PolicyPreset::V4,
        PolicyPreset::V5,
        PolicyPreset::V6,
    ];

    /// The preset's place in the campaign's order, 1 to 6.
    pub fn number(self) -> u32 {
        self as u32 + 1
    }

    pub fn from_number(number: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.number() == number)
    }

    pub fn word(self) -> &'static str {
        match self {
            PolicyPreset::V1 => "v1",
            PolicyPreset::V2 => "v2",
            PolicyPreset::V3 => "v3",
            PolicyPreset::V4 => "v4",
            PolicyPreset::V5 => "v5",
            PolicyPreset::V6 => "v6",
        }
    }

    /// The switches the preset declares.
    pub fn levers(self) -> PolicyLevers {
        let at_least = |p: PolicyPreset| self >= p;
        PolicyLevers {
            separation_law: if at_least(PolicyPreset::V3) {
                SeparationLaw::FirstOrderMarginalLaws
            } else {
                SeparationLaw::PredictedLawsAtEtaZero
            },
            class_members_block: at_least(PolicyPreset::V2),
            nested_parsimony: at_least(PolicyPreset::V2),
            separated_extensions_compete: at_least(PolicyPreset::V3),
            uninformed_extensions_read_separation: at_least(PolicyPreset::V5),
            stability_arm_rule: if at_least(PolicyPreset::V4) {
                StabilityArmRule::ContradictionOnly
            } else {
                StabilityArmRule::AnyChange
            },
        }
    }

    /// Whether the preset's switches read `PolicySpec::nested_extension_band`.
    pub fn reads_nested_extension_band(self) -> bool {
        self >= PolicyPreset::V5
    }

    /// Whether the preset's switches read `PolicySpec::extension_equivalence`.
    pub fn reads_extension_equivalence(self) -> bool {
        self >= PolicyPreset::V6
    }
}

/// Which separation of two candidates' predicted laws the policy compares with
/// `PolicySpec::separation_threshold`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SeparationLaw {
    /// The local Fisher-Rao quadratic form of the predicted laws with every random effect at
    /// zero (`separation::SeparationDeclaration`); it sees no difference in a variance.
    PredictedLawsAtEtaZero,
    /// The same form on the first-order marginal laws, whose covariance carries the random
    /// effects (`separation::PopulationSeparationDeclaration`). A screening computes these
    /// separations only where its policy reads them.
    FirstOrderMarginalLaws,
}

impl SeparationLaw {
    pub fn word(self) -> &'static str {
        match self {
            SeparationLaw::PredictedLawsAtEtaZero => "predicted_laws_at_eta_zero",
            SeparationLaw::FirstOrderMarginalLaws => "first_order_marginal_laws",
        }
    }
}

/// The policy's switches, resolved from the request's preset and the switches it declares: what
/// the main decision and every stability arm were made under, recorded on each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PolicyLevers {
    /// The separation the threshold is compared with.
    pub separation_law: SeparationLaw,
    /// Every member of the leading equivalence class must pass its gates for the class to be
    /// preferred; a gated member blocks the preference.
    pub class_members_block: bool,
    /// The nested-pair rules over the catalog's declared `nests_in`: an extension within the
    /// margin of its passing subset is unsupported (the subset is preferred), and a gated one
    /// within the margin is uninformed support for its subset.
    pub nested_parsimony: bool,
    /// Under nested parsimony: an extension within the margin of its subset that the separation
    /// separates from it competes rather than giving way.
    pub separated_extensions_compete: bool,
    /// Under nested parsimony: a gated extension supports its subset as uninformed only where
    /// the separation does not separate the two; where it does, its failed gates block.
    pub uninformed_extensions_read_separation: bool,
    /// How a stability arm moves a preferred decision.
    pub stability_arm_rule: StabilityArmRule,
}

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
    /// enumeration or materialization; the `nested_parsimony` lever reads it to place the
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
    /// `occasion_kappa`) is fitted: the occasion-aware trust-region fitter (`mantra fit` on an
    /// occasion-level plan) under `LaplaceContinuous` with the joint subject and occasion effects, the
    /// fit request's budget, stopping and audit, and its own uncertainty request. Absent, such a
    /// candidate is `unsupported` by name (`occasion_fitter_not_declared`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion: Option<OccasionObjectiveSpec>,
}

/// The occasion-aware fitter's declared settings (`mantra fit`'s on an occasion-level plan).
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
            metric_density: Default::default(),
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
    /// The saddle audit of every candidate's fit (issue #286); off by default. A fitter with no
    /// audit refuses a non-default request by name.
    #[serde(default, skip_serializing_if = "SaddleAuditRequest::is_default")]
    pub saddle_audit: SaddleAuditRequest,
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
            saddle_audit: self.saddle_audit.clone(),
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

/// How the policy reads its stability arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StabilityArmRule {
    /// An arm moves a `preferred` decision where it changes the leader, the retained set or the
    /// outcome, each arm decided at the request's own margin (presets `v1` to `v3`).
    AnyChange,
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
            StabilityArmRule::AnyChange => "any_change",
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
    /// A named configuration of the switches below (`PolicyPreset`). A switch the request
    /// declares takes the preset's place; without a preset the request declares every switch it
    /// reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<PolicyPreset>,
    pub reference: ReferenceChoice,
    /// In objective units; a candidate is ahead of another when its objective is lower by at
    /// least this. Declared, never defaulted.
    pub objective_margin: f64,
    /// In the separation's own units: the threshold the separation `separation_law` selects is
    /// compared with. Declared, never defaulted.
    pub separation_threshold: f64,
    /// Switch: which separation the threshold is compared with (`PolicyLevers::separation_law`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separation_law: Option<SeparationLaw>,
    /// Switch: `PolicyLevers::class_members_block`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_members_block: Option<bool>,
    /// Switch: `PolicyLevers::nested_parsimony`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nested_parsimony: Option<bool>,
    /// Switch, read under nested parsimony: `PolicyLevers::separated_extensions_compete`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub separated_extensions_compete: Option<bool>,
    /// Switch, read under nested parsimony: `PolicyLevers::uninformed_extensions_read_separation`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uninformed_extensions_read_separation: Option<bool>,
    /// Switch: how a stability arm moves the decision (`docs/model-screening.md`,
    /// "Version 4").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability_arm_rule: Option<StabilityArmRule>,
    /// Read under nested parsimony, and on where declared: in objective units, at least zero and
    /// at most `objective_margin`. A passing extension ahead of its passing subset by at least
    /// this but not by the margin, and not separated from it, stays a competitor
    /// (`NestedRole::LeaningExtension`) where it would otherwise be unsupported. At
    /// `objective_margin` it decides as no band does. A stability arm that scales the margin
    /// scales the band with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nested_extension_band: Option<f64>,
    /// Read under nested parsimony, and on where declared: when the parameters a nested
    /// extension adds count as shown negligible, so that its subset may be preferred over it
    /// (`ExtensionEquivalence`). A screening records every candidate's parameter intervals only
    /// where it is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extension_equivalence: Option<ExtensionEquivalence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equivalence_classes: Vec<EquivalenceClass>,
    /// The baselines reported beside the main decision.
    pub baselines: Vec<BaselinePolicy>,
}

impl PolicySpec {
    /// The switches this policy decides under: the preset's, with every switch the request
    /// declares in its place. Refused by name where a switch is neither declared nor preset,
    /// where a lever read only under nested parsimony is turned on without it, or where the
    /// preset reads a quantity the request does not declare.
    pub fn levers(&self) -> std::result::Result<PolicyLevers, String> {
        fn take<T: Copy>(
            declared: Option<T>,
            preset: Option<T>,
            name: &'static str,
            missing: &mut Vec<&'static str>,
            unset: T,
        ) -> T {
            declared.or(preset).unwrap_or_else(|| {
                missing.push(name);
                unset
            })
        }
        let preset = self.preset.map(PolicyPreset::levers);
        let mut missing = Vec::new();
        let separation_law = take(
            self.separation_law,
            preset.map(|p| p.separation_law),
            "separation_law",
            &mut missing,
            SeparationLaw::PredictedLawsAtEtaZero,
        );
        let class_members_block = take(
            self.class_members_block,
            preset.map(|p| p.class_members_block),
            "class_members_block",
            &mut missing,
            false,
        );
        let nested_parsimony = take(
            self.nested_parsimony,
            preset.map(|p| p.nested_parsimony),
            "nested_parsimony",
            &mut missing,
            false,
        );
        let stability_arm_rule = take(
            self.stability_arm_rule,
            preset.map(|p| p.stability_arm_rule),
            "stability_arm_rule",
            &mut missing,
            StabilityArmRule::AnyChange,
        );
        let (separated_extensions_compete, uninformed_extensions_read_separation) =
            if nested_parsimony {
                let compete = take(
                    self.separated_extensions_compete,
                    preset.map(|p| p.separated_extensions_compete),
                    "separated_extensions_compete",
                    &mut missing,
                    false,
                );
                let uninformed = take(
                    self.uninformed_extensions_read_separation,
                    preset.map(|p| p.uninformed_extensions_read_separation),
                    "uninformed_extensions_read_separation",
                    &mut missing,
                    false,
                );
                (compete, uninformed)
            } else {
                let on = [
                    (
                        "separated_extensions_compete",
                        self.separated_extensions_compete == Some(true),
                    ),
                    (
                        "uninformed_extensions_read_separation",
                        self.uninformed_extensions_read_separation == Some(true),
                    ),
                    (
                        "nested_extension_band",
                        self.nested_extension_band.is_some(),
                    ),
                    (
                        "extension_equivalence",
                        self.extension_equivalence.is_some(),
                    ),
                ];
                if let Some((name, _)) = on.iter().find(|(_, on)| *on) {
                    return Err(format!(
                        "policy.{name} acts on nested pairs, which policy.nested_parsimony \
                         turns off"
                    ));
                }
                (false, false)
            };
        if !missing.is_empty() {
            return Err(format!(
                "policy names no preset, so it must declare {}",
                missing
                    .iter()
                    .map(|name| format!("policy.{name}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if let Some(p) = self.preset.filter(|_| nested_parsimony) {
            if p.reads_nested_extension_band() && self.nested_extension_band.is_none() {
                return Err(format!(
                    "preset {} reads a nested extension band, which the request must declare \
                     in policy.nested_extension_band",
                    p.word()
                ));
            }
            if p.reads_extension_equivalence() && self.extension_equivalence.is_none() {
                return Err(format!(
                    "preset {} reads extension equivalence margins, which the request must \
                     declare in policy.extension_equivalence",
                    p.word()
                ));
            }
        }
        Ok(PolicyLevers {
            separation_law,
            class_members_block,
            nested_parsimony,
            separated_extensions_compete,
            uninformed_extensions_read_separation,
            stability_arm_rule,
        })
    }

    /// Whether the policy reads the first-order marginal-law separation, which a screening then
    /// computes. A request whose levers do not resolve reads none.
    pub fn reads_population_separation(&self) -> bool {
        self.levers()
            .is_ok_and(|l| l.separation_law == SeparationLaw::FirstOrderMarginalLaws)
    }

    /// The policy's name in a sentence: its id and preset, or its id where it names none.
    pub fn label(&self) -> String {
        match self.preset {
            Some(p) => format!("{}/{}", self.id, p.word()),
            None => self.id.clone(),
        }
    }
}

/// The margins within which the parameters a nested extension adds are negligible.
/// A parameter is shown negligible where its two-sided 95% normal interval on the natural scale
/// (estimate plus or minus 1.96 standard deviations, from the extension's uncertainty report) lies
/// within its margin. Both margins are in the model's own units, so they are declared, never
/// defaulted; a parameter of any other kind (a positive or bounded fixed effect, a residual scale,
/// a covariance) is not tested, and an extension that adds only such parameters is read as it
/// would be without the margins.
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
        if self.policy.id != POLICY_ID {
            return Err(invalid(format!(
                "policy {} is not implemented; this build implements {POLICY_ID}",
                self.policy.id
            )));
        }
        self.policy.levers().map_err(invalid)?;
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
        if let Some(band) = self.policy.nested_extension_band {
            if !band.is_finite() || band < 0.0 || band > self.policy.objective_margin {
                return Err(invalid(
                    "policy.nested_extension_band must be finite, not negative and at most \
                     policy.objective_margin",
                ));
            }
        }
        if let Some(e) = self.policy.extension_equivalence {
            if !(e.coefficient_margin.is_finite() && e.coefficient_margin > 0.0)
                || !(e.standard_deviation_margin.is_finite() && e.standard_deviation_margin > 0.0)
            {
                return Err(invalid(
                    "policy.extension_equivalence margins must be finite and positive",
                ));
            }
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
