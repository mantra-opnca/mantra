//! The closed, typed operation vocabulary. An operation transforms a complete model package
//! into a complete package; `json_patch` takes any RFC 6902 patch and is recorded under its own
//! name: an edit MANTRA applied, not a scientific operation it understood.

use mantra_model::frem_trajectory::{
    FremMeasurementScale, FremObservationWindow, FremTimeOrigin, FremTrajectoryDomain,
};
use mantra_model::model_events::{ModelEventRegister, ModelEventRule};
use mantra_model::{
    CovarianceStructure, DoseValueSource, Endpoint, Expression, HiddenMarkovChain, OccasionRule,
    ParameterDomain, ParameterRole, RandomEffectLevel, SeriesImputation, StructuralComponent,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::rename::IdClass;

/// A slot of `dose_values`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseSlot {
    Amount,
    Rate,
    Duration,
    Lag,
    Bioavailability,
}

/// A parameter an operation adds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NewParameter {
    pub id: String,
    pub value: f64,
    /// The unit symbol (`L/h`, `1` for a dimensionless coefficient); the grammar requires one.
    pub unit: String,
    /// The parameter's domain (`positive`, `real`, `nonnegative`, ...).
    pub domain: String,
}

/// How a covariate scales an individual parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CovariateForm {
    /// `(covariate / reference) ^ coefficient`.
    Power,
    /// `1 + coefficient * (covariate - reference)`.
    Linear,
    /// `exp(coefficient * (covariate - reference))`.
    Exponential,
}

/// The chart a numeric covariate's effect is written on: the coordinate `z(c)` its terms are
/// functions of (issue #85).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CovariateChart {
    /// `z = c`.
    Identity,
    /// `z = ln c`, for a covariate that is positive.
    Log,
    /// `z = ln((c - lower) / (upper - c))`, for a covariate inside `(lower, upper)`.
    Logit { lower: f64, upper: f64 },
}

/// The functions of a covariate a term adds, one coefficient each (issue #85). Every function is
/// zero at the reference value, so a term whose coefficients are all zero is no effect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CovariateTerm {
    /// `z(c) - z(reference)`: one coefficient. On the log chart under a multiplicative entry this
    /// is the power effect `(c / reference)^theta`; on the identity chart, the exponential effect.
    Linear {
        chart: CovariateChart,
        reference: f64,
    },
    /// Fractional polynomial terms of `x = c / reference` (a positive covariate): `x^p - 1` for
    /// `p != 0` and `ln x` for `p = 0`, a repeated power multiplied by `ln x` once more each time
    /// it repeats. One coefficient per power.
    FractionalPolynomial { powers: Vec<f64>, reference: f64 },
    /// A restricted (natural) cubic spline in `z(c)` with `knots` (at least three, increasing, in
    /// chart coordinates): the linear function and one truncated-cubic function per interior
    /// knot, linear beyond the boundary knots, each minus its value at the reference. `knots.len()
    /// - 1` coefficients.
    RestrictedCubicSpline {
        chart: CovariateChart,
        knots: Vec<f64>,
        reference: f64,
    },
    /// Treatment contrasts of a categorical covariate: the indicator of each level but
    /// `reference_level`. One coefficient per other level, in the order given.
    TreatmentContrasts {
        levels: Vec<String>,
        reference_level: String,
    },
}

impl CovariateTerm {
    /// How many coefficients the term carries.
    pub fn coefficient_count(&self) -> usize {
        match self {
            Self::Linear { .. } => 1,
            Self::FractionalPolynomial { powers, .. } => powers.len(),
            Self::RestrictedCubicSpline { knots, .. } => knots.len().saturating_sub(1),
            Self::TreatmentContrasts {
                levels,
                reference_level,
            } => levels.iter().filter(|l| *l != reference_level).count(),
        }
    }
}

/// How a term's linear predictor `sum_k theta_k f_k(c)` enters an individual parameter: declared,
/// never inferred from the expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EffectEntry {
    /// The parameter is multiplied by `exp` of the linear predictor (additive on its log chart).
    Multiplicative,
    /// The linear predictor is added to the parameter.
    Additive,
    /// The linear predictor is added on the chart of a parameter whose variability a
    /// `bounded_variability` declaration owns (issue #299), beside its random effects:
    /// `chart^-1(chart(P) + sum theta_k f_k + sum eta)`. Refused for any other parameter, and the
    /// only entry such a parameter accepts.
    Chart,
}

/// The explicit form of a curve trajectory in its clock `tau` (issue #216). Each form is written
/// from the grammar's ordinary operations; its slots are the parameters `add_trajectory` takes, in
/// order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TrajectoryForm {
    /// `intercept + slope tau`.
    Linear,
    /// `asymptote + (initial - asymptote) exp(-rate tau)`.
    Exponential,
    /// `lower + (upper - lower) / (1 + exp(-rate (tau - midpoint)))`.
    Logistic,
    /// `initial + emax x^hill / (1 + x^hill)`, `x = tau / t50`: the sigmoid Emax curve
    /// `tau^hill / (t50^hill + tau^hill)`, defined for `tau >= 0`.
    Emax,
    /// `intercept + slope tau + sum_j spline_j g_j(tau)`: a restricted (natural) cubic spline in
    /// the clock with `knots` (at least three, increasing, in the clock's unit), one coefficient
    /// per interior knot, linear beyond the boundary knots. A coefficient's unit is the curve's
    /// per clock unit cubed. Each knot is a point where the curve's third derivative jumps, so a
    /// solve that reads the curve stops there.
    RestrictedCubicSpline { knots: Vec<f64> },
}

/// A subject-level random effect on one of a trajectory's parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryEffect {
    /// The trajectory parameter (one of `parameters`) the effect enters.
    pub parameter: String,
    /// The new random effect's id.
    pub effect: String,
    pub variance: f64,
    /// `multiplicative` (`P exp(eta)`) or `additive` (`P + eta`).
    pub entry: EffectEntry,
}

/// How a trajectory's measurements are scored: Gaussian error on the declared scale, with a new
/// residual parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryMeasurement {
    pub scale: FremMeasurementScale,
    /// The error's standard deviation: `sigma_add` on the identity scale, `sigma_log` on the log.
    pub error: NewParameter,
}

/// One hidden layer of a network `add_network` writes (issue #56).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetworkHiddenLayer {
    pub width: usize,
    pub activation: mantra_model::networks::Activation,
}

/// One transformation of a model package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TransformOperation {
    /// Sets a population parameter's declared value.
    SetInitial { parameter: String, value: f64 },
    /// Sets a covariance cell, both triangles, of the block holding both effects.
    SetCovariance {
        row: String,
        column: String,
        value: f64,
    },
    /// Adds a peripheral compartment. A `one_compartment_linear` becomes the
    /// `mammillary_linear` with one peripheral that has the same central disposition and dose
    /// handling; a `mammillary_linear` gains one more peripheral. Each new parameter is read
    /// through an individual parameter with no random effect: `individuals` names the clearance's
    /// and the volume's, which are `<id>_i` where it is left out.
    AddPeripheral {
        clearance: NewParameter,
        volume: NewParameter,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        individuals: Option<[String; 2]>,
    },
    /// Replaces an endpoint's residual error with one of the five built-in normal kinds,
    /// adding the residual parameters it names that do not exist; a residual parameter no
    /// likelihood reads afterwards is removed.
    SetResidualError {
        endpoint: String,
        /// The likelihood declaration, `{"kind": "proportional_normal", "sigma_prop": ...}`.
        likelihood: Value,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        new_parameters: Vec<NewParameter>,
    },
    /// Multiplies an individual parameter by a covariate effect with a new coefficient.
    AddCovariateEffect {
        individual_parameter: String,
        covariate: String,
        form: CovariateForm,
        reference: f64,
        coefficient: NewParameter,
    },
    /// Adds a covariate term to an individual parameter with new coefficients (issue #85): a
    /// linear, fractional-polynomial or restricted-cubic-spline function of a numeric covariate on
    /// a declared chart, or treatment contrasts of a categorical one, entering as declared.
    AddCovariateTerm {
        individual_parameter: String,
        covariate: String,
        term: CovariateTerm,
        entry: EffectEntry,
        coefficients: Vec<NewParameter>,
    },
    /// Any RFC 6902 patch of the package document, recorded as such.
    JsonPatch { patch: Vec<Value> },
    /// Declares a population parameter; `id` must be new in every class (issue #59).
    AddParameter {
        id: String,
        value: f64,
        /// The unit symbol (`L/h`, `1` for a dimensionless coefficient).
        unit: String,
        domain: ParameterDomain,
        role: ParameterRole,
    },
    /// Changes a population parameter's value, unit or domain; at least one is given.
    SetParameter {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        domain: Option<ParameterDomain>,
    },
    /// Removes a population parameter. A reference left behind is what the compiler reports.
    RemoveParameter { id: String },
    /// Adds a random effect with `variance` to `block`, which grows by a zero row and column
    /// (its Cholesky factor by a `sqrt(variance)` pivot, a block-diagonal structure by a singleton
    /// group), or declares `block` as a subject-level block with that one effect.
    AddRandomEffect {
        effect: String,
        block: String,
        variance: f64,
    },
    /// Removes a random effect and its row and column; an emptied block is removed. An effect
    /// in a `same` group or an `iov_lumped` declaration is refused, and so is one that is not the
    /// last of a block declared by its Cholesky factor.
    RemoveRandomEffect { effect: String },
    /// Declares an individual parameter with the grammar's own `expression`.
    AddIndividual {
        id: String,
        unit: String,
        expression: Expression,
    },
    /// Replaces an individual parameter's expression.
    SetExpression {
        individual: String,
        expression: Expression,
    },
    /// Removes an individual parameter.
    RemoveIndividual { id: String },
    /// Sets the model's single structural component, replacing the one it has.
    SetComponent { component: StructuralComponent },
    /// Adds an endpoint; a residual parameter another endpoint owns is refused.
    AddEndpoint { endpoint: Endpoint },
    /// Removes an endpoint; a residual parameter no likelihood reads afterwards is removed.
    RemoveEndpoint { id: String },
    /// Declares an output port of the model's interface (issue #396): a named quantity over the
    /// model's states, parameters, effects and covariates, which an endpoint may observe
    /// (`prediction: {"output": {"id": ...}}`) and a composition may link. The interface is
    /// declared where the model has none; an id an output already has is refused.
    AddOutput {
        id: String,
        /// The output's unit symbol; without one the output's unit is reported unverified.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        expression: Expression,
    },
    /// Removes an output port; one an endpoint observes is refused, naming the endpoint.
    RemoveOutput { id: String },
    /// Declares an input port of the model's interface (issue #396): the covariate `covariate`,
    /// in `unit`, named as a place a composition may connect a signal. Standalone the model reads
    /// the covariate from the data as it would without the port. An id a port already has, and a
    /// covariate another input port names, are refused.
    AddInput {
        id: String,
        covariate: String,
        unit: String,
    },
    /// Removes an input port.
    RemoveInput { id: String },
    /// Declares a hidden chain several endpoints share (issues #386, #396): its states, logits
    /// and correlations; each member endpoint names it in a `hidden_markov_member` likelihood. An
    /// id a chain already has is refused.
    AddHiddenChain { chain: HiddenMarkovChain },
    /// Removes a hidden chain; one an endpoint is a member of is refused, naming the endpoints.
    RemoveHiddenChain { id: String },
    /// Declares a spatial field (issue #22, PDE slice 1; `docs/differential-pde.md`): a 1D
    /// reaction-diffusion field on a declared mesh with its sensor table, the model's one
    /// structural component. A second field, or one beside a component, is refused.
    AddSpatialField {
        field: mantra_model::spatial_fields::SpatialField,
    },
    /// Removes a spatial field; one an endpoint observes is refused, naming the endpoints.
    RemoveSpatialField { id: String },
    /// Declares a model-event rule (issues #194, #396), after the rules already declared; an id
    /// a rule already has is refused.
    AddModelEventRule { rule: ModelEventRule },
    /// Removes a model-event rule; one another rule is triggered by is refused, naming it.
    RemoveModelEventRule { id: String },
    /// Declares a model-event register (issues #326, #396); an id a register already has is
    /// refused.
    AddModelEventRegister { register: ModelEventRegister },
    /// Removes a model-event register.
    RemoveModelEventRegister { id: String },
    /// Declares, or with no `structure` removes, a subject-level block's covariance structure
    /// (issue #396): the groups of a `block_diagonal` structure partition the block's effects, and
    /// every covariance between two groups must already be exactly zero, in the matrix and in a
    /// declared Cholesky factor. A nonzero one is refused by its cell, never set to zero.
    SetBlockStructure {
        block: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        structure: Option<CovarianceStructure>,
    },
    /// Declares how a covariate is imputed between its series values (issue #396), replacing a
    /// declaration it has. `step_forward` is written as an entry too, though it is the default
    /// for a covariate with none.
    SetCovariateImputation {
        covariate: String,
        imputation: SeriesImputation,
    },
    /// Sets the level a random-effect block is drawn at (issue #396): subject, occasion, period,
    /// inferred occasion or group. A second occasion-tier block, and a non-subject level on a
    /// block with a `same` group or a covariance structure (both subject level only), are
    /// refused.
    SetBlockLevel {
        block: String,
        level: RandomEffectLevel,
    },
    /// Declares a reaction of the model's `generic_ode` component (issue #329): its signed
    /// stoichiometry and rate. Each state it changes has `n * flux` added to its derivative, so a
    /// declaration the compiler proved before is proved after; with `declare_only` the
    /// derivatives are left as they are (declaring the reactions of written dynamics). An id a
    /// reaction already has is refused.
    AddReaction {
        reaction: mantra_model::reactions::Reaction,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        declare_only: bool,
    },
    /// Removes a declared reaction. Its terms leave the derivatives of the states it changes,
    /// each rewritten as `N v` of the reactions that remain, which is exact only where the
    /// derivatives were proved equal to `N v` before (refused otherwise); with `declare_only` the
    /// derivatives are left as they are.
    RemoveReaction {
        id: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        declare_only: bool,
    },
    /// Rewrites every derivative of the `generic_ode` component as `N v` of its declared
    /// reactions (issue #329): a state no reaction changes gets a zero derivative.
    DeriveDerivatives,
    /// Declares a state assignment of the model's `generic_ode` component (issue #329, slice 3):
    /// the values a `reset` event naming it sets its states to. An id an assignment already has
    /// is refused.
    AddAssignment {
        assignment: mantra_model::StateAssignment,
    },
    /// Removes a declared state assignment.
    RemoveAssignment { id: String },
    /// Declares process noise on the model's `generic_ode` component (issue #22, the SDE slice;
    /// `docs/differential-sde.md`): its Wiener drivers and diffusion matrix. A component that
    /// already declares process noise is refused: remove it first.
    AddProcessNoise {
        process_noise: mantra_model::process_noise::ProcessNoise,
    },
    /// Removes the `generic_ode` component's process noise, leaving its drift as an ODE.
    RemoveProcessNoise,
    /// Renames an id of one class everywhere the package reads it; see `rename.rs`.
    Rename {
        class: IdClass,
        from: String,
        to: String,
    },
    /// Sets one slot of `dose_values`; `event` clears it.
    SetDoseValue {
        slot: DoseSlot,
        source: DoseValueSource,
    },
    /// Adds lumped inter-occasion variability (issue #183) to an individual parameter: one eta
    /// per occasion group, `effects` in occasion order or, where they are not named,
    /// `<id>_OCC1` .. `<id>_OCC<max_groups>`, each added to the subject-level
    /// `block` with `variance` and tied to the first by `same`, the parameter multiplied by
    /// `exp` of their sum, and the `iov_lumped` declaration that masks each record to its own
    /// occasion's eta under `rule`. Each eta is a group of its own in the block's covariance
    /// structure, declared if the block has none, so it covaries with nothing (issue #506).
    AddIovLumped {
        id: String,
        individual_parameter: String,
        block: String,
        rule: OccasionRule,
        max_groups: usize,
        variance: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effects: Option<Vec<String>>,
    },
    /// Adds an occasion-level random effect (issue #52) to an individual parameter: `effect`
    /// with `variance` in the occasion-level block `block` (declared under `rule` if the model has
    /// none; an existing occasion block grows by a zero row and column and keeps its rule, which
    /// `rule` must equal), the parameter multiplied by `exp(effect)`.
    AddOccasionEffect {
        effect: String,
        block: String,
        individual_parameter: String,
        rule: OccasionRule,
        variance: f64,
    },
    /// Declares a parameter relation (issue #98, `docs/model-ir.md` "Parameter relations"):
    /// `dependent` determined by `source` through `kind`. The relation's `auxiliary` (every kind
    /// but `same`) is declared with the domain, unit and role the relation requires and the value
    /// that makes the stored dependents and sources satisfy it; values no auxiliary satisfies are
    /// refused. With `block`, the members are effects of that random-effect block.
    RelateParameters {
        id: String,
        /// The relation's kind: `same`, `factor`, `lt`, `le`, `gt` or `ge`.
        relation: mantra_model::parameter_relations::RelationKind,
        dependent: Vec<String>,
        source: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        auxiliary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        form: Option<mantra_model::parameter_relations::RelationForm>,
    },
    /// Removes a parameter relation (issue #98); its dependents keep their values and become free,
    /// and its auxiliary goes with it unless the model reads it elsewhere.
    RemoveRelation { id: String },
    /// Adds a FREM curve trajectory (issue #216): a covariate measured with error over time,
    /// described by `form` in `clock`, with new population parameters and optional subject-level
    /// random effects. Writes the parameters, the effects (their own group of the subject block,
    /// merged with the groups of any `associated_effects`), the curve `curve`, an output port
    /// `output` that is exactly the curve, the measurement endpoint, and the `frem.trajectories`
    /// entry. With `replace_covariate_reads`, every read of the covariate as known data becomes a
    /// read of the curve, and its data declaration is removed.
    AddTrajectory {
        covariate: String,
        curve: String,
        /// The curve's unit symbol: the measured covariate's unit.
        unit: String,
        /// The subject-level block the effects start in a model that has none: `<curve>_IIV` where
        /// it is left out. A model with a subject-level block takes the effects into it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block: Option<String>,
        /// A clock leaf (`{"op": "time", "unit": ...}`, `time_since`, ...).
        clock: Expression,
        form: TrajectoryForm,
        /// One per slot of `form`, in its order.
        parameters: Vec<NewParameter>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        random_effects: Vec<TrajectoryEffect>,
        measurement: TrajectoryMeasurement,
        output: String,
        endpoint: String,
        domain: FremTrajectoryDomain,
        window: FremObservationWindow,
        time_origin: FremTimeOrigin,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        associated_effects: Vec<String>,
        /// The population parameters through which the response reads the curve; non-empty
        /// makes the trajectory structural.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        structural_parameters: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        replace_covariate_reads: bool,
    },
    /// Introduces a population mixture (issue #176: a mixture's class count is a tuning axis):
    /// classes `classes`, in order, with `weights`. Each parameter in `split` becomes one
    /// parameter per class, by the ids it names or `<parameter>_<class>`, with the class's value and the parameter's unit,
    /// domain and role. Every read of the parameter becomes a `mixture_select` over the classes,
    /// the last class the final branch, and the parameter itself is removed. A model that has a
    /// mixture, a parameter that no expression reads, or one a relation names is refused by name.
    AddPopulationMixture {
        id: String,
        classes: Vec<String>,
        weights: mantra_model::MixtureWeights,
        split: Vec<MixtureSplit>,
    },
    /// Removes the population mixture, keeping class `keep` (issue #176): every `mixture_select`
    /// or `mixture_condition` over it becomes the branch `keep` takes, the parameters only the
    /// other classes read are removed, and so is the mixture. A class that overrides a block's
    /// covariance is refused by name: the override would have to become the block's own.
    RemovePopulationMixture { keep: String },
    /// Declares a feed-forward network (issue #56): `inputs` with their scaling, `hidden` layers
    /// in order, then an identity output layer of one unit per entry of `outputs`, every weight
    /// (and, with `bias`, every bias) a new dimensionless real parameter
    /// `<id>_L<l>_W<j>_<k>`/`<id>_L<l>_B<j>` drawn by the Glorot `method` from `seed` and
    /// recorded with the draw's digest. No call is written; read an output with
    /// `network(ID, [...], OUTPUT)`.
    AddNetwork {
        id: String,
        inputs: Vec<mantra_model::networks::NetworkInput>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        hidden: Vec<NetworkHiddenLayer>,
        outputs: Vec<mantra_model::networks::NetworkOutput>,
        bias: bool,
        method: mantra_model::networks::InitializationMethod,
        seed: u64,
        /// A factor on the output layer's draws (issue #103); absent is 1.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_gain: Option<f64>,
    },
    /// Inserts or replaces one network whose slots are stated, together with every expression
    /// that calls it, against a named base package (issue #447). Refused whole, unlike the other
    /// operations, where the result does not compile.
    ApplyNetwork {
        edit: Box<crate::network_edit::NetworkEdit>,
    },
}

/// A population parameter split into one parameter per mixture class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureSplit {
    pub parameter: String,
    /// One value per class, in class order.
    pub values: Vec<f64>,
    /// The class parameters' ids, in class order; `<parameter>_<class>` where left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ids: Option<Vec<String>>,
}

impl MixtureSplit {
    /// The class parameters' ids, one for each of `classes`.
    pub(crate) fn class_ids(&self, classes: &[String]) -> std::result::Result<Vec<String>, String> {
        match &self.ids {
            Some(ids) if ids.len() != classes.len() => Err(format!(
                "`{}` names {} class parameters for {} classes",
                self.parameter,
                ids.len(),
                classes.len()
            )),
            Some(ids) => Ok(ids.clone()),
            None => Ok(classes
                .iter()
                .map(|class| format!("{}_{class}", self.parameter))
                .collect()),
        }
    }
}

impl TransformOperation {
    pub fn word(&self) -> &'static str {
        match self {
            Self::SetInitial { .. } => "set_initial",
            Self::SetCovariance { .. } => "set_covariance",
            Self::AddPeripheral { .. } => "add_peripheral",
            Self::SetResidualError { .. } => "set_residual_error",
            Self::AddCovariateEffect { .. } => "add_covariate_effect",
            Self::AddCovariateTerm { .. } => "add_covariate_term",
            Self::JsonPatch { .. } => "json_patch",
            Self::AddParameter { .. } => "add_parameter",
            Self::SetParameter { .. } => "set_parameter",
            Self::RemoveParameter { .. } => "remove_parameter",
            Self::AddRandomEffect { .. } => "add_random_effect",
            Self::RemoveRandomEffect { .. } => "remove_random_effect",
            Self::AddIndividual { .. } => "add_individual",
            Self::SetExpression { .. } => "set_expression",
            Self::RemoveIndividual { .. } => "remove_individual",
            Self::SetComponent { .. } => "set_component",
            Self::AddEndpoint { .. } => "add_endpoint",
            Self::RemoveEndpoint { .. } => "remove_endpoint",
            Self::Rename { .. } => "rename",
            Self::SetDoseValue { .. } => "set_dose_value",
            Self::AddIovLumped { .. } => "add_iov_lumped",
            Self::AddOccasionEffect { .. } => "add_occasion_effect",
            Self::AddTrajectory { .. } => "add_trajectory",
            Self::RelateParameters { .. } => "relate_parameters",
            Self::RemoveRelation { .. } => "remove_relation",
            Self::AddPopulationMixture { .. } => "add_population_mixture",
            Self::RemovePopulationMixture { .. } => "remove_population_mixture",
            Self::AddNetwork { .. } => "add_network",
            Self::ApplyNetwork { .. } => "apply_network",
            Self::AddOutput { .. } => "add_output",
            Self::RemoveOutput { .. } => "remove_output",
            Self::AddInput { .. } => "add_input",
            Self::RemoveInput { .. } => "remove_input",
            Self::AddHiddenChain { .. } => "add_hidden_chain",
            Self::RemoveHiddenChain { .. } => "remove_hidden_chain",
            Self::AddSpatialField { .. } => "add_spatial_field",
            Self::RemoveSpatialField { .. } => "remove_spatial_field",
            Self::AddModelEventRule { .. } => "add_model_event_rule",
            Self::RemoveModelEventRule { .. } => "remove_model_event_rule",
            Self::AddModelEventRegister { .. } => "add_model_event_register",
            Self::RemoveModelEventRegister { .. } => "remove_model_event_register",
            Self::SetBlockStructure { .. } => "set_block_structure",
            Self::SetCovariateImputation { .. } => "set_covariate_imputation",
            Self::SetBlockLevel { .. } => "set_block_level",
            Self::AddReaction { .. } => "add_reaction",
            Self::RemoveReaction { .. } => "remove_reaction",
            Self::DeriveDerivatives => "derive_derivatives",
            Self::AddAssignment { .. } => "add_assignment",
            Self::RemoveAssignment { .. } => "remove_assignment",
            Self::AddProcessNoise { .. } => "add_process_noise",
            Self::RemoveProcessNoise => "remove_process_noise",
        }
    }
}
