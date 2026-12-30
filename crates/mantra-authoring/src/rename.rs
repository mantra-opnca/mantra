//! Renaming one id of one class everywhere the package reads it (issue #59).
//!
//! The package is walked as JSON, and every string is classified by where it sits — the id of a
//! population parameter, a random effect, an individual parameter, a block, a state, a component,
//! an endpoint or a covariate; or a string that is never one of those (a unit symbol, an enum
//! word, a label, a data name, a declaration's own id). A string equal to the old id at a position
//! this module does not classify refuses the rename naming the position: nothing is renamed by
//! guess, and nothing is renamed in part. A rename whose result does not compile where its source
//! did is refused the same way, so a position the table misses can never leave a dangling
//! reference behind.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::apply::Step;
use crate::expression_text::{node, Declarations};

/// The classes an id can be renamed in.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum IdClass {
    Parameter,
    RandomEffect,
    Individual,
    Block,
    State,
    Component,
    Endpoint,
    Covariate,
    /// An output port of the model's interface (issue #396), and every endpoint observing it.
    Output,
    /// The scientific model's own id (issue #396), which nothing else reads.
    Model,
}

impl IdClass {
    /// Every class, in declaration order.
    pub const ALL: [IdClass; 10] = [
        Self::Parameter,
        Self::RandomEffect,
        Self::Individual,
        Self::Block,
        Self::State,
        Self::Component,
        Self::Endpoint,
        Self::Covariate,
        Self::Output,
        Self::Model,
    ];

    pub fn word(self) -> &'static str {
        match self {
            Self::Parameter => "population parameter",
            Self::RandomEffect => "random effect",
            Self::Individual => "individual parameter",
            Self::Block => "random-effect block",
            Self::State => "state",
            Self::Component => "component",
            Self::Endpoint => "endpoint",
            Self::Covariate => "covariate",
            Self::Output => "output port",
            Self::Model => "model",
        }
    }
}

/// What a string at a position is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Position {
    Id(IdClass),
    /// A string that is never an id of a renameable class.
    Known,
    Unknown,
}

/// Keys whose string value is an enumeration word of the grammar, wherever they sit.
const ENUM_KEYS: &[&str] = &[
    "kind",
    "mode",
    "op",
    "domain",
    "role",
    "form",
    "cmp",
    "function",
    "model",
    "link",
    "transform",
    "curve",
    "before_first_boundary",
    "missing_value",
    "administration",
    "imputation",
    "dosing",
    "level",
    "method",
    "backend",
    "schema_version",
    // A library family, a dosing route, a threshold's direction and a rule's lifecycle (found by
    // the review's reference walk, issue #407).
    "family",
    "route",
    "direction",
    "lifecycle",
    // A clock's or a processed window's words (issues #303, #317).
    "select",
    "side",
    "basis",
    "start_side",
    "end_side",
    "boundary",
    "estimand",
    // A segmented-IOV level's policy (issue #293).
    "inadmissible_count",
    // A delayed state's history series' interpolation (issue #22).
    "interpolation",
];

/// Keys whose string value is a datum's name (a series, a tag, a statistic), a label, or a
/// declaration's own name: never a renameable id.
const DATA_KEYS: &[&str] = &[
    "series",
    "tag",
    "tag_change",
    "statistic",
    "count",
    "threshold",
    "sample_size",
    "value",
    "symbol",
    "description",
    "mixture",
    "class",
];

/// Keys whose string value names a population parameter.
const PARAMETER_KEYS: &[&str] = &[
    "sigma_add",
    "sigma_prop",
    "sigma_log",
    "power",
    "alpha",
    "intercept",
    "slope",
    "lambda",
    "g",
    "h",
    "s",
    "df",
    "nu",
    "mu",
    "sigma",
    "delta",
    "epsilon",
    "typical_value",
    "spread",
    "scale",
    "dispersion",
];

/// Keys whose string value names an individual parameter (a component's slots, a dose value's
/// source, `n` of a transit declaration, the parameter a declaration drives).
const INDIVIDUAL_KEYS: &[&str] = &[
    "clearance",
    "volume",
    "absorption_rate",
    "central_clearance",
    "central_volume",
    "vmax",
    "km",
    "k0",
    "rate_constant",
    "dose_fraction",
    "rate",
    "bioavailability",
    "n",
    "parameter",
];

/// Keys whose string value (or list of strings) names a random effect.
const RANDOM_EFFECT_KEYS: &[&str] = &["effects", "effect", "group_etas", "blocks"];

/// Keys whose string value names a state.
const STATE_KEYS: &[&str] = &[
    "compartments",
    "dose_compartment",
    "target_compartment",
    "compartment",
];

/// The class of a string whose key path (array levels removed) is `keys`, the last being the
/// string's own key; `sibling_source` is the value of a `source` key beside it, where there is one.
fn position(keys: &[&str], sibling_source: Option<&str>) -> Position {
    let keys: Vec<&str> = keys.iter().copied().filter(|k| *k != "[]").collect();
    let keys = keys.as_slice();
    let last = *keys.last().unwrap_or(&"");
    let parent = keys.len().checked_sub(2).map(|i| keys[i]).unwrap_or("");
    let grand = keys.len().checked_sub(3).map(|i| keys[i]).unwrap_or("");
    match keys {
        ["schema_version"] | ["capability_requirements"] => return Position::Known,
        ["data_bindings", ..] | ["extensions", ..] => return Position::Known,
        ["scientific_model", "id"] => return Position::Id(IdClass::Model),
        // A processed value's source label is for a reader (issue #317), though a composition
        // writes there the output port it read.
        ["scientific_model", "processed_values", "source", "label"] => return Position::Known,
        ["scientific_model", "interface", "outputs", "id"]
        | ["scientific_model", "endpoints", "prediction", "output", "id"] => {
            return Position::Id(IdClass::Output)
        }
        ["scientific_model", "parameters", "id"] => return Position::Id(IdClass::Parameter),
        ["scientific_model", "random_effects", "id"] => return Position::Id(IdClass::Block),
        ["scientific_model", "individual_parameters", "id"] => {
            return Position::Id(IdClass::Individual)
        }
        ["scientific_model", "components", "id"] => return Position::Id(IdClass::Component),
        ["scientific_model", "endpoints", "id"] => return Position::Id(IdClass::Endpoint),
        ["scientific_model", "endpoints", "component"] => return Position::Id(IdClass::Component),
        // Model event registers (issue #326) are named by their rules alone: no renameable class;
        // so is a rule itself.
        ["scientific_model", "model_event_registers", "id"]
        | ["scientific_model", "model_events", "id"] => return Position::Known,
        // An endpoint's prediction given as a word of the grammar (`central_concentration`).
        ["scientific_model", "endpoints", "prediction"] => return Position::Known,
        // A time-to-event endpoint's end of follow-up is a covariate (issue #387); found by the
        // review's reference walk (issue #407), before which a rename of it was refused.
        ["scientific_model", "endpoints", "likelihood", "end_of_follow_up"] => {
            return Position::Id(IdClass::Covariate)
        }
        // Its event process (issue #401): the marker series that place risk and assessments, the
        // recurrence clock's word, and a cause's own name and record value are no model ids; a
        // cause's hazard is an output port.
        ["scientific_model", "endpoints", "likelihood", "entry" | "assessments"]
        | ["scientific_model", "endpoints", "likelihood", "risk_gaps", "suspend" | "resume"]
        | ["scientific_model", "endpoints", "likelihood", "process", "clock" | "origin"]
        | ["scientific_model", "endpoints", "likelihood", "causes", "record_value"]
        | ["scientific_model", "endpoints", "likelihood", "causes", "causes", "id"] => {
            return Position::Known
        }
        ["scientific_model", "endpoints", "likelihood", "causes", "causes", "hazard"] => {
            return Position::Id(IdClass::Output)
        }
        // Declared unit definitions (issue #240) name substances: labels, never model ids.
        ["scientific_model", "unit_definitions", ..] => return Position::Known,
        // A shared hidden chain's states are its own names, which its rows and members read.
        ["scientific_model", "hidden_markov_chains", "states"] => return Position::Known,
        // A shared hidden chain (issue #386): its own name, which its members' likelihoods read,
        // is no renameable class; a within-state correlation names its two member endpoints.
        ["scientific_model", "hidden_markov_chains", "id"]
        | ["scientific_model", "endpoints", "likelihood", "chain"] => return Position::Known,
        ["scientific_model", "hidden_markov_chains", "correlations", "members"] => {
            return Position::Id(IdClass::Endpoint)
        }
        // A network (issue #56): its weight and bias slots name population parameters; every
        // other string (its name, its inputs' and outputs' names, units, words, the recipe's
        // digest) is no renameable id.
        ["scientific_model", "networks", "layers", "weights" | "bias", "parameter"] => {
            return Position::Id(IdClass::Parameter)
        }
        ["scientific_model", "networks", ..] => return Position::Known,
        // Process noise (issue #22): its Wiener drivers are its own names, which only its
        // diffusion's rows read; the rows are keyed by state (`map_key_position`).
        ["scientific_model", "components", "process_noise", "drivers"] => return Position::Known,
        // A spatial field (issue #22): its id is the component its endpoints name (its reaction's
        // `state` read of it is classed with it, so a rename moves both); its sensor output is the output port its endpoints observe; its
        // coordinate is the individual parameter its reaction reads. Its sensors' names and
        // codes, its selector (a record value's name) and its words are labels.
        ["scientific_model", "spatial_fields", "id"] => return Position::Id(IdClass::Component),
        ["scientific_model", "spatial_fields", "sensors", "output"] => {
            return Position::Id(IdClass::Output)
        }
        ["scientific_model", "spatial_fields", "domain", "coordinate"] => {
            return Position::Id(IdClass::Individual)
        }
        ["scientific_model", "spatial_fields", "sensors", "selector"]
        | ["scientific_model", "spatial_fields", "sensors", "sensors", "id"]
        | ["scientific_model", "spatial_fields", "sensors", "sensors", "location", _]
        | ["scientific_model", "spatial_fields", "domain", "geometry"] => return Position::Known,
        ["scientific_model", "covariates", "id"] => return Position::Id(IdClass::Covariate),
        // A FREM section (issue #212): its covariate, the row that is its coordinate, its mean.
        ["scientific_model", "frem", "covariates", "covariate"] => {
            return Position::Id(IdClass::Covariate)
        }
        ["scientific_model", "frem", "covariates", "effect"] => {
            return Position::Id(IdClass::RandomEffect)
        }
        ["scientific_model", "frem", "covariates", "mean"] => {
            return Position::Id(IdClass::Parameter)
        }
        // A FREM trajectory (issue #212, Stage 2): the measured covariate, its state, the
        // endpoint that observes it, its effects and the response effects it is associated with.
        ["scientific_model", "frem", "trajectories", "covariate"] => {
            return Position::Id(IdClass::Covariate)
        }
        ["scientific_model", "frem", "trajectories", "state"] => {
            return Position::Id(IdClass::State)
        }
        // A curve trajectory (issue #216) names the individual parameter that is the curve.
        ["scientific_model", "frem", "trajectories", "curve"] => {
            return Position::Id(IdClass::Individual)
        }
        ["scientific_model", "frem", "trajectories", "endpoint"] => {
            return Position::Id(IdClass::Endpoint)
        }
        // A trajectory's measurement scale is a word of the grammar (`identity`, `log`), though
        // `scale` elsewhere names a parameter (issue #336: found by the draft-status sweep).
        ["scientific_model", "frem", "trajectories", "scale"]
        | ["scientific_model", "frem", "trajectories", "time_origin", "anchor"] => {
            return Position::Known
        }
        ["scientific_model", "frem", "trajectories", "effects" | "associated_effects"] => {
            return Position::Id(IdClass::RandomEffect)
        }
        ["scientific_model", "frem", "trajectories", "structural_parameters"] => {
            return Position::Id(IdClass::Parameter)
        }
        // Categorical FREM covariates (issue #302): the covariate, its levels and reference (the
        // data's labels), each shift's parameter (under the effect it shifts), the interactions'
        // covariates, and each cell's logit parameter (its cell's levels are labels).
        ["scientific_model", "frem", "categorical", "covariate"]
        | ["scientific_model", "frem", "interactions", "covariates"] => {
            return Position::Id(IdClass::Covariate)
        }
        ["scientific_model", "frem", "categorical", "levels" | "reference"]
        | ["scientific_model", "frem", "categorical", "model", "shifts", "level"]
        | ["scientific_model", "frem", "interactions", "shifts", "levels", _]
        | ["scientific_model", "frem", "cells", "logits", "levels", _] => return Position::Known,
        // A parameter relation (issue #98): its auxiliary, its block, and (beside no block) its
        // members, which with a block are that block's effects (classified in `walk`).
        ["scientific_model", "parameter_relations", "auxiliary"] => {
            return Position::Id(IdClass::Parameter)
        }
        ["scientific_model", "parameter_relations", "block"] => {
            return Position::Id(IdClass::Block)
        }
        ["scientific_model", "parameter_relations", "dependent" | "source"] => {
            return Position::Id(IdClass::Parameter)
        }
        ["scientific_model", "frem", "categorical", "model", "shifts", "parameters", _]
        | ["scientific_model", "frem", "interactions", "shifts", "parameters", _]
        | ["scientific_model", "frem", "cells", "logits", "parameter"]
        | ["scientific_model", "frem", "categorical", "model", "thresholds"] => {
            return Position::Id(IdClass::Parameter)
        }
        _ => {}
    }
    if last == "id" {
        return match (grand, parent, sibling_source) {
            (_, _, Some("individual")) => Position::Id(IdClass::Individual),
            // A delayed read's parameter lag (issue #22).
            (_, "lag", Some("fixed")) => Position::Id(IdClass::Parameter),
            (_, "residual", _) => Position::Id(IdClass::Parameter),
            (_, "compartment", _) => Position::Id(IdClass::State),
            // An algebraic variable (issue #22) is read as a state, by `state` leaves.
            (_, "algebraic", _) => Position::Id(IdClass::State),
            (_, "output", _) => Position::Known,
            // A declaration's own name: iov_lumped, random_effect_transforms, population_mixture
            // and its classes, gauss_hermite_cohort, residual_effects, bounded_variability, the
            // interface's ports, hidden states, aggregate terms, reactions and state assignments.
            (
                _,
                "iov_lumped"
                | "random_effect_transforms"
                | "population_mixture"
                | "classes"
                | "gauss_hermite_cohort"
                | "residual_effects"
                | "bounded_variability"
                | "parameter_relations"
                | "processed_values"
                | "inputs"
                | "outputs"
                | "states"
                | "terms"
                | "reactions"
                | "assignments",
                _,
            ) => Position::Known,
            _ => Position::Unknown,
        };
    }
    // The clock anchored on an endpoint's own events (issue #401), wherever a hazard reads it.
    if parent == "anchor" && last == "endpoint" {
        return Position::Id(IdClass::Endpoint);
    }
    if parent == "same" && (last == "source" || last == "replicas") {
        return Position::Id(IdClass::RandomEffect);
    }
    if last == "source" {
        return Position::Known;
    }
    if ENUM_KEYS.contains(&last) || DATA_KEYS.contains(&last) {
        return Position::Known;
    }
    if parent == "group" && (last == "covariate" || last == "parent") {
        return Position::Id(IdClass::Covariate);
    }
    if parent == "inputs" && last == "covariate" {
        return Position::Id(IdClass::Covariate);
    }
    if (last == "from" || last == "to") && parent == "transfers" {
        return Position::Id(IdClass::State);
    }
    if last == "from" || last == "to" || last == "state" {
        // Hidden Markov rows and targets name hidden states.
        return Position::Known;
    }
    if last == "parameters" && parent == "likelihood"
        || last == "parameters" && grand == "likelihood"
    {
        // A custom likelihood's parameter list.
        return Position::Id(IdClass::Parameter);
    }
    if PARAMETER_KEYS.contains(&last) {
        return Position::Id(IdClass::Parameter);
    }
    if INDIVIDUAL_KEYS.contains(&last) {
        return Position::Id(IdClass::Individual);
    }
    if RANDOM_EFFECT_KEYS.contains(&last) {
        return Position::Id(IdClass::RandomEffect);
    }
    if STATE_KEYS.contains(&last) {
        return Position::Id(IdClass::State);
    }
    // The register a `set` changes (issue #326) is a register's name.
    if last == "register" {
        return Position::Known;
    }
    Position::Unknown
}

/// The class of id a string field holds, by its key path from the package root (issue #336:
/// `model explain` says which declaration a slot names from the table a rename reads).
pub(crate) fn reference_class(keys: &[&str], sibling_source: Option<&str>) -> Option<IdClass> {
    match position(keys, sibling_source) {
        Position::Id(class) => Some(class),
        Position::Known | Position::Unknown => None,
    }
}

/// The class of the keys of an object at `keys` (array levels marked `[]`), where the object is
/// a map keyed by ids; an array's item is never one.
fn map_key_position(keys: &[&str]) -> Option<Position> {
    // A categorical FREM section's maps (issue #302): a shift's parameters by the effect they
    // shift, and a cell's or an interaction's levels by covariate.
    let named: Vec<&str> = keys.iter().copied().filter(|k| *k != "[]").collect();
    match named.as_slice() {
        ["scientific_model", "frem", "categorical", "model", "shifts", "parameters"]
        | ["scientific_model", "frem", "interactions", "shifts", "parameters"] => {
            return Some(Position::Id(IdClass::RandomEffect))
        }
        ["scientific_model", "frem", "interactions", "shifts", "levels"]
        | ["scientific_model", "frem", "cells", "logits", "levels"] => {
            return Some(Position::Id(IdClass::Covariate))
        }
        // A state assignment's values (issue #329) are keyed by the states it sets.
        [.., "components", "assignments", "values"] => return Some(Position::Id(IdClass::State)),
        // A diffusion matrix (issue #22) is keyed by the states it drives; each row by the
        // component's own Wiener drivers, which are labels.
        [.., "components", "process_noise", "diffusion"] => {
            return Some(Position::Id(IdClass::State))
        }
        [.., "components", "process_noise", "diffusion", _] => return Some(Position::Known),
        _ => {}
    }
    match keys.last().copied() {
        // A reaction's stoichiometry (issue #329) is keyed by the states it changes, and a
        // state's declared history (issue #22) by the state.
        Some("initial_state" | "state_units" | "stoichiometry" | "history") => {
            Some(Position::Id(IdClass::State))
        }
        Some(
            "random_effect_covariance_overrides" | "random_effect_covariance_cholesky_overrides",
        ) => Some(Position::Id(IdClass::Block)),
        Some("parameters") => Some(Position::Known),
        Some("mappings") => Some(Position::Known),
        _ => None,
    }
}

/// The class of a string field of an expression node.
fn expression_position(op: &str, field: &str) -> Position {
    match (op, field) {
        ("fixed", "id") | ("sigma", "id") => Position::Id(IdClass::Parameter),
        ("random_effect", "id") | ("omega", "row" | "col") => Position::Id(IdClass::RandomEffect),
        ("transformed_random_effect", "effect") => Position::Id(IdClass::RandomEffect),
        ("individual", "id") => Position::Id(IdClass::Individual),
        ("state", "id") | ("delayed", "state") => Position::Id(IdClass::State),
        ("omega", "block") => Position::Id(IdClass::Block),
        ("covariate" | "has_covariate_occurred" | "categorical_covariate_equals", "id") => {
            Position::Id(IdClass::Covariate)
        }
        ("categorical_select" | "categorical_condition", "covariate") => {
            Position::Id(IdClass::Covariate)
        }
        ("summary" | "has_summary" | "record_value" | "has_record_value", "id") => Position::Known,
        // A processed value (issue #317) is named by its declaration alone.
        ("processed" | "has_processed", "id") => Position::Known,
        // A model event register (issue #326) is named by its rules alone; what a guard assesses
        // names an endpoint.
        ("register", "id") => Position::Known,
        // A network call (issue #56) names a network and one of its outputs: no renameable class.
        ("network", "network" | "output") => Position::Known,
        ("assessed", "endpoint") => Position::Id(IdClass::Endpoint),
        // A clock's unit (issue #303) is a UCUM symbol, never a model id; its anchor's words and a
        // reached event's rule (issue #194) are no renameable class either (issue #407).
        (_, "symbol" | "select" | "side" | "basis" | "rule") => Position::Known,
        (
            _,
            "op" | "form" | "cmp" | "function" | "value" | "mixture" | "class" | "equal_to"
            | "not_equal_to",
        ) => Position::Known,
        _ => Position::Unknown,
    }
}

/// What the walk does with one classified string (or id-keyed map key) at `path`.
type Visit<'a> = dyn FnMut(&mut String, Position, &str) -> Step<()> + 'a;

/// The walk over a package document that classifies every string by where it sits. A rename and
/// the reference listing (issue #336) are two visitors of the one walk.
struct Renamer<'a> {
    visit: &'a mut Visit<'a>,
}

impl Renamer<'_> {
    fn string(&mut self, s: &mut String, position: Position, path: &str) -> Step<()> {
        (self.visit)(s, position, path)
    }

    fn walk(&mut self, value: &mut Value, keys: &mut Vec<String>, path: &str) -> Step<()> {
        match value {
            Value::Object(map) => {
                let op = map
                    .get("op")
                    .and_then(Value::as_str)
                    .filter(|op| node(op).is_some())
                    .map(String::from);
                let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
                if let Some(key_position) = map_key_position(&key_refs) {
                    let entries: Vec<(String, Value)> =
                        map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    map.clear();
                    for (mut key, mut child) in entries {
                        self.string(&mut key, key_position, &format!("{path}.<key>"))?;
                        keys.push(key.clone());
                        // A string value of an id-keyed map is classified by its own path where
                        // that path is a known position (a categorical FREM shift's parameter,
                        // issue #302); elsewhere such a value is a label, as it always was.
                        if let Value::String(text) = &mut child {
                            let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
                            let value_position = position(&key_refs, None);
                            if !matches!(value_position, Position::Unknown) {
                                self.string(text, value_position, &format!("{path}.{key}"))?;
                            }
                        } else {
                            self.walk(&mut child, keys, &format!("{path}.{key}"))?;
                        }
                        keys.pop();
                        map.insert(key, child);
                    }
                    return Ok(());
                }
                let sibling_source = map.get("source").and_then(Value::as_str).map(String::from);
                // A relation between a block's effects (issue #98) names effects, not parameters.
                let named: Vec<&str> = key_refs.iter().copied().filter(|k| *k != "[]").collect();
                let relation_effects = named == ["scientific_model", "parameter_relations"]
                    && map.contains_key("block");
                for (key, child) in map.iter_mut() {
                    let child_path = format!("{path}.{key}");
                    if relation_effects && (key == "dependent" || key == "source") {
                        for (i, item) in child.as_array_mut().into_iter().flatten().enumerate() {
                            if let Value::String(s) = item {
                                self.string(
                                    s,
                                    Position::Id(IdClass::RandomEffect),
                                    &format!("{child_path}[{i}]"),
                                )?;
                            }
                        }
                        continue;
                    }
                    keys.push(key.clone());
                    if let Value::String(s) = child {
                        let position = match &op {
                            // The one state a spatial field's expressions may read is the field
                            // itself (issue #22): that leaf names the field, so a rename of the
                            // field reaches it.
                            Some(op) => match expression_position(op, key) {
                                Position::Id(IdClass::State)
                                    if keys.get(1).map(String::as_str)
                                        == Some("spatial_fields") =>
                                {
                                    Position::Id(IdClass::Component)
                                }
                                other => other,
                            },
                            None => {
                                let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
                                position(&key_refs, sibling_source.as_deref())
                            }
                        };
                        self.string(s, position, &child_path)?;
                    } else {
                        self.walk(child, keys, &child_path)?;
                    }
                    keys.pop();
                }
                Ok(())
            }
            Value::Array(items) => {
                let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
                let list_position = position(&key_refs, None);
                for (i, item) in items.iter_mut().enumerate() {
                    let child_path = format!("{path}[{i}]");
                    if let Value::String(s) = item {
                        self.string(s, list_position, &child_path)?;
                    } else {
                        keys.push("[]".into());
                        self.walk(item, keys, &child_path)?;
                        keys.pop();
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// What a package declares in each class.
pub(crate) fn declared_in(document: &Value, class: IdClass) -> Vec<String> {
    let model = &document["scientific_model"];
    let d = Declarations::of_value(model);
    let ids = |key: &str| -> Vec<String> {
        model[key]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| e.get("id").and_then(Value::as_str).map(String::from))
            .collect()
    };
    match class {
        IdClass::Parameter => d.parameters.into_iter().collect(),
        IdClass::RandomEffect => d.random_effects.into_iter().collect(),
        IdClass::Individual => d.individuals.into_iter().collect(),
        IdClass::Covariate => d.covariates.into_iter().collect(),
        // A `generic_ode`'s compartments and algebraic variables (issue #22) only: a closed-form
        // kernel's state names, which an expression may read, are the grammar's and never renamed.
        IdClass::State => model["components"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|component| component["kind"] == "generic_ode")
            .flat_map(|component| {
                component["compartments"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .chain(
                        component["algebraic"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(|variable| &variable["id"]),
                    )
            })
            .filter_map(|state| state.as_str().map(String::from))
            .collect(),
        IdClass::Block => ids("random_effects"),
        // A spatial field (issue #22) is the component its endpoints name.
        IdClass::Component => ids("components")
            .into_iter()
            .chain(ids("spatial_fields"))
            .collect(),
        IdClass::Endpoint => ids("endpoints"),
        // A spatial field's sensor output is the output its endpoints observe.
        IdClass::Output => model["interface"]["outputs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|e| e.get("id").and_then(Value::as_str).map(String::from))
            .chain(
                model["spatial_fields"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|f| f["sensors"]["output"].as_str().map(String::from)),
            )
            .collect(),
        IdClass::Model => model["id"].as_str().map(String::from).into_iter().collect(),
    }
}

/// Renames `from` to `to` in `class` throughout the package document.
pub(crate) fn rename(document: &mut Value, class: IdClass, from: &str, to: &str) -> Step<()> {
    if from == to {
        return Err(format!("`{from}` is renamed to itself"));
    }
    if !declared_in(document, class).iter().any(|id| id == from) {
        return Err(format!("the model declares no {} `{from}`", class.word()));
    }
    // The model's own id is no name an expression or a declaration reads, and an output port is
    // read only by the endpoints observing it (a composition names a port after the endpoint or
    // state it carries), so each is a namespace of its own.
    let namespace = |c: IdClass| match c {
        IdClass::Model => 1,
        IdClass::Output => 2,
        _ => 0,
    };
    let taken: Vec<IdClass> = IdClass::ALL
        .into_iter()
        .filter(|c| namespace(*c) == namespace(class))
        .filter(|c| declared_in(document, *c).iter().any(|id| id == to))
        .collect();
    if let Some(class) = taken.first() {
        let word = class.word();
        let article = if word.starts_with(['a', 'e', 'i', 'o', 'u']) {
            "an"
        } else {
            "a"
        };
        return Err(format!("`{to}` is already {article} {word} of the model"));
    }
    let mut renamed = document.clone();
    let mut visit = |s: &mut String, position: Position, path: &str| -> Step<()> {
        if s != from {
            return Ok(());
        }
        match position {
            Position::Id(found) if found == class => {
                *s = to.to_string();
                Ok(())
            }
            Position::Id(_) | Position::Known => Ok(()),
            Position::Unknown => Err(format!(
                "`{from}` also appears at `{path}`, a position this rename does not classify; \
                 nothing was renamed"
            )),
        }
    };
    Renamer { visit: &mut visit }.walk(&mut renamed, &mut Vec::new(), "$")?;
    if let Some(error) = compile_error(&renamed) {
        if compile_error(document).is_none() {
            return Err(format!(
                "renaming `{from}` left the model not compiling ({error}); nothing was renamed"
            ));
        }
    }
    *document = renamed;
    Ok(())
}

/// One id read at one position of a package document: its class, and the path of the string
/// (array members by index, as the rename's refusals name them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IdPosition {
    pub path: String,
    pub class: IdClass,
    pub id: String,
}

/// Every string of the document that sits at an id position of a renameable class, declarations
/// and references alike, in document order.
pub(crate) fn id_positions(document: &Value) -> Vec<IdPosition> {
    let mut out = Vec::new();
    let mut visit = |s: &mut String, position: Position, path: &str| -> Step<()> {
        if let Position::Id(class) = position {
            out.push(IdPosition {
                path: path.to_string(),
                class,
                id: s.clone(),
            });
        }
        Ok(())
    };
    let mut copy = document.clone();
    Renamer { visit: &mut visit }
        .walk(&mut copy, &mut Vec::new(), "$")
        .expect("a visitor that refuses nothing");
    out
}

/// Every string of the document whose position the walk does not classify (issue #407): where
/// one exists, a listing of who reads an id is incomplete, since that string may be a reference.
pub(crate) fn unclassified_positions(document: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut visit = |_: &mut String, position: Position, path: &str| -> Step<()> {
        if position == Position::Unknown {
            out.push(path.to_string());
        }
        Ok(())
    };
    let mut copy = document.clone();
    Renamer { visit: &mut visit }
        .walk(&mut copy, &mut Vec::new(), "$")
        .expect("a visitor that refuses nothing");
    out
}

fn compile_error(document: &Value) -> Option<String> {
    match serde_json::from_value::<mantra_model::ModelPackage>(document.clone()) {
        Ok(package) => package.compile().err().map(|e| e.to_string()),
        Err(e) => Some(e.to_string()),
    }
}
