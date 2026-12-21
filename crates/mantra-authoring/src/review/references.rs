//! Who reads each declaration (issue #407): one index over every id position of the package,
//! direct and through the declarations a read passes through (individual parameters, output
//! ports, networks), each read with the declaration that makes it, where within it, and how.
//!
//! The positions come from the walk `rename` classifies (`id_positions`), so a reference the
//! grammar can hold is found wherever it sits: a hidden chain's transition logit, a network's
//! weight slot, a FREM covariate. Where the walk meets a string it does not classify, a listing is
//! incomplete and says so: an empty listing is `unused` only when nothing was left unclassified.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use mantra_model::ScientificModel;

use crate::expression_text::{node, Declarations};
use crate::rename::{id_positions, unclassified_positions, IdClass};

/// A section of a scientific model: one per field of [`ScientificModel`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Section {
    Id,
    Parameters,
    RandomEffects,
    IndividualParameters,
    Components,
    Endpoints,
    Covariates,
    IovLumped,
    RandomEffectTransforms,
    DoseValues,
    PopulationMixture,
    GaussHermiteCohort,
    ResidualEffects,
    BoundedVariability,
    Interface,
    Frem,
    ProcessedValues,
    UnitDefinitions,
    ParameterRelations,
    ModelEvents,
    HiddenMarkovChains,
    ModelEventRegisters,
    Networks,
    SpatialFields,
}

impl Section {
    pub const ALL: [Section; 24] = [
        Self::Id,
        Self::Parameters,
        Self::RandomEffects,
        Self::IndividualParameters,
        Self::Components,
        Self::Endpoints,
        Self::Covariates,
        Self::IovLumped,
        Self::RandomEffectTransforms,
        Self::DoseValues,
        Self::PopulationMixture,
        Self::GaussHermiteCohort,
        Self::ResidualEffects,
        Self::BoundedVariability,
        Self::Interface,
        Self::Frem,
        Self::ProcessedValues,
        Self::UnitDefinitions,
        Self::ParameterRelations,
        Self::ModelEvents,
        Self::HiddenMarkovChains,
        Self::ModelEventRegisters,
        Self::Networks,
        Self::SpatialFields,
    ];

    /// The section's key in the package.
    pub fn key(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::Parameters => "parameters",
            Self::RandomEffects => "random_effects",
            Self::IndividualParameters => "individual_parameters",
            Self::Components => "components",
            Self::Endpoints => "endpoints",
            Self::Covariates => "covariates",
            Self::IovLumped => "iov_lumped",
            Self::RandomEffectTransforms => "random_effect_transforms",
            Self::DoseValues => "dose_values",
            Self::PopulationMixture => "population_mixture",
            Self::GaussHermiteCohort => "gauss_hermite_cohort",
            Self::ResidualEffects => "residual_effects",
            Self::BoundedVariability => "bounded_variability",
            Self::Interface => "interface",
            Self::Frem => "frem",
            Self::ProcessedValues => "processed_values",
            Self::UnitDefinitions => "unit_definitions",
            Self::ParameterRelations => "parameter_relations",
            Self::ModelEvents => "model_events",
            Self::HiddenMarkovChains => "hidden_markov_chains",
            Self::ModelEventRegisters => "model_event_registers",
            Self::Networks => "networks",
            Self::SpatialFields => "spatial_fields",
        }
    }

    /// The word a reader in the section is named by.
    pub fn word(self) -> &'static str {
        match self {
            Self::Id => "model",
            Self::Parameters => "parameter",
            Self::RandomEffects => "block",
            Self::IndividualParameters => "individual",
            Self::Components => "component",
            Self::Endpoints => "endpoint",
            Self::Covariates => "covariate imputation",
            Self::IovLumped => "lumped IOV",
            Self::RandomEffectTransforms => "effect transform",
            Self::DoseValues => "dose values",
            Self::PopulationMixture => "population mixture",
            Self::GaussHermiteCohort => "Gauss-Hermite cohort",
            Self::ResidualEffects => "residual effect",
            Self::BoundedVariability => "bounded variability",
            Self::Interface => "interface",
            Self::Frem => "FREM",
            Self::ProcessedValues => "processed value",
            Self::UnitDefinitions => "unit definitions",
            Self::ParameterRelations => "parameter relation",
            Self::ModelEvents => "model-event rule",
            Self::HiddenMarkovChains => "hidden chain",
            Self::ModelEventRegisters => "model-event register",
            Self::Networks => "network",
            Self::SpatialFields => "spatial field",
        }
    }

    pub fn of_key(key: &str) -> Option<Section> {
        Self::ALL.into_iter().find(|s| s.key() == key)
    }
}

/// Every field of the scientific model, destructured without `..`: a field the grammar gains does
/// not compile until it is given a [`Section`] here, and a test holds [`Section::ALL`] to the
/// generated schema's fields.
#[allow(dead_code)]
fn every_field_has_a_section(model: &ScientificModel) {
    let ScientificModel {
        id: _,
        parameters: _,
        random_effects: _,
        individual_parameters: _,
        components: _,
        endpoints: _,
        covariates: _,
        iov_lumped: _,
        random_effect_transforms: _,
        dose_values: _,
        population_mixture: _,
        gauss_hermite_cohort: _,
        residual_effects: _,
        bounded_variability: _,
        interface: _,
        frem: _,
        processed_values: _,
        unit_definitions: _,
        parameter_relations: _,
        model_events: _,
        hidden_markov_chains: _,
        model_event_registers: _,
        networks: _,
        spatial_fields: _,
    } = model;
}

/// How a declaration reads an id.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Relation {
    /// Inside an expression: an equation, a derivative, an output's definition, a logit.
    Equation,
    /// A structural component's slot names the individual parameter.
    Slot,
    /// A likelihood or hidden-chain field binds the parameter (a residual scale, a family
    /// parameter, a weight, a correlation).
    LikelihoodBinding,
    /// An endpoint observes an output port or a state.
    PredictionSource,
    /// The effect is a member of a covariance block (or a replica of one).
    CovarianceMembership,
    /// The parameter is a weight or bias of a network.
    NetworkWeight,
    /// The parameter or effect is ordered or scaled against another by a declared relation.
    ParameterRelation,
    /// The covariate, effect or parameter is part of the FREM joint covariate model.
    JointCovariateModel,
    /// The endpoint is a correlated member of a shared hidden chain.
    ChainMembership,
    /// An interface input port is bound to the covariate.
    InputPort,
    /// Any other declaration field naming the id (a dose value's source, a lumped IOV's effects,
    /// an effect transform's target): a reference whose role is the field's own.
    DeclarationField,
}

impl Relation {
    pub fn word(self) -> &'static str {
        match self {
            Self::Equation => "equation",
            Self::Slot => "slot",
            Self::LikelihoodBinding => "likelihood binding",
            Self::PredictionSource => "prediction source",
            Self::CovarianceMembership => "covariance member",
            Self::NetworkWeight => "network weight",
            Self::ParameterRelation => "relation",
            Self::JointCovariateModel => "joint covariate model",
            Self::ChainMembership => "chain member",
            Self::InputPort => "input port",
            Self::DeclarationField => "declared field",
        }
    }
}

/// One read of an id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reader {
    /// The declaration that reads it, as `<word> <id>` (`component MYELO`, `endpoint CONC`).
    pub consumer: String,
    pub section: Section,
    pub relation: Relation,
    /// Where within that declaration (`d(A)/dt`, `clearance`, `likelihood.parameters.sigma`).
    pub at: String,
    /// The declarations the read passes through, nearest the id first (`CL_i`, `output CP`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub via: Vec<String>,
}

impl Reader {
    pub fn text(&self) -> String {
        let mut text = self.consumer.clone();
        if !self.at.is_empty() {
            text.push_str(&format!(" {}", self.at));
        }
        if !self.via.is_empty() {
            text.push_str(&format!(" via {}", self.via.join(" > ")));
        }
        text
    }
}

/// The readers of one id, and whether the listing is complete.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Readers {
    /// `false` where the walk left a string it does not classify: an empty listing then means
    /// "none found", not "unused".
    pub complete: bool,
    pub readers: Vec<Reader>,
}

impl Readers {
    /// The listing as text, at most `limit` readers: `unused` only when complete.
    pub fn text(&self, limit: usize) -> String {
        if self.readers.is_empty() {
            return if self.complete {
                "unused".into()
            } else {
                "no reader found (the reference walk is incomplete: see coverage)".into()
            };
        }
        let mut parts: Vec<String> = self.readers.iter().take(limit).map(Reader::text).collect();
        if self.readers.len() > limit {
            parts.push(format!(
                "+{} more (--format json lists every one)",
                self.readers.len() - limit
            ));
        }
        parts.join("; ")
    }

    /// The consumers, once each, in order.
    pub fn consumers(&self) -> Vec<String> {
        let mut seen = BTreeSet::new();
        self.readers
            .iter()
            .filter(|r| seen.insert(r.consumer.clone()))
            .map(|r| r.consumer.clone())
            .collect()
    }
}

/// What the reference walk covered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceCoverage {
    pub complete: bool,
    /// The strings the walk does not classify, by path.
    pub unclassified_positions: Vec<String>,
    /// A read naming an id no declaration of its class declares (a draft), by path.
    pub unresolved: Vec<UnresolvedReference>,
    /// Chains of intermediate declarations that read themselves.
    pub cycles: Vec<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnresolvedReference {
    pub class: String,
    pub id: String,
    pub path: String,
}

/// One segment of a position path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Segment {
    Key(String),
    Index(usize),
}

/// The segments of a `$.a.b[0].c` path.
pub(crate) fn segments(path: &str) -> Vec<Segment> {
    let mut out = Vec::new();
    for piece in path
        .trim_start_matches('$')
        .split('.')
        .filter(|p| !p.is_empty())
    {
        let (key, mut rest) = match piece.find('[') {
            Some(at) => (&piece[..at], &piece[at..]),
            None => (piece, ""),
        };
        if !key.is_empty() {
            out.push(Segment::Key(key.to_string()));
        }
        while let Some(close) = rest.find(']') {
            if let Ok(index) = rest[1..close].parse() {
                out.push(Segment::Index(index));
            }
            rest = &rest[close + 1..];
        }
    }
    out
}

fn child<'a>(value: &'a Value, segment: &Segment) -> Option<&'a Value> {
    match segment {
        Segment::Key(key) => value.get(key),
        Segment::Index(index) => value.get(*index),
    }
}

pub(crate) fn is_expression(value: &Value) -> bool {
    value
        .get("op")
        .and_then(Value::as_str)
        .is_some_and(|op| node(op).is_some())
}

fn label(segments: &[Segment]) -> String {
    let mut out = String::new();
    for segment in segments {
        match segment {
            Segment::Key(key) => {
                if !out.is_empty() {
                    out.push('.');
                }
                out.push_str(key);
            }
            Segment::Index(index) => out.push_str(&format!("[{index}]")),
        }
    }
    out
}

/// A position within an entry as a reader would name it: an array member by its own `state` or
/// `id` where it has one (`emissions[exacerbation]`), and without the `residual.id` that only
/// says how the id is held.
fn named_label(entry: &Value, segments: &[Segment]) -> String {
    let mut at = entry;
    let mut named = Vec::with_capacity(segments.len());
    for segment in segments {
        let next = child(at, segment);
        named.push(match (segment, next) {
            (Segment::Index(i), Some(item)) => match item
                .get("state")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
            {
                Some(name) => Segment::Key(format!("[{name}]")),
                None => Segment::Index(*i),
            },
            _ => segment.clone(),
        });
        match next {
            Some(next) => at = next,
            None => break,
        }
    }
    while matches!(named.last(), Some(Segment::Key(k)) if k == "id" || k == "residual") {
        named.pop();
    }
    label(&named).replace(".[", "[")
}

/// A read before it is attributed transitively.
#[derive(Debug, Clone)]
struct Direct {
    consumer: Consumer,
    relation: Relation,
    at: String,
}

/// The declaration a read sits in.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Consumer {
    section: Section,
    /// The entry's own name (an id, or `#index` where it has none).
    name: String,
    /// The intermediate it is, where its own readers extend a read (an individual parameter, an
    /// output port, a network).
    intermediate: Option<(Intermediate, String)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Intermediate {
    Individual,
    Output,
    Network,
}

impl Intermediate {
    fn label(self, name: &str) -> String {
        match self {
            Self::Individual => name.to_string(),
            Self::Output => format!("output {name}"),
            Self::Network => format!("network {name}"),
        }
    }
}

impl Consumer {
    fn text(&self) -> String {
        match self.section {
            // An interface or FREM entry names its own kind.
            Section::Interface | Section::Frem => self.name.clone(),
            _ => format!("{} {}", self.section.word(), self.name),
        }
    }
}

/// The index of every read in one package document.
pub struct ReferenceIndex {
    direct: BTreeMap<(IdClass, String), Vec<Direct>>,
    /// Reads of each intermediate, by its kind and name.
    intermediate: BTreeMap<(Intermediate, String), Vec<Direct>>,
    pub coverage: ReferenceCoverage,
}

impl ReferenceIndex {
    /// The index of `document`, a whole package.
    pub fn new(document: &Value) -> Self {
        let model = &document["scientific_model"];
        let declared = Declarations::of_value(model);
        let mut direct: BTreeMap<(IdClass, String), Vec<Direct>> = BTreeMap::new();
        let mut intermediate: BTreeMap<(Intermediate, String), Vec<Direct>> = BTreeMap::new();
        let mut unresolved = Vec::new();
        for position in id_positions(document) {
            let segments = segments(&position.path);
            let Some(read) = attribute(document, &segments, position.class) else {
                continue;
            };
            let known = match position.class {
                IdClass::Parameter => Some(&declared.parameters),
                IdClass::RandomEffect => Some(&declared.random_effects),
                IdClass::Individual => Some(&declared.individuals),
                // A covariate is a name the events supply, never declared by the package.
                IdClass::Covariate
                | IdClass::Block
                | IdClass::State
                | IdClass::Component
                | IdClass::Endpoint
                | IdClass::Output
                | IdClass::Model => None,
            };
            if known.is_some_and(|known| !known.contains(&position.id)) {
                unresolved.push(UnresolvedReference {
                    class: position.class.word().into(),
                    id: position.id.clone(),
                    path: position.path.clone(),
                });
            }
            let through = match position.class {
                IdClass::Individual => Some(Intermediate::Individual),
                IdClass::Output => Some(Intermediate::Output),
                IdClass::Parameter
                | IdClass::RandomEffect
                | IdClass::Block
                | IdClass::State
                | IdClass::Component
                | IdClass::Endpoint
                | IdClass::Covariate
                | IdClass::Model => None,
            };
            if let Some(kind) = through {
                intermediate
                    .entry((kind, position.id.clone()))
                    .or_default()
                    .push(read.clone());
            }
            direct
                .entry((position.class, position.id))
                .or_default()
                .push(read);
        }
        // A network call names its network by a string no rename class holds (issue #56).
        let mut calls = Vec::new();
        network_calls(
            model,
            &mut vec![Segment::Key("scientific_model".into())],
            &mut calls,
        );
        for (network, path) in calls {
            if let Some(read) = attribute(document, &path, IdClass::Parameter) {
                intermediate
                    .entry((Intermediate::Network, network))
                    .or_default()
                    .push(read);
            }
        }
        let unclassified = unclassified_positions(document);
        let mut index = ReferenceIndex {
            direct,
            intermediate,
            coverage: ReferenceCoverage {
                complete: unclassified.is_empty(),
                unclassified_positions: unclassified,
                unresolved,
                cycles: Vec::new(),
            },
        };
        index.coverage.cycles = index.cycles();
        index
    }

    /// Every reader of `id` of `class`, direct and through intermediates.
    pub fn readers(&self, class: IdClass, id: &str) -> Readers {
        let mut readers = Vec::new();
        let mut stack = Vec::new();
        for read in self
            .direct
            .get(&(class, id.to_string()))
            .into_iter()
            .flatten()
        {
            self.extend(read, &mut stack, &mut readers);
        }
        Readers {
            complete: self.coverage.complete,
            readers,
        }
    }

    fn intermediate_readers(&self, kind: Intermediate, name: &str) -> Readers {
        let mut readers = Vec::new();
        let mut stack = vec![(kind, name.to_string())];
        for read in self
            .intermediate
            .get(&(kind, name.to_string()))
            .into_iter()
            .flatten()
        {
            self.extend(read, &mut stack, &mut readers);
        }
        // The read starts at the intermediate itself: it is not its own `via`.
        for reader in &mut readers {
            reader.via.remove(0);
        }
        Readers {
            complete: self.coverage.complete,
            readers,
        }
    }

    /// The endpoints (and anything else) reading an output port.
    pub fn output_readers(&self, output: &str) -> Readers {
        self.intermediate_readers(Intermediate::Output, output)
    }

    /// The expressions calling a network.
    pub fn network_readers(&self, network: &str) -> Readers {
        self.intermediate_readers(Intermediate::Network, network)
    }

    fn extend(
        &self,
        read: &Direct,
        stack: &mut Vec<(Intermediate, String)>,
        out: &mut Vec<Reader>,
    ) {
        out.push(Reader {
            consumer: read.consumer.text(),
            section: read.consumer.section,
            relation: read.relation,
            at: read.at.clone(),
            via: stack.iter().map(|(kind, name)| kind.label(name)).collect(),
        });
        let Some(next) = read.consumer.intermediate.clone() else {
            return;
        };
        if stack.contains(&next) {
            return;
        }
        stack.push(next.clone());
        for further in self.intermediate.get(&next).into_iter().flatten() {
            self.extend(further, stack, out);
        }
        stack.pop();
    }

    /// The chains of intermediates that read themselves, each named once from its first member.
    fn cycles(&self) -> Vec<Vec<String>> {
        let mut found: BTreeSet<Vec<String>> = BTreeSet::new();
        for start in self.intermediate.keys() {
            let mut path = vec![start.clone()];
            self.find_cycles(start, &mut path, &mut found);
        }
        found.into_iter().collect()
    }

    fn find_cycles(
        &self,
        start: &(Intermediate, String),
        path: &mut Vec<(Intermediate, String)>,
        found: &mut BTreeSet<Vec<String>>,
    ) {
        let last = path.last().cloned().expect("a nonempty path");
        for read in self.intermediate.get(&last).into_iter().flatten() {
            let Some(next) = read.consumer.intermediate.clone() else {
                continue;
            };
            if &next == start {
                let mut names: Vec<String> =
                    path.iter().map(|(kind, name)| kind.label(name)).collect();
                let first = names
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                names.rotate_left(first);
                found.insert(names);
            } else if !path.contains(&next) {
                path.push(next);
                self.find_cycles(start, path, found);
                path.pop();
            }
        }
    }
}

fn network_calls(value: &Value, path: &mut Vec<Segment>, out: &mut Vec<(String, Vec<Segment>)>) {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some("network") {
                if let Some(network) = map.get("network").and_then(Value::as_str) {
                    let mut at = path.clone();
                    at.push(Segment::Key("network".into()));
                    out.push((network.to_string(), at));
                }
            }
            for (key, child) in map {
                path.push(Segment::Key(key.clone()));
                network_calls(child, path, out);
                path.pop();
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                path.push(Segment::Index(i));
                network_calls(item, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

/// The declaration a position sits in, where within it, and how it reads the id there; `None`
/// for a declaration's own id and for strings outside the scientific model.
fn attribute(document: &Value, segments: &[Segment], class: IdClass) -> Option<Direct> {
    let [Segment::Key(root), Segment::Key(key), rest @ ..] = segments else {
        return None;
    };
    if root != "scientific_model" {
        return None;
    }
    let section = Section::of_key(key)?;
    let section_value = &document["scientific_model"][key.as_str()];
    // The entry: an array member of the section, a port of the interface, a FREM entry, or the
    // section itself.
    let (entry, entry_rest, name, intermediate) = match (section, rest) {
        (Section::Interface, [Segment::Key(side), Segment::Index(i), tail @ ..]) => {
            let entry = &section_value[side.as_str()][*i];
            let id = entry["id"].as_str().unwrap_or_default().to_string();
            let output = side == "outputs";
            let word = if output { "output" } else { "input" };
            let intermediate = output.then(|| (Intermediate::Output, id.clone()));
            (entry, tail, format!("{word} {id}"), intermediate)
        }
        (Section::Frem, [Segment::Key(part), Segment::Index(i), tail @ ..]) => {
            let entry = &section_value[part.as_str()][*i];
            let id = entry["covariate"]
                .as_str()
                .or_else(|| entry["id"].as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("#{i}"));
            (entry, tail, format!("FREM {part} {id}"), None)
        }
        (_, [Segment::Index(i), tail @ ..]) => {
            let entry = &section_value[*i];
            let id = entry["id"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| format!("#{i}"));
            let intermediate = match section {
                Section::IndividualParameters => Some((Intermediate::Individual, id.clone())),
                Section::Networks => Some((Intermediate::Network, id.clone())),
                _ => None,
            };
            (entry, tail, id, intermediate)
        }
        (_, tail) => (
            section_value,
            tail,
            section_value["id"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| section.key().to_string()),
            None,
        ),
    };
    if section == Section::Id {
        return None;
    }
    // A declaration's own id is no read.
    if entry_rest == [Segment::Key("id".into())] {
        let declares = matches!(
            (section, class),
            (Section::Parameters, IdClass::Parameter)
                | (Section::RandomEffects, IdClass::Block)
                | (Section::IndividualParameters, IdClass::Individual)
                | (Section::Components, IdClass::Component)
                | (Section::Endpoints, IdClass::Endpoint)
                | (Section::Covariates, IdClass::Covariate)
                | (Section::Interface, IdClass::Output)
        );
        if declares {
            return None;
        }
    }
    // Where the read sits: cut at the expression it is inside, if any.
    let mut at_value = entry;
    let mut cut = entry_rest.len();
    let mut in_expression = false;
    for (i, segment) in entry_rest.iter().enumerate() {
        if is_expression(at_value) {
            cut = i;
            in_expression = true;
            break;
        }
        match child(at_value, segment) {
            Some(next) => at_value = next,
            None => break,
        }
    }
    let within = &entry_rest[..cut];
    let at = match (section, within) {
        (Section::Components, [Segment::Key(k), Segment::Index(i), ..]) if k == "derivatives" => {
            let state = entry["compartments"][*i].as_str().unwrap_or("?");
            format!("d({state})/dt")
        }
        (Section::Components, [Segment::Key(k), Segment::Key(state), ..])
            if k == "initial_state" =>
        {
            format!("initial {state}")
        }
        // An algebraic variable's constraint (issue #22): `0 = g` determining it.
        (Section::Components, [Segment::Key(k), Segment::Index(i), Segment::Key(field), ..])
            if k == "algebraic" && field == "constraint" =>
        {
            let variable = entry["algebraic"][*i]["id"].as_str().unwrap_or("?");
            format!("constraint of {variable}")
        }
        _ => named_label(entry, within),
    };
    let relation = if in_expression {
        Relation::Equation
    } else {
        relation_of(section, class)
    };
    Some(Direct {
        consumer: Consumer {
            section,
            name,
            intermediate,
        },
        relation,
        at,
    })
}

/// How a declaration field outside an expression reads an id of `class` in `section`.
fn relation_of(section: Section, class: IdClass) -> Relation {
    match section {
        Section::Components => match class {
            IdClass::Individual => Relation::Slot,
            IdClass::Parameter
            | IdClass::RandomEffect
            | IdClass::Block
            | IdClass::State
            | IdClass::Component
            | IdClass::Endpoint
            | IdClass::Covariate
            | IdClass::Output
            | IdClass::Model => Relation::DeclarationField,
        },
        Section::Endpoints => match class {
            IdClass::Output | IdClass::State | IdClass::Component => Relation::PredictionSource,
            IdClass::Parameter
            | IdClass::RandomEffect
            | IdClass::Block
            | IdClass::Individual
            | IdClass::Endpoint
            | IdClass::Covariate
            | IdClass::Model => Relation::LikelihoodBinding,
        },
        Section::HiddenMarkovChains => match class {
            IdClass::Endpoint => Relation::ChainMembership,
            IdClass::Parameter
            | IdClass::RandomEffect
            | IdClass::Block
            | IdClass::Individual
            | IdClass::State
            | IdClass::Component
            | IdClass::Covariate
            | IdClass::Output
            | IdClass::Model => Relation::LikelihoodBinding,
        },
        Section::RandomEffects => Relation::CovarianceMembership,
        Section::Networks => Relation::NetworkWeight,
        Section::ParameterRelations => Relation::ParameterRelation,
        Section::Frem => Relation::JointCovariateModel,
        Section::Interface => Relation::InputPort,
        Section::Id
        | Section::Parameters
        | Section::IndividualParameters
        | Section::Covariates
        | Section::IovLumped
        | Section::RandomEffectTransforms
        | Section::DoseValues
        | Section::PopulationMixture
        | Section::GaussHermiteCohort
        | Section::ResidualEffects
        | Section::BoundedVariability
        | Section::ProcessedValues
        | Section::UnitDefinitions
        | Section::ModelEvents
        | Section::ModelEventRegisters
        | Section::SpatialFields => Relation::DeclarationField,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_splits_into_keys_and_indices() {
        assert_eq!(
            segments("$.scientific_model.endpoints[0].likelihood.parameters.sigma"),
            vec![
                Segment::Key("scientific_model".into()),
                Segment::Key("endpoints".into()),
                Segment::Index(0),
                Segment::Key("likelihood".into()),
                Segment::Key("parameters".into()),
                Segment::Key("sigma".into()),
            ]
        );
        assert_eq!(
            segments("$.a[1][2].b"),
            vec![
                Segment::Key("a".into()),
                Segment::Index(1),
                Segment::Index(2),
                Segment::Key("b".into()),
            ]
        );
    }

    #[test]
    fn every_section_is_a_field_of_the_generated_scientific_model_and_back() {
        let schema =
            serde_json::to_value(schemars::schema_for!(mantra_model::ModelPackage)).unwrap();
        let definitions = schema
            .get("$defs")
            .or_else(|| schema.get("definitions"))
            .expect("the generated schema has definitions");
        let fields: BTreeSet<&str> = definitions["ScientificModel"]["properties"]
            .as_object()
            .expect("the generated schema defines the scientific model")
            .keys()
            .map(String::as_str)
            .collect();
        let sections: BTreeSet<&str> = Section::ALL.iter().map(|s| s.key()).collect();
        assert_eq!(fields, sections);
    }

    fn package(model: Value) -> Value {
        serde_json::json!({ "schema_version": "mantra.model-package/v1alpha5", "scientific_model": model })
    }

    fn fixed(id: &str) -> Value {
        serde_json::json!({ "op": "fixed", "id": id })
    }

    fn individual(id: &str) -> Value {
        serde_json::json!({ "op": "individual", "id": id })
    }

    #[test]
    fn a_read_through_individual_parameters_names_the_chain_and_a_cycle_is_named() {
        let document = package(serde_json::json!({
            "id": "m",
            "parameters": [{ "id": "THETA" }],
            "individual_parameters": [
                { "id": "A_i", "expression": fixed("THETA") },
                { "id": "B_i", "expression": individual("A_i") },
                { "id": "C_i", "expression": individual("D_i") },
                { "id": "D_i", "expression": individual("C_i") },
            ],
            "components": [{
                "id": "PK", "kind": "generic_ode", "compartments": ["X"],
                "derivatives": [{ "op": "multiply", "args": [individual("B_i"), { "op": "state", "id": "X" }] }],
            }],
        }));
        let index = ReferenceIndex::new(&document);
        let readers = index.readers(IdClass::Parameter, "THETA");
        let texts: Vec<String> = readers.readers.iter().map(Reader::text).collect();
        assert_eq!(
            texts,
            vec![
                "individual A_i expression",
                "individual B_i expression via A_i",
                "component PK d(X)/dt via A_i > B_i",
            ]
        );
        assert!(readers
            .readers
            .iter()
            .all(|r| r.relation == Relation::Equation));
        assert_eq!(
            index.coverage.cycles,
            vec![vec!["C_i".to_string(), "D_i".to_string()]]
        );
        // Every reader of THETA is found, so an empty listing elsewhere would read `unused`.
        assert!(readers.complete);
        assert_eq!(
            index.readers(IdClass::Parameter, "NOBODY").text(4),
            "unused"
        );
    }

    #[test]
    fn an_unclassified_string_makes_every_listing_incomplete_and_an_undeclared_read_unresolved() {
        let document = package(serde_json::json!({
            "id": "m",
            "parameters": [{ "id": "THETA" }],
            "individual_parameters": [{ "id": "A_i", "expression": fixed("MISSING") }],
            "a_field_no_walk_knows": { "names": "THETA" },
        }));
        let index = ReferenceIndex::new(&document);
        assert!(!index.coverage.complete);
        assert_eq!(
            index.coverage.unclassified_positions,
            vec!["$.scientific_model.a_field_no_walk_knows.names".to_string()]
        );
        let readers = index.readers(IdClass::Parameter, "THETA");
        assert!(readers.readers.is_empty());
        assert!(readers.text(4).starts_with("no reader found"));
        assert_eq!(
            index.coverage.unresolved.len(),
            1,
            "{:?}",
            index.coverage.unresolved
        );
        assert_eq!(index.coverage.unresolved[0].id, "MISSING");
    }
}
