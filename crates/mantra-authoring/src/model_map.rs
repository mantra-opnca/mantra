//! A model's topology as a matrix map (issue #223, `docs/model-map.md`): the nodes of the compiled
//! plan in a fixed order, typed relations read **row source -> column target**, and a ledger that
//! carries each relation's equation. The map is presentation data projected from an
//! `ExecutableModelPlan`: it is no second model, it is in no package and no semantic hash, and
//! every renderer (7-bit ASCII, Unicode, JSON) reads the one [`ModelMap`].
//!
//! Two rules are the point of the projection. A kernel that declares compartments, transfers and
//! eliminations gives typed flows; a `generic_ode` declares derivatives, which identify no unique
//! flux decomposition, so it gives state dependencies and never a flow. And a closed-form
//! absorption history is not an addressable compartment, so it is a tagged input relation and
//! never a node.
//!
//! The wire format is `mantra.model-map/v1alpha2` (issue #334, decision 8): each dose quantity a
//! route reads is a `dose_modifier` node with a `modify` relation into its input node
//! (`modifiers.rs`). `v1alpha1`, which stated them as detail lines of the input relation, is a
//! read-only migration input ([`read`], `v1alpha1.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use mantra_model::{
    CompiledAbsorptionModel, CompiledComponent, CompiledGenericOdeDosing, CompiledTransitShape,
    DoseLanding, DoseRoute, DoseShape, DoseValueSource, ExecutableModelPlan, InitialValueSource,
    MammillaryDosing, ModelPackage, RouteOrigin, SemanticId,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::expression_text::{print, Declarations};
use modifiers::Modifier;

mod dependency;
mod modifiers;
mod tables;
mod text;
pub mod v1alpha1;

pub use dependency::{DependencyInput, DependencyProfile, DependencyRead, InputRole};
pub use tables::{map_of_tables, tables, ModelMapTables, TABLES_SCHEMA_VERSION};
pub use text::{render, Charset};

pub const SCHEMA_VERSION: &str = "mantra.model-map/v1alpha2";

/// What a node is. The order of the variants is the order of the lanes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    /// A dose quantity a route reads (amount, rate, duration, lag, bioavailability, a lag spread,
    /// a depot's release window), supplied by the model or by the dose record (issue #334).
    DoseModifier,
    /// A dose route the compiled route table admits.
    Input,
    /// An addressable compartment of the structural component.
    State,
    /// A value computed from the state for an endpoint to observe; a view node, not an authored
    /// model object.
    Readout,
    /// An endpoint with its likelihood.
    Endpoint,
    /// Where an elimination goes.
    Sink,
}

impl NodeRole {
    /// The letter a matrix puts on the diagonal.
    pub fn letter(self) -> char {
        match self {
            Self::DoseModifier => 'M',
            Self::Input => 'I',
            Self::State => 'S',
            Self::Readout => 'A',
            Self::Endpoint => 'E',
            Self::Sink => 'X',
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::DoseModifier => "dose_modifier",
            Self::Input => "input",
            Self::State => "state",
            Self::Readout => "readout",
            Self::Endpoint => "endpoint",
            Self::Sink => "sink",
        }
    }

    /// Every role, in lane order.
    pub const ALL: [Self; 6] = [
        Self::DoseModifier,
        Self::Input,
        Self::State,
        Self::Readout,
        Self::Endpoint,
        Self::Sink,
    ];

    /// The role a name spells, as [`NodeRole::name`] writes it.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|role| role.name() == name)
    }
}

/// What a relation is. A relation is not always a physical flow, and its kind is in every
/// rendering.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    /// The source dose modifier sets a quantity of each dose of the target route (issue #334).
    /// Never a flow.
    Modify,
    /// A dose of the source route lands in the target.
    Input,
    /// Amount moves from the source compartment to the target, as the component declares.
    Transfer,
    /// Amount leaves the source compartment for the sink, as the component declares.
    Removal,
    /// The target readout is computed from the source state.
    Derive,
    /// The target state's derivative reads the source state. Never a flow.
    StateDependency,
    /// The target endpoint scores observations of the source.
    Observe,
}

impl RelationKind {
    /// The letter of a display id.
    pub fn letter(self) -> char {
        match self {
            Self::Modify => 'M',
            Self::Input => 'I',
            Self::Transfer => 'T',
            Self::Removal => 'R',
            Self::Derive => 'D',
            Self::StateDependency => 'P',
            Self::Observe => 'O',
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Modify => "modify",
            Self::Input => "input",
            Self::Transfer => "transfer",
            Self::Removal => "removal",
            Self::Derive => "derive",
            Self::StateDependency => "state_dependency",
            Self::Observe => "observe",
        }
    }

    /// Every kind.
    pub const ALL: [Self; 7] = [
        Self::Modify,
        Self::Input,
        Self::Transfer,
        Self::Removal,
        Self::Derive,
        Self::StateDependency,
        Self::Observe,
    ];

    /// The kind a name spells, as [`RelationKind::name`] writes it.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MapNode {
    /// The node's identity, `<role>:<name>`. A matrix coordinate is never identity.
    pub id: String,
    pub role: NodeRole,
    /// The name a rendering prints.
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// A dose modifier's expression text (`lag = ALAG_i = ALAG * exp(ETA_ALAG)`, or what the
    /// dose record supplies); absent on every other role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equation: Option<String>,
    /// The model ids a dose modifier's equation names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
    /// The fact a dose modifier was read from: `model_supplied`, `dose_record`, `depot_release`
    /// or `lag_spread`; absent on every other role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<String>,
    /// What the ledger says of the node: an initial value, a derivative, the accepted dose shapes,
    /// which of its route's landings a dose modifier modifies.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<String>,
    /// What the model does to or reads at this node that is not a relation of the map (issue
    /// #334): a model event's reset or dose, a clock or processed value its equation reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MapAnnotation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MapRelation {
    /// The relation's identity, `<kind>:<source>-><target>`, with `#n` where a component declares
    /// more than one of a kind between the same two nodes.
    pub id: String,
    /// The label a matrix cell holds (`T1`): the kind's letter and an ordinal in row-major order.
    /// It changes when the model does; `id` is what a reader keeps.
    pub display_id: String,
    pub kind: RelationKind,
    pub source: String,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equation: Option<String>,
    /// The model ids the relation's equation names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
    /// The fact of the compiled plan the relation was read from.
    pub provenance: String,
    /// What the relation's equation reads that is not a node of the map (issue #334).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MapAnnotation>,
}

/// A fact the map states on a node or a relation without drawing it (issue #334): never a
/// relation, never an inferred flow. `code` is one of `model_event_reset`, `model_event_dose`,
/// `reads_clock`, `reads_processed`, `reads_model_event_switch`, `reads_mixture_class`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MapAnnotation {
    pub code: String,
    pub text: String,
}

/// Something the model has and this map does not draw.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MapOmission {
    pub code: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelMap {
    pub schema_version: String,
    pub scientific_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_hash: Option<String>,
    pub component: String,
    pub component_kind: String,
    /// `structural`, or `dependency` where [`ModelMap::dependencies`] is projected too.
    pub profile: String,
    /// `row_source_to_column_target`, stated once for every renderer.
    pub direction: String,
    /// In matrix order: row and column `i` are `nodes[i]`.
    pub nodes: Vec<MapNode>,
    /// In row-major order of the matrix.
    pub relations: Vec<MapRelation>,
    pub omissions: Vec<MapOmission>,
    /// The dependency profile (issue #334): which population parameters, random effects and
    /// covariates each relation and node reads, as a second matrix. Present exactly when
    /// `profile` is `dependency`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dependencies: Option<DependencyProfile>,
}

/// Which projection a map carries: the structural nodes and relations alone, or with the
/// dependency matrix beside them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    #[default]
    Structural,
    Dependency,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Structural => "structural",
            Self::Dependency => "dependency",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "structural" => Some(Self::Structural),
            "dependency" => Some(Self::Dependency),
            _ => None,
        }
    }
}

impl ModelMap {
    /// The position of a node in the matrix.
    pub fn index_of(&self, node: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.id == node)
    }

    /// The display ids of every cell that holds a relation, by `(row, column)`.
    pub fn cells(&self) -> BTreeMap<(usize, usize), Vec<String>> {
        let mut cells: BTreeMap<(usize, usize), Vec<String>> = BTreeMap::new();
        for relation in &self.relations {
            let row = self
                .index_of(&relation.source)
                .expect("a relation's source is a node");
            let column = self
                .index_of(&relation.target)
                .expect("a relation's target is a node");
            cells
                .entry((row, column))
                .or_default()
                .push(relation.display_id.clone());
        }
        cells
    }
}

struct Builder<'a> {
    plan: &'a ExecutableModelPlan,
    declarations: Declarations,
    nodes: Vec<MapNode>,
    relations: Vec<MapRelation>,
    omissions: Vec<MapOmission>,
    /// What each node or relation (by id) reads, for the dependency walk: model ids and
    /// expressions.
    roots: BTreeMap<String, Vec<dependency::Root>>,
    /// Each input relation's dose modifiers, made nodes once the matrix is in order.
    modifiers: BTreeMap<String, Vec<Modifier>>,
    /// The synthetic definitions a network call is lowered to (issue #56), by id: what a read of
    /// a call's output reaches.
    synthetic: BTreeMap<String, Value>,
    /// Each network call's authored form, by the id of the synthetic output definition it is
    /// lowered to: what a ledger prints in its place.
    calls: BTreeMap<String, Value>,
}

fn state(name: &str) -> String {
    format!("state:{name}")
}

fn local(node: &str) -> &str {
    node.split_once(':').map_or(node, |(_, name)| name)
}

impl Builder<'_> {
    fn node(&mut self, role: NodeRole, name: &str) -> String {
        let id = format!("{}:{name}", role.name());
        if !self.nodes.iter().any(|n| n.id == id) {
            self.nodes.push(MapNode {
                id: id.clone(),
                role,
                label: name.to_string(),
                unit: None,
                equation: None,
                reads: Vec::new(),
                provenance: None,
                details: Vec::new(),
                annotations: Vec::new(),
            });
        }
        id
    }

    /// Records that `consumer` (a node or relation id) reads `root`.
    fn root(&mut self, consumer: &str, root: dependency::Root) {
        self.roots
            .entry(consumer.to_string())
            .or_default()
            .push(root);
    }

    /// The text of an individual parameter's expression, where the model declares one.
    fn individual_text(&self, id: &SemanticId) -> Option<String> {
        self.plan
            .model
            .individual_parameters
            .iter()
            .find(|p| p.id == *id)
            .map(|p| print(&p.expression, &self.declarations))
    }

    /// The text of a compiled expression, each lowered network call printed as the call the
    /// model wrote (`network(FLUX, [Central, RENAL], RATE)`), never as its synthetic definition.
    fn text(&self, expression: &mantra_model::Expression) -> String {
        if self.calls.is_empty() {
            return print(expression, &self.declarations);
        }
        fn restore(value: &mut Value, calls: &BTreeMap<String, Value>) {
            match value {
                Value::Object(map) => {
                    let call = (map.get("op").and_then(Value::as_str) == Some("individual"))
                        .then(|| map.get("id").and_then(Value::as_str))
                        .flatten()
                        .and_then(|id| calls.get(id));
                    if let Some(call) = call {
                        *value = call.clone();
                        return;
                    }
                    for child in map.values_mut() {
                        restore(child, calls);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        restore(item, calls);
                    }
                }
                _ => {}
            }
        }
        let mut value = serde_json::to_value(expression).expect("an expression serializes");
        restore(&mut value, &self.calls);
        let restored: mantra_model::Expression =
            serde_json::from_value(value).expect("a network call is an expression");
        print(&restored, &self.declarations)
    }

    fn detail(&mut self, node: &str, line: String) {
        let node = self
            .nodes
            .iter_mut()
            .find(|n| n.id == node)
            .expect("a detail names a node the map holds");
        node.details.push(line);
    }

    fn relate(
        &mut self,
        kind: RelationKind,
        source: &str,
        target: &str,
        equation: Option<String>,
        reads: &[&SemanticId],
        provenance: &str,
    ) {
        let base = format!("{}:{}->{}", kind.name(), local(source), local(target));
        let repeats = self
            .relations
            .iter()
            .filter(|r| r.kind == kind && r.source == source && r.target == target)
            .count();
        let id = if repeats == 0 {
            base
        } else {
            format!("{base}#{}", repeats + 1)
        };
        for read in reads {
            self.root(&id, dependency::Root::Id(read.0.clone()));
        }
        self.relations.push(MapRelation {
            id,
            display_id: String::new(),
            kind,
            source: source.to_string(),
            target: target.to_string(),
            equation,
            reads: reads.iter().map(|id| id.0.clone()).collect(),
            provenance: provenance.to_string(),
            annotations: Vec::new(),
        });
    }

    fn omit(&mut self, code: &str, reason: impl Into<String>) {
        self.omissions.push(MapOmission {
            code: code.to_string(),
            reason: reason.into(),
        });
    }

    /// The states an expression reads. A read is a `state` leaf of the expression itself, or of a
    /// network call it reads: compilation lowers a call to a read of the call's synthetic output
    /// definition (issue #56), whose definitions read the call's inputs, so those are followed.
    /// No other individual parameter is: compilation refuses a derivative that reaches a state
    /// through one (an event-scoped parameter feeds dose values only, issue #99), and a test holds
    /// that.
    fn reads_of(&self, expression: &mantra_model::Expression) -> BTreeSet<String> {
        fn walk(
            value: &Value,
            synthetic: &BTreeMap<String, Value>,
            seen: &mut BTreeSet<String>,
            out: &mut BTreeSet<String>,
        ) {
            match value {
                Value::Object(map) => {
                    let op = map.get("op").and_then(Value::as_str);
                    let id = map.get("id").and_then(Value::as_str);
                    match (op, id) {
                        (Some("state"), Some(id)) => {
                            out.insert(id.to_string());
                        }
                        // A delayed read (issue #22) reads its state's past.
                        (Some("delayed"), _) => {
                            if let Some(state) = map.get("state").and_then(Value::as_str) {
                                out.insert(state.to_string());
                            }
                        }
                        (Some("individual"), Some(id)) => {
                            if let Some(definition) = synthetic.get(id) {
                                if seen.insert(id.to_string()) {
                                    walk(definition, synthetic, seen, out);
                                }
                            }
                        }
                        _ => {}
                    }
                    for child in map.values() {
                        walk(child, synthetic, seen, out);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        walk(item, synthetic, seen, out);
                    }
                }
                _ => {}
            }
        }
        let value = serde_json::to_value(expression).expect("an expression serializes");
        let mut out = BTreeSet::new();
        walk(&value, &self.synthetic, &mut BTreeSet::new(), &mut out);
        out
    }

    fn sink(&mut self) -> String {
        self.node(NodeRole::Sink, "outside")
    }

    fn removal(&mut self, source: &str, equation: String, reads: &[&SemanticId], provenance: &str) {
        let sink = self.sink();
        self.relate(
            RelationKind::Removal,
            source,
            &sink,
            Some(equation),
            reads,
            provenance,
        );
    }

    /// Central with its peripherals: two directed transfers a peripheral, never one exchange.
    fn disposition(
        &mut self,
        clearance: &SemanticId,
        volume: &SemanticId,
        peripherals: &[mantra_model::CompiledPeripheralCompartment],
    ) {
        let central = state("central");
        for (i, peripheral) in peripherals.iter().enumerate() {
            let name = format!("peripheral_{}", i + 1);
            self.relate(
                RelationKind::Transfer,
                &central,
                &state(&name),
                Some(format!(
                    "rate = {} / {} * central",
                    peripheral.clearance.0, volume.0
                )),
                &[&peripheral.clearance, volume],
                "declared_peripheral",
            );
            self.relate(
                RelationKind::Transfer,
                &state(&name),
                &central,
                Some(format!(
                    "rate = {} / {} * {name}",
                    peripheral.clearance.0, peripheral.volume.0
                )),
                &[&peripheral.clearance, &peripheral.volume],
                "declared_peripheral",
            );
        }
        self.removal(
            &central,
            format!("rate = {} / {} * central", clearance.0, volume.0),
            &[clearance, volume],
            "declared_clearance",
        );
    }

    fn dynamics(&mut self) {
        let plan = self.plan;
        match &plan.kernel {
            CompiledComponent::OneCompartmentLinear(kernel) => {
                if let Some(rate) = &kernel.absorption_rate {
                    self.relate(
                        RelationKind::Transfer,
                        &state("depot"),
                        &state("central"),
                        Some(format!("rate = {} * depot", rate.0)),
                        &[rate],
                        "declared_absorption_rate",
                    );
                }
                self.disposition(&kernel.clearance, &kernel.volume, &[]);
            }
            CompiledComponent::OneCompartmentMichaelisMenten(kernel) => self.removal(
                &state("central"),
                format!(
                    "michaelis_menten(vmax = {}, km = {}, volume = {})",
                    kernel.vmax.0, kernel.km.0, kernel.volume.0
                ),
                &[&kernel.vmax, &kernel.km, &kernel.volume],
                "declared_elimination",
            ),
            CompiledComponent::OneCompartmentZeroOrderElimination(kernel) => self.removal(
                &state("central"),
                format!(
                    "zero_order(k0 = {}, volume = {})",
                    kernel.k0.0, kernel.volume.0
                ),
                &[&kernel.k0, &kernel.volume],
                "declared_elimination",
            ),
            CompiledComponent::MammillaryLinear(kernel) => {
                for (i, depot) in kernel.dosing.depots().iter().enumerate() {
                    let name = format!("depot_{}", i + 1);
                    self.relate(
                        RelationKind::Transfer,
                        &state(&name),
                        &state("central"),
                        Some(format!("rate = {} * {name}", depot.rate_constant.0)),
                        &[&depot.rate_constant],
                        "declared_depot",
                    );
                }
                self.disposition(
                    &kernel.central_clearance,
                    &kernel.central_volume,
                    &kernel.peripherals,
                );
            }
            CompiledComponent::TransitAbsorptionLinear(kernel) => self.disposition(
                &kernel.central_clearance,
                &kernel.central_volume,
                &kernel.peripherals,
            ),
            CompiledComponent::MatrixExponential(kernel) => {
                for transfer in &kernel.transfers {
                    self.relate(
                        RelationKind::Transfer,
                        &state(&transfer.from.0),
                        &state(&transfer.to.0),
                        Some(format!("rate = {} * {}", transfer.rate.0, transfer.from.0)),
                        &[&transfer.rate],
                        "declared_transfer",
                    );
                }
                for elimination in &kernel.eliminations {
                    self.removal(
                        &state(&elimination.compartment.0),
                        format!(
                            "rate = {} * {}",
                            elimination.rate.0, elimination.compartment.0
                        ),
                        &[&elimination.rate],
                        "declared_elimination",
                    );
                }
            }
            CompiledComponent::GenericOde(kernel) => {
                let shown = kernel.compartments.len() - kernel.quadratures;
                for (compartment, derivative) in kernel
                    .compartments
                    .iter()
                    .zip(&kernel.derivatives)
                    .take(shown)
                {
                    let target = state(&compartment.0);
                    let text = self.text(derivative);
                    self.detail(&target, format!("d({})/dt = {text}", compartment.0));
                    // Issue #22: a delayed read is the state's value one lag ago.
                    for read in mantra_model::delays::delayed_reads(derivative) {
                        let lag = match &read.lag {
                            mantra_model::delays::DelayLag::Literal { value } => value.to_string(),
                            mantra_model::delays::DelayLag::Fixed { id } => id.0.clone(),
                        };
                        self.detail(
                            &target,
                            format!(
                                "its derivative reads {}(t - {lag} {}), a delayed state",
                                read.state.0, read.unit.symbol
                            ),
                        );
                    }
                    self.root(&target, dependency::Root::expression(derivative));
                    for read in self.reads_of(derivative) {
                        if read == compartment.0 {
                            self.detail(&target, "its derivative reads the state itself".into());
                        } else if self.nodes.iter().any(|n| n.id == state(&read)) {
                            self.relate(
                                RelationKind::StateDependency,
                                &state(&read),
                                &target,
                                None,
                                &[],
                                "derivative_reads_state",
                            );
                        }
                    }
                }
                match &kernel.reactions {
                    // Declared reactions (issue #329), proved against the derivatives at compile:
                    // each consumed species transfers to each produced one, a reaction that
                    // produces nothing is a removal, and one that consumes nothing is a detail
                    // of what it produces (the map has no source node).
                    Some(reactions) => {
                        let shown_states = &kernel.compartments[..shown];
                        for (j, id) in reactions.ids.iter().enumerate() {
                            let coefficient = |i: usize| reactions.stoichiometry[i][j];
                            let consumed: Vec<usize> = (0..shown_states.len())
                                .filter(|&i| coefficient(i) < 0.0)
                                .collect();
                            let produced: Vec<usize> = (0..shown_states.len())
                                .filter(|&i| coefficient(i) > 0.0)
                                .collect();
                            let flux = self.text(&reactions.fluxes[j]);
                            let equation = format!("{}: flux = {flux}", id.0);
                            let reads: Vec<SemanticId> = reactions.reads[j]
                                .iter()
                                .filter(|read| !shown_states.contains(read))
                                .cloned()
                                .collect();
                            let reads: Vec<&SemanticId> = reads.iter().collect();
                            for &c in &consumed {
                                for &p in &produced {
                                    self.relate(
                                        RelationKind::Transfer,
                                        &state(&shown_states[c].0),
                                        &state(&shown_states[p].0),
                                        Some(equation.clone()),
                                        &reads,
                                        "declared_reaction",
                                    );
                                }
                                if produced.is_empty() {
                                    self.removal(
                                        &state(&shown_states[c].0),
                                        equation.clone(),
                                        &reads,
                                        "declared_reaction",
                                    );
                                }
                            }
                            if consumed.is_empty() {
                                for &p in &produced {
                                    self.detail(
                                        &state(&shown_states[p].0),
                                        format!("produced by reaction {equation}"),
                                    );
                                }
                            }
                        }
                        if let Some(conserved) =
                            reactions.conserved.as_ref().filter(|c| !c.is_empty())
                        {
                            self.omit(
                                "conserved_moieties",
                                format!(
                                    "the reactions conserve {}; the map draws flows, not totals",
                                    conserved
                                        .iter()
                                        .map(|m| m
                                            .coefficients
                                            .iter()
                                            .map(|(s, c)| if *c == 1.0 {
                                                s.0.clone()
                                            } else {
                                                format!("{c}*{}", s.0)
                                            })
                                            .collect::<Vec<_>>()
                                            .join(" + "))
                                        .collect::<Vec<_>>()
                                        .join("; ")
                                ),
                            );
                        }
                    }
                    None => self.omit(
                        "generic_ode_flows_not_inferred",
                        "a generic_ode declares derivatives, which identify no unique flux \
decomposition: the map shows which states each derivative reads, never a transfer or a removal",
                    ),
                }
                if let Some(algebraic) = &kernel.algebraic {
                    // Issue #22: an algebraic variable is no state the map draws; its constraint
                    // is listed, and a derivative that reads it reads what the constraint reads.
                    let constraints: Vec<String> = algebraic
                        .ids
                        .iter()
                        .zip(&algebraic.constraints)
                        .map(|(id, constraint)| format!("{}: 0 = {}", id.0, self.text(constraint)))
                        .collect();
                    self.omit(
                        "algebraic_variables",
                        format!(
                            "algebraic variables, each solved from the constraints wherever the \
dynamics are evaluated, are not drawn as states ({})",
                            constraints.join("; ")
                        ),
                    );
                }
                if kernel.quadratures > 0 {
                    self.omit(
                        "hidden_quadrature_states",
                        format!(
                            "{} quadrature compartment(s) compilation added for processed values",
                            kernel.quadratures
                        ),
                    );
                }
                if let Some(kind) = &kernel.lowered_from {
                    self.omit(
                        "lowered_component",
                        format!(
                            "authored as {kind} and compiled as the generic_ode it solves: the \
map reads the compiled plan"
                        ),
                    );
                }
            }
        }
    }

    /// Where a dose of one route lands: `(state, equation, provenance, reads)`.
    fn landings(
        &mut self,
        route: DoseRoute,
    ) -> Vec<(String, Option<String>, String, Vec<SemanticId>)> {
        let plan = self.plan;
        let direct = |name: &str| {
            (
                name.to_string(),
                None,
                "route_table".to_string(),
                Vec::new(),
            )
        };
        match &plan.kernel {
            CompiledComponent::OneCompartmentLinear(kernel) => match route {
                DoseRoute::Extravascular if kernel.absorption_rate.is_some() => {
                    vec![direct("depot")]
                }
                _ => vec![direct("central")],
            },
            CompiledComponent::OneCompartmentMichaelisMenten(_)
            | CompiledComponent::OneCompartmentZeroOrderElimination(_) => vec![direct("central")],
            CompiledComponent::MammillaryLinear(kernel) => {
                if route == DoseRoute::Iv {
                    return vec![direct("central")];
                }
                let dosing = kernel.dosing.execution_form();
                let mut out = Vec::new();
                for (i, depot) in dosing.depots().iter().enumerate() {
                    let mut parts = Vec::new();
                    let mut reads = Vec::new();
                    if let Some(fraction) = &depot.dose_fraction {
                        parts.push(format!("fraction = {}", fraction.0));
                        reads.push(fraction.clone());
                    }
                    if depot.release.is_some() {
                        parts.push("zero-order release over a declared duration".to_string());
                    }
                    out.push((
                        format!("depot_{}", i + 1),
                        (!parts.is_empty()).then(|| parts.join(", ")),
                        "declared_depot".to_string(),
                        reads,
                    ));
                }
                if let Some(model) = dosing.absorption_model() {
                    let kind = serde_json::to_value(model)
                        .ok()
                        .and_then(|v| v.get("model").and_then(Value::as_str).map(String::from))
                        .unwrap_or_else(|| "absorption".to_string());
                    let mut equation = format!("closed-form {kind} absorption history");
                    let mut reads = Vec::new();
                    if let MammillaryDosing::Complex { absorption, .. } = &dosing {
                        let _ = write!(equation, ", fraction = {}", absorption.dose_fraction.0);
                        reads.push(absorption.dose_fraction.clone());
                    }
                    out.push((
                        "central".to_string(),
                        Some(equation),
                        "absorption_history".to_string(),
                        reads,
                    ));
                    self.absorption_history_omission();
                }
                if out.is_empty() {
                    out.push(direct("central"));
                }
                out
            }
            CompiledComponent::TransitAbsorptionLinear(kernel) => {
                let through_history = route == DoseRoute::Extravascular
                    || kernel.routes.origin == RouteOrigin::LegacySingleRoute;
                if !through_history {
                    return vec![direct("central")];
                }
                let CompiledAbsorptionModel::Transit { rate, n, .. } = &kernel.absorption;
                self.absorption_history_omission();
                vec![(
                    "central".to_string(),
                    Some(transit_text(rate, n)),
                    "absorption_history".to_string(),
                    transit_reads(rate, n),
                )]
            }
            CompiledComponent::MatrixExponential(kernel) => {
                let compartment = match route {
                    DoseRoute::Iv => &kernel.dose_compartment,
                    DoseRoute::Extravascular => kernel
                        .extravascular_compartment
                        .as_ref()
                        .unwrap_or(&kernel.dose_compartment),
                };
                vec![direct(&compartment.0)]
            }
            CompiledComponent::GenericOde(kernel) => {
                let mut out: Vec<(String, Option<String>, String, Vec<SemanticId>)> = Vec::new();
                for shape in shapes_of(route) {
                    if !kernel.routes.accepts(shape) {
                        continue;
                    }
                    let landing = match kernel.landings.of(shape) {
                        Some(DoseLanding::Compartment(index)) => {
                            direct(&kernel.compartments[index].0)
                        }
                        Some(DoseLanding::Transit) => match &kernel.dosing {
                            CompiledGenericOdeDosing::Transit {
                                target_compartment,
                                rate,
                                n,
                                ..
                            } => (
                                target_compartment.0.clone(),
                                Some(transit_text(rate, n)),
                                "absorption_history".to_string(),
                                transit_reads(rate, n),
                            ),
                            CompiledGenericOdeDosing::Direct { dose_compartment } => {
                                direct(&dose_compartment.0)
                            }
                        },
                        None => continue,
                    };
                    if landing.2 == "absorption_history" {
                        self.absorption_history_omission();
                    }
                    if !out
                        .iter()
                        .any(|seen| seen.0 == landing.0 && seen.2 == landing.2)
                    {
                        out.push(landing);
                    }
                }
                out
            }
        }
    }

    fn absorption_history_omission(&mut self) {
        if self
            .omissions
            .iter()
            .any(|o| o.code == "absorption_history_not_addressable")
        {
            return;
        }
        self.omit(
            "absorption_history_not_addressable",
            "the closed-form absorption history is dose-history state, not addressable \
compartments: it is an input relation into the compartment it feeds, never nodes",
        );
    }

    fn inputs(&mut self) {
        let table = self.plan.kernel.route_table();
        for route in [DoseRoute::Iv, DoseRoute::Extravascular] {
            let accepted: Vec<String> = shapes_of(route)
                .into_iter()
                .filter(|shape| table.accepts(*shape))
                .map(|shape| shape.to_string())
                .collect();
            if accepted.is_empty() {
                continue;
            }
            let landings = self.landings(route);
            let node = self.node(NodeRole::Input, route.label());
            self.detail(&node, format!("accepts: {}", accepted.join(", ")));
            for (target, equation, provenance, reads) in landings {
                let modifiers = self.dose_modifiers(route, &provenance, &target);
                let reads: Vec<&SemanticId> = reads.iter().collect();
                self.relate(
                    RelationKind::Input,
                    &node,
                    &state(&target),
                    equation,
                    &reads,
                    &provenance,
                );
                let id = self
                    .relations
                    .last()
                    .expect("the input relation was just added")
                    .id
                    .clone();
                self.modifiers.insert(id, modifiers);
            }
        }
    }

    /// A model-supplied dose value as a modifier, `None` for one the dose record supplies.
    fn source_line(&self, slot: &str, source: Option<&DoseValueSource>) -> Option<Modifier> {
        let (equation, reads) = match source? {
            DoseValueSource::Event => return None,
            DoseValueSource::Literal { value } => (format!("{slot} = {value}"), Vec::new()),
            DoseValueSource::Individual { id } => {
                let line = match self.individual_text(id) {
                    Some(text) => format!("{slot} = {} = {text}", id.0),
                    None => format!("{slot} = {}", id.0),
                };
                (line, vec![id.0.clone()])
            }
        };
        Some(Modifier {
            slot: slot.to_string(),
            equation,
            reads,
            provenance: modifiers::MODEL_SUPPLIED,
        })
    }

    /// The dose modifiers of one input relation (issue #334): which dose quantities the model
    /// sources and with what expression, which the dose record supplies, a depot's release
    /// window and a lag spread. Read from the same declarations the engine reads; nothing is
    /// inferred.
    fn dose_modifiers(&self, route: DoseRoute, provenance: &str, target: &str) -> Vec<Modifier> {
        let plan = self.plan;
        let mut lines: Vec<Modifier> = Vec::new();
        let mut from_record: Vec<&str> = Vec::new();
        let take = |line: Option<Modifier>,
                    slot: &'static str,
                    lines: &mut Vec<Modifier>,
                    from_record: &mut Vec<&str>| match line {
            Some(modifier) => lines.push(modifier),
            None => from_record.push(slot),
        };
        // A closed-form submodel other than transit owns every dose slot itself.
        let submodel = match &plan.kernel {
            CompiledComponent::MammillaryLinear(kernel) if provenance == "absorption_history" => {
                kernel.dosing.execution_form().absorption_model().cloned()
            }
            _ => None,
        };
        match &submodel {
            Some(model) if !matches!(model, mantra_model::AbsorptionModel::Transit { .. }) => {
                for (slot, source) in model.named_dose_value_sources() {
                    let line = self.source_line(slot, Some(source));
                    take(line, slot, &mut lines, &mut from_record);
                }
            }
            _ => {
                let sources = plan.model.dose_sources_for(route);
                // A rate or a duration belongs to a finite-duration dose; a route that takes none
                // reads neither.
                let finite = plan.kernel.route_table().accepts(shapes_of(route)[1]);
                for (slot, source) in [
                    ("amount", sources.amount.as_ref()),
                    ("rate", sources.rate.as_ref()),
                    ("duration", sources.duration.as_ref()),
                    ("lag", sources.lag.as_ref()),
                    ("bioavailability", sources.bioavailability.as_ref()),
                ] {
                    let line = self.source_line(slot, source);
                    if line.is_none() && !finite && matches!(slot, "rate" | "duration") {
                        continue;
                    }
                    let transit_f = (slot == "bioavailability" && line.is_none())
                        .then(|| self.transit_bioavailability(provenance, &submodel))
                        .flatten();
                    match transit_f {
                        Some(id) => {
                            let source = DoseValueSource::Individual { id };
                            let line = self.source_line("bioavailability", Some(&source));
                            take(line, slot, &mut lines, &mut from_record);
                        }
                        None => take(line, slot, &mut lines, &mut from_record),
                    }
                }
                if let Some(spread) = &sources.lag_spread {
                    lines.push(Modifier {
                        slot: "lag_spread".to_string(),
                        equation: format!(
                            "a triangular arrival of width {} {} about the lagged dose time",
                            spread.width, spread.unit.symbol
                        ),
                        reads: Vec::new(),
                        provenance: modifiers::LAG_SPREAD,
                    });
                }
            }
        }
        if provenance == "declared_depot" {
            if let CompiledComponent::MammillaryLinear(kernel) = &plan.kernel {
                let index = target
                    .strip_prefix("depot_")
                    .and_then(|i| i.parse::<usize>().ok());
                let dosing = kernel.dosing.execution_form();
                if let Some(release) = index
                    .and_then(|i| dosing.depots().get(i - 1))
                    .and_then(|d| d.release.as_ref())
                {
                    let duration = self.source_line("duration", Some(&release.duration));
                    let lag = self.source_line("lag", release.lag.as_ref());
                    let reads = [&duration, &lag]
                        .into_iter()
                        .flatten()
                        .flat_map(|m| m.reads.iter().cloned())
                        .collect();
                    let duration = duration
                        .map_or_else(|| "duration from the record".to_string(), |m| m.equation);
                    let lag = lag.map_or_else(|| "lag = 0".to_string(), |m| m.equation);
                    lines.push(Modifier {
                        slot: "release".to_string(),
                        equation: format!(
                            "its share enters at a constant rate over {duration}, after {lag}"
                        ),
                        reads,
                        provenance: modifiers::DEPOT_RELEASE,
                    });
                }
            }
        }
        lines.extend(from_record.into_iter().map(Modifier::record));
        lines
    }

    /// The bioavailability a transit absorption history declares itself.
    fn transit_bioavailability(
        &self,
        provenance: &str,
        submodel: &Option<mantra_model::AbsorptionModel>,
    ) -> Option<SemanticId> {
        if provenance != "absorption_history" {
            return None;
        }
        match (&self.plan.kernel, submodel) {
            (
                _,
                Some(mantra_model::AbsorptionModel::Transit {
                    bioavailability, ..
                }),
            ) => bioavailability.clone(),
            (CompiledComponent::TransitAbsorptionLinear(kernel), _) => {
                let CompiledAbsorptionModel::Transit {
                    bioavailability, ..
                } = &kernel.absorption;
                bioavailability.clone()
            }
            (CompiledComponent::GenericOde(kernel), _) => match &kernel.dosing {
                CompiledGenericOdeDosing::Transit {
                    bioavailability,
                    event_scoped_bioavailability,
                    ..
                } => bioavailability
                    .clone()
                    .or_else(|| event_scoped_bioavailability.clone()),
                CompiledGenericOdeDosing::Direct { .. } => None,
            },
            _ => None,
        }
    }

    fn central_volume(&self) -> Option<&SemanticId> {
        match &self.plan.kernel {
            CompiledComponent::OneCompartmentLinear(kernel) => Some(&kernel.volume),
            CompiledComponent::OneCompartmentMichaelisMenten(kernel) => Some(&kernel.volume),
            CompiledComponent::OneCompartmentZeroOrderElimination(kernel) => Some(&kernel.volume),
            CompiledComponent::MammillaryLinear(kernel) => Some(&kernel.central_volume),
            CompiledComponent::TransitAbsorptionLinear(kernel) => Some(&kernel.central_volume),
            CompiledComponent::MatrixExponential(_) | CompiledComponent::GenericOde(_) => None,
        }
    }

    fn endpoints(&mut self, states: &[String]) {
        let plan = self.plan;
        let residual_ids = plan.residual_parameter_ids();
        for (index, endpoint) in plan.endpoints.iter().enumerate() {
            let sources = if let Some(compartment) = endpoint.compartment_index {
                vec![state(&states[compartment])]
            } else if let Some(output) = endpoint.output {
                vec![self.output_readout(output, states)]
            } else if let Some(causes) = endpoint
                .time_to_event
                .as_ref()
                .and_then(|compiled| compiled.causes.as_ref())
            {
                // Competing causes (issue #401): a record reads the total hazard, or its cause's.
                std::iter::once(causes.total)
                    .chain(causes.causes.iter().map(|cause| cause.output))
                    .map(|output| self.output_readout(output, states))
                    .collect()
            } else if let Some(field) = plan.spatial_field_of_endpoint(index) {
                // A spatial field's endpoint (issue #22) observes each sensor's port; a record
                // selects which by its code.
                field
                    .sensors
                    .iter()
                    .map(|sensor| self.output_readout(sensor.output, states))
                    .collect()
            } else {
                let fresh = !self
                    .nodes
                    .iter()
                    .any(|n| n.id == "readout:central_concentration");
                let readout = self.node(NodeRole::Readout, "central_concentration");
                if fresh {
                    let volume = self.central_volume().cloned();
                    let reads: Vec<&SemanticId> = volume.iter().collect();
                    self.relate(
                        RelationKind::Derive,
                        &state("central"),
                        &readout,
                        volume
                            .as_ref()
                            .map(|v| format!("central_concentration = central / {}", v.0)),
                        &reads,
                        "central_concentration_prediction",
                    );
                }
                vec![readout]
            };
            let node = self.node(NodeRole::Endpoint, &endpoint.id.0);
            let unit = plan
                .model
                .endpoints
                .iter()
                .find(|e| e.id == endpoint.id)
                .and_then(|e| e.unit.as_ref())
                .map(|u| u.symbol.clone());
            self.nodes
                .iter_mut()
                .find(|n| n.id == node)
                .expect("the endpoint node was just added")
                .unit = unit;
            let residuals: Vec<&SemanticId> = residual_ids[endpoint.residual_range.clone()]
                .iter()
                .collect();
            let names: Vec<&str> = residuals.iter().map(|id| id.0.as_str()).collect();
            for source in &sources {
                self.relate(
                    RelationKind::Observe,
                    source,
                    &node,
                    Some(format!(
                        "{}({})",
                        plan.endpoint_likelihood_kind(index),
                        names.join(", ")
                    )),
                    &residuals,
                    "endpoint_likelihood",
                );
            }
        }
    }

    /// The readout node of output port `output`, added with its definition and its reads of the
    /// states the first time an endpoint observes it.
    fn output_readout(&mut self, output: usize, states: &[String]) -> String {
        let plan = self.plan;
        let output = &plan.outputs[output];
        let fresh = !self
            .nodes
            .iter()
            .any(|n| n.id == format!("readout:{}", output.id.0));
        let readout = self.node(NodeRole::Readout, &output.id.0);
        if fresh {
            let text = self.text(&output.expression);
            self.detail(&readout, format!("{} = {text}", output.id.0));
            self.root(&readout, dependency::Root::expression(&output.expression));
            for read in self.reads_of(&output.expression) {
                if states.contains(&read) {
                    self.relate(
                        RelationKind::Derive,
                        &state(&read),
                        &readout,
                        None,
                        &[],
                        "output_reads_state",
                    );
                }
            }
        }
        readout
    }

    /// A model event's doses and resets as annotations on the nodes they act on (issue #334):
    /// a rule computes when it fires, so it is no relation of the topology and never a flow.
    fn model_event_annotations(&mut self) {
        let plan = self.plan;
        let states: Vec<String> = self
            .nodes
            .iter()
            .filter(|n| n.role == NodeRole::State)
            .map(|n| n.id.clone())
            .collect();
        for rule in &plan.model.model_events {
            for (ordinal, event) in rule.events.iter().enumerate() {
                let ordinal = ordinal + 1;
                match &event.action {
                    mantra_model::model_events::ModelEventAction::Dose {
                        administration, ..
                    } => {
                        let route = match administration {
                            mantra_types::DoseAdministration::Iv => DoseRoute::Iv,
                            mantra_types::DoseAdministration::Extravascular => {
                                DoseRoute::Extravascular
                            }
                        };
                        let node = format!("input:{}", route.label());
                        if let Some(node) = self.nodes.iter_mut().find(|n| n.id == node) {
                            node.annotations.push(MapAnnotation {
                                code: "model_event_dose".to_string(),
                                text: format!(
                                    "rule {} (event {ordinal}) gives doses of this route at times the model computes",
                                    rule.id.0
                                ),
                            });
                        }
                    }
                    mantra_model::model_events::ModelEventAction::Reset { compartments } => {
                        let targets: Vec<String> = match compartments {
                            mantra_model::clocks::ResetCompartments::Every(_) => states.clone(),
                            mantra_model::clocks::ResetCompartments::Named(names) => {
                                names.iter().map(|n| state(&n.0)).collect()
                            }
                        };
                        for target in targets {
                            if let Some(node) = self.nodes.iter_mut().find(|n| n.id == target) {
                                node.annotations.push(MapAnnotation {
                                    code: "model_event_reset".to_string(),
                                    text: format!(
                                        "rule {} (event {ordinal}) returns it to its initial amount",
                                        rule.id.0
                                    ),
                                });
                            }
                        }
                    }
                    mantra_model::model_events::ModelEventAction::Assign { targets } => {
                        for target in targets {
                            let id = state(&target.compartment.0);
                            if let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) {
                                node.annotations.push(MapAnnotation {
                                    code: "model_event_assign".to_string(),
                                    text: format!(
                                        "rule {} gives it a new amount each time its condition \
                                         turns true",
                                        rule.id.0
                                    ),
                                });
                            }
                        }
                    }
                    mantra_model::model_events::ModelEventAction::Breakpoint
                    | mantra_model::model_events::ModelEventAction::Set { .. } => {}
                }
            }
        }
    }

    fn structure_omissions(&mut self) {
        let plan = self.plan;
        self.omit(
            "structural_profile",
            "individual parameters, random effects and covariates are not drawn; \
`--profile dependency` adds them as a second matrix and `mantra model show` lists each with its \
expression",
        );
        let model = serde_json::to_value(&plan.model).expect("a model serializes");
        let declares = |key: &str| {
            model.get(key).is_some_and(|v| match v {
                Value::Null => false,
                Value::Array(items) => !items.is_empty(),
                Value::Object(fields) => !fields.is_empty(),
                _ => true,
            })
        };
        let checks: [(bool, &str, &str); 9] = [
            (
                plan.population_mixture.is_some(),
                "population_mixture",
                "the model is a mixture of classes; the map draws the one structural component \
every class shares",
            ),
            (
                plan.occasion_block.is_some() || plan.period_block.is_some(),
                "occasion_effects",
                "occasion- or period-level random effects; the dependency profile states each \
effect's level",
            ),
            (
                !plan.group_chain.is_empty(),
                "group_effects",
                "group-level random effects; the dependency profile states each effect's level",
            ),
            (
                !plan.iov_lumped.is_empty(),
                "iov_lumped",
                "lumped interoccasion effects",
            ),
            (
                !plan.clocks.is_empty() || plan.reads_time,
                "clocks",
                "the model reads time through declared clocks; a node or relation whose equation reads one \
is annotated `reads_clock`",
            ),
            (
                !plan.processed.is_empty(),
                "processed_values",
                "processed values computed over windows of the solve; a node or relation whose equation \
reads one is annotated `reads_processed`",
            ),
            (
                declares("model_events"),
                "model_events",
                "model-triggered events are no relations: a rule's doses and resets are annotations on the \
input and state nodes they act on; `mantra model-events` writes their trace",
            ),
            (declares("frem"), "frem", "jointly modelled covariates"),
            (
                !plan.parameter_relations.is_empty(),
                "parameter_relations",
                "relations between parameters",
            ),
        ];
        for (present, code, reason) in checks {
            if present {
                self.omit(code, reason);
            }
        }
    }
}

/// Pairs each network call of the authored model with the synthetic output definition the
/// lowering reads in its place: the two models are the same tree but for the calls.
fn network_calls(authored: &Value, lowered: &Value, out: &mut BTreeMap<String, Value>) {
    match (authored, lowered) {
        (Value::Object(a), Value::Object(l)) => {
            let is_call = a.get("op").and_then(Value::as_str) == Some("network");
            let read = (l.get("op").and_then(Value::as_str) == Some("individual"))
                .then(|| l.get("id").and_then(Value::as_str))
                .flatten();
            if let (true, Some(id)) = (is_call, read) {
                out.insert(id.to_string(), authored.clone());
                return;
            }
            for (key, child) in a {
                if let Some(other) = l.get(key) {
                    network_calls(child, other, out);
                }
            }
        }
        (Value::Array(a), Value::Array(l)) => {
            for (child, other) in a.iter().zip(l) {
                network_calls(child, other, out);
            }
        }
        _ => {}
    }
}

fn shapes_of(route: DoseRoute) -> [DoseShape; 2] {
    match route {
        DoseRoute::Iv => [DoseShape::IvBolus, DoseShape::IvInfusion],
        DoseRoute::Extravascular => [
            DoseShape::ExtravascularInstantaneous,
            DoseShape::ExtravascularFinite,
        ],
    }
}

fn transit_text(rate: &SemanticId, n: &CompiledTransitShape) -> String {
    let n = match n {
        CompiledTransitShape::Fixed(value) => value.to_string(),
        CompiledTransitShape::Parameter(id) => id.0.clone(),
    };
    format!(
        "closed-form transit absorption history (rate = {}, n = {n})",
        rate.0
    )
}

fn transit_reads(rate: &SemanticId, n: &CompiledTransitShape) -> Vec<SemanticId> {
    let mut reads = vec![rate.clone()];
    if let CompiledTransitShape::Parameter(id) = n {
        reads.push(id.clone());
    }
    reads
}

/// Puts nodes and relations in matrix order and numbers the relations: lanes in role order (within
/// a lane the order they were added, a stable sort), relations row-major and within a cell by kind
/// then id, each display id its kind's letter and ordinal; annotations sorted, each once.
fn arrange(nodes: &mut [MapNode], relations: &mut [MapRelation]) {
    nodes.sort_by_key(|node| node.role);
    let position: BTreeMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.id.clone(), i))
        .collect();
    relations.sort_by(|a, b| {
        (position[&a.source], position[&a.target], a.kind, &a.id).cmp(&(
            position[&b.source],
            position[&b.target],
            b.kind,
            &b.id,
        ))
    });
    let mut ordinals: BTreeMap<RelationKind, usize> = BTreeMap::new();
    for relation in relations.iter_mut() {
        let ordinal = ordinals.entry(relation.kind).or_insert(0);
        *ordinal += 1;
        relation.display_id = format!("{}{ordinal}", relation.kind.letter());
        relation.annotations.sort();
        relation.annotations.dedup();
    }
    for node in nodes.iter_mut() {
        node.annotations.sort();
        node.annotations.dedup();
    }
}

/// Reads a model map document: `mantra.model-map/v1alpha2` as it is, a `v1alpha1` map migrated
/// to v1alpha2 ([`v1alpha1::migrate`]), or the flat tables of either version
/// (`mantra.model-map-tables/v1alpha2` or `v1alpha1`) put back into the map they were printed
/// from. Anything else is refused by name.
pub fn read(bytes: &[u8]) -> Result<ModelMap, String> {
    let value: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("a model map document is JSON: {e}"))?;
    let version = value
        .get("schema_version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let shape = |e: serde_json::Error| format!("not a {version} document: {e}");
    let map = match version.as_str() {
        SCHEMA_VERSION => serde_json::from_value::<ModelMap>(value).map_err(shape)?,
        v1alpha1::SCHEMA_VERSION => {
            v1alpha1::migrate(serde_json::from_value(value).map_err(shape)?)?
        }
        TABLES_SCHEMA_VERSION => map_of_tables(serde_json::from_value(value).map_err(shape)?)?,
        v1alpha1::TABLES_SCHEMA_VERSION => v1alpha1::migrate(v1alpha1::map_of_tables(
            serde_json::from_value(value).map_err(shape)?,
        )?)?,
        other => {
            return Err(format!(
                "`{other}` is no model map this reader knows ({SCHEMA_VERSION}, \
{TABLES_SCHEMA_VERSION}, and the read-only {} and {})",
                v1alpha1::SCHEMA_VERSION,
                v1alpha1::TABLES_SCHEMA_VERSION
            ))
        }
    };
    map.check()?;
    Ok(map)
}

impl ModelMap {
    /// Refuses a map whose relations or dependency reads name what it does not hold.
    fn check(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "the map names `{}`, which is not {SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        for relation in &self.relations {
            for end in [&relation.source, &relation.target] {
                if self.index_of(end).is_none() {
                    return Err(format!(
                        "the relation `{}` names `{end}`, which is no node of the map",
                        relation.id
                    ));
                }
            }
        }
        if let Some(profile) = &self.dependencies {
            for read in &profile.reads {
                let consumer = profile.consumers.contains(&read.consumer)
                    && (self.index_of(&read.consumer).is_some()
                        || self.relations.iter().any(|r| r.id == read.consumer));
                if !consumer || !profile.inputs.iter().any(|i| i.id == read.input) {
                    return Err(format!(
                        "the dependency read of `{}` by `{}` names what the map does not hold",
                        read.input, read.consumer
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Projects a compiled plan under the structural profile. `scientific_model` and
/// `semantic_hash` are the package's.
pub fn project_plan(
    plan: &ExecutableModelPlan,
    scientific_model: &str,
    semantic_hash: Option<String>,
) -> ModelMap {
    project_plan_with(plan, scientific_model, semantic_hash, Profile::Structural)
}

/// Projects a compiled plan under `profile`.
pub fn project_plan_with(
    plan: &ExecutableModelPlan,
    scientific_model: &str,
    semantic_hash: Option<String>,
    profile: Profile,
) -> ModelMap {
    // A network call (issue #56) reaches what it reads through the synthetic definitions
    // compilation lowers it to: the walks read the model with its calls lowered the same way.
    // The plan compiled, so the lowering succeeds; were it to fail, no call would be followed.
    // A spatial field (issue #22) is read the same way: through the model its lowering writes,
    // whose cell widths and centres are typed constants the dynamics and sensors read.
    let fields_lowered = (!plan.spatial_fields.is_empty())
        .then(|| mantra_model::spatial_fields::lower_spatial_fields(&plan.model).ok())
        .flatten()
        .map(|(model, _)| model);
    let authored = fields_lowered.as_ref().unwrap_or(&plan.model);
    let lowered = (!plan.networks.is_empty())
        .then(|| mantra_model::networks::lower_networks(authored).ok())
        .flatten()
        .map(|(model, _)| model);
    let walked = lowered.as_ref().unwrap_or(authored);
    let synthetic: BTreeMap<String, Value> = walked
        .individual_parameters
        .iter()
        .filter(|p| mantra_model::networks::is_synthetic(&p.id))
        .map(|p| {
            (
                p.id.0.clone(),
                serde_json::to_value(&p.expression).expect("an expression serializes"),
            )
        })
        .collect();
    let mut calls = BTreeMap::new();
    if let Some(lowered) = &lowered {
        network_calls(
            &serde_json::to_value(authored).expect("a model serializes"),
            &serde_json::to_value(lowered).expect("a model serializes"),
            &mut calls,
        );
    }
    let mut builder = Builder {
        plan,
        declarations: Declarations::of_model(authored),
        nodes: Vec::new(),
        relations: Vec::new(),
        omissions: Vec::new(),
        roots: BTreeMap::new(),
        modifiers: BTreeMap::new(),
        synthetic,
        calls,
    };
    let states = plan.kernel.compartment_names();
    for name in &states {
        builder.node(NodeRole::State, name);
    }
    for initial in &plan.initial_state {
        let value = match &initial.source {
            InitialValueSource::Literal { value } => value.to_string(),
            InitialValueSource::Individual { id } => {
                builder.root(
                    &state(&initial.compartment),
                    dependency::Root::Id(id.0.clone()),
                );
                id.0.clone()
            }
        };
        builder.detail(&state(&initial.compartment), format!("initial = {value}"));
    }
    builder.inputs();
    builder.dynamics();
    builder.endpoints(&states);
    builder.model_event_annotations();
    builder.structure_omissions();

    let Builder {
        declarations,
        mut nodes,
        mut relations,
        mut omissions,
        mut roots,
        modifiers,
        ..
    } = builder;
    arrange(&mut nodes, &mut relations);
    modifiers::attach(&mut nodes, &mut relations, &modifiers);
    for node in nodes.iter().filter(|n| n.role == NodeRole::DoseModifier) {
        for read in &node.reads {
            roots
                .entry(node.id.clone())
                .or_default()
                .push(dependency::Root::Id(read.clone()));
        }
    }

    let walk = dependency::Walk::new(walked, &declarations);
    let reached: BTreeMap<String, dependency::Reached> = roots
        .iter()
        .map(|(consumer, roots)| (consumer.clone(), walk.reach(roots)))
        .collect();
    for (consumer, reach) in &reached {
        let annotations = reach.annotations();
        if annotations.is_empty() {
            continue;
        }
        if let Some(node) = nodes.iter_mut().find(|n| n.id == *consumer) {
            node.annotations.extend(annotations);
        } else if let Some(relation) = relations.iter_mut().find(|r| r.id == *consumer) {
            relation.annotations.extend(annotations);
        }
    }
    arrange(&mut nodes, &mut relations);
    let dependencies = (profile == Profile::Dependency).then(|| {
        let structural = omissions
            .iter_mut()
            .find(|o| o.code == "structural_profile")
            .expect("every map names its profile");
        *structural = MapOmission {
            code: "dependency_profile".to_string(),
            reason: "individual parameters are not inputs: each read names the individual \
parameters it passes through (`via`); `mantra model show` lists their expressions"
                .to_string(),
        };
        dependency::profile(&plan.model, &nodes, &relations, &reached)
    });
    ModelMap {
        schema_version: SCHEMA_VERSION.to_string(),
        scientific_model: scientific_model.to_string(),
        semantic_hash,
        component: plan.kernel.id().0.clone(),
        component_kind: plan.kernel.kind_name().to_string(),
        profile: profile.name().to_string(),
        direction: "row_source_to_column_target".to_string(),
        nodes,
        relations,
        omissions,
        dependencies,
    }
}

/// Projects a package under the structural profile. A map is read from the compiled plan, so a
/// package that does not compile has none, and the refusal says why.
pub fn project(package: &ModelPackage) -> Result<ModelMap, String> {
    project_with(package, Profile::Structural)
}

/// Projects a package under `profile`.
pub fn project_with(package: &ModelPackage, profile: Profile) -> Result<ModelMap, String> {
    let plan = package.compile().map_err(|e| {
        format!("a model map is read from the compiled plan, and this model does not compile: {e}")
    })?;
    Ok(project_plan_with(
        &plan,
        &package.scientific_model.id.0,
        package.semantic_hash().ok(),
        profile,
    ))
}

#[cfg(test)]
mod tests;
