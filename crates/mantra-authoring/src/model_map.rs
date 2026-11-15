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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use mantra_model::{
    CompiledAbsorptionModel, CompiledComponent, CompiledGenericOdeDosing, CompiledTransitShape,
    DoseLanding, DoseRoute, DoseShape, ExecutableModelPlan, InitialValueSource, MammillaryDosing,
    ModelPackage, RouteOrigin, SemanticId,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::expression_text::{print, Declarations};

pub const SCHEMA_VERSION: &str = "mantra.model-map/v1alpha1";

/// What a node is. The order of the variants is the order of the lanes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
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
            Self::Input => 'I',
            Self::State => 'S',
            Self::Readout => 'A',
            Self::Endpoint => 'E',
            Self::Sink => 'X',
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::State => "state",
            Self::Readout => "readout",
            Self::Endpoint => "endpoint",
            Self::Sink => "sink",
        }
    }
}

/// What a relation is. A relation is not always a physical flow, and its kind is in every
/// rendering.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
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
            Self::Input => "input",
            Self::Transfer => "transfer",
            Self::Removal => "removal",
            Self::Derive => "derive",
            Self::StateDependency => "state_dependency",
            Self::Observe => "observe",
        }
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
    /// What the ledger says of the node: an initial value, a derivative, the accepted dose shapes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<String>,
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
    /// `structural`: the only profile this version projects.
    pub profile: String,
    /// `row_source_to_column_target`, stated once for every renderer.
    pub direction: String,
    /// In matrix order: row and column `i` are `nodes[i]`.
    pub nodes: Vec<MapNode>,
    /// In row-major order of the matrix.
    pub relations: Vec<MapRelation>,
    pub omissions: Vec<MapOmission>,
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
                details: Vec::new(),
            });
        }
        id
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
        self.relations.push(MapRelation {
            id,
            display_id: String::new(),
            kind,
            source: source.to_string(),
            target: target.to_string(),
            equation,
            reads: reads.iter().map(|id| id.0.clone()).collect(),
            provenance: provenance.to_string(),
        });
    }

    fn omit(&mut self, code: &str, reason: impl Into<String>) {
        self.omissions.push(MapOmission {
            code: code.to_string(),
            reason: reason.into(),
        });
    }

    /// The states an expression reads. A read is a `state` leaf of the expression itself:
    /// compilation refuses a derivative that reaches a state through an individual parameter
    /// (an event-scoped parameter feeds dose values only, issue #99), and a test holds that.
    fn reads_of(&self, expression: &mantra_model::Expression) -> BTreeSet<String> {
        fn walk(value: &Value, out: &mut BTreeSet<String>) {
            match value {
                Value::Object(map) => {
                    let op = map.get("op").and_then(Value::as_str);
                    let id = map.get("id").and_then(Value::as_str);
                    if let (Some("state"), Some(id)) = (op, id) {
                        out.insert(id.to_string());
                    }
                    for child in map.values() {
                        walk(child, out);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        walk(item, out);
                    }
                }
                _ => {}
            }
        }
        let value = serde_json::to_value(expression).expect("an expression serializes");
        let mut out = BTreeSet::new();
        walk(&value, &mut out);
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
                    let text = print(derivative, &self.declarations);
                    self.detail(&target, format!("d({})/dt = {text}", compartment.0));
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
                self.omit(
                    "generic_ode_flows_not_inferred",
                    "a generic_ode declares derivatives, which identify no unique flux \
decomposition: the map shows which states each derivative reads, never a transfer or a removal",
                );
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
                        .and_then(|v| v.get("kind").and_then(Value::as_str).map(String::from))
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
                let reads: Vec<&SemanticId> = reads.iter().collect();
                self.relate(
                    RelationKind::Input,
                    &node,
                    &state(&target),
                    equation,
                    &reads,
                    &provenance,
                );
            }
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
            let source = if let Some(compartment) = endpoint.compartment_index {
                state(&states[compartment])
            } else if let Some(output) = endpoint.output {
                let output = &plan.outputs[output];
                let fresh = !self
                    .nodes
                    .iter()
                    .any(|n| n.id == format!("readout:{}", output.id.0));
                let readout = self.node(NodeRole::Readout, &output.id.0);
                if fresh {
                    let text = print(&output.expression, &self.declarations);
                    self.detail(&readout, format!("{} = {text}", output.id.0));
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
                readout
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
            self.relate(
                RelationKind::Observe,
                &source,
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

    fn structure_omissions(&mut self) {
        let plan = self.plan;
        self.omit(
            "structural_profile",
            "individual parameters, random effects and covariates are not drawn; \
`mantra model show` lists each with its expression",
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
                "occasion- or period-level random effects",
            ),
            (
                !plan.group_chain.is_empty(),
                "group_effects",
                "group-level random effects",
            ),
            (
                !plan.iov_lumped.is_empty(),
                "iov_lumped",
                "lumped interoccasion effects",
            ),
            (
                !plan.clocks.is_empty() || plan.reads_time,
                "clocks",
                "the model reads time through declared clocks",
            ),
            (
                !plan.processed.is_empty(),
                "processed_values",
                "processed values computed over windows of the solve",
            ),
            (
                declares("model_events"),
                "model_events",
                "model-triggered events; `mantra model-events` writes their trace",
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

/// Projects a compiled plan. `scientific_model` and `semantic_hash` are the package's.
pub fn project_plan(
    plan: &ExecutableModelPlan,
    scientific_model: &str,
    semantic_hash: Option<String>,
) -> ModelMap {
    let mut builder = Builder {
        plan,
        declarations: Declarations::of_model(&plan.model),
        nodes: Vec::new(),
        relations: Vec::new(),
        omissions: Vec::new(),
    };
    let states = plan.kernel.compartment_names();
    for name in &states {
        builder.node(NodeRole::State, name);
    }
    for initial in &plan.initial_state {
        let value = match &initial.source {
            InitialValueSource::Literal { value } => value.to_string(),
            InitialValueSource::Individual { id } => id.0.clone(),
        };
        builder.detail(&state(&initial.compartment), format!("initial = {value}"));
    }
    builder.inputs();
    builder.dynamics();
    builder.endpoints(&states);
    builder.structure_omissions();

    let Builder {
        mut nodes,
        mut relations,
        omissions,
        ..
    } = builder;
    // Lanes in role order; within a lane, the order the plan gave (a stable sort).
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
    for relation in &mut relations {
        let ordinal = ordinals.entry(relation.kind).or_insert(0);
        *ordinal += 1;
        relation.display_id = format!("{}{ordinal}", relation.kind.letter());
    }
    ModelMap {
        schema_version: SCHEMA_VERSION.to_string(),
        scientific_model: scientific_model.to_string(),
        semantic_hash,
        component: plan.kernel.id().0.clone(),
        component_kind: plan.kernel.kind_name().to_string(),
        profile: "structural".to_string(),
        direction: "row_source_to_column_target".to_string(),
        nodes,
        relations,
        omissions,
    }
}

/// Projects a package. A map is read from the compiled plan, so a package that does not compile
/// has none, and the refusal says why.
pub fn project(package: &ModelPackage) -> Result<ModelMap, String> {
    let plan = package.compile().map_err(|e| {
        format!("a model map is read from the compiled plan, and this model does not compile: {e}")
    })?;
    Ok(project_plan(
        &plan,
        &package.scientific_model.id.0,
        package.semantic_hash().ok(),
    ))
}

/// The characters a text rendering may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Charset {
    /// 7-bit ASCII only.
    Ascii,
    Unicode,
}

struct Glyphs {
    arrow: &'static str,
    empty: &'static str,
    bar: &'static str,
    rule: char,
}

impl Charset {
    fn glyphs(self) -> Glyphs {
        match self {
            Self::Ascii => Glyphs {
                arrow: "->",
                empty: ".",
                bar: "|",
                rule: '-',
            },
            Self::Unicode => Glyphs {
                arrow: "\u{2192}",
                empty: "\u{b7}",
                bar: "\u{2502}",
                rule: '\u{2500}',
            },
        }
    }

    /// The text as this charset may print it: ASCII escapes every other character.
    fn text(self, text: &str) -> String {
        match self {
            Self::Unicode => text.to_string(),
            Self::Ascii => text
                .chars()
                .map(|c| {
                    if c.is_ascii() {
                        c.to_string()
                    } else {
                        format!("\\u{{{:x}}}", c as u32)
                    }
                })
                .collect(),
        }
    }
}

fn width_of(text: &str) -> usize {
    text.chars().count()
}

fn pad(text: &str, width: usize) -> String {
    let mut out = text.to_string();
    for _ in width_of(text)..width {
        out.push(' ');
    }
    out
}

fn matrix(map: &ModelMap, charset: Charset) -> Vec<String> {
    let glyphs = charset.glyphs();
    let n = map.nodes.len();
    let cells = map.cells();
    let cell = |row: usize, column: usize| -> String {
        if row == column {
            format!("[{}]", map.nodes[row].role.letter())
        } else {
            cells
                .get(&(row, column))
                .map_or_else(|| glyphs.empty.to_string(), |ids| ids.join(","))
        }
    };
    let labels: Vec<String> = map
        .nodes
        .iter()
        .enumerate()
        .map(|(i, node)| format!("{:>2} {}", i + 1, charset.text(&node.label)))
        .collect();
    let label_width = labels.iter().map(|l| width_of(l)).max().unwrap_or(0);
    let widths: Vec<usize> = (0..n)
        .map(|column| {
            (0..n)
                .map(|row| width_of(&cell(row, column)))
                .max()
                .unwrap_or(0)
                .max(width_of(&(column + 1).to_string()))
        })
        .collect();
    let mut lines = Vec::new();
    let mut header = format!("{} {}", pad("", label_width), glyphs.bar);
    for (column, width) in widths.iter().enumerate() {
        let _ = write!(header, " {}", pad(&(column + 1).to_string(), *width));
    }
    let rule: String = std::iter::repeat_n(glyphs.rule, width_of(header.trim_end())).collect();
    lines.push(header.trim_end().to_string());
    lines.push(rule);
    for (row, label) in labels.iter().enumerate() {
        let mut line = format!("{} {}", pad(label, label_width), glyphs.bar);
        for (column, width) in widths.iter().enumerate() {
            let _ = write!(line, " {}", pad(&cell(row, column), *width));
        }
        lines.push(line.trim_end().to_string());
    }
    lines
}

fn columns(rows: &[Vec<String>], out: &mut String) {
    let count = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..count)
        .map(|c| {
            rows.iter()
                .map(|r| r.get(c).map_or(0, |s| width_of(s)))
                .max()
                .unwrap_or(0)
        })
        .collect();
    for row in rows {
        let mut line = String::from(" ");
        for (c, text) in row.iter().enumerate() {
            line.push(' ');
            if c + 1 == row.len() {
                line.push_str(text);
            } else {
                line.push_str(&pad(text, widths[c]));
                line.push(' ');
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
}

/// The text view: the matrix where it fits in `width` columns and the same relations as a
/// coordinate list where it does not, then the node ledger, the relation ledger and what is not
/// drawn. No relation is dropped at any width.
pub fn render(map: &ModelMap, charset: Charset, width: usize) -> String {
    let glyphs = charset.glyphs();
    let label = |node: &str| -> String {
        let index = map.index_of(node).expect("a relation names a node");
        format!("{} {}", index + 1, charset.text(&map.nodes[index].label))
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "model map {} ({}, {} profile)",
        charset.text(&map.scientific_model),
        map.schema_version,
        map.profile
    );
    let _ = writeln!(
        out,
        "component {}: {}",
        charset.text(&map.component),
        map.component_kind
    );
    let _ = writeln!(
        out,
        "row {} column: the row's node is the source, the column's node the target",
        glyphs.arrow
    );
    out.push('\n');
    let lines = matrix(map, charset);
    if lines.iter().all(|line| width_of(line) <= width) {
        for line in lines {
            out.push_str(&line);
            out.push('\n');
        }
    } else {
        let _ = writeln!(
            out,
            "the matrix is wider than {width} columns; the same relations as a coordinate list:"
        );
        let rows: Vec<Vec<String>> = map
            .cells()
            .into_iter()
            .map(|((row, column), ids)| {
                vec![
                    format!(
                        "{} {} {}:",
                        label(&map.nodes[row].id),
                        glyphs.arrow,
                        label(&map.nodes[column].id)
                    ),
                    ids.join(","),
                ]
            })
            .collect();
        columns(&rows, &mut out);
    }
    out.push_str("\nnodes:\n");
    let mut rows = Vec::new();
    for (index, node) in map.nodes.iter().enumerate() {
        let mut text = node.id.clone();
        if let Some(unit) = &node.unit {
            let _ = write!(text, " [{unit}]");
        }
        let mut details = node.details.iter();
        rows.push(vec![
            (index + 1).to_string(),
            format!("[{}]", node.role.letter()),
            charset.text(&text),
            charset.text(details.next().map_or("", String::as_str)),
        ]);
        for detail in details {
            rows.push(vec![
                String::new(),
                String::new(),
                String::new(),
                charset.text(detail),
            ]);
        }
    }
    columns(&rows, &mut out);
    out.push_str("\nrelations:\n");
    let rows: Vec<Vec<String>> = map
        .relations
        .iter()
        .map(|relation| {
            vec![
                relation.display_id.clone(),
                relation.kind.name().to_string(),
                format!(
                    "{} {} {}",
                    label(&relation.source),
                    glyphs.arrow,
                    label(&relation.target)
                ),
                charset.text(relation.equation.as_deref().unwrap_or("")),
            ]
        })
        .collect();
    columns(&rows, &mut out);
    out.push_str("\nnot drawn:\n");
    let rows: Vec<Vec<String>> = map
        .omissions
        .iter()
        .map(|omission| vec![omission.code.clone(), charset.text(&omission.reason)])
        .collect();
    columns(&rows, &mut out);
    out
}

#[cfg(test)]
mod tests;
