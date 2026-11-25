//! `mantra.model-map/v1alpha1` and `mantra.model-map-tables/v1alpha1`, read-only migration inputs
//! (issue #334, decision 8). A v1alpha1 map stated a route's dose modifiers as detail lines of its
//! input relations; v1alpha2 makes each a `dose_modifier` node with a `modify` relation into the
//! input node. [`migrate`] parses those lines into the modifiers the projection reads from a plan
//! and hands them to the same function that makes the nodes, so a migrated map is the map the
//! projection gives for the same model. Where a v1alpha1 document does not say which modifier read
//! what (two of one relation's quantities reaching the same input through individual parameters,
//! or an annotation two of them could carry), the migration refuses by name rather than guess.
//!
//! The types below are the v1alpha1 wire shapes, kept as they were: the retained schemas
//! (`schemas/model-map-v1alpha1.schema.json`, `schemas/model-map-tables-v1alpha1.schema.json`) are
//! generated from them.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::dependency::{DependencyProfile, DependencyRead};
use super::modifiers::{self, Modifier};
use super::tables::{
    AnnotationRow, DependencyReadRow, DependencyViaRow, DetailRow, InputRow, OmissionRow,
    RelationReadRow, RelationRow,
};
use super::{arrange, MapAnnotation, MapOmission};

pub const SCHEMA_VERSION: &str = "mantra.model-map/v1alpha1";
pub const TABLES_SCHEMA_VERSION: &str = "mantra.model-map-tables/v1alpha1";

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
    /// The model ids the relation's equation and details name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
    /// The fact of the compiled plan the relation was read from.
    pub provenance: String,
    /// Ledger lines beside the equation (issue #334): an input relation's dose modifiers
    /// (bioavailability, lag, release window, dose values from the record or the model, a lag
    /// spread), each with its expression text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub details: Vec<String>,
    /// What the relation's equation reads that is not a node of the map (issue #334).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<MapAnnotation>,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeRow {
    /// The node's row and column in the matrix, from 1.
    pub index: usize,
    pub id: String,
    pub role: String,
    pub label: String,
    pub unit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelMapTables {
    /// `mantra.model-map-tables/v1alpha1`.
    pub schema_version: String,
    /// The schema of the map the tables were read from.
    pub map_schema_version: String,
    pub scientific_model: String,
    pub semantic_hash: Option<String>,
    pub component: String,
    pub component_kind: String,
    pub profile: String,
    pub direction: String,
    pub nodes: Vec<NodeRow>,
    pub node_details: Vec<DetailRow>,
    pub relations: Vec<RelationRow>,
    pub relation_reads: Vec<RelationReadRow>,
    pub relation_details: Vec<DetailRow>,
    pub annotations: Vec<AnnotationRow>,
    pub omissions: Vec<OmissionRow>,
    /// Empty under the structural profile.
    pub dependency_inputs: Vec<InputRow>,
    pub dependency_input_details: Vec<DetailRow>,
    pub dependency_reads: Vec<DependencyReadRow>,
    pub dependency_via: Vec<DependencyViaRow>,
}

impl NodeRole {
    fn current(self) -> super::NodeRole {
        match self {
            Self::Input => super::NodeRole::Input,
            Self::State => super::NodeRole::State,
            Self::Readout => super::NodeRole::Readout,
            Self::Endpoint => super::NodeRole::Endpoint,
            Self::Sink => super::NodeRole::Sink,
        }
    }

    fn parse(name: &str) -> Result<Self, String> {
        serde_json::from_value(serde_json::Value::String(name.to_string()))
            .map_err(|_| format!("`{name}` is no v1alpha1 node role"))
    }
}

impl RelationKind {
    fn current(self) -> super::RelationKind {
        match self {
            Self::Input => super::RelationKind::Input,
            Self::Transfer => super::RelationKind::Transfer,
            Self::Removal => super::RelationKind::Removal,
            Self::Derive => super::RelationKind::Derive,
            Self::StateDependency => super::RelationKind::StateDependency,
            Self::Observe => super::RelationKind::Observe,
        }
    }

    fn parse(name: &str) -> Result<Self, String> {
        serde_json::from_value(serde_json::Value::String(name.to_string()))
            .map_err(|_| format!("`{name}` is no v1alpha1 relation kind"))
    }
}

const RECORD_PREFIX: &str = "from the dose record: ";
const RECORD_SUFFIX: &str = " (bioavailability 1 and lag 0 where it gives none)";
const SPREAD_PREFIX: &str = "lag spread: ";
const RELEASE_PREFIX: &str = "release window: ";
const RELEASE_OVER: &str = "its share enters at a constant rate over ";
const RELEASE_AFTER: &str = ", after ";

/// The id an `<slot> = <id> = <expression>` text names, where `reads` holds it.
fn named_id(text: &str, slot: &str, reads: &[String]) -> Option<String> {
    let rest = text.strip_prefix(&format!("{slot} = "))?;
    let id = rest.split(" = ").next()?;
    reads.iter().any(|r| r == id).then(|| id.to_string())
}

/// The modifiers a v1alpha1 input relation's detail lines state, in the order the projection
/// reads them.
fn modifiers_of(relation: &MapRelation) -> Result<Vec<Modifier>, String> {
    let mut out = Vec::new();
    let refused = |line: &str| {
        format!(
            "the v1alpha1 detail line `{line}` of `{}` is no dose modifier this reader knows",
            relation.id
        )
    };
    for line in &relation.details {
        if let Some(slots) = line.strip_prefix(RECORD_PREFIX) {
            let slots = slots
                .strip_suffix(RECORD_SUFFIX)
                .ok_or_else(|| refused(line))?;
            out.extend(slots.split(", ").map(Modifier::record));
        } else if let Some(text) = line.strip_prefix(SPREAD_PREFIX) {
            out.push(Modifier {
                slot: "lag_spread".to_string(),
                equation: text.to_string(),
                reads: Vec::new(),
                provenance: modifiers::LAG_SPREAD,
            });
        } else if let Some(text) = line.strip_prefix(RELEASE_PREFIX) {
            let (duration, lag) = text
                .strip_prefix(RELEASE_OVER)
                .and_then(|t| t.split_once(RELEASE_AFTER))
                .ok_or_else(|| refused(line))?;
            let reads = [
                named_id(duration, "duration", &relation.reads),
                named_id(lag, "lag", &relation.reads),
            ]
            .into_iter()
            .flatten()
            .collect();
            out.push(Modifier {
                slot: "release".to_string(),
                equation: text.to_string(),
                reads,
                provenance: modifiers::DEPOT_RELEASE,
            });
        } else if let Some((slot, _)) = line.split_once(" = ") {
            if slot.is_empty() || slot.contains(' ') {
                return Err(refused(line));
            }
            out.push(Modifier {
                slot: slot.to_string(),
                equation: line.clone(),
                reads: named_id(line, slot, &relation.reads).into_iter().collect(),
                provenance: modifiers::MODEL_SUPPLIED,
            });
        } else {
            return Err(refused(line));
        }
    }
    Ok(out)
}

/// The words of an equation, where a model id it reads is one of them.
fn words(text: &str) -> BTreeSet<&str> {
    text.split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '='))
        .filter(|w| !w.is_empty())
        .collect()
}

/// Migrates a v1alpha1 map to v1alpha2: each input relation's dose-modifier detail lines become
/// `dose_modifier` nodes with `modify` relations, each reading what its line names; the input
/// relation keeps the ids its own equation names. Everything else carries over. Refused by name
/// where the v1alpha1 document does not say which of a relation's quantities read an input or
/// carry an annotation.
pub fn migrate(map: ModelMap) -> Result<super::ModelMap, String> {
    if map.schema_version != SCHEMA_VERSION {
        return Err(format!("`{}` is not {SCHEMA_VERSION}", map.schema_version));
    }
    let mut lines: BTreeMap<String, Vec<Modifier>> = BTreeMap::new();
    let mut nodes: Vec<super::MapNode> = map
        .nodes
        .iter()
        .map(|n| super::MapNode {
            id: n.id.clone(),
            role: n.role.current(),
            label: n.label.clone(),
            unit: n.unit.clone(),
            equation: None,
            reads: Vec::new(),
            provenance: None,
            details: n.details.clone(),
            annotations: n.annotations.clone(),
        })
        .collect();
    // The annotations a v1alpha1 input relation carried for all its quantities, reassigned below.
    let mut pending: BTreeMap<String, Vec<MapAnnotation>> = BTreeMap::new();
    let mut relations = Vec::new();
    for r in &map.relations {
        let mut reads = r.reads.clone();
        let mut annotations = r.annotations.clone();
        if r.kind == RelationKind::Input {
            lines.insert(r.id.clone(), modifiers_of(r)?);
            let own = words(r.equation.as_deref().unwrap_or(""));
            reads.retain(|id| own.contains(id.as_str()));
            pending.insert(r.id.clone(), std::mem::take(&mut annotations));
        } else if !r.details.is_empty() {
            return Err(format!(
                "the v1alpha1 relation `{}` has detail lines, which only an input relation's dose \
modifiers were",
                r.id
            ));
        }
        relations.push(super::MapRelation {
            id: r.id.clone(),
            display_id: r.display_id.clone(),
            kind: r.kind.current(),
            source: r.source.clone(),
            target: r.target.clone(),
            equation: r.equation.clone(),
            reads,
            provenance: r.provenance.clone(),
            annotations,
        });
    }
    arrange(&mut nodes, &mut relations);
    let became = modifiers::attach(&mut nodes, &mut relations, &lines);

    // Who among a v1alpha1 input relation's quantities reads anything: the relation itself where
    // its equation names an id, and each modifier node that does.
    let readers: BTreeMap<String, Vec<(String, Vec<String>)>> = pending
        .keys()
        .map(|relation| {
            let own = relations
                .iter()
                .find(|r| r.id == *relation)
                .map(|r| r.reads.clone())
                .unwrap_or_default();
            let mut out = Vec::new();
            if !own.is_empty() {
                out.push((relation.clone(), own));
            }
            for id in became.get(relation).into_iter().flatten() {
                let node = nodes.iter().find(|n| n.id == *id).expect("attached");
                if !node.reads.is_empty() && !out.iter().any(|(o, _)| o == id) {
                    out.push((id.clone(), node.reads.clone()));
                }
            }
            (relation.clone(), out)
        })
        .collect();
    for (relation, annotations) in &pending {
        if annotations.is_empty() {
            continue;
        }
        let candidates = &readers[relation];
        let [(owner, _)] = candidates.as_slice() else {
            return Err(format!(
                "the v1alpha1 relation `{relation}` carries the annotation `{}` for {} of its \
quantities, and v1alpha1 does not say which: project the map from the model",
                annotations[0].code,
                candidates.len()
            ));
        };
        let owner = owner.clone();
        if let Some(node) = nodes.iter_mut().find(|n| n.id == owner) {
            node.annotations.extend(annotations.iter().cloned());
        } else if let Some(r) = relations.iter_mut().find(|r| r.id == owner) {
            r.annotations.extend(annotations.iter().cloned());
        }
    }

    arrange(&mut nodes, &mut relations);
    let dependencies = match map.dependencies {
        None => None,
        Some(profile) => {
            let label: BTreeMap<&str, &str> = profile
                .inputs
                .iter()
                .map(|i| (i.id.as_str(), i.label.as_str()))
                .collect();
            let mut reads: Vec<DependencyRead> = Vec::new();
            for read in &profile.reads {
                if !pending.contains_key(&read.consumer) {
                    reads.push(read.clone());
                    continue;
                }
                let model_id = label.get(read.input.as_str()).copied().unwrap_or("");
                let reaching: Vec<String> = readers[&read.consumer]
                    .iter()
                    .filter(|(_, roots)| {
                        roots.iter().any(|r| r == model_id || read.via.contains(r))
                    })
                    .map(|(owner, _)| owner.clone())
                    .collect();
                if reaching.is_empty() || (reaching.len() > 1 && !read.via.is_empty()) {
                    return Err(format!(
                        "the v1alpha1 read of `{}` by `{}` passes through {} of its quantities, \
and v1alpha1 does not say which individual parameters each passes through: project the map from \
the model",
                        read.input,
                        read.consumer,
                        reaching.len()
                    ));
                }
                for consumer in reaching {
                    let moved = DependencyRead {
                        input: read.input.clone(),
                        consumer,
                        via: read.via.clone(),
                    };
                    match reads
                        .iter()
                        .find(|r| r.input == moved.input && r.consumer == moved.consumer)
                    {
                        Some(seen) if *seen != moved => {
                            return Err(format!(
                                "`{}` reads `{}` through different individual parameters on two \
of its landings",
                                moved.consumer, moved.input
                            ))
                        }
                        Some(_) => {}
                        None => reads.push(moved),
                    }
                }
            }
            Some(super::dependency::reorder(
                &nodes,
                &relations,
                profile.inputs,
                reads,
            ))
        }
    };
    Ok(super::ModelMap {
        schema_version: super::SCHEMA_VERSION.to_string(),
        scientific_model: map.scientific_model,
        semantic_hash: map.semantic_hash,
        component: map.component,
        component_kind: map.component_kind,
        profile: map.profile,
        direction: map.direction,
        nodes,
        relations,
        omissions: map.omissions,
        dependencies,
    })
}

/// The v1alpha1 map v1alpha1 tables were printed from: each list's rows put back on the node,
/// relation or input they name.
pub fn map_of_tables(tables: ModelMapTables) -> Result<ModelMap, String> {
    if tables.schema_version != TABLES_SCHEMA_VERSION {
        return Err(format!(
            "`{}` is not {TABLES_SCHEMA_VERSION}",
            tables.schema_version
        ));
    }
    let lines = super::tables::lines_by_owner(&tables.node_details);
    let annotations = super::tables::annotations_by_owner(&tables.annotations);
    let mut node_rows = tables.nodes.clone();
    node_rows.sort_by_key(|n| n.index);
    let nodes = node_rows
        .into_iter()
        .map(|n| {
            Ok(MapNode {
                role: NodeRole::parse(&n.role)?,
                details: lines.get(&n.id).cloned().unwrap_or_default(),
                annotations: annotations.get(&n.id).cloned().unwrap_or_default(),
                id: n.id,
                label: n.label,
                unit: n.unit,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let details = super::tables::lines_by_owner(&tables.relation_details);
    let reads = super::tables::reads_by_relation(&tables.relation_reads);
    let relations = tables
        .relations
        .into_iter()
        .map(|r| {
            Ok(MapRelation {
                kind: RelationKind::parse(&r.kind)?,
                reads: reads.get(&r.id).cloned().unwrap_or_default(),
                details: details.get(&r.id).cloned().unwrap_or_default(),
                annotations: annotations.get(&r.id).cloned().unwrap_or_default(),
                id: r.id,
                display_id: r.display_id,
                source: r.source,
                target: r.target,
                equation: r.equation,
                provenance: r.provenance,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let dependencies = super::tables::dependencies_of_rows(
        &tables.profile,
        &tables.dependency_inputs,
        &tables.dependency_input_details,
        &tables.dependency_reads,
        &tables.dependency_via,
    )?;
    Ok(ModelMap {
        schema_version: tables.map_schema_version,
        scientific_model: tables.scientific_model,
        semantic_hash: tables.semantic_hash,
        component: tables.component,
        component_kind: tables.component_kind,
        profile: tables.profile,
        direction: tables.direction,
        nodes,
        relations,
        omissions: tables
            .omissions
            .into_iter()
            .map(|o| MapOmission {
                code: o.code,
                reason: o.reason,
            })
            .collect(),
        dependencies,
    })
}
