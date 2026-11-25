//! A model map as flat tables (issue #334): one row per node, relation, omission, detail line,
//! read and annotation, every field a scalar and every row carrying every field (`null` where it
//! has no value), the ids as the join keys. An R or Python reader turns each list into a data
//! frame without parsing the text renderings; nothing here is computed that the map does not hold,
//! and [`map_of_tables`] puts the rows back into the map they were printed from.
//!
//! `v1alpha2` (decision 8 of issue #334): a node row carries its equation and provenance (a dose
//! modifier's), `node_reads` lists the ids a node's equation names, and `relation_details` is gone
//! with the input relations' detail lines. `v1alpha1` is a read-only migration input.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::dependency::{DependencyInput, DependencyProfile, DependencyRead, InputRole};
use super::{MapAnnotation, MapNode, MapOmission, MapRelation, ModelMap, NodeRole, RelationKind};

pub const TABLES_SCHEMA_VERSION: &str = "mantra.model-map-tables/v1alpha2";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeRow {
    /// The node's row and column in the matrix, from 1.
    pub index: usize,
    pub id: String,
    pub role: String,
    pub label: String,
    pub unit: Option<String>,
    /// A dose modifier's expression text; `null` for every other node.
    pub equation: Option<String>,
    /// The fact a dose modifier was read from; `null` for every other node.
    pub provenance: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RelationRow {
    pub id: String,
    pub display_id: String,
    pub kind: String,
    pub source: String,
    pub target: String,
    /// The matrix cell, from 1: the source's row and the target's column.
    pub row: usize,
    pub column: usize,
    pub equation: Option<String>,
    pub provenance: String,
}

/// A ledger line of a node, a relation or a dependency input, in its order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DetailRow {
    pub owner: String,
    pub ordinal: usize,
    pub text: String,
}

/// A model id a node's equation names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeReadRow {
    pub node: String,
    pub ordinal: usize,
    pub id: String,
}

/// A model id a relation's equation or details name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RelationReadRow {
    pub relation: String,
    pub ordinal: usize,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnnotationRow {
    /// The node or relation id it is stated on.
    pub owner: String,
    pub code: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OmissionRow {
    pub code: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputRow {
    /// The input's row in the dependency matrix, from 1.
    pub index: usize,
    pub id: String,
    pub role: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DependencyReadRow {
    pub input: String,
    /// A node or relation id.
    pub consumer: String,
    /// The dependency matrix cell, from 1.
    pub row: usize,
    pub column: usize,
}

/// One individual parameter a dependency read passes through.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DependencyViaRow {
    pub input: String,
    pub consumer: String,
    pub ordinal: usize,
    pub individual_parameter: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelMapTables {
    /// `mantra.model-map-tables/v1alpha2`.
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
    pub node_reads: Vec<NodeReadRow>,
    pub relations: Vec<RelationRow>,
    pub relation_reads: Vec<RelationReadRow>,
    pub annotations: Vec<AnnotationRow>,
    pub omissions: Vec<OmissionRow>,
    /// Empty under the structural profile.
    pub dependency_inputs: Vec<InputRow>,
    pub dependency_input_details: Vec<DetailRow>,
    pub dependency_reads: Vec<DependencyReadRow>,
    pub dependency_via: Vec<DependencyViaRow>,
}

fn details(owner: &str, lines: &[String], out: &mut Vec<DetailRow>) {
    out.extend(lines.iter().enumerate().map(|(i, text)| DetailRow {
        owner: owner.to_string(),
        ordinal: i + 1,
        text: text.clone(),
    }));
}

/// The map's tables.
pub fn tables(map: &ModelMap) -> ModelMapTables {
    let mut out = ModelMapTables {
        schema_version: TABLES_SCHEMA_VERSION.to_string(),
        map_schema_version: map.schema_version.clone(),
        scientific_model: map.scientific_model.clone(),
        semantic_hash: map.semantic_hash.clone(),
        component: map.component.clone(),
        component_kind: map.component_kind.clone(),
        profile: map.profile.clone(),
        direction: map.direction.clone(),
        nodes: Vec::new(),
        node_details: Vec::new(),
        node_reads: Vec::new(),
        relations: Vec::new(),
        relation_reads: Vec::new(),
        annotations: Vec::new(),
        omissions: Vec::new(),
        dependency_inputs: Vec::new(),
        dependency_input_details: Vec::new(),
        dependency_reads: Vec::new(),
        dependency_via: Vec::new(),
    };
    for (i, node) in map.nodes.iter().enumerate() {
        out.nodes.push(NodeRow {
            index: i + 1,
            id: node.id.clone(),
            role: node.role.name().to_string(),
            label: node.label.clone(),
            unit: node.unit.clone(),
            equation: node.equation.clone(),
            provenance: node.provenance.clone(),
        });
        details(&node.id, &node.details, &mut out.node_details);
        out.node_reads
            .extend(node.reads.iter().enumerate().map(|(i, id)| NodeReadRow {
                node: node.id.clone(),
                ordinal: i + 1,
                id: id.clone(),
            }));
        out.annotations
            .extend(node.annotations.iter().map(|a| AnnotationRow {
                owner: node.id.clone(),
                code: a.code.clone(),
                text: a.text.clone(),
            }));
    }
    for relation in &map.relations {
        let index = |id: &str| map.index_of(id).expect("a relation names a node") + 1;
        out.relations.push(RelationRow {
            id: relation.id.clone(),
            display_id: relation.display_id.clone(),
            kind: relation.kind.name().to_string(),
            source: relation.source.clone(),
            target: relation.target.clone(),
            row: index(&relation.source),
            column: index(&relation.target),
            equation: relation.equation.clone(),
            provenance: relation.provenance.clone(),
        });
        out.relation_reads
            .extend(
                relation
                    .reads
                    .iter()
                    .enumerate()
                    .map(|(i, id)| RelationReadRow {
                        relation: relation.id.clone(),
                        ordinal: i + 1,
                        id: id.clone(),
                    }),
            );
        out.annotations
            .extend(relation.annotations.iter().map(|a| AnnotationRow {
                owner: relation.id.clone(),
                code: a.code.clone(),
                text: a.text.clone(),
            }));
    }
    out.omissions = map
        .omissions
        .iter()
        .map(|o| OmissionRow {
            code: o.code.clone(),
            reason: o.reason.clone(),
        })
        .collect();
    if let Some(profile) = &map.dependencies {
        for (i, input) in profile.inputs.iter().enumerate() {
            out.dependency_inputs.push(InputRow {
                index: i + 1,
                id: input.id.clone(),
                role: input.role.name().to_string(),
                label: input.label.clone(),
            });
            details(&input.id, &input.details, &mut out.dependency_input_details);
        }
        for read in &profile.reads {
            let row = profile
                .inputs
                .iter()
                .position(|i| i.id == read.input)
                .expect("a read names an input")
                + 1;
            let column = profile
                .consumers
                .iter()
                .position(|c| *c == read.consumer)
                .expect("a read names a consumer")
                + 1;
            out.dependency_reads.push(DependencyReadRow {
                input: read.input.clone(),
                consumer: read.consumer.clone(),
                row,
                column,
            });
            out.dependency_via
                .extend(read.via.iter().enumerate().map(|(i, id)| DependencyViaRow {
                    input: read.input.clone(),
                    consumer: read.consumer.clone(),
                    ordinal: i + 1,
                    individual_parameter: id.clone(),
                }));
        }
    }
    out
}

/// Each owner's lines in their ordinal order.
pub(super) fn lines_by_owner(rows: &[DetailRow]) -> BTreeMap<String, Vec<String>> {
    let mut sorted: Vec<&DetailRow> = rows.iter().collect();
    sorted.sort_by(|a, b| (&a.owner, a.ordinal).cmp(&(&b.owner, b.ordinal)));
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in sorted {
        out.entry(row.owner.clone())
            .or_default()
            .push(row.text.clone());
    }
    out
}

/// Each owner's annotations in the order the tables list them.
pub(super) fn annotations_by_owner(rows: &[AnnotationRow]) -> BTreeMap<String, Vec<MapAnnotation>> {
    let mut out: BTreeMap<String, Vec<MapAnnotation>> = BTreeMap::new();
    for row in rows {
        out.entry(row.owner.clone())
            .or_default()
            .push(MapAnnotation {
                code: row.code.clone(),
                text: row.text.clone(),
            });
    }
    out
}

/// Each relation's reads in their ordinal order.
pub(super) fn reads_by_relation(rows: &[RelationReadRow]) -> BTreeMap<String, Vec<String>> {
    let mut sorted: Vec<&RelationReadRow> = rows.iter().collect();
    sorted.sort_by(|a, b| (&a.relation, a.ordinal).cmp(&(&b.relation, b.ordinal)));
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in sorted {
        out.entry(row.relation.clone())
            .or_default()
            .push(row.id.clone());
    }
    out
}

/// The dependency profile the dependency rows were printed from: the inputs by their row, the
/// consumers by their column, each read with its `via` steps in order. `None` under the
/// structural profile.
pub(super) fn dependencies_of_rows(
    profile: &str,
    inputs: &[InputRow],
    input_details: &[DetailRow],
    reads: &[DependencyReadRow],
    via: &[DependencyViaRow],
) -> Result<Option<DependencyProfile>, String> {
    if profile != "dependency" {
        return Ok(None);
    }
    let details = lines_by_owner(input_details);
    let mut rows: Vec<&InputRow> = inputs.iter().collect();
    rows.sort_by_key(|i| i.index);
    let inputs = rows
        .into_iter()
        .map(|i| {
            Ok(DependencyInput {
                id: i.id.clone(),
                role: InputRole::parse(&i.role)
                    .ok_or_else(|| format!("`{}` is no dependency input role", i.role))?,
                label: i.label.clone(),
                details: details.get(&i.id).cloned().unwrap_or_default(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut columns: BTreeMap<usize, &str> = BTreeMap::new();
    for read in reads {
        if let Some(seen) = columns.insert(read.column, &read.consumer) {
            if seen != read.consumer {
                return Err(format!(
                    "dependency column {} names both `{seen}` and `{}`",
                    read.column, read.consumer
                ));
            }
        }
    }
    if columns.keys().copied().ne(1..=columns.len()) {
        return Err("the dependency reads leave a column with no consumer".to_string());
    }
    let mut steps: Vec<&DependencyViaRow> = via.iter().collect();
    steps.sort_by(|a, b| {
        (&a.input, &a.consumer, a.ordinal).cmp(&(&b.input, &b.consumer, b.ordinal))
    });
    let mut sorted: Vec<&DependencyReadRow> = reads.iter().collect();
    sorted.sort_by_key(|r| (r.row, r.column));
    Ok(Some(DependencyProfile {
        direction: "row_input_to_column_consumer".to_string(),
        consumers: columns.values().map(|c| c.to_string()).collect(),
        inputs,
        reads: sorted
            .into_iter()
            .map(|r| DependencyRead {
                input: r.input.clone(),
                consumer: r.consumer.clone(),
                via: steps
                    .iter()
                    .filter(|s| s.input == r.input && s.consumer == r.consumer)
                    .map(|s| s.individual_parameter.clone())
                    .collect(),
            })
            .collect(),
    }))
}

/// The map v1alpha2 tables were printed from: each list's rows put back on the node, relation or
/// input they name.
pub fn map_of_tables(tables: ModelMapTables) -> Result<ModelMap, String> {
    if tables.schema_version != TABLES_SCHEMA_VERSION {
        return Err(format!(
            "`{}` is not {TABLES_SCHEMA_VERSION}",
            tables.schema_version
        ));
    }
    let lines = lines_by_owner(&tables.node_details);
    let annotations = annotations_by_owner(&tables.annotations);
    let mut node_reads: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut rows: Vec<&NodeReadRow> = tables.node_reads.iter().collect();
    rows.sort_by(|a, b| (&a.node, a.ordinal).cmp(&(&b.node, b.ordinal)));
    for row in rows {
        node_reads
            .entry(row.node.clone())
            .or_default()
            .push(row.id.clone());
    }
    let mut node_rows = tables.nodes.clone();
    node_rows.sort_by_key(|n| n.index);
    let nodes = node_rows
        .into_iter()
        .map(|n| {
            Ok(MapNode {
                role: NodeRole::parse(&n.role)
                    .ok_or_else(|| format!("`{}` is no node role", n.role))?,
                details: lines.get(&n.id).cloned().unwrap_or_default(),
                reads: node_reads.get(&n.id).cloned().unwrap_or_default(),
                annotations: annotations.get(&n.id).cloned().unwrap_or_default(),
                id: n.id,
                label: n.label,
                unit: n.unit,
                equation: n.equation,
                provenance: n.provenance,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let reads = reads_by_relation(&tables.relation_reads);
    let relations = tables
        .relations
        .into_iter()
        .map(|r| {
            Ok(MapRelation {
                kind: RelationKind::parse(&r.kind)
                    .ok_or_else(|| format!("`{}` is no relation kind", r.kind))?,
                reads: reads.get(&r.id).cloned().unwrap_or_default(),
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
    let dependencies = dependencies_of_rows(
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
