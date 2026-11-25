//! A model map as flat tables (issue #334): one row per node, relation, omission, detail line,
//! read and annotation, every field a scalar and every row carrying every field (`null` where it
//! has no value), the ids as the join keys. An R or Python reader turns each list into a data
//! frame without parsing the text renderings; nothing here is computed that the map does not hold.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::ModelMap;

pub const TABLES_SCHEMA_VERSION: &str = "mantra.model-map-tables/v1alpha1";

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
        relations: Vec::new(),
        relation_reads: Vec::new(),
        relation_details: Vec::new(),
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
        });
        details(&node.id, &node.details, &mut out.node_details);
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
        details(&relation.id, &relation.details, &mut out.relation_details);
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
