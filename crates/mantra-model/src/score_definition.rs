//! Composite item scores (issue #422, `docs/composite-scores.md`): the detachable
//! `mantra.score-definition/v1alpha1` contract and its compiler.
//!
//! A score definition declares how a bounded score is assembled from several item endpoints: each
//! item's categories and the score each carries (a reverse or fractional score is a declared table,
//! never inferred), and a closed, typed DAG of nodes over the items (weighted sums with an offset,
//! products, piecewise branches on a comparison, constants) whose `output` is the score. It is an
//! analysis artifact: it names the model's endpoints and never becomes a likelihood endpoint; the
//! items keep their own likelihoods and objective.
//!
//! Compilation resolves the items against a plan's endpoints, orders the nodes (a cycle, an unknown
//! reference or a repeated id is refused by name), finds an affine output's coefficient on each item
//! and its offset, and proves what it can of the support: every value the score can take where it
//! is affine or the joint categories can be enumerated within a budget, conservative bounds
//! otherwise, checked against the declared support. The score of one assessment's item values is
//! [`CompiledScore::evaluate`]; its law under the item laws is the engine's
//! (`mantra_engine::composite_score`).

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::metric_contract::Comparison;
use crate::ExecutableModelPlan;
use mantra_types::SemanticId;

pub const SCORE_DEFINITION_SCHEMA: &str = "mantra.score-definition/v1alpha1";

/// Joint item outcomes the compiler enumerates to prove a nonlinear score's support exactly;
/// beyond it the support is reported as conservative bounds.
pub const SUPPORT_ENUMERATION_LIMIT: u64 = 1 << 20;

/// Relative tolerance at which two score values are one point.
pub const LATTICE_TOLERANCE: f64 = 1e-9;

/// `mantra.score-definition/v1alpha1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra score definition")]
pub struct ScoreDefinition {
    /// Always `mantra.score-definition/v1alpha1`.
    pub schema_version: String,
    /// The score's id, named in every result that reads it.
    pub id: SemanticId,
    /// What the score is, for a reader; nothing is computed from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The score's unit (`points`, `1`), carried into every result.
    pub unit: String,
    /// Which direction of the score is worse, for a reader; nothing is computed from it.
    pub orientation: Orientation,
    /// The items: each an endpoint of the model and the score of each of its categories.
    pub items: Vec<ScoreItem>,
    /// The nodes over the items and other nodes, in any order (compilation orders them).
    #[serde(default)]
    pub nodes: Vec<ScoreNode>,
    /// The node (or item) whose value is the score.
    pub output: SemanticId,
    /// The support the instrument declares; compilation checks what it can prove against it.
    pub support: DeclaredSupport,
    /// How an assessment's records are found.
    #[serde(default)]
    pub assessment: AssessmentRule,
    /// What an assessment with an unanswered item is: `non_evaluable` (the default) or a declared
    /// proration.
    #[serde(default)]
    pub incomplete: IncompleteRule,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    HigherIsWorse,
    HigherIsBetter,
    Unordered,
}

/// One item: an endpoint and the score of each category it can take.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreItem {
    /// The item's id, which nodes and results name it by.
    pub id: SemanticId,
    /// The model endpoint whose records are this item's responses.
    pub endpoint: SemanticId,
    pub map: ScoreMap,
}

/// The score of each category of an item. Every category the item's law can put mass on is
/// declared: mass on a value outside them is refused, never scored as zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScoreMap {
    /// Each declared value scores itself.
    Identity {
        /// Every category value the item can take.
        values: Vec<f64>,
    },
    /// Each declared value scores `min + max - value` (a reverse-keyed item).
    Reverse {
        /// Every category value the item can take.
        values: Vec<f64>,
    },
    /// An explicit table: each value and its score (a non-unit or fractional score).
    Table {
        /// Every category value the item can take, each with its score.
        scores: Vec<CategoryScore>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CategoryScore {
    /// The category's recorded value.
    pub value: f64,
    /// The score it carries.
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreNode {
    /// The node's id, which other nodes and `output` name it by.
    pub id: SemanticId,
    pub op: ScoreOperation,
}

/// A node's operation. The set is closed: no expression language and no callback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScoreOperation {
    /// `offset + sum_k weight_k * value(of_k)`; a subscale is a sum another node reads.
    Sum {
        /// The items or nodes summed, each with its weight.
        terms: Vec<WeightedTerm>,
        /// Added to the weighted sum (default 0).
        #[serde(default)]
        offset: f64,
    },
    /// The product of the values of at least two items or nodes.
    Product {
        /// The items or nodes multiplied.
        factors: Vec<SemanticId>,
    },
    /// `then` where `of` compares with `threshold` as declared, `otherwise` elsewhere.
    Piecewise {
        /// The comparison that selects the branch.
        condition: ScoreCondition,
        /// The item or node taken where the condition holds.
        then: SemanticId,
        /// The item or node taken elsewhere.
        otherwise: SemanticId,
    },
    /// A constant (a branch's fixed value).
    Constant {
        /// The constant's value.
        value: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedTerm {
    /// The item or node.
    pub of: SemanticId,
    /// Its weight (default 1).
    #[serde(default = "unit_weight")]
    pub weight: f64,
}

fn unit_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreCondition {
    /// The item or node compared.
    pub of: SemanticId,
    /// How it is compared with the threshold.
    pub comparison: Comparison,
    /// The value it is compared with.
    pub threshold: f64,
}

/// The support an instrument declares for its score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DeclaredSupport {
    /// The values `lower, lower + step, ..., upper` (a fractional `step` such as `0.5` is a
    /// lattice like any other).
    Lattice {
        /// The least value.
        lower: f64,
        /// The greatest value.
        upper: f64,
        /// The spacing of the values.
        step: f64,
    },
    /// Any value in `[lower, upper]`.
    Bounded {
        /// The least value.
        lower: f64,
        /// The greatest value.
        upper: f64,
    },
}

/// How an assessment's records are found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AssessmentRule {
    /// A subject's records of the item endpoints at one time form an assessment, with at most one
    /// record per item; a second record of an item at that time is refused, naming both.
    #[default]
    SameTime,
}

/// What a score is where an item has no value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum IncompleteRule {
    /// The score is not evaluable; the assessment is kept and counted with its items' states.
    #[default]
    NonEvaluable,
    /// For an affine score whose every item has a positive coefficient, with `minimum_answered`
    /// items or more answered: `offset + (sum over answered of c_j s_j) * (sum of all c_j) / (sum
    /// over answered of c_j)`. A prorated value is named `prorated` in every result.
    Prorate {
        /// The fewest answered items an assessment is prorated from.
        minimum_answered: usize,
    },
}

/// A reference in the DAG: an item or a node, by index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreRef {
    Item(usize),
    Node(usize),
}

/// A node with its references resolved (node references in evaluation order).
#[derive(Debug, Clone, PartialEq)]
pub enum CompiledOperation {
    Sum {
        terms: Vec<(ScoreRef, f64)>,
        offset: f64,
    },
    Product(Vec<ScoreRef>),
    Piecewise {
        of: ScoreRef,
        comparison: Comparison,
        threshold: f64,
        then: ScoreRef,
        otherwise: ScoreRef,
    },
    Constant(f64),
}

/// One item resolved against the plan: its endpoint's index and its categories, values ascending.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledItem {
    pub id: String,
    pub endpoint: String,
    pub endpoint_index: usize,
    pub categories: Vec<CategoryScore>,
}

impl CompiledItem {
    /// The index of a category value, or `None` where the value is not one of the item's.
    pub fn category_of(&self, value: f64) -> Option<usize> {
        self.categories
            .iter()
            .position(|c| same_value(c.value, value))
    }

    /// The score of a category value, or `None` where the value is not one of the item's.
    pub fn score_of(&self, value: f64) -> Option<f64> {
        self.category_of(value).map(|k| self.categories[k].score)
    }

    /// The declared category values, as text for a refusal.
    pub fn category_list(&self) -> String {
        self.categories
            .iter()
            .map(|c| c.value.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// What compilation could prove of the support.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProvenSupport {
    /// Every value the score can take, ascending.
    Exact { values: Vec<f64> },
    /// Bounds by interval arithmetic: every value lies within them, not every point is attained.
    Conservative { lower: f64, upper: f64 },
}

/// An affine score: `offset + sum_j coefficients[j] * s_j`, in item order.
#[derive(Debug, Clone, PartialEq)]
pub struct Affine {
    pub offset: f64,
    pub coefficients: Vec<f64>,
}

/// A score definition compiled against a plan.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledScore {
    pub definition: ScoreDefinition,
    /// `sha256:` of the definition's canonical JSON.
    pub digest: String,
    pub items: Vec<CompiledItem>,
    /// Nodes in evaluation order (each after every node it reads), with their declared ids.
    pub nodes: Vec<(String, CompiledOperation)>,
    pub output: ScoreRef,
    pub affine: Option<Affine>,
    pub support: ProvenSupport,
}

/// One item's value at an assessment, as the score reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ItemValue {
    /// A category value of the item.
    Value(f64),
    /// No value, with the record's state carried into the score's status.
    Missing(ItemState),
}

/// Why an item has no value.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ItemState {
    /// No record of the item at the assessment.
    Absent,
    /// A record of the item marked missing.
    Missing,
    /// A record known only to lie beyond a limit: its category is unknown, never its limit.
    Censored,
    /// A record excluded from the analysis.
    Excluded,
    /// A simulated value that was not drawn (a failed subject simulation).
    Failed,
}

/// A score at one assessment.
#[derive(Debug, Clone, PartialEq)]
pub enum ScoreValue {
    /// Every item answered.
    Complete(f64),
    /// Prorated under the declared rule from `answered` of the items.
    Prorated { value: f64, answered: usize },
    /// Not evaluable: each item without a value and its state.
    NonEvaluable(Vec<(String, ItemState)>),
}

impl ScoreValue {
    pub fn value(&self) -> Option<f64> {
        match self {
            Self::Complete(v) | Self::Prorated { value: v, .. } => Some(*v),
            Self::NonEvaluable(_) => None,
        }
    }
}

fn same_value(a: f64, b: f64) -> bool {
    (a - b).abs() <= LATTICE_TOLERANCE * a.abs().max(b.abs()).max(1.0)
}

/// `sha256:` of a value's canonical JSON.
pub fn canonical_digest<T: Serialize>(value: &T) -> String {
    let bytes = serde_json_canonicalizer::to_vec(value).unwrap_or_default();
    format!("sha256:{:x}", Sha256::digest(bytes))
}

impl ScoreItem {
    /// The item's categories and their scores, in declared order.
    pub fn table(&self) -> Vec<CategoryScore> {
        match &self.map {
            ScoreMap::Identity { values } => values
                .iter()
                .map(|v| CategoryScore {
                    value: *v,
                    score: *v,
                })
                .collect(),
            ScoreMap::Reverse { values } => {
                let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                values
                    .iter()
                    .map(|v| CategoryScore {
                        value: *v,
                        score: lo + hi - v,
                    })
                    .collect()
            }
            ScoreMap::Table { scores } => scores.clone(),
        }
    }
}

impl ScoreDefinition {
    /// The definition's own problems, before any plan is read.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema_version != SCORE_DEFINITION_SCHEMA {
            out.push(format!(
                "schema_version: expected {SCORE_DEFINITION_SCHEMA}, found {}",
                self.schema_version
            ));
        }
        if self.items.is_empty() {
            out.push("items: a score reads at least one item".into());
        }
        let mut ids = BTreeSet::new();
        for id in self
            .items
            .iter()
            .map(|i| &i.id)
            .chain(self.nodes.iter().map(|n| &n.id))
        {
            if !ids.insert(id.0.as_str()) {
                out.push(format!(
                    "`{}` is declared twice (items and nodes share one namespace)",
                    id.0
                ));
            }
        }
        let mut endpoints = BTreeSet::new();
        for item in &self.items {
            if !endpoints.insert(item.endpoint.0.as_str()) {
                out.push(format!(
                    "items: endpoint `{}` is read by two items; a record is one item's response",
                    item.endpoint.0
                ));
            }
            let table = item.table();
            if table.is_empty() {
                out.push(format!("items.{}: the map declares no category", item.id.0));
            }
            let mut seen: Vec<f64> = Vec::new();
            for c in &table {
                if !c.value.is_finite() || !c.score.is_finite() {
                    out.push(format!(
                        "items.{}: a category's value and score are finite numbers",
                        item.id.0
                    ));
                } else if seen.iter().any(|v| same_value(*v, c.value)) {
                    out.push(format!(
                        "items.{}: category {} is declared twice",
                        item.id.0, c.value
                    ));
                }
                seen.push(c.value);
            }
        }
        for node in &self.nodes {
            match &node.op {
                ScoreOperation::Sum { terms, offset } => {
                    if terms.is_empty() {
                        out.push(format!(
                            "nodes.{}: a sum reads at least one term",
                            node.id.0
                        ));
                    }
                    if !offset.is_finite() || terms.iter().any(|t| !t.weight.is_finite()) {
                        out.push(format!(
                            "nodes.{}: weights and the offset are finite",
                            node.id.0
                        ));
                    }
                }
                ScoreOperation::Product { factors } if factors.len() < 2 => {
                    out.push(format!(
                        "nodes.{}: a product reads at least two factors",
                        node.id.0
                    ));
                }
                ScoreOperation::Piecewise { condition, .. } if !condition.threshold.is_finite() => {
                    out.push(format!("nodes.{}: the threshold is finite", node.id.0));
                }
                ScoreOperation::Constant { value } if !value.is_finite() => {
                    out.push(format!("nodes.{}: a constant is finite", node.id.0));
                }
                _ => {}
            }
        }
        let (lower, upper) = match self.support {
            DeclaredSupport::Lattice { lower, upper, step } => {
                if !(step.is_finite() && step > 0.0) {
                    out.push("support: a lattice's step is positive".into());
                }
                (lower, upper)
            }
            DeclaredSupport::Bounded { lower, upper } => (lower, upper),
        };
        if !(lower.is_finite() && upper.is_finite() && lower <= upper) {
            out.push("support: lower and upper are finite, lower at most upper".into());
        }
        if let IncompleteRule::Prorate { minimum_answered } = self.incomplete {
            if minimum_answered == 0 || minimum_answered > self.items.len() {
                out.push(format!(
                    "incomplete: minimum_answered is between 1 and the {} items",
                    self.items.len()
                ));
            }
        }
        out
    }

    /// Compiles the definition against a plan's endpoints.
    pub fn compile(&self, plan: &ExecutableModelPlan) -> Result<CompiledScore, String> {
        let problems = self.problems();
        if !problems.is_empty() {
            return Err(format!(
                "the score definition is invalid: {}",
                problems.join("; ")
            ));
        }
        let mut items = Vec::with_capacity(self.items.len());
        for item in &self.items {
            let endpoint_index = plan
                .endpoints
                .iter()
                .position(|e| e.id == item.endpoint)
                .ok_or_else(|| {
                    format!(
                        "item `{}` reads endpoint `{}`, which the model does not declare ({})",
                        item.id.0,
                        item.endpoint.0,
                        plan.endpoints
                            .iter()
                            .map(|e| e.id.0.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
            let mut categories = item.table();
            categories.sort_by(|a, b| a.value.total_cmp(&b.value));
            items.push(CompiledItem {
                id: item.id.0.clone(),
                endpoint: item.endpoint.0.clone(),
                endpoint_index,
                categories,
            });
        }
        let item_index: BTreeMap<&str, usize> = self
            .items
            .iter()
            .enumerate()
            .map(|(i, x)| (x.id.0.as_str(), i))
            .collect();
        let node_index: BTreeMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, x)| (x.id.0.as_str(), i))
            .collect();
        let resolve = |id: &SemanticId, at: &str| -> Result<ScoreRef, String> {
            if let Some(&i) = item_index.get(id.0.as_str()) {
                Ok(ScoreRef::Item(i))
            } else if let Some(&n) = node_index.get(id.0.as_str()) {
                Ok(ScoreRef::Node(n))
            } else {
                Err(format!(
                    "{at} reads `{}`, which is neither an item nor a node",
                    id.0
                ))
            }
        };
        let mut resolved = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let at = format!("node `{}`", node.id.0);
            resolved.push(match &node.op {
                ScoreOperation::Sum { terms, offset } => CompiledOperation::Sum {
                    terms: terms
                        .iter()
                        .map(|t| Ok((resolve(&t.of, &at)?, t.weight)))
                        .collect::<Result<_, String>>()?,
                    offset: *offset,
                },
                ScoreOperation::Product { factors } => CompiledOperation::Product(
                    factors
                        .iter()
                        .map(|f| resolve(f, &at))
                        .collect::<Result<_, String>>()?,
                ),
                ScoreOperation::Piecewise {
                    condition,
                    then,
                    otherwise,
                } => CompiledOperation::Piecewise {
                    of: resolve(&condition.of, &at)?,
                    comparison: condition.comparison,
                    threshold: condition.threshold,
                    then: resolve(then, &at)?,
                    otherwise: resolve(otherwise, &at)?,
                },
                ScoreOperation::Constant { value } => CompiledOperation::Constant(*value),
            });
        }
        let order = evaluation_order(&resolved).map_err(|left| {
            format!(
                "the score's nodes {} read each other in a cycle",
                left.iter()
                    .map(|&n| format!("`{}`", self.nodes[n].id.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        let mut position = vec![0; resolved.len()];
        for (k, &n) in order.iter().enumerate() {
            position[n] = k;
        }
        let renumber = |r: ScoreRef| match r {
            ScoreRef::Node(n) => ScoreRef::Node(position[n]),
            item => item,
        };
        let nodes: Vec<(String, CompiledOperation)> = order
            .iter()
            .map(|&n| {
                let op = match &resolved[n] {
                    CompiledOperation::Sum { terms, offset } => CompiledOperation::Sum {
                        terms: terms.iter().map(|(r, w)| (renumber(*r), *w)).collect(),
                        offset: *offset,
                    },
                    CompiledOperation::Product(f) => {
                        CompiledOperation::Product(f.iter().map(|r| renumber(*r)).collect())
                    }
                    CompiledOperation::Piecewise {
                        of,
                        comparison,
                        threshold,
                        then,
                        otherwise,
                    } => CompiledOperation::Piecewise {
                        of: renumber(*of),
                        comparison: *comparison,
                        threshold: *threshold,
                        then: renumber(*then),
                        otherwise: renumber(*otherwise),
                    },
                    CompiledOperation::Constant(v) => CompiledOperation::Constant(*v),
                };
                (self.nodes[n].id.0.clone(), op)
            })
            .collect();
        let output = renumber(resolve(&self.output, "output")?);
        let mut compiled = CompiledScore {
            definition: self.clone(),
            digest: canonical_digest(self),
            items,
            nodes,
            output,
            affine: None,
            support: ProvenSupport::Conservative {
                lower: 0.0,
                upper: 0.0,
            },
        };
        compiled.affine = compiled.affine_form();
        if let IncompleteRule::Prorate { .. } = self.incomplete {
            let positive = compiled
                .affine
                .as_ref()
                .is_some_and(|a| a.coefficients.iter().all(|c| *c > 0.0));
            if !positive {
                return Err(
                    "incomplete: proration is defined for an affine score whose every item has a \
                     positive coefficient, and this score is not one"
                        .into(),
                );
            }
        }
        compiled.support = compiled.prove_support();
        compiled.check_declared_support()?;
        Ok(compiled)
    }
}

/// Kahn's order over the nodes, taking the first ready node in declared order so the order is
/// deterministic; `Err` with the nodes left on or behind a cycle.
fn evaluation_order(nodes: &[CompiledOperation]) -> Result<Vec<usize>, Vec<usize>> {
    let reads = |op: &CompiledOperation| -> Vec<usize> {
        let refs: Vec<ScoreRef> = match op {
            CompiledOperation::Sum { terms, .. } => terms.iter().map(|t| t.0).collect(),
            CompiledOperation::Product(f) => f.clone(),
            CompiledOperation::Piecewise {
                of,
                then,
                otherwise,
                ..
            } => vec![*of, *then, *otherwise],
            CompiledOperation::Constant(_) => Vec::new(),
        };
        refs.into_iter()
            .filter_map(|r| match r {
                ScoreRef::Node(n) => Some(n),
                ScoreRef::Item(_) => None,
            })
            .collect()
    };
    let mut placed = vec![false; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    while order.len() < nodes.len() {
        match (0..nodes.len()).find(|&n| !placed[n] && reads(&nodes[n]).iter().all(|&m| placed[m]))
        {
            Some(n) => {
                placed[n] = true;
                order.push(n);
            }
            None => return Err((0..nodes.len()).filter(|&n| !placed[n]).collect()),
        }
    }
    Ok(order)
}

impl CompiledScore {
    /// The score given every item's score (`scores[j]` the score of item `j`'s category), every
    /// node evaluated in order.
    pub fn value_of_scores(&self, scores: &[f64]) -> f64 {
        let mut nodes = vec![0.0; self.nodes.len()];
        let read = |r: ScoreRef, nodes: &[f64]| match r {
            ScoreRef::Item(i) => scores[i],
            ScoreRef::Node(n) => nodes[n],
        };
        for (k, (_, op)) in self.nodes.iter().enumerate() {
            nodes[k] = match op {
                CompiledOperation::Sum { terms, offset } => {
                    offset + terms.iter().map(|(r, w)| w * read(*r, &nodes)).sum::<f64>()
                }
                CompiledOperation::Product(f) => f.iter().map(|r| read(*r, &nodes)).product(),
                CompiledOperation::Piecewise {
                    of,
                    comparison,
                    threshold,
                    then,
                    otherwise,
                } => {
                    if comparison.holds(read(*of, &nodes), *threshold) {
                        read(*then, &nodes)
                    } else {
                        read(*otherwise, &nodes)
                    }
                }
                CompiledOperation::Constant(v) => *v,
            };
        }
        read(self.output, &nodes)
    }

    /// The score of one assessment from each item's value (`values[j]` item `j`'s). A value that
    /// is not one of the item's categories is refused by name.
    pub fn evaluate(&self, values: &[ItemValue]) -> Result<ScoreValue, String> {
        let mut scores = vec![0.0; self.items.len()];
        let mut unanswered = Vec::new();
        for (j, (item, value)) in self.items.iter().zip(values).enumerate() {
            match value {
                ItemValue::Value(v) => {
                    scores[j] = item.score_of(*v).ok_or_else(|| {
                        format!(
                            "item `{}` (endpoint `{}`) has the value {v}, which is not one of its \
                             declared categories ({})",
                            item.id,
                            item.endpoint,
                            item.category_list()
                        )
                    })?;
                }
                ItemValue::Missing(state) => unanswered.push((j, *state)),
            }
        }
        if unanswered.is_empty() {
            return Ok(ScoreValue::Complete(self.value_of_scores(&scores)));
        }
        match (self.definition.incomplete, &self.affine) {
            (IncompleteRule::Prorate { minimum_answered }, Some(affine))
                if self.items.len() - unanswered.len() >= minimum_answered =>
            {
                let answered: Vec<usize> = (0..self.items.len())
                    .filter(|j| !unanswered.iter().any(|(k, _)| k == j))
                    .collect();
                let partial: f64 = answered
                    .iter()
                    .map(|&j| affine.coefficients[j] * scores[j])
                    .sum();
                let answered_weight: f64 = answered.iter().map(|&j| affine.coefficients[j]).sum();
                let total_weight: f64 = affine.coefficients.iter().sum();
                Ok(ScoreValue::Prorated {
                    value: affine.offset + partial * total_weight / answered_weight,
                    answered: answered.len(),
                })
            }
            _ => Ok(ScoreValue::NonEvaluable(
                unanswered
                    .iter()
                    .map(|(j, s)| (self.items[*j].id.clone(), *s))
                    .collect(),
            )),
        }
    }

    /// The output's affine form in the item scores, or `None` where it reads a product of two
    /// non-constant values or a branch.
    fn affine_form(&self) -> Option<Affine> {
        let n = self.items.len();
        let mut forms: Vec<Option<Affine>> = Vec::with_capacity(self.nodes.len());
        let form_of = |r: ScoreRef, forms: &[Option<Affine>]| -> Option<Affine> {
            match r {
                ScoreRef::Item(i) => {
                    let mut coefficients = vec![0.0; n];
                    coefficients[i] = 1.0;
                    Some(Affine {
                        offset: 0.0,
                        coefficients,
                    })
                }
                ScoreRef::Node(k) => forms[k].clone(),
            }
        };
        let constant = |a: &Affine| a.coefficients.iter().all(|c| *c == 0.0);
        for (_, op) in &self.nodes {
            let form = match op {
                CompiledOperation::Constant(v) => Some(Affine {
                    offset: *v,
                    coefficients: vec![0.0; n],
                }),
                CompiledOperation::Sum { terms, offset } => {
                    let mut acc = Affine {
                        offset: *offset,
                        coefficients: vec![0.0; n],
                    };
                    let mut affine = true;
                    for (r, w) in terms {
                        match form_of(*r, &forms) {
                            Some(f) => {
                                acc.offset += w * f.offset;
                                for (a, b) in acc.coefficients.iter_mut().zip(&f.coefficients) {
                                    *a += w * b;
                                }
                            }
                            None => affine = false,
                        }
                    }
                    affine.then_some(acc)
                }
                CompiledOperation::Product(factors) => factors
                    .iter()
                    .map(|r| form_of(*r, &forms))
                    .collect::<Option<Vec<Affine>>>()
                    .and_then(|parts| {
                        let scale: f64 = parts
                            .iter()
                            .filter(|p| constant(p))
                            .map(|p| p.offset)
                            .product();
                        let variable: Vec<&Affine> =
                            parts.iter().filter(|p| !constant(p)).collect();
                        match variable.as_slice() {
                            [] => Some(Affine {
                                offset: scale,
                                coefficients: vec![0.0; n],
                            }),
                            [one] => Some(Affine {
                                offset: scale * one.offset,
                                coefficients: one.coefficients.iter().map(|c| c * scale).collect(),
                            }),
                            _ => None,
                        }
                    }),
                CompiledOperation::Piecewise { .. } => None,
            };
            forms.push(form);
        }
        form_of(self.output, &forms)
    }

    /// The values the score can take: exactly where it is affine (sums over the items' scores) or
    /// the joint categories number at most [`SUPPORT_ENUMERATION_LIMIT`], otherwise bounds by
    /// interval arithmetic.
    fn prove_support(&self) -> ProvenSupport {
        if let Some(affine) = &self.affine {
            let mut values: Vec<f64> = vec![affine.offset];
            for (item, c) in self.items.iter().zip(&affine.coefficients) {
                let mut next = Vec::with_capacity(values.len() * item.categories.len());
                for v in &values {
                    for cat in &item.categories {
                        next.push(v + c * cat.score);
                    }
                }
                values = dedup_sorted(next);
            }
            return ProvenSupport::Exact { values };
        }
        if self.joint_outcomes() <= SUPPORT_ENUMERATION_LIMIT {
            let mut values = Vec::new();
            self.for_each_joint(|scores, _| values.push(self.value_of_scores(scores)));
            return ProvenSupport::Exact {
                values: dedup_sorted(values),
            };
        }
        let (lower, upper) = self.interval();
        ProvenSupport::Conservative { lower, upper }
    }

    /// The number of joint item outcomes (saturating).
    pub fn joint_outcomes(&self) -> u64 {
        self.items
            .iter()
            .map(|i| i.categories.len() as u64)
            .try_fold(1u64, |acc, k| acc.checked_mul(k))
            .unwrap_or(u64::MAX)
    }

    /// Calls `f(scores, categories)` for every joint outcome of the items (`categories[j]` the
    /// index of item `j`'s category), first item fastest.
    pub fn for_each_joint(&self, mut f: impl FnMut(&[f64], &[usize])) {
        let mut index = vec![0usize; self.items.len()];
        let mut scores: Vec<f64> = self.items.iter().map(|i| i.categories[0].score).collect();
        loop {
            f(&scores, &index);
            let mut j = 0;
            loop {
                if j == index.len() {
                    return;
                }
                index[j] += 1;
                if index[j] < self.items[j].categories.len() {
                    scores[j] = self.items[j].categories[index[j]].score;
                    break;
                }
                index[j] = 0;
                scores[j] = self.items[j].categories[0].score;
                j += 1;
            }
        }
    }

    /// Interval-arithmetic bounds of the output.
    fn interval(&self) -> (f64, f64) {
        let mut bounds: Vec<(f64, f64)> = Vec::with_capacity(self.nodes.len());
        let of = |r: ScoreRef, bounds: &[(f64, f64)]| match r {
            ScoreRef::Item(i) => {
                let s = self.items[i].categories.iter().map(|c| c.score);
                (
                    s.clone().fold(f64::INFINITY, f64::min),
                    s.fold(f64::NEG_INFINITY, f64::max),
                )
            }
            ScoreRef::Node(k) => bounds[k],
        };
        for (_, op) in &self.nodes {
            let b = match op {
                CompiledOperation::Constant(v) => (*v, *v),
                CompiledOperation::Sum { terms, offset } => {
                    terms.iter().fold((*offset, *offset), |(lo, hi), (r, w)| {
                        let (a, b) = of(*r, &bounds);
                        let (x, y) = (w * a, w * b);
                        (lo + x.min(y), hi + x.max(y))
                    })
                }
                CompiledOperation::Product(f) => f.iter().fold((1.0, 1.0), |acc, r| {
                    let (a, b) = of(*r, &bounds);
                    let c = [acc.0 * a, acc.0 * b, acc.1 * a, acc.1 * b];
                    (
                        c.iter().copied().fold(f64::INFINITY, f64::min),
                        c.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    )
                }),
                CompiledOperation::Piecewise {
                    then, otherwise, ..
                } => {
                    let (a, b) = of(*then, &bounds);
                    let (c, d) = of(*otherwise, &bounds);
                    (a.min(c), b.max(d))
                }
            };
            bounds.push(b);
        }
        of(self.output, &bounds)
    }

    /// Refuses a proven value outside the declared support, or off its lattice, naming it.
    fn check_declared_support(&self) -> Result<(), String> {
        if let ProvenSupport::Exact { values } = &self.support {
            for v in values {
                if !self.on_declared_support(*v) {
                    return Err(format!(
                        "the score can take {v}, which its declared support ({}) does not contain",
                        self.declared_support_text()
                    ));
                }
            }
        }
        Ok(())
    }

    /// Whether every value the score can take is proved to lie in the declared support: always for
    /// an exact support (compilation checked it point by point), and for conservative bounds only
    /// where they lie within the declared ones.
    pub fn support_proved(&self) -> bool {
        match self.support {
            ProvenSupport::Exact { .. } => true,
            ProvenSupport::Conservative { lower, upper } => {
                let (a, b) = self.declared_bounds();
                lower >= a - LATTICE_TOLERANCE * a.abs().max(1.0)
                    && upper <= b + LATTICE_TOLERANCE * b.abs().max(1.0)
            }
        }
    }

    fn declared_bounds(&self) -> (f64, f64) {
        match self.definition.support {
            DeclaredSupport::Lattice { lower, upper, .. }
            | DeclaredSupport::Bounded { lower, upper } => (lower, upper),
        }
    }

    fn declared_support_text(&self) -> String {
        match self.definition.support {
            DeclaredSupport::Lattice { lower, upper, step } => {
                format!("{lower} to {upper} in steps of {step}")
            }
            DeclaredSupport::Bounded { lower, upper } => format!("[{lower}, {upper}]"),
        }
    }

    /// Whether a value is a point of the declared support (any value within a bounded one).
    pub fn on_declared_support(&self, v: f64) -> bool {
        let (lower, upper) = self.declared_bounds();
        let inside = v >= lower - LATTICE_TOLERANCE * lower.abs().max(1.0)
            && v <= upper + LATTICE_TOLERANCE * upper.abs().max(1.0);
        match self.definition.support {
            DeclaredSupport::Lattice { step, .. } => {
                let k = (v - lower) / step;
                inside && (k - k.round()).abs() <= 1e-7
            }
            DeclaredSupport::Bounded { .. } => inside,
        }
    }
}

fn dedup_sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    let mut out: Vec<f64> = Vec::with_capacity(values.len());
    for v in values {
        if out.last().is_none_or(|last| !same_value(*last, v)) {
            out.push(v);
        }
    }
    out
}

// ---- assessments -----------------------------------------------------------------------------

/// One record of a score item at a subject's visit, as an assessment reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct ItemRecord {
    /// The record's endpoint.
    pub endpoint: String,
    pub time: f64,
    pub source_row: usize,
    /// Its value, or the state it has instead of one.
    pub value: ItemValue,
}

/// An item of one assessment: its record's row and its value or state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssessedItem {
    pub item: String,
    /// The record's source row; absent for an item with no record at the assessment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_row: Option<usize>,
    /// The category drawn or observed, where the record has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Why the item has no value, where it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ItemState>,
}

/// What an assessment's score is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssessmentStatus {
    Complete,
    /// Prorated under the definition's declared rule.
    Prorated,
    /// An item has no value and the definition does not prorate it (or too few are answered).
    NonEvaluable,
}

/// One assessment of a subject: its time, score and the lineage of every item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    pub time: f64,
    pub status: AssessmentStatus,
    /// The score; absent where it is not evaluable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Every item in declared order, answered or not.
    pub items: Vec<AssessedItem>,
}

impl CompiledScore {
    /// One subject's assessments from its item records (any order; records of other endpoints
    /// are not given): under `same_time`, the records at one time are one assessment, an item
    /// with no record there is `absent`, and a second record of an item at one time is refused,
    /// naming both rows. Assessments are in time order.
    pub fn assess(&self, records: &[ItemRecord]) -> Result<Vec<Assessment>, String> {
        let AssessmentRule::SameTime = self.definition.assessment;
        let mut by_time: BTreeMap<u64, (f64, Vec<Option<&ItemRecord>>)> = BTreeMap::new();
        for record in records {
            let Some(j) = self
                .items
                .iter()
                .position(|i| i.endpoint == record.endpoint)
            else {
                return Err(format!(
                    "a record of endpoint `{}` (source row {}) is not an item of score `{}`",
                    record.endpoint, record.source_row, self.definition.id.0
                ));
            };
            if !record.time.is_finite() {
                return Err(format!(
                    "source row {} has a non-finite time",
                    record.source_row
                ));
            }
            // Order by time: a finite non-negative-or-negative time keyed by its total order.
            let key = record.time.to_bits()
                ^ if record.time.is_sign_negative() {
                    u64::MAX
                } else {
                    1 << 63
                };
            let slot = by_time
                .entry(key)
                .or_insert_with(|| (record.time, vec![None; self.items.len()]));
            if let Some(first) = slot.1[j] {
                return Err(format!(
                    "score `{}`: item `{}` has two records at time {} (source rows {} and {}); an \
                     assessment reads one record per item",
                    self.definition.id.0,
                    self.items[j].id,
                    record.time,
                    first.source_row,
                    record.source_row
                ));
            }
            slot.1[j] = Some(record);
        }
        let mut out = Vec::with_capacity(by_time.len());
        for (time, found) in by_time.into_values() {
            let values: Vec<ItemValue> = found
                .iter()
                .map(|r| r.map_or(ItemValue::Missing(ItemState::Absent), |r| r.value))
                .collect();
            let score = self.evaluate(&values)?;
            let items = self
                .items
                .iter()
                .zip(&found)
                .zip(&values)
                .map(|((item, record), value)| AssessedItem {
                    item: item.id.clone(),
                    source_row: record.map(|r| r.source_row),
                    value: match value {
                        ItemValue::Value(v) => Some(*v),
                        ItemValue::Missing(_) => None,
                    },
                    state: match value {
                        ItemValue::Value(_) => None,
                        ItemValue::Missing(state) => Some(*state),
                    },
                })
                .collect();
            let (status, value) = match score {
                ScoreValue::Complete(v) => (AssessmentStatus::Complete, Some(v)),
                ScoreValue::Prorated { value, .. } => (AssessmentStatus::Prorated, Some(value)),
                ScoreValue::NonEvaluable(_) => (AssessmentStatus::NonEvaluable, None),
            };
            out.push(Assessment {
                time,
                status,
                value,
                items,
            });
        }
        Ok(out)
    }

    /// Whether `endpoint` is one of the score's item endpoints.
    pub fn reads(&self, endpoint: &str) -> bool {
        self.items.iter().any(|i| i.endpoint == endpoint)
    }
}
