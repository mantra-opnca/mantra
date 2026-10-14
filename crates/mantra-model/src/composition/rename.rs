//! Namespacing a child's ids (issue #34).
//!
//! Expressions are renamed through their serialized form against [`EXPRESSION_NODES`], a table of
//! every expression node with the id fields it carries and what each id names. A node the table
//! does not list is refused, never passed through, so a new `Expression` variant cannot escape
//! namespacing silently; `tests::the_table_lists_every_expression_node` holds the table equal to
//! the generated schema's list of nodes.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{MantraError, Result, SemanticId};
use serde_json::Value;

use crate::Expression;

/// What an id inside an expression names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdClass {
    /// A population parameter, structural or residual (`fixed`, `sigma`).
    Parameter,
    RandomEffect,
    Individual,
    State,
    /// A random-effect block (`omega`'s `block`).
    Block,
    /// Data read from the subject (covariates, summary statistics): the subject's facts keep
    /// their names, so two children reading one covariate read one fact.
    Data,
    /// A node a composed child may not use (mixture leaves: a child with a population mixture is
    /// refused before any renaming).
    Refused,
}

use IdClass::*;

/// Every expression node (`op`) with the id fields it carries.
pub(crate) const EXPRESSION_NODES: &[(&str, &[(&str, IdClass)])] = &[
    ("constant", &[]),
    ("fixed", &[("id", Parameter)]),
    ("random_effect", &[("id", RandomEffect)]),
    ("individual", &[("id", Individual)]),
    ("state", &[("id", State)]),
    ("prediction", &[]),
    ("observation", &[]),
    ("lloq", &[]),
    ("uloq", &[]),
    ("lag", &[]),
    ("has_lag", &[]),
    ("dt", &[]),
    ("summary", &[("id", Data)]),
    ("has_summary", &[("id", Data)]),
    ("covariate", &[("id", Data)]),
    ("has_covariate_occurred", &[("id", Data)]),
    ("categorical_covariate_equals", &[("id", Data)]),
    ("mixture_class_equals", &[("mixture", Refused)]),
    (
        "omega",
        &[
            ("block", Block),
            ("row", RandomEffect),
            ("col", RandomEffect),
        ],
    ),
    ("sigma", &[("id", Parameter)]),
    ("add", &[]),
    ("subtract", &[]),
    ("multiply", &[]),
    ("divide", &[]),
    ("exp", &[]),
    ("log", &[]),
    ("sin", &[]),
    ("cos", &[]),
    ("tan", &[]),
    ("asin", &[]),
    ("acos", &[]),
    ("atan", &[]),
    ("sinh", &[]),
    ("cosh", &[]),
    ("tanh", &[]),
    ("asinh", &[]),
    ("acosh", &[]),
    ("atanh", &[]),
    ("logit", &[]),
    ("expit", &[]),
    ("lgamma", &[]),
    ("digamma", &[]),
    ("trigamma", &[]),
    ("log1p", &[]),
    ("expm1", &[]),
    ("erf", &[]),
    ("log_ndtr", &[]),
    ("lbeta", &[]),
    ("lgamma_p", &[]),
    ("lgamma_q", &[]),
    ("lgamma_ix", &[]),
    ("ln_lgamma_p", &[]),
    ("ln_lgamma_q", &[]),
    ("ln_lgamma_ix", &[]),
    ("ln_skew_normal_cdf", &[]),
    ("logsumexp", &[]),
    ("linear_algebra", &[]),
    ("select", &[]),
    ("condition", &[("covariate", Data)]),
    ("categorical_select", &[("covariate", Data)]),
    ("categorical_condition", &[("covariate", Data)]),
    ("mixture_select", &[("mixture", Refused)]),
    ("mixture_condition", &[("mixture", Refused)]),
    ("sqrt", &[]),
    ("abs", &[]),
    ("negate", &[]),
    ("softplus", &[]),
    ("relu", &[]),
    ("pow", &[]),
    ("min", &[]),
    ("max", &[]),
    ("transformed_random_effect", &[("effect", RandomEffect)]),
    ("box_cox", &[]),
];

/// How one child's ids are written in the flattened model: `namespace.id`, except a parameter the
/// composition shares, which takes the shared id.
pub(crate) struct Namer {
    pub namespace: String,
    pub shared: BTreeMap<SemanticId, SemanticId>,
    pub parameters: BTreeSet<SemanticId>,
    pub individuals: BTreeSet<SemanticId>,
}

impl Namer {
    pub fn qualified(&self, id: &SemanticId) -> SemanticId {
        SemanticId(format!("{}.{}", self.namespace, id.0))
    }

    pub fn parameter(&self, id: &SemanticId) -> SemanticId {
        self.shared
            .get(id)
            .cloned()
            .unwrap_or_else(|| self.qualified(id))
    }

    fn name(&self, class: IdClass, id: &str) -> Result<Option<String>> {
        let id = SemanticId(id.into());
        Ok(match class {
            Parameter => Some(self.parameter(&id).0),
            RandomEffect | Individual | State | Block => Some(self.qualified(&id).0),
            Data => None,
            Refused => {
                return Err(MantraError::Unsupported(format!(
                    "a composed child may not read population-mixture class {} (issue #34)",
                    id.0
                )))
            }
        })
    }

    /// A reference to a parameter or an individual parameter by bare id, as dose values and
    /// transit rates make them.
    pub fn value_reference(&self, id: &SemanticId) -> Result<SemanticId> {
        if self.individuals.contains(id) {
            Ok(self.qualified(id))
        } else if self.parameters.contains(id) {
            Ok(self.parameter(id))
        } else {
            Err(MantraError::Validation(format!(
                "child {} references {}, which is neither a parameter nor an individual parameter",
                self.namespace, id.0
            )))
        }
    }
}

fn rename_node(value: &mut Value, namer: &Namer) -> Result<()> {
    match value {
        Value::Object(map) => {
            if let Some(Value::String(op)) = map.get("op") {
                let op = op.clone();
                let fields = EXPRESSION_NODES
                    .iter()
                    .find(|(name, _)| *name == op)
                    .map(|(_, fields)| *fields)
                    .ok_or_else(|| {
                        MantraError::Unsupported(format!(
                            "expression node `{op}` has no namespacing rule; a composed child \
                             cannot use it (issue #34)"
                        ))
                    })?;
                for (field, class) in fields {
                    if let Some(Value::String(id)) = map.get(*field) {
                        if let Some(renamed) = namer.name(*class, id)? {
                            map.insert((*field).to_string(), Value::String(renamed));
                        }
                    }
                }
            }
            for child in map.values_mut() {
                rename_node(child, namer)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                rename_node(item, namer)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(crate) fn rename_expression(expression: &Expression, namer: &Namer) -> Result<Expression> {
    let mut value =
        serde_json::to_value(expression).map_err(|e| MantraError::Serialization(e.to_string()))?;
    rename_node(&mut value, namer)?;
    serde_json::from_value(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

/// A likelihood (or any other declaration that names parameters by bare string beside its
/// expressions): its expressions renamed as expressions, and every other string that is one of
/// the child's parameter ids renamed as that parameter. The caller checks the residual ids the
/// result declares against the renamed originals.
pub(crate) fn rename_declaration<T>(declaration: &T, namer: &Namer) -> Result<T>
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    fn walk(value: &mut Value, namer: &Namer) -> Result<()> {
        match value {
            Value::Object(map) if map.contains_key("op") => rename_node(value, namer),
            Value::Object(map) => {
                for child in map.values_mut() {
                    walk(child, namer)?;
                }
                Ok(())
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, namer)?;
                }
                Ok(())
            }
            Value::String(text) => {
                let id = SemanticId(text.clone());
                if namer.parameters.contains(&id) {
                    *text = namer.parameter(&id).0;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    let mut value =
        serde_json::to_value(declaration).map_err(|e| MantraError::Serialization(e.to_string()))?;
    walk(&mut value, namer)?;
    serde_json::from_value(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

/// Every covariate read in `expression` replaced by `values[covariate]` where there is one.
pub(crate) fn substitute_covariates(
    expression: &Expression,
    values: &BTreeMap<SemanticId, Expression>,
) -> Result<Expression> {
    if values.is_empty() {
        return Ok(expression.clone());
    }
    fn walk(value: &mut Value, values: &BTreeMap<String, Value>) -> Result<()> {
        match value {
            Value::Object(map) => {
                let op = map.get("op").and_then(|op| op.as_str()).map(str::to_owned);
                let id = map.get("id").and_then(|id| id.as_str()).map(str::to_owned);
                match (op.as_deref(), id) {
                    (Some("covariate"), Some(id)) if values.contains_key(&id) => {
                        *value = values[&id].clone();
                        return Ok(());
                    }
                    (Some("has_covariate_occurred" | "categorical_covariate_equals"), Some(id))
                        if values.contains_key(&id) =>
                    {
                        return Err(MantraError::Unsupported(format!(
                            "linked input covariate {id} is read as categorical or event data, \
                             which a continuous signal cannot supply (issue #34)"
                        )));
                    }
                    _ => {}
                }
                for (field, class) in EXPRESSION_NODES
                    .iter()
                    .find(|(name, _)| Some(*name) == op.as_deref())
                    .map_or(&[][..], |(_, fields)| fields)
                {
                    if *class == Data && *field == "covariate" {
                        if let Some(Value::String(id)) = map.get(*field) {
                            if values.contains_key(id) {
                                return Err(MantraError::Unsupported(format!(
                                    "linked input covariate {id} is compared as a condition or \
                                     category, which a link cannot rewrite (issue #34)"
                                )));
                            }
                        }
                    }
                }
                for child in map.values_mut() {
                    walk(child, values)?;
                }
                Ok(())
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, values)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    let values: BTreeMap<String, Value> = values
        .iter()
        .map(|(id, expression)| {
            serde_json::to_value(expression)
                .map(|value| (id.0.clone(), value))
                .map_err(|e| MantraError::Serialization(e.to_string()))
        })
        .collect::<Result<_>>()?;
    let mut value =
        serde_json::to_value(expression).map_err(|e| MantraError::Serialization(e.to_string()))?;
    walk(&mut value, &values)?;
    serde_json::from_value(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

/// Every `individual` read of an id in `inline` replaced by its definition, recursively.
pub(crate) fn inline_individuals(
    expression: &Expression,
    inline: &BTreeMap<SemanticId, Expression>,
) -> Result<Expression> {
    if inline.is_empty() {
        return Ok(expression.clone());
    }
    fn walk(value: &mut Value, inline: &BTreeMap<String, Value>, depth: usize) -> Result<()> {
        if depth > 64 {
            return Err(MantraError::Validation(
                "individual parameters inlined into a composed right-hand side nest more than 64 \
                 deep"
                    .into(),
            ));
        }
        match value {
            Value::Object(map) => {
                if map.get("op").and_then(|op| op.as_str()) == Some("individual") {
                    if let Some(id) = map.get("id").and_then(|id| id.as_str()) {
                        if let Some(definition) = inline.get(id) {
                            *value = definition.clone();
                            return walk(value, inline, depth + 1);
                        }
                    }
                }
                for child in map.values_mut() {
                    walk(child, inline, depth)?;
                }
                Ok(())
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, inline, depth)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    let inline: BTreeMap<String, Value> = inline
        .iter()
        .map(|(id, expression)| {
            serde_json::to_value(expression)
                .map(|value| (id.0.clone(), value))
                .map_err(|e| MantraError::Serialization(e.to_string()))
        })
        .collect::<Result<_>>()?;
    let mut value =
        serde_json::to_value(expression).map_err(|e| MantraError::Serialization(e.to_string()))?;
    walk(&mut value, &inline, 0)?;
    serde_json::from_value(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

/// The ids of every node of `kind` (`state`, `covariate`, `individual`) read in `expression`.
pub(crate) fn reads(expression: &Expression, kind: &str) -> BTreeSet<SemanticId> {
    fn walk(value: &Value, kind: &str, out: &mut BTreeSet<SemanticId>) {
        match value {
            Value::Object(map) => {
                if map.get("op").and_then(|op| op.as_str()) == Some(kind) {
                    if let Some(id) = map.get("id").and_then(|id| id.as_str()) {
                        out.insert(SemanticId(id.into()));
                    }
                }
                for child in map.values() {
                    walk(child, kind, out);
                }
            }
            Value::Array(items) => items.iter().for_each(|item| walk(item, kind, out)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    if let Ok(value) = serde_json::to_value(expression) {
        walk(&value, kind, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table and the grammar list the same expression nodes: a node added to `Expression`
    /// without a namespacing rule fails here, not silently in a composition.
    #[test]
    fn the_table_lists_every_expression_node() {
        let schema = schemars::schema_for!(Expression);
        let value = serde_json::to_value(&schema).unwrap();
        fn ops(value: &Value, out: &mut BTreeSet<String>) {
            match value {
                Value::Object(map) => {
                    if let Some(Value::Object(op)) = map.get("properties").and_then(|p| p.get("op"))
                    {
                        if let Some(Value::String(name)) = op.get("const") {
                            out.insert(name.clone());
                        }
                        if let Some(Value::Array(names)) = op.get("enum") {
                            out.extend(names.iter().filter_map(|n| n.as_str().map(String::from)));
                        }
                    }
                    map.values().for_each(|child| ops(child, out));
                }
                Value::Array(items) => items.iter().for_each(|item| ops(item, out)),
                _ => {}
            }
        }
        let mut grammar = BTreeSet::new();
        ops(&value, &mut grammar);
        let table: BTreeSet<String> = EXPRESSION_NODES
            .iter()
            .map(|(op, _)| op.to_string())
            .collect();
        assert!(!grammar.is_empty());
        assert_eq!(
            grammar, table,
            "expression nodes without a namespacing rule, or rules for none"
        );
    }

    #[test]
    fn ids_are_qualified_by_class_and_data_keeps_its_name() {
        let namer = Namer {
            namespace: "pd".into(),
            shared: BTreeMap::from([(SemanticId("F".into()), SemanticId("F".into()))]),
            parameters: BTreeSet::from([SemanticId("EC50".into()), SemanticId("F".into())]),
            individuals: BTreeSet::new(),
        };
        let expression: Expression = serde_json::from_value(serde_json::json!({
        "op": "multiply", "args": [
            {"op": "fixed", "id": "EC50"}, {"op": "fixed", "id": "F"},
            {"op": "covariate", "id": "WT"}, {"op": "state", "id": "Effect"},
            {"op": "omega", "block": "IIV", "row": "ETA_E", "col": "ETA_E", "form": "variance"}
        ]}))
        .unwrap();
        let renamed =
            serde_json::to_value(rename_expression(&expression, &namer).unwrap()).unwrap();
        let args = renamed["args"].as_array().unwrap();
        assert_eq!(args[0]["id"], "pd.EC50");
        assert_eq!(args[1]["id"], "F");
        assert_eq!(args[2]["id"], "WT");
        assert_eq!(args[3]["id"], "pd.Effect");
        assert_eq!(args[4]["block"], "pd.IIV");
        assert_eq!(args[4]["row"], "pd.ETA_E");
    }
}
