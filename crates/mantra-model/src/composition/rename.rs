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
    // A delayed read (issue #22): composition refuses a child with delays before renaming, so
    // its nested lag parameter is never met here.
    ("delayed", &[("state", State)]),
    ("prediction", &[]),
    ("observation", &[]),
    ("lloq", &[]),
    ("uloq", &[]),
    ("lag", &[]),
    ("has_lag", &[]),
    ("dt", &[]),
    ("summary", &[("id", Data)]),
    ("has_summary", &[("id", Data)]),
    ("record_value", &[("id", Data)]),
    ("has_record_value", &[("id", Data)]),
    ("covariate", &[("id", Data)]),
    ("has_covariate_occurred", &[("id", Data)]),
    ("categorical_covariate_equals", &[("id", Data)]),
    // One flattened `generic_ode` has one event-time axis (issue #303): every child reads it.
    ("time", &[]),
    // Anchored clocks (issue #303) carry no model id at their top level; a reset anchor's named
    // compartments are checked against the flattened model when a subject resolves its clocks.
    ("time_since", &[]),
    ("time_until", &[]),
    ("has_time_anchor", &[]),
    // A declared unit conversion (issue #240) names units, never an id.
    ("conversion_factor", &[]),
    // A child that declares model events is refused, so a leaf naming a rule never reaches here.
    ("model_event_reached", &[]),
    // Registers and assessments are read by rules alone (issue #326), which a child may not declare.
    ("register", &[("id", Refused)]),
    ("assessed", &[("endpoint", Refused)]),
    ("nominal_time", &[]),
    // A regimen is a declared event series: data, shared by every child.
    ("regimen_cycle_time", &[("series", Data)]),
    ("calendar", &[]),
    ("phase", &[]),
    // A processed value (issue #317) is the child's own, namespaced as its states are.
    ("processed", &[("id", State)]),
    ("has_processed", &[("id", State)]),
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
    // A composed child refuses a `networks` section (issue #56), so a call names nothing a
    // composition could namespace.
    ("network", &[("network", Refused)]),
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

    fn expression(value: serde_json::Value) -> Expression {
        serde_json::from_value(value).expect("the expression document is valid")
    }

    fn namer() -> Namer {
        Namer {
            namespace: "pd".into(),
            shared: BTreeMap::new(),
            parameters: BTreeSet::from([SemanticId("EC50".into())]),
            individuals: BTreeSet::from([SemanticId("EC50_i".into())]),
        }
    }

    #[test]
    fn a_value_reference_is_an_individual_or_a_parameter_and_nothing_else() {
        let namer = namer();
        assert_eq!(
            namer.value_reference(&SemanticId("EC50_i".into())).unwrap(),
            SemanticId("pd.EC50_i".into())
        );
        assert_eq!(
            namer.value_reference(&SemanticId("EC50".into())).unwrap(),
            SemanticId("pd.EC50".into())
        );
        let error = namer
            .value_reference(&SemanticId("GHOST".into()))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("child pd references GHOST, which is neither a parameter nor an individual parameter"),
            "{error}"
        );
    }

    #[test]
    fn a_composed_child_may_not_read_a_population_mixture_class() {
        let error = rename_expression(
            &expression(
                serde_json::json!({"op": "mixture_class_equals", "mixture": "MIX", "class": "A"}),
            ),
            &namer(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error
                .contains("a composed child may not read population-mixture class MIX (issue #34)"),
            "{error}"
        );
    }

    #[test]
    fn a_declaration_renames_its_expressions_and_every_string_that_is_one_of_its_parameters() {
        // A custom likelihood names its residual parameters beside its expressions: both are
        // renamed, and a string that is not a parameter id (a state, a label) is left alone.
        let likelihood: crate::ObservationLikelihood = serde_json::from_value(serde_json::json!({
            "kind": "custom", "parameters": ["EC50"],
            "observed_nll": {"op": "divide", "numerator": {"op": "observation"},
                             "denominator": {"op": "fixed", "id": "EC50"}}}))
        .unwrap();
        let renamed = rename_declaration(&likelihood, &namer()).unwrap();
        let value = serde_json::to_value(&renamed).unwrap();
        assert_eq!(value["parameters"], serde_json::json!(["pd.EC50"]));
        assert_eq!(value["observed_nll"]["denominator"]["id"], "pd.EC50");
        let unrelated: crate::ObservationLikelihood = serde_json::from_value(
            serde_json::json!({"kind": "additive_normal", "sigma_add": "SIGMA"}),
        )
        .unwrap();
        assert_eq!(rename_declaration(&unrelated, &namer()).unwrap(), unrelated);
    }

    #[test]
    fn a_linked_covariate_is_replaced_by_its_signal_wherever_it_is_read_as_a_number() {
        let signal = expression(serde_json::json!({"op": "state", "id": "pk.Central"}));
        let values = BTreeMap::from([(SemanticId("CP".into()), signal.clone())]);
        let source = expression(serde_json::json!({"op": "multiply", "args": [
            {"op": "covariate", "id": "CP"}, {"op": "covariate", "id": "WT"}]}));
        let replaced = substitute_covariates(&source, &values).unwrap();
        assert_eq!(
            serde_json::to_value(&replaced).unwrap(),
            serde_json::json!({"op": "multiply", "args": [
                {"op": "state", "id": "pk.Central"}, {"op": "covariate", "id": "WT"}]})
        );
        // With nothing linked the expression is returned as it is.
        assert_eq!(
            substitute_covariates(&source, &BTreeMap::new()).unwrap(),
            source
        );
    }

    #[test]
    fn a_linked_covariate_read_as_event_data_or_a_category_cannot_take_a_continuous_signal() {
        let values = BTreeMap::from([(
            SemanticId("CP".into()),
            expression(serde_json::json!({"op": "constant", "value": 1.0})),
        )]);
        for document in [
            serde_json::json!({"op": "has_covariate_occurred", "id": "CP"}),
            serde_json::json!({"op": "categorical_covariate_equals", "id": "CP", "value": "M"}),
        ] {
            let error = substitute_covariates(&expression(document), &values)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("linked input covariate CP is read as categorical or event data"),
                "{error}"
            );
        }
        let select = expression(serde_json::json!({
            "op": "categorical_select", "covariate": "CP", "cmp": "eq", "value": "M",
            "then": {"op": "constant", "value": 1.0}, "otherwise": {"op": "constant", "value": 0.0}}));
        let error = substitute_covariates(&select, &values)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("linked input covariate CP is compared as a condition or category"),
            "{error}"
        );
        // A covariate that is not linked is not in the way.
        let other = expression(serde_json::json!({
            "op": "categorical_select", "covariate": "SEX", "cmp": "eq", "value": "M",
            "then": {"op": "constant", "value": 1.0}, "otherwise": {"op": "constant", "value": 0.0}}));
        assert_eq!(substitute_covariates(&other, &values).unwrap(), other);
    }

    #[test]
    fn inlined_individuals_are_expanded_through_each_other_and_a_runaway_nest_is_refused() {
        let inline = BTreeMap::from([
            (
                SemanticId("A".into()),
                expression(serde_json::json!({"op": "multiply", "args": [
                    {"op": "constant", "value": 2.0}, {"op": "individual", "id": "B"}]})),
            ),
            (
                SemanticId("B".into()),
                expression(serde_json::json!({"op": "state", "id": "pk.Central"})),
            ),
        ]);
        let source = expression(serde_json::json!({"op": "add", "args": [
            {"op": "individual", "id": "A"}, {"op": "individual", "id": "KEEP"}]}));
        let expanded = inline_individuals(&source, &inline).unwrap();
        assert_eq!(
            serde_json::to_value(&expanded).unwrap(),
            serde_json::json!({"op": "add", "args": [
                {"op": "multiply", "args": [
                    {"op": "constant", "value": 2.0}, {"op": "state", "id": "pk.Central"}]},
                {"op": "individual", "id": "KEEP"}]})
        );
        assert_eq!(
            inline_individuals(&source, &BTreeMap::new()).unwrap(),
            source
        );
        // A parameter defined in terms of itself never finishes expanding.
        let cyclic = BTreeMap::from([(
            SemanticId("A".into()),
            expression(serde_json::json!({"op": "negate", "arg": {"op": "individual", "id": "A"}})),
        )]);
        let error = inline_individuals(
            &expression(serde_json::json!({"op": "individual", "id": "A"})),
            &cyclic,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("nest more than 64 deep"), "{error}");
    }

    #[test]
    fn reads_lists_the_ids_of_one_kind_of_node_wherever_they_are_nested() {
        let source = expression(serde_json::json!({"op": "add", "args": [
            {"op": "state", "id": "S2"},
            {"op": "negate", "arg": {"op": "state", "id": "S1"}},
            {"op": "individual", "id": "I"}]}));
        let states: Vec<String> = reads(&source, "state").into_iter().map(|id| id.0).collect();
        assert_eq!(states, ["S1", "S2"]);
        assert_eq!(reads(&source, "individual").len(), 1);
        assert!(reads(&source, "covariate").is_empty());
    }
}
