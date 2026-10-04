//! Which fixed effects each random effect acts on, read from the compiled model's own
//! individual-parameter expressions (issue #61). Names are never parsed for meaning.

use std::collections::{BTreeMap, BTreeSet};

use mantra_model::ExecutableModelPlan;
use serde_json::Value;

#[derive(Default)]
struct Dependencies {
    fixed: BTreeSet<String>,
    random_effects: BTreeSet<String>,
    individuals: BTreeSet<String>,
}

fn walk(value: &Value, out: &mut Dependencies) {
    match value {
        Value::Object(map) => {
            if let (Some(Value::String(op)), Some(Value::String(id))) =
                (map.get("op"), map.get("id"))
            {
                match op.as_str() {
                    "fixed" => {
                        out.fixed.insert(id.clone());
                    }
                    "random_effect" => {
                        out.random_effects.insert(id.clone());
                    }
                    "individual" => {
                        out.individuals.insert(id.clone());
                    }
                    _ => {}
                }
            }
            for child in map.values() {
                walk(child, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| walk(item, out)),
        _ => {}
    }
}

/// For each random-effect id, the fixed-effect parameter ids of every individual parameter whose
/// expression reads that random effect, directly or through other individual parameters.
pub fn random_effect_targets(plan: &ExecutableModelPlan) -> BTreeMap<String, BTreeSet<String>> {
    let mut direct: BTreeMap<String, Dependencies> = BTreeMap::new();
    for individual in &plan.model.individual_parameters {
        let mut dependencies = Dependencies::default();
        if let Ok(expression) = serde_json::to_value(&individual.expression) {
            walk(&expression, &mut dependencies);
        }
        direct.insert(individual.id.0.clone(), dependencies);
    }
    let resolve = |id: &str| -> (BTreeSet<String>, BTreeSet<String>) {
        let mut fixed = BTreeSet::new();
        let mut etas = BTreeSet::new();
        let mut stack = vec![id.to_string()];
        let mut seen = BTreeSet::new();
        while let Some(current) = stack.pop() {
            if !seen.insert(current.clone()) {
                continue;
            }
            if let Some(dependencies) = direct.get(&current) {
                fixed.extend(dependencies.fixed.iter().cloned());
                etas.extend(dependencies.random_effects.iter().cloned());
                stack.extend(dependencies.individuals.iter().cloned());
            }
        }
        (fixed, etas)
    };
    let mut targets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for id in direct.keys() {
        let (fixed, etas) = resolve(id);
        for eta in etas {
            targets
                .entry(eta)
                .or_default()
                .extend(fixed.iter().cloned());
        }
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_finds_nested_references() {
        let value: Value = serde_json::json!({
            "op": "multiply",
            "args": [
                {"op": "fixed", "id": "CL"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}},
                {"op": "individual", "id": "other"}
            ]
        });
        let mut found = Dependencies::default();
        walk(&value, &mut found);
        assert!(found.fixed.contains("CL"));
        assert!(found.random_effects.contains("ETA_CL"));
        assert!(found.individuals.contains("other"));
    }
}
