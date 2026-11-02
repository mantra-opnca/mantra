//! Issue #34 evidence: every composition fixture flattened by `mantra_model::composition` against a
//! monolithic model written by hand, and every way a composition can be wrong refused by name.
//!
//! The monoliths (`validation/model_composition/fixtures/*_monolith.model.json`) are written
//! directly by `validation/scripts/model_composition_generate.py`, never by the flattener, with
//! the ids a flattening gives (`pk.CL`, `pd.Ce`). For each composition the report compares, on the
//! composition's own data: the population `LaplaceContinuous` objective at the declared point;
//! per subject at a fixed nonzero `eta`, the conditional negative log-likelihood and its joint
//! gradient and Hessian over `[fixed_log; eta]`, matched by id; and an `Rtr` fit of each from the
//! declared point, its objective and every parameter matched by id. It also records what the
//! flattening did: links, feedback cycles, disconnected children, inlined individual parameters.
//!
//! The error matrix mutates valid compositions into each invalid one and records the refusal.
//!
//! `--mode full` (on demand, `just model-composition-flatten-full`, about two minutes) fits every
//! composition and writes `reports/flatten_oracle.json`, stamped with the revision it ran at.
//! `--mode smoke` (every commit, in `just validation`) leaves out the two chains' fits and writes
//! `reports/flatten_oracle_smoke.json`. Both write `reports/error_matrix.json`, which does not
//! depend on the mode.

use mantra_types::math;
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::time::Instant;

use mantra_data::SegmentedPopulation;
use mantra_engine::conditional_nll_joint_gradient_hessian;
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::{flatten, FlattenedComposition};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, ModelPackage, RuntimePolicy,
};
use serde_json::{json, Value};

const FIXTURES: &str = "validation/model_composition/fixtures";
const REPORTS: &str = "validation/model_composition/reports";

/// Composition, monolith, and whether the monolith names its ids without namespaces (section 1's
/// disconnected pair predates the flattener's naming).
const CASES: [(&str, &str, bool); 12] = [
    (
        "disconnected_pk_biomarker",
        "disconnected_pk_biomarker",
        true,
    ),
    ("pkpd_effect_emax", "pkpd_effect_emax_monolith", false),
    ("pkpd_irm", "pkpd_irm_monolith", false),
    ("autoinduction", "autoinduction_monolith", false),
    ("chain_three", "chain_three_monolith", false),
    ("chain_four", "chain_four_monolith", false),
    ("auc_driven", "auc_driven_monolith", false),
    // Issue #317: processed composition endpoints.
    ("auc_window_driven", "auc_window_driven_monolith", false),
    ("cmax_driven", "cmax_driven_monolith", false),
    ("cavg_ss_driven", "cavg_ss_driven_monolith", false),
    (
        "biomarker_duration_er",
        "biomarker_duration_er_monolith",
        false,
    ),
    ("lagged_auc_driven", "lagged_auc_driven_monolith", false),
];

/// The processed compositions (issue #317).
const PROCESSED: [&str; 5] = [
    "auc_window_driven",
    "cmax_driven",
    "cavg_ss_driven",
    "biomarker_duration_er",
    "lagged_auc_driven",
];

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(path).unwrap())
        .unwrap()
        .package
}

fn composition(name: &str) -> (ModelComposition, BTreeMap<String, ModelPackage>) {
    let composition: ModelComposition =
        serde_json::from_value(read(&format!("{FIXTURES}/{name}.composition.json"))).unwrap();
    let packages = composition
        .children
        .iter()
        .map(|child| {
            (
                child.namespace.clone(),
                package(
                    child
                        .source
                        .as_deref()
                        .expect("fixture children name their source"),
                ),
            )
        })
        .collect();
    (composition, packages)
}

/// The composition's events with each observation's endpoint rebound to its flattened name (the
/// name a unique child declares), as `mantra compose-rebind-events` does.
fn rebound(events: &Value, flattened: &ModelPackage) -> Value {
    let endpoints: Vec<String> = flattened
        .scientific_model
        .endpoints
        .iter()
        .map(|e| e.id.0.clone())
        .collect();
    let mut events = events.clone();
    for record in events["records"].as_array_mut().unwrap() {
        if let Some(endpoint) = record.get("endpoint").and_then(|e| e.as_str()) {
            let matches: Vec<&String> = endpoints
                .iter()
                .filter(|e| e.rsplit_once('.').map(|(_, id)| id) == Some(endpoint))
                .collect();
            assert_eq!(matches.len(), 1, "endpoint {endpoint}");
            record["endpoint"] = json!(matches[0]);
        }
    }
    events
}

fn population(events: &Value) -> SegmentedPopulation {
    let bytes = serde_json::to_vec(events).unwrap();
    let document = mantra_data::load_event_document(&bytes).unwrap().document;
    mantra_data::compile_event_document(&document).unwrap()
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / (1.0 + a.abs().max(b.abs()))
}

fn coordinates(plan: &ExecutableModelPlan, strip: bool) -> Vec<String> {
    // The joint coordinates are `[fixed_log; residual_log; eta]`.
    plan.fixed_parameter_ids
        .iter()
        .cloned()
        .chain(plan.residual_parameter_ids())
        .chain(plan.eta_ids.iter().cloned())
        .map(|id| {
            if strip {
                id.0.split_once('.')
                    .map_or(id.0.clone(), |(_, rest)| rest.to_string())
            } else {
                id.0.clone()
            }
        })
        .collect()
}

fn fitted(result: &FitResult, strip: bool) -> BTreeMap<String, f64> {
    let mut values: BTreeMap<String, f64> = result
        .model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p.value))
        .collect();
    let block = &result.model.random_effects[0];
    for (i, row) in block.effects.iter().enumerate() {
        for (j, column) in block.effects.iter().enumerate().take(i + 1) {
            values.insert(
                format!("omega[{},{}]", row.0, column.0),
                block.covariance[i][j],
            );
        }
    }
    if strip {
        values = values
            .into_iter()
            .map(|(k, v)| {
                let stripped = k.replace("pk.", "").replace("bio.", "");
                (stripped, v)
            })
            .collect();
    }
    values
}

fn row(name: &str, monolith: &str, strip: bool, fit_it: bool) -> Value {
    let (document, packages) = composition(name);
    let started = Instant::now();
    let FlattenedComposition { package, record } = flatten(&document, &packages).unwrap();
    let flatten_seconds = started.elapsed().as_secs_f64();
    let monolith = self::package(&format!("{FIXTURES}/{monolith}.model.json"));
    let events = read(&format!("{FIXTURES}/{name}.events.json"));
    let flat_events = population(&rebound(&events, &package));
    let monolith_events = if strip {
        population(&events)
    } else {
        population(&rebound(&events, &package))
    };
    let flat = package.compile().unwrap();
    let hand = monolith.compile().unwrap();
    let policy = RuntimePolicy::default();
    let objective = |plan: &ExecutableModelPlan, events: &SegmentedPopulation| {
        mantra_engine::evaluate_population(plan, events, &policy)
            .unwrap()
            .objective
            .unwrap()
    };
    let (flat_objective, hand_objective) = (
        objective(&flat, &flat_events),
        objective(&hand, &monolith_events),
    );

    // Joint derivatives at a fixed eta, matched by id.
    let flat_names = coordinates(&flat, strip);
    let hand_names = coordinates(&hand, false);
    let map: Vec<usize> = flat_names
        .iter()
        .map(|name| {
            hand_names
                .iter()
                .position(|h| h == name)
                .unwrap_or_else(|| panic!("{name}"))
        })
        .collect();
    let eta: Vec<f64> = (0..flat.eta_dimension())
        .map(|k| 0.1 * math::sin(1.0 + k as f64))
        .collect();
    let hand_eta: Vec<f64> = {
        let mut out = vec![0.0; eta.len()];
        let p = flat.fixed_parameter_ids.len() + flat.residual_parameter_ids().len();
        let q = hand.fixed_parameter_ids.len() + hand.residual_parameter_ids().len();
        for (k, value) in eta.iter().enumerate() {
            out[map[p + k] - q] = *value;
        }
        out
    };
    let (mut nll_gap, mut gradient_gap, mut hessian_gap): (f64, f64, f64) = (0.0, 0.0, 0.0);
    let solver = GenericOdeSolverPolicy::default();
    for (a, b) in flat_events.subjects.iter().zip(&monolith_events.subjects) {
        let (va, ga, ha) = conditional_nll_joint_gradient_hessian(&flat, a, &eta, solver).unwrap();
        let (vb, gb, hb) =
            conditional_nll_joint_gradient_hessian(&hand, b, &hand_eta, solver).unwrap();
        nll_gap = nll_gap.max(relative(va, vb));
        for (i, gi) in ga.iter().enumerate() {
            gradient_gap = gradient_gap.max(relative(*gi, gb[map[i]]));
            for (j, hij) in ha[i].iter().enumerate() {
                hessian_gap = hessian_gap.max(relative(*hij, hb[map[i]][map[j]]));
            }
        }
    }

    // One fit of each from the declared point.
    let fit = |plan: &ExecutableModelPlan, events: &SegmentedPopulation| {
        let started = Instant::now();
        let result = fit_with_optimizer(
            OptimizerKind::Rtr,
            plan,
            events,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        (result, started.elapsed().as_secs_f64())
    };
    let fit_report = if fit_it {
        let (flat_fit, flat_seconds) = fit(&flat, &flat_events);
        let (hand_fit, hand_seconds) = fit(&hand, &monolith_events);
        let (flat_values, hand_values) = (fitted(&flat_fit, strip), fitted(&hand_fit, false));
        let parameter_gap = flat_values
            .iter()
            .map(|(id, value)| relative(*value, hand_values[id]))
            .fold(0.0_f64, f64::max);
        json!({
            "flattened": {"objective": flat_fit.objective, "converged": flat_fit.converged,
                          "iterations": flat_fit.iterations.len(), "seconds": flat_seconds},
            "monolith": {"objective": hand_fit.objective, "converged": hand_fit.converged,
                         "iterations": hand_fit.iterations.len(), "seconds": hand_seconds},
            "objective_relative_gap": relative(flat_fit.objective, hand_fit.objective),
            "max_parameter_relative_gap": parameter_gap,
            "parameters": flat_values.iter().map(|(id, v)| json!({
                "id": id, "flattened": v, "monolith": hand_values[id]})).collect::<Vec<_>>(),
        })
    } else {
        Value::Null
    };

    let model = &package.scientific_model;
    let states = match &model.components[0] {
        mantra_model::StructuralComponent::GenericOde { compartments, .. } => compartments.len(),
        _ => 0,
    };
    json!({
        "composition": name,
        "monolith": monolith.scientific_model.id,
        "children": record.children.iter().map(|c| json!({
            "namespace": c.namespace, "kind": c.lowering.kind,
            "inlined_individual_parameters": c.inlined_individual_parameters,
            "dosing_dropped": c.dosing_dropped,
        })).collect::<Vec<_>>(),
        "links": record.links.iter().map(|l| json!({
            "from": format!("{}.{}", l.from.child, l.from.port.0),
            "to": format!("{}.{}", l.to.child, l.to.port.0),
        })).collect::<Vec<_>>(),
        "processing": record.processing.iter().map(|p| p.id.clone()).collect::<Vec<_>>(),
        "feedback": record.feedback,
        "disconnected": record.disconnected,
        "dose_owner": record.dose_owner,
        "states": states,
        "parameters": model.parameters.len(),
        "random_effects": model.random_effects[0].effects.len(),
        "omega_groups": model.random_effects[0].structure.as_ref().map(|s| match s {
            mantra_model::CovarianceStructure::BlockDiagonal { blocks } => blocks.len(),
        }).unwrap_or(1),
        "endpoints": model.endpoints.len(),
        "subjects": flat_events.subjects.len(),
        "flatten_seconds": flatten_seconds,
        "objective": {"flattened": flat_objective, "monolith": hand_objective,
                      "relative_gap": relative(flat_objective, hand_objective)},
        "max_relative_gap": {"conditional_nll": nll_gap, "gradient": gradient_gap,
                             "hessian": hessian_gap},
        "fit": fit_report,
    })
}

/// A valid composition mutated into an invalid one, and what flattening it says.
fn error_case(
    label: &str,
    expected: &[&str],
    base: &str,
    mutate: impl FnOnce(&mut Value, &mut BTreeMap<String, Value>),
) -> Value {
    let (document, packages) = composition(base);
    let mut document = serde_json::to_value(&document).unwrap();
    let mut children: BTreeMap<String, Value> = packages
        .into_iter()
        .map(|(namespace, package)| (namespace, serde_json::to_value(&package).unwrap()))
        .collect();
    mutate(&mut document, &mut children);
    // A mutated child is pinned again by its own hash, so the composition fails for the reason
    // the case is about rather than for a stale hash.
    let mut packages = BTreeMap::new();
    for (namespace, value) in &children {
        let package: ModelPackage = serde_json::from_value(value.clone()).unwrap();
        if label != "a child that is not the package the composition pins" {
            if let Ok(hash) = package.semantic_hash() {
                for child in document["children"].as_array_mut().unwrap() {
                    if child["namespace"] == json!(namespace) {
                        child["semantic_hash"] = json!(hash);
                    }
                }
            }
        }
        packages.insert(namespace.clone(), package);
    }
    let outcome = serde_json::from_value::<ModelComposition>(document)
        .map_err(|e| e.to_string())
        .and_then(|document| flatten(&document, &packages).map_err(|e| e.to_string()));
    let message = match &outcome {
        Ok(_) => "flattened".to_string(),
        Err(message) => message.clone(),
    };
    let matched = outcome.is_err() && expected.iter().all(|needle| message.contains(needle));
    json!({"case": label, "refused": outcome.is_err(), "message": message,
           "expected": expected, "matched": matched})
}

fn errors() -> Vec<Value> {
    let passthrough = |child: &mut Value| {
        child["scientific_model"]["interface"]["outputs"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": "PASS", "unit": {"symbol": "mg/L"},
                         "expression": {"op": "covariate", "id": "CP"}}));
    };
    vec![
        error_case(
            "a link whose units disagree",
            &["unit", "scale"],
            "pkpd_effect_emax",
            |_, c| {
                c.get_mut("pd").unwrap()["scientific_model"]["interface"]["inputs"][0]["unit"] =
                    json!({"symbol": "ug/L"});
            },
        ),
        error_case(
            "a link whose scale is not the conversion its unit states",
            &["1 ug/mg", "not a unit conversion", "the factor is 1000"],
            "pkpd_effect_emax",
            |d, c| {
                c.get_mut("pd").unwrap()["scientific_model"]["interface"]["inputs"][0]["unit"] =
                    json!({"symbol": "ug/L"});
                d["links"][0]["scale"] = json!({"value": 1.0, "unit": {"symbol": "ug/mg"}});
            },
        ),
        error_case(
            "a link from an output that declares no unit",
            &["declares no unit"],
            "pkpd_effect_emax",
            |_, c| {
                c.get_mut("pk").unwrap()["scientific_model"]["interface"]["outputs"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("unit");
            },
        ),
        error_case(
            "a unit that is not UCUM",
            &["not valid UCUM", "mcg"],
            "pkpd_effect_emax",
            |d, _| {
                d["links"][0]["scale"] = json!({"value": 1.0, "unit": {"symbol": "mcg/mg"}});
            },
        ),
        error_case(
            "an integral whose unit is not its source's times a time",
            &["processing node AUC_CP", "times a time"],
            "auc_driven",
            |d, _| {
                d["processing"].as_array_mut().unwrap().push(
                    json!({"kind": "integral", "id": "AUC_CP",
                           "from": {"child": "pk", "port": "CP"},
                           "unit": {"symbol": "mg/L"}}),
                );
            },
        ),
        error_case(
            "an integral on another time axis than its source's model",
            &["one solve has one time unit"],
            "auc_driven",
            |d, c| {
                c.get_mut("pk").unwrap()["scientific_model"]["endpoints"][0]["unit"] =
                    json!({"symbol": "mg/L"});
                d["processing"].as_array_mut().unwrap().push(
                    json!({"kind": "integral", "id": "AUC_MIN",
                                 "from": {"child": "pk", "port": "CP"},
                                 "unit": {"symbol": "mg.min/L"}}),
                );
            },
        ),
        error_case(
            "two children reading one data covariate in different units",
            &["covariate WT", "must agree on its unit"],
            "pkpd_effect_emax",
            |_, c| {
                for (child, unit) in [("pk", "kg"), ("pd", "g")] {
                    let model = &mut c.get_mut(child).unwrap()["scientific_model"];
                    let parameter = &mut model["individual_parameters"][0];
                    let expression = parameter["expression"].take();
                    parameter["expression"] = json!({"op": "multiply", "args": [expression,
                        {"op": "pow", "base": {"op": "divide",
                            "numerator": {"op": "covariate", "id": "WT"},
                            "denominator": {"op": "constant", "value": 70.0}},
                         "exponent": {"op": "constant", "value": 0.75}}]});
                    let port = json!({"id": "WT_IN", "covariate": "WT", "unit": {"symbol": unit}});
                    match model["interface"]["inputs"].as_array_mut() {
                        Some(inputs) => inputs.push(port),
                        None => model["interface"]["inputs"] = json!([port]),
                    }
                }
            },
        ),
        error_case(
            "a shared parameter whose members declare different units",
            &["differ in unit (1/h against 1/min)"],
            "pkpd_effect_emax",
            |d, c| {
                d["shared_parameters"] = json!([{"id": "K", "value": 0.4, "members": [
                {"child": "pk", "parameter": "KA"}, {"child": "pd", "parameter": "KE0"}]}]);
                c.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["unit"] =
                    json!({"symbol": "1/min"});
            },
        ),
        error_case(
            "a link to a port that does not exist",
            &["CP_TYPO", "does not declare"],
            "pkpd_effect_emax",
            |d, _| {
                d["links"][0]["to"]["port"] = json!("CP_TYPO");
            },
        ),
        error_case(
            "two dosed children and no dose owner",
            &["dosing.child"],
            "pkpd_effect_emax",
            |d, _| {
                d.as_object_mut().unwrap().remove("dosing");
            },
        ),
        error_case(
            "a namespace used twice",
            &["more than once"],
            "pkpd_effect_emax",
            |d, _| {
                d["children"][1]["namespace"] = json!("pk");
            },
        ),
        error_case(
            "the reserved processing namespace",
            &["reserved"],
            "pkpd_effect_emax",
            |d, c| {
                d["children"][1]["namespace"] = json!("processing");
                d["links"][0]["to"]["child"] = json!("processing");
                let pd = c.remove("pd").unwrap();
                c.insert("processing".into(), pd);
            },
        ),
        error_case(
            "an algebraic loop with no state between",
            &["algebraic loop"],
            "pkpd_effect_emax",
            |d, c| {
                let mut a = c["pd"].clone();
                passthrough(&mut a);
                c.insert("pd".into(), a.clone());
                c.insert("pd2".into(), a);
                d["children"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"namespace": "pd2", "semantic_hash": ""}));
                d["links"] = json!([
                {"from": {"child": "pd", "port": "PASS"}, "to": {"child": "pd2", "port": "CP_IN"}},
                {"from": {"child": "pd2", "port": "PASS"}, "to": {"child": "pd", "port": "CP_IN"}}]);
            },
        ),
        error_case(
            "an input fed by two links",
            &["more than one link"],
            "chain_three",
            |d, _| {
                d["links"][1]["to"] = json!({"child": "pd", "port": "CP_IN"});
            },
        ),
        error_case(
            "a child that is not the package the composition pins",
            &["pinned to semantic hash"],
            "pkpd_effect_emax",
            |_, c| {
                c.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["value"] = json!(0.5);
            },
        ),
        error_case(
            "a child with a population mixture",
            &["population mixture"],
            "pkpd_effect_emax",
            |_, c| {
                let mixture: Value =
                    read("validation/population_mixture/fixtures/two_class_recovery.model.json");
                c.insert("pk".into(), mixture);
            },
        ),
        error_case(
            "a linked input read in a likelihood",
            &["likelihood"],
            "pkpd_effect_emax",
            |_, c| {
                let pd = c.get_mut("pd").unwrap();
                pd["scientific_model"]["endpoints"][0]["likelihood"] = json!({
                "kind": "custom", "parameters": ["SIGMA_EFFECT"],
                "observed_nll": {"op": "multiply", "args": [
                    {"op": "constant", "value": 0.5},
                    {"op": "pow", "base": {"op": "divide",
                        "numerator": {"op": "subtract", "left": {"op": "observation"},
                                      "right": {"op": "add", "args": [{"op": "prediction"},
                                          {"op": "divide", "numerator": {"op": "covariate", "id": "CP"},
                                           "denominator": {"op": "fixed", "id": "EC50"}}]}},
                        "denominator": {"op": "fixed", "id": "SIGMA_EFFECT"}},
                     "exponent": {"op": "constant", "value": 2.0}}]}});
            },
        ),
        error_case(
            "a shared parameter that is not a parameter",
            &["shares parameter", "NOPE"],
            "pkpd_effect_emax",
            |d, _| {
                d["shared_parameters"] = json!([{"id": "S", "value": 1.0, "members": [
                {"child": "pk", "parameter": "NOPE"}, {"child": "pd", "parameter": "E0"}]}]);
            },
        ),
        error_case(
            "a link from an undeclared processing node",
            &["processing node", "AUC2"],
            "auc_driven",
            |d, _| {
                d["links"][0]["from"]["port"] = json!("AUC2");
            },
        ),
        // Issue #317: processed composition endpoints.
        error_case(
            "a cumulative integral in a v1alpha2 composition",
            &["cumulative `integral`", "declare a `processed` node"],
            "auc_window_driven",
            |d, _| {
                d["processing"][0] = json!({"kind": "integral", "id": "AUC24",
                    "from": {"child": "pk", "port": "CP"}, "unit": {"symbol": "mg.h/L"}});
            },
        ),
        error_case(
            "a processed node in a v1alpha1 composition",
            &["`processed`", "v1alpha1 does not have"],
            "auc_window_driven",
            |d, _| {
                d["schema_version"] = json!("mantra.model-composition/v1alpha1");
            },
        ),
        error_case(
            "a processed value whose unit is not its metric's",
            &["processing node CMAX1", "in the source's unit"],
            "cmax_driven",
            |d, _| {
                d["processing"][0]["unit"] = json!({"symbol": "mg.h/L"});
            },
        ),
        error_case(
            "a reversed window",
            &["empty or reversed"],
            "auc_window_driven",
            |d, _| {
                d["processing"][0]["window"]["end_offset"] = json!(-24.0);
            },
        ),
        error_case(
            "a window anchored on a moving selection",
            &["`next` reads a later anchor"],
            "cmax_driven",
            |d, _| {
                d["processing"][0]["window"]["select"] = json!("next");
            },
        ),
        error_case(
            "a window anchored on a record-only anchor",
            &["has a value only at a record"],
            "cmax_driven",
            |d, _| {
                d["processing"][0]["window"]["anchor"] = json!({"kind": "previous_record"});
            },
        ),
        error_case(
            "a metric whose output no model input reads",
            &["an indicator", "no model input reads"],
            "cmax_driven",
            |d, _| {
                d["processing"][0]["metric"] = json!({"kind": "condition_at_time",
                    "condition": {"comparison": "greater_than", "threshold": 1.0}, "time": 1.0});
            },
        ),
        error_case(
            "a noisy or sampled estimand",
            &["different estimand"],
            "cmax_driven",
            |d, _| {
                d["processing"][0]["source"] = json!("observed_outcome");
            },
        ),
        error_case(
            "a value read in the dynamics before its window closes",
            &["read inside generic_ode dynamics without a guard"],
            "cmax_driven",
            |d, _| {
                d["processing"][0]["availability"] = json!({"kind": "after_window",
                    "before": {"kind": "refused"}});
            },
        ),
        error_case(
            "a processing node declared twice",
            &["processing node CMAX1 more than once"],
            "cmax_driven",
            |d, _| {
                let node = d["processing"][0].clone();
                d["processing"].as_array_mut().unwrap().push(node);
            },
        ),
        error_case(
            "a reference value whose source depends on its reader",
            &["dependency cycle", "processing.CMAX"],
            "autoinduction",
            |d, _| {
                d["schema_version"] = json!("mantra.model-composition/v1alpha2");
                d["processing"] = json!([{"kind": "processed", "id": "CMAX",
                    "from": {"child": "pk", "port": "CP"}, "metric": {"kind": "maximum"},
                    "window": {"kind": "literal", "start": 0.0, "end": 24.0,
                               "start_side": "after", "end_side": "before"},
                    "availability": {"kind": "reference", "regimen": {
                        "cycle": [{"kind": "declared", "offset": 0.0,
                                   "administration": "extravascular", "amount": 100.0}],
                        "period": 24.0, "burn_in": {"kind": "fixed_cycles", "count": 1}}},
                    "unit": {"symbol": "mg/L"}}]);
                d["links"][0]["from"] = json!({"child": "processing", "port": "CMAX"});
            },
        ),
    ]
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let mode = arguments
        .windows(2)
        .find(|pair| pair[0] == "--mode")
        .map(|pair| pair[1].clone())
        .expect("--mode smoke|full");
    let full = match mode.as_str() {
        "full" => true,
        "smoke" => false,
        other => panic!("--mode must be smoke or full, not {other}"),
    };
    let mut report = json!({"issue": 34, "mode": mode, "description":
        "Compositions flattened by mantra compose against monoliths written by hand"});
    if full {
        evidence_provenance::stamp(&mut report, std::path::Path::new("."));
    }
    let rows: Vec<Value> = CASES
        .iter()
        .map(|(name, monolith, strip)| {
            eprintln!("{name}");
            // The chains' and the processed compositions' fits take most of a run: full only.
            let slow = name.starts_with("chain") || PROCESSED.contains(name);
            row(name, monolith, *strip, full || !slow)
        })
        .collect();
    report["rows"] = json!(rows);
    std::fs::create_dir_all(REPORTS).unwrap();
    let path = if full {
        format!("{REPORTS}/flatten_oracle.json")
    } else {
        format!("{REPORTS}/flatten_oracle_smoke.json")
    };
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
    let report = json!({"issue": 34, "description":
        "Invalid compositions and how flattening refuses them", "cases": errors()});
    let path = format!("{REPORTS}/error_matrix.json");
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
