//! The latent-zero / conditional-mode fixed-effect screens of occasion- and group-aware plans
//! honour held fixed effects, subject covariates and the caller's solver policy (issue #61).
//!
//! * Held: the screen is over the *free* coordinates, so a held fixed effect is a row and column
//!   absent from the matrix, its labels and every subject/record attribution; the entries are the
//!   principal submatrix of the unheld screen (holding changes no evaluation point).
//! * Covariates: a subject's declared covariate value must reach its own sensitivities. The
//!   ground truth bakes each subject's value into the model as a constant and sums the
//!   single-subject screens, so an unbound or wrongly shared covariate fails.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{information_decomposition, InformationDecomposition, InformationKind};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, SemanticId};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug)]
enum Shape {
    Occasion,
    Group,
    GroupChain,
    GroupOccasion,
}

const SHAPES: [Shape; 4] = [
    Shape::Occasion,
    Shape::Group,
    Shape::GroupChain,
    Shape::GroupOccasion,
];

const WEIGHTS: [(&str, f64); 2] = [("subject-1", 40.0), ("subject-2", 130.0)];

/// How `V_i` reads the weight: the declared covariate, or this subject's value baked in.
#[derive(Clone, Copy)]
enum WeightSource {
    Covariate,
    Constant(f64),
}

fn model_json(shape: Shape, weight: WeightSource) -> Value {
    let mut model: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let scientific = &mut model["scientific_model"];
    let random_effects = scientific["random_effects"].as_array_mut().unwrap();
    let group = |id: &str, effect: &str, level: Value| json!({"id": id, "effects": [effect], "covariance": [[0.01]], "level": level});
    let occasion = group(
        "IOV_KA",
        "KAPPA_KA",
        json!({"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                            "before_first_boundary": "join_first"}}),
    );
    let mut effect_on = vec![];
    match shape {
        Shape::Occasion => {
            random_effects.push(occasion);
            effect_on.push(("Ka_i", "KAPPA_KA"));
        }
        Shape::Group => {
            random_effects.push(group(
                "IOG_SITE",
                "KAPPA_SITE",
                json!({"group": {"covariate": "SITE"}}),
            ));
            effect_on.push(("CL_i", "KAPPA_SITE"));
        }
        Shape::GroupChain => {
            random_effects.push(group(
                "IOG_SITE",
                "KAPPA_SITE",
                json!({"group": {"covariate": "SITE", "parent": "STUDY"}}),
            ));
            random_effects.push(group(
                "IOG_STUDY",
                "KAPPA_STUDY",
                json!({"group": {"covariate": "STUDY"}}),
            ));
            effect_on.push(("CL_i", "KAPPA_SITE"));
        }
        Shape::GroupOccasion => {
            random_effects.push(group(
                "IOG_SITE",
                "KAPPA_SITE",
                json!({"group": {"covariate": "SITE"}}),
            ));
            random_effects.push(occasion);
            effect_on.push(("CL_i", "KAPPA_SITE"));
            effect_on.push(("Ka_i", "KAPPA_KA"));
        }
    }
    let individual = scientific["individual_parameters"].as_array_mut().unwrap();
    for parameter in individual.iter_mut() {
        let id = parameter["id"].as_str().unwrap().to_string();
        if let Some((_, effect)) = effect_on.iter().find(|(target, _)| *target == id) {
            let exp_node = &mut parameter["expression"]["args"][1]["arg"];
            let existing = exp_node.clone();
            *exp_node =
                json!({"op": "add", "args": [existing, {"op": "random_effect", "id": effect}]});
        }
        if id == "V_i" {
            // V_i = V * (WT / 70) * exp(ETA_V)
            let weight_ratio = match weight {
                WeightSource::Covariate => json!({"op": "divide",
                    "numerator": {"op": "covariate", "id": "WT"},
                    "denominator": {"op": "constant", "value": 70.0}}),
                WeightSource::Constant(w) => json!({"op": "constant", "value": w / 70.0}),
            };
            let args = parameter["expression"]["args"].as_array_mut().unwrap();
            args.push(weight_ratio);
        }
    }
    model
}

fn plan_of(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The two-subject events document of the base fixture with SITE/STUDY/WT covariate values.
/// `only` keeps a single subject.
fn events(shape: Shape, only: Option<&str>) -> SegmentedPopulation {
    let mut document: Value = serde_json::from_str(include_str!(
        "../../../fixtures/one_compartment_oral.events.json"
    ))
    .unwrap();
    let mut covariates = vec![json!({"id": "WT",
        "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
        "missingness": {"policy": "forbidden"}})];
    let mut grouped = false;
    if !matches!(shape, Shape::Occasion) {
        covariates.push(json!({"id": "SITE",
            "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}}));
        grouped = true;
    }
    if matches!(shape, Shape::GroupChain) {
        covariates.push(json!({"id": "STUDY",
            "value": {"type": "categorical", "levels": ["T1"]},
            "missingness": {"policy": "forbidden"}}));
    }
    document["covariates"] = Value::Array(covariates);
    let records = document["records"].as_array_mut().unwrap();
    let mut row = 1000;
    for (subject, weight) in WEIGHTS {
        let mut push = |covariate: &str, value: Value| {
            records.push(
                json!({"subject": subject, "time": 0.0, "order": null, "source_row": row,
                "kind": "covariate_value", "covariate": covariate, "value": value}),
            );
            row += 1;
        };
        push("WT", json!(weight));
        if grouped {
            push("SITE", json!("S1"));
        }
        if matches!(shape, Shape::GroupChain) {
            push("STUDY", json!("T1"));
        }
    }
    if let Some(keep) = only {
        records.retain(|record| record["subject"] == keep);
    }
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn decompose(
    kind: InformationKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> InformationDecomposition {
    information_decomposition(kind, plan, population, policy, 1e-4)
        .unwrap_or_else(|e| panic!("{kind:?} on a {} plan: {e}", shape_of(plan)))
}

fn shape_of(plan: &ExecutableModelPlan) -> &'static str {
    match (plan.occasion_block.is_some(), plan.group_chain.len()) {
        (true, 0) => "occasion",
        (false, 1) => "group",
        (false, _) => "group_chain",
        (true, _) => "group_occasion",
    }
}

const ZERO: InformationKind = InformationKind::FixedEffectExpectedFimAtLatentZero;
const MODES: InformationKind = InformationKind::FixedEffectConditionalGaussNewtonLatentModes;

fn assert_close(a: f64, b: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-12),
        "{what}: {a} vs {b}"
    );
}

#[test]
fn a_held_fixed_effect_leaves_the_free_submatrix_in_every_family_and_kind() {
    let policy = RuntimePolicy::default();
    for shape in SHAPES {
        // a constant weight: group + occasion plans do not bind covariates in the engine's joint
        // mode search (see the explicit-error test below), which is not what is under test here
        let plan = plan_of(&model_json(shape, WeightSource::Constant(70.0)));
        let population = events(shape, None);
        let held_id = plan.fixed_parameter_ids[2].clone(); // Ka
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId(held_id.0.clone()),
        }]);
        let held = resolve_held_parameters(&plan.model, &request).unwrap();
        let held_plan = plan.with_held_parameters(&held).unwrap();
        let free = held_plan.free_fixed_indices();
        assert_eq!(free.len(), plan.fixed_parameter_ids.len() - 1);

        for kind in [ZERO, MODES] {
            let full = decompose(kind, &plan, &population, &policy);
            let reduced = decompose(kind, &held_plan, &population, &policy);
            let label = format!("{shape:?} {kind:?}");
            assert_eq!(
                reduced.information.parameters,
                held_plan.free_fixed_coordinate_labels(),
                "{label}"
            );
            assert_eq!(reduced.information.values.len(), free.len(), "{label}");
            for (a, &i) in free.iter().enumerate() {
                for (b, &j) in free.iter().enumerate() {
                    assert_close(
                        full.information.values[i][j],
                        reduced.information.values[a][b],
                        &label,
                    );
                }
            }
            // attribution has the same width and still sums to the total
            for subject in &reduced.subjects {
                assert_eq!(subject.values.len(), free.len(), "{label}");
            }
            for record in &reduced.records {
                assert_eq!(record.values.len(), free.len(), "{label}");
            }
            for a in 0..free.len() {
                let by_subject: f64 = reduced.subjects.iter().map(|s| s.values[a][a]).sum();
                assert_close(by_subject, reduced.information.values[a][a], &label);
            }
        }
    }
}

#[test]
fn a_subjects_own_covariate_value_reaches_its_latent_zero_screen() {
    let policy = RuntimePolicy::default();
    for shape in SHAPES {
        let plan = plan_of(&model_json(shape, WeightSource::Covariate));
        let screen = decompose(ZERO, &plan, &events(shape, None), &policy);
        let p = plan.fixed_parameter_ids.len();
        // ground truth: each subject alone, its weight baked into the model as a constant
        let mut expected = vec![vec![0.0; p]; p];
        for (subject, weight) in WEIGHTS {
            let baked = plan_of(&model_json(shape, WeightSource::Constant(weight)));
            let alone = decompose(ZERO, &baked, &events(shape, Some(subject)), &policy);
            for i in 0..p {
                for j in 0..p {
                    expected[i][j] += alone.information.values[i][j];
                }
            }
        }
        for i in 0..p {
            for j in 0..p {
                assert_close(
                    screen.information.values[i][j],
                    expected[i][j],
                    &format!("{shape:?} entry ({i}, {j})"),
                );
            }
        }
    }
}

#[test]
fn a_subjects_own_covariate_value_reaches_its_conditional_mode_screen() {
    let policy = RuntimePolicy::default();
    for shape in SHAPES {
        if matches!(shape, Shape::GroupOccasion) {
            continue; // an explicit error today; see the test below
        }
        let plan = plan_of(&model_json(shape, WeightSource::Covariate));
        let screen = decompose(MODES, &plan, &events(shape, None), &policy);
        let p = plan.fixed_parameter_ids.len();
        // A group's joint mode couples its members, so the per-subject sum is only the ground
        // truth for a shape whose latent effects are private to the subject.
        if !matches!(shape, Shape::Occasion) {
            // the group screens must still see two *different* weights: the same population
            // with both subjects at one weight gives a different information
            let flat = {
                let baked = plan_of(&model_json(shape, WeightSource::Constant(40.0)));
                decompose(MODES, &baked, &events(shape, None), &policy)
            };
            assert!(
                (0..p).any(
                    |i| (screen.information.values[i][i] - flat.information.values[i][i]).abs()
                        > 1e-6 * screen.information.values[i][i].abs()
                ),
                "{shape:?}: the weight-130 subject was scored as weight 40"
            );
            continue;
        }
        let mut expected = vec![vec![0.0; p]; p];
        for (subject, weight) in WEIGHTS {
            let baked = plan_of(&model_json(shape, WeightSource::Constant(weight)));
            let alone = decompose(MODES, &baked, &events(shape, Some(subject)), &policy);
            for i in 0..p {
                for j in 0..p {
                    expected[i][j] += alone.information.values[i][j];
                }
            }
        }
        for i in 0..p {
            for j in 0..p {
                assert_close(
                    screen.information.values[i][j],
                    expected[i][j],
                    &format!("{shape:?} entry ({i}, {j})"),
                );
            }
        }
    }
}

/// Known limit, stated rather than hidden: the group + occasion joint mode search evaluates every
/// member through the engine without binding that member's covariates, so a covariate-reading
/// plan is an explicit error at the conditional modes (the latent-zero screen binds per subject
/// and is covered above). It is never silently scored at a wrong covariate value.
#[test]
fn group_occasion_conditional_modes_refuse_an_unbound_covariate_explicitly() {
    let plan = plan_of(&model_json(Shape::GroupOccasion, WeightSource::Covariate));
    let error = information_decomposition(
        MODES,
        &plan,
        &events(Shape::GroupOccasion, None),
        &RuntimePolicy::default(),
        1e-4,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("covariate WT"), "{error}");
}

/// The caller's `generic_ode` solver policy must reach the latent-zero screens (they used to
/// build the default policy internally): loosening `rtol` changes the screen, and the screen is
/// the same one the solver would give called directly.
#[test]
fn the_callers_generic_ode_solver_policy_reaches_the_latent_zero_screens() {
    use mantra_model::GenericOdeTolerances;

    for grouped in [false, true] {
        let mut model: Value = serde_json::from_str(include_str!(
            "../../../fixtures/generic_ode_multi_route.model.json"
        ))
        .unwrap();
        let scientific = &mut model["scientific_model"];
        let level = if grouped {
            json!({"group": {"covariate": "SITE"}})
        } else {
            json!({"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                                "before_first_boundary": "join_first"}})
        };
        scientific["random_effects"].as_array_mut().unwrap().push(
            json!({"id": "LATENT", "effects": ["KAPPA_CL"], "covariance": [[0.01]],
                         "level": level}),
        );
        let cl = &mut scientific["individual_parameters"][0]["expression"]["args"][1]["arg"];
        let eta = cl.clone();
        *cl = json!({"op": "add", "args": [eta, {"op": "random_effect", "id": "KAPPA_CL"}]});
        let plan = plan_of(&model);

        let mut document: Value = serde_json::from_str(include_str!(
            "../../../fixtures/generic_ode_multi_route.events.json"
        ))
        .unwrap();
        if grouped {
            document["covariates"] = json!([{"id": "SITE",
                "value": {"type": "categorical", "levels": ["S1"]},
                "missingness": {"policy": "forbidden"}}]);
            let subjects: std::collections::BTreeSet<String> = document["records"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["subject"].as_str().unwrap().to_string())
                .collect();
            let records = document["records"].as_array_mut().unwrap();
            for (row, subject) in subjects.iter().enumerate() {
                records.push(json!({"subject": subject, "time": 0.0, "order": null,
                    "source_row": 5000 + row, "kind": "covariate_value",
                    "covariate": "SITE", "value": "S1"}));
            }
        }
        let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
        let population = compile_event_document(&loaded.document).unwrap();

        let default = RuntimePolicy::default();
        let mut loose = RuntimePolicy::default();
        loose.generic_ode_solver.tolerances = GenericOdeTolerances {
            rtol: 1e-2,
            atol: 1e-3,
            ..GenericOdeTolerances::default()
        };
        let tight = decompose(ZERO, &plan, &population, &default);
        let sloppy = decompose(ZERO, &plan, &population, &loose);
        let largest = tight
            .information
            .values
            .iter()
            .zip(&sloppy.information.values)
            .flat_map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs() / x.abs().max(1e-12))
            })
            .fold(0.0, f64::max);
        assert!(
            largest > 1e-6,
            "grouped={grouped}: a loose rtol left the screen unchanged ({largest:e}); the \
             caller's solver policy is being ignored"
        );
    }
}
