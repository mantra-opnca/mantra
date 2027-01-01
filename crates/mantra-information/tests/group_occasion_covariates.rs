//! Issue #262: a group + occasion plan whose individual parameters read a subject covariate scores
//! every member at *its own* covariate value.
//!
//! Members of one group have different covariates, so the joint mode search, the population
//! closure and the simulation paths must bind per member. The ground truth is independent of the
//! binding: each member's covariate is baked into the model as a constant and evaluated alone
//! (`group_occasion_full_joint_gradient_hessian` on a one-member group); a group's joint
//! objective is then the sum of its members' terms minus the shared group prior counted once more
//! than it should be. An unbound plan errors, and a plan bound once per group (every member scored
//! at one member's value) disagrees with this reconstruction.

#![allow(clippy::needless_range_loop)]

use mantra_data::{
    compile_event_document, load_event_document, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::group_membership::UnitHub;
use mantra_engine::group_occasion_execution::{
    group_occasion_full_joint_gradient_hessian, group_occasion_joint_mode_search, MemberSchedule,
};
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
};
use mantra_engine::occasions::build_subject_schedules_with_period;
use mantra_engine::prior_whitened_curvature::{occasion_block_curvatures, BlockCurvature};
use mantra_engine::{simulate_population_occasion_aware_stochastic, SimulationConfig};
use mantra_information::{
    group_occasion_block_curvatures, population_group_occasion_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure_batched, population_occasion_laplace_nll_closure,
    OccasionClosureSettings,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use serde_json::{json, Value};

const WEIGHTS: [(&str, f64); 2] = [("a", 40.0), ("b", 130.0)];

/// How `V_i` reads the weight.
#[derive(Clone, Copy)]
enum WeightSource {
    /// A time-invariant declared covariate (`covariate_value` records).
    Covariate,
    /// A series-backed covariate (`series_event` records, here one value per subject at t = 0).
    Series,
    /// This member's value baked into the model as a constant.
    Constant(f64),
}

fn model_json(weight: WeightSource) -> Value {
    let weight_ratio = match weight {
        WeightSource::Covariate | WeightSource::Series => json!({"op": "divide",
            "numerator": {"op": "covariate", "id": "WT"},
            "denominator": {"op": "constant", "value": 70.0}}),
        WeightSource::Constant(w) => json!({"op": "constant", "value": w / 70.0}),
    };
    let mut model = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-covariates",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose", "every_nth": 2},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "join_first"}}},
                {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[0.06]],
                 "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}]},
                        {"op": "random_effect", "id": "KAPPA_GROUP"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"}, weight_ratio]}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    if matches!(weight, WeightSource::Series) {
        model["scientific_model"]["covariates"] =
            json!([{"id": "WT", "imputation": "step_forward"}]);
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

/// Subject `a` has four doses (two occasions of `every_nth: 2`, latent width 3) and `b` two doses
/// (one occasion, width 2), both at site `S1`. `only` keeps one subject.
fn events(weight: WeightSource, only: Option<&str>) -> SegmentedPopulation {
    let series = matches!(weight, WeightSource::Series);
    let mut records: Vec<Value> = Vec::new();
    let mut row = 0usize;
    let mut push = |subject: &str, time: f64, order: i64, rest: Value| {
        let mut record =
            json!({"subject": subject, "time": time, "order": order, "source_row": row});
        for (key, value) in rest.as_object().unwrap() {
            record[key] = value.clone();
        }
        row += 1;
        records.push(record);
    };
    let schedule: [(&str, &[(f64, f64)]); 2] = [
        (
            "a",
            &[(0.0, 100.0), (12.0, 100.0), (24.0, 100.0), (36.0, 100.0)],
        ),
        ("b", &[(0.0, 100.0), (12.0, 100.0)]),
    ];
    let observed = |subject: &str, i: usize| match (subject, i) {
        ("a", 0) => 7.0,
        ("a", 1) => 8.0,
        ("a", 2) => 8.2,
        ("a", 3) => 8.3,
        ("b", 0) => 2.5,
        _ => 2.8,
    };
    for (subject, weight_value) in WEIGHTS {
        if series {
            push(
                subject,
                0.0,
                0,
                json!({"kind": "series_event", "series": "WT", "value": weight_value}),
            );
        } else {
            push(
                subject,
                0.0,
                -2,
                json!({"kind": "covariate_value", "covariate": "WT", "value": weight_value}),
            );
        }
        push(
            subject,
            0.0,
            -1,
            json!({"kind": "covariate_value", "covariate": "SITE", "value": "S1"}),
        );
        let doses = schedule.iter().find(|(id, _)| *id == subject).unwrap().1;
        for (i, (time, amount)) in doses.iter().enumerate() {
            push(
                subject,
                *time,
                1,
                json!({"kind": "dose", "administration": "iv", "amount": amount}),
            );
            push(
                subject,
                time + 1.0,
                2,
                json!({"kind": "observation", "value": observed(subject, i)}),
            );
        }
    }
    if let Some(keep) = only {
        records.retain(|record| record["subject"] == keep);
    }
    let mut covariates = vec![json!({"id": "SITE",
        "value": {"type": "categorical", "levels": ["S1", "S2"]},
        "missingness": {"policy": "forbidden"}})];
    let mut document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "records": records
    });
    if series {
        document["series"] = json!([{"id": "WT",
            "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
            "missingness": {"policy": "forbidden"}}]);
    } else {
        covariates.push(json!({"id": "WT",
            "value": {"type": "numeric", "unit": "kg", "lower": 1.0, "upper": 400.0},
            "missingness": {"policy": "forbidden"}}));
    }
    document["covariates"] = Value::Array(covariates);
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

/// The plan as the CLI hands it to the engine: series-backed covariates bound at plan level.
fn plan_for(weight: WeightSource, population: &SegmentedPopulation) -> ExecutableModelPlan {
    let plan = plan_of(&model_json(weight));
    bind_series_backed_covariates(plan, &population.declarations).unwrap()
}

fn member<'a>(population: &'a SegmentedPopulation, id: &str) -> &'a SubjectEvents {
    population
        .subjects
        .iter()
        .find(|subject| subject.subject.0 == id)
        .unwrap()
}

fn schedule_of(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> MemberSchedule {
    build_subject_schedules_with_period(plan, subject).unwrap()
}

fn assert_close(a: f64, b: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0),
        "{what}: {a} vs {b}"
    );
}

fn solver() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy::default()
}

type Joint = (f64, Vec<f64>, Vec<Vec<f64>>);

fn joint(
    plan: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
) -> mantra_types::Result<Joint> {
    let schedules: Vec<MemberSchedule> = members
        .iter()
        .map(|subject| schedule_of(plan, subject))
        .collect();
    let hub = UnitHub::single_tier(plan, members.len());
    group_occasion_full_joint_gradient_hessian(plan, &hub, members, &schedules, point, solver())
}

/// The group's joint objective, gradient and Hessian at `point = [kappa_g; latent_a; latent_b]`
/// rebuilt from one-member groups on plans with that member's weight baked in. Both one-member
/// groups carry the shared group prior, so one extra copy (a zero-member group) is removed.
fn per_member_truth(
    population: &SegmentedPopulation,
    point: &[f64],
    prefix: usize,
    widths: [usize; 2],
) -> Joint {
    let (a, b) = (member(population, "a"), member(population, "b"));
    let kappa = &point[..1];
    let latent_a = &point[1..1 + widths[0]];
    let latent_b = &point[1 + widths[0]..];
    let plan_a = plan_of(&model_json(WeightSource::Constant(WEIGHTS[0].1)));
    let plan_b = plan_of(&model_json(WeightSource::Constant(WEIGHTS[1].1)));
    let one = |plan: &ExecutableModelPlan, subject: &SubjectEvents, latent: &[f64]| {
        let mut local = kappa.to_vec();
        local.extend_from_slice(latent);
        joint(plan, &[subject], &local).unwrap()
    };
    let (nll_a, grad_a, hess_a) = one(&plan_a, a, latent_a);
    let (nll_b, grad_b, hess_b) = one(&plan_b, b, latent_b);
    let (prior_nll, prior_grad, prior_hess) = joint(&plan_a, &[], kappa).unwrap();

    let n = prefix + point.len();
    let nll = nll_a + nll_b - prior_nll;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    // global index of local coordinate `c` of member `m` (0 = a, 1 = b): kappa first, then a, b
    let global = |m: usize, c: usize| -> usize {
        if c == 0 {
            prefix
        } else if m == 0 {
            prefix + c
        } else {
            prefix + widths[0] + c
        }
    };
    for (m, (grad, hess)) in [(grad_a, hess_a), (grad_b, hess_b)].into_iter().enumerate() {
        let local = 1 + widths[m];
        for i in 0..prefix {
            gradient[i] += grad[i];
            for j in 0..prefix {
                hessian[i][j] += hess[i][j];
            }
        }
        for c in 0..local {
            gradient[global(m, c)] += grad[prefix + c];
            for i in 0..prefix {
                hessian[i][global(m, c)] += hess[i][prefix + c];
                hessian[global(m, c)][i] += hess[prefix + c][i];
            }
            for d in 0..local {
                hessian[global(m, c)][global(m, d)] += hess[prefix + c][prefix + d];
            }
        }
    }
    gradient[prefix] -= prior_grad[prefix];
    hessian[prefix][prefix] -= prior_hess[prefix][prefix];
    (nll, gradient, hessian)
}

const POINT: [f64; 6] = [0.05, 0.10, -0.05, 0.03, -0.02, 0.04];

fn widths(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> [usize; 2] {
    let w = |id: &str| {
        let schedule = schedule_of(plan, member(population, id));
        plan.eta_dimension()
            + plan.kappa_dimension() * schedule.0.group_count()
            + plan.period_dimension() * schedule.1.as_ref().map_or(0, |p| p.group_count())
    };
    [w("a"), w("b")]
}

fn check_joint_matches_per_member_truth(weight: WeightSource) {
    let population = events(weight, None);
    let plan = plan_for(weight, &population);
    let prefix = plan.fixed_parameter_ids.len() + plan.residual_parameter_count();
    let widths = widths(&plan, &population);
    assert_eq!(widths, [3, 2], "the members have different latent widths");
    let members = [member(&population, "a"), member(&population, "b")];
    let (nll, gradient, hessian) = joint(&plan, &members, &POINT).unwrap();
    let (expected_nll, expected_gradient, expected_hessian) =
        per_member_truth(&population, &POINT, prefix, widths);
    assert_close(nll, expected_nll, "joint conditional NLL");
    for i in 0..gradient.len() {
        assert_close(gradient[i], expected_gradient[i], &format!("gradient[{i}]"));
    }
    // theta block, theta x latent cross terms and every within-member latent block; the a x b
    // latent cross block is zero (members couple only through kappa_g) and is checked too
    for i in 0..hessian.len() {
        for j in 0..hessian.len() {
            assert_close(
                hessian[i][j],
                expected_hessian[i][j],
                &format!("hessian[{i}][{j}]"),
            );
        }
    }
    // the members really are scored at different weights: every member at one member's value
    // (what a once-per-group binding would do) is a different objective
    for (_, wrong) in WEIGHTS {
        let flat = plan_of(&model_json(WeightSource::Constant(wrong)));
        let (flat_nll, _, _) = joint(&flat, &members, &POINT).unwrap();
        assert!(
            (flat_nll - nll).abs() > 1e-3,
            "a member was scored at the weight {wrong}: {flat_nll} vs {nll}"
        );
    }
}

#[test]
fn the_group_occasion_joint_derivatives_use_each_members_own_covariate() {
    check_joint_matches_per_member_truth(WeightSource::Covariate);
}

#[test]
fn the_group_occasion_joint_derivatives_use_each_members_own_series_covariate() {
    check_joint_matches_per_member_truth(WeightSource::Series);
}

/// The stationarity of the *true* (per-member baked) objective at a mode the search returned:
/// zero unless the search was scored at the wrong covariate values.
fn truth_gradient_norm(
    population: &SegmentedPopulation,
    plan: &ExecutableModelPlan,
    mode: &[f64],
) -> f64 {
    let prefix = plan.fixed_parameter_ids.len() + plan.residual_parameter_count();
    let widths = widths(plan, population);
    let (_, gradient, _) = per_member_truth(population, mode, prefix, widths);
    gradient[prefix..].iter().map(|g| g * g).sum::<f64>().sqrt()
}

fn check_mode_search(weight: WeightSource) {
    let population = events(weight, None);
    let plan = plan_for(weight, &population);
    let members = [member(&population, "a"), member(&population, "b")];
    let schedules: Vec<MemberSchedule> = members
        .iter()
        .map(|subject| schedule_of(&plan, subject))
        .collect();
    let hub = UnitHub::single_tier(&plan, members.len());
    let result = group_occasion_joint_mode_search(
        &plan,
        &hub,
        &members,
        &schedules,
        1e-10,
        100,
        solver(),
        None,
    )
    .unwrap();
    assert!(result.converged, "{:?}", result.termination);
    let norm = truth_gradient_norm(&population, &plan, &result.mode);
    assert!(
        norm < 1e-6,
        "the mode is not stationary for the true objective: {norm}"
    );
    // and it is not the mode of the plan with both members at one weight
    for (_, wrong) in WEIGHTS {
        let flat = plan_of(&model_json(WeightSource::Constant(wrong)));
        let flat_mode = group_occasion_joint_mode_search(
            &flat,
            &hub,
            &members,
            &schedules,
            1e-10,
            100,
            solver(),
            None,
        )
        .unwrap();
        let distance = result
            .mode
            .iter()
            .zip(&flat_mode.mode)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(distance > 1e-4, "mode equals the weight-{wrong} mode");
    }
}

#[test]
fn the_group_occasion_joint_mode_search_scores_each_member_at_its_own_covariate() {
    check_mode_search(WeightSource::Covariate);
}

#[test]
fn the_group_occasion_joint_mode_search_scores_each_member_at_its_own_series_covariate() {
    check_mode_search(WeightSource::Series);
}

#[test]
fn the_group_occasion_population_closures_score_each_member_at_its_own_covariate() {
    let policy = RuntimePolicy::default();
    for weight in [WeightSource::Covariate, WeightSource::Series] {
        let population = events(weight, None);
        let plan = plan_for(weight, &population);
        let plain =
            population_group_occasion_laplace_nll_closure(&plan, &population, &policy, 1e-4, None)
                .unwrap();
        let batched = population_group_occasion_laplace_nll_closure_batched(
            &plan,
            std::slice::from_ref(&population),
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        assert_eq!(batched.len(), 1);
        for closure in [&plain, batched[0].as_ref().unwrap()] {
            assert_eq!(closure.group_closures.len(), 1);
            assert!(closure.objective.is_finite());
            assert!(closure.gradient.iter().all(|g| g.is_finite()));
            let norm = truth_gradient_norm(&population, &plan, &closure.group_closures[0].mode);
            assert!(
                norm < 1e-3,
                "the closure's mode is not the true mode: {norm}"
            );
        }
        for (_, wrong) in WEIGHTS {
            let flat = plan_of(&model_json(WeightSource::Constant(wrong)));
            let flat = population_group_occasion_laplace_nll_closure(
                &flat,
                &population,
                &policy,
                1e-4,
                None,
            )
            .unwrap();
            assert!(
                (flat.objective - plain.objective).abs() > 1e-3,
                "the closure scored every member at the weight {wrong}"
            );
        }
    }
}

#[test]
fn stochastic_group_occasion_simulation_uses_each_members_own_covariate() {
    let config = SimulationConfig {
        with_residual_noise: false,
        ..SimulationConfig::default()
    };
    let policy = RuntimePolicy::default();
    for weight in [WeightSource::Covariate, WeightSource::Series] {
        let population = events(weight, None);
        let plan = plan_for(weight, &population);
        let report = simulate_population_occasion_aware_stochastic(
            &plan,
            &population,
            &config,
            &policy,
            "h",
        )
        .unwrap();
        for (subject, value) in WEIGHTS {
            // the same draws (keyed by seed, subject and group label), the weight baked in
            let baked = plan_of(&model_json(WeightSource::Constant(value)));
            let alone = events(weight, Some(subject));
            let expected = simulate_population_occasion_aware_stochastic(
                &baked, &alone, &config, &policy, "h",
            )
            .unwrap();
            let got: Vec<f64> = report
                .records
                .iter()
                .filter(|r| r.subject.0 == subject)
                .map(|r| r.prediction)
                .collect();
            let want: Vec<f64> = expected.records.iter().map(|r| r.prediction).collect();
            assert!(!got.is_empty() && got.len() == want.len());
            for (g, w) in got.iter().zip(&want) {
                assert_close(*g, *w, &format!("subject {subject} prediction"));
            }
        }
    }
}

/// The occasion-only sibling: `model_json` without the group tier.
fn occasion_only_model_json(weight: WeightSource) -> Value {
    let mut model = model_json(weight);
    let scientific = &mut model["scientific_model"];
    scientific["random_effects"].as_array_mut().unwrap().pop(); // IOG
    let parameters = scientific["individual_parameters"].as_array_mut().unwrap();
    let exponent = &mut parameters[0]["expression"]["args"][1]["arg"];
    *exponent = exponent["args"][0].clone(); // drop KAPPA_GROUP
    model
}

/// Subjects of an occasion-only plan are independent, so the population objective is exactly the
/// sum of each subject alone on a plan with its own weight baked in. Both the population evaluator
/// and the closure (which the occasion fitters drive) must score each subject at its own value.
#[test]
fn occasion_only_population_objectives_score_each_subject_at_its_own_covariate() {
    let policy = RuntimePolicy::default();
    let settings = OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: 1e-10,
        max_iterations: 100,
        generic_ode_solver: solver(),
        population_carry_over_budget: None,
    };
    let weight = WeightSource::Covariate;
    let population = events(weight, None);
    let plan = plan_of(&occasion_only_model_json(weight));
    let evaluated = evaluate_population_occasion_aware(&plan, &population, &settings).unwrap();
    assert_eq!(evaluated.failed_subjects, 0);
    let closure = population_occasion_laplace_nll_closure(
        &plan,
        &population,
        &policy,
        &OccasionClosureSettings::default(),
        None,
    )
    .unwrap();
    let (mut expected, mut flat) = (0.0, [0.0, 0.0]);
    for (subject, value) in WEIGHTS {
        let alone = events(weight, Some(subject));
        let baked = plan_of(&occasion_only_model_json(WeightSource::Constant(value)));
        expected += evaluate_population_occasion_aware(&baked, &alone, &settings)
            .unwrap()
            .objective
            .unwrap();
        for (k, (_, wrong)) in WEIGHTS.iter().enumerate() {
            let wrong_plan = plan_of(&occasion_only_model_json(WeightSource::Constant(*wrong)));
            flat[k] += evaluate_population_occasion_aware(&wrong_plan, &alone, &settings)
                .unwrap()
                .objective
                .unwrap();
        }
    }
    assert_close(
        evaluated.objective.unwrap(),
        expected,
        "population evaluator",
    );
    // the closure runs its own mode-search tolerance
    assert!(
        (closure.objective.unwrap() - expected).abs() < 1e-6 * expected.abs().max(1.0),
        "closure: {:?} vs {expected}",
        closure.objective
    );
    for wrong in flat {
        assert!(
            (wrong - expected).abs() > 1e-3,
            "a subject was scored at the other's weight"
        );
    }
}

// ---- issue #271: the prior-whitened curvature of the occasion and group-occasion blocks --------

/// The fixture with an additive-normal residual of standard deviation `sigma` (a proportional
/// one keeps a `ln f` term whose curvature does not vanish as `sigma` grows), with or without
/// its group tier.
fn additive_plan(sigma: f64, group: bool) -> ExecutableModelPlan {
    let mut model = model_json(WeightSource::Constant(70.0));
    let scientific = &mut model["scientific_model"];
    scientific["parameters"][2] = json!({"id": "SIGMA_PROP", "value": sigma,
        "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"});
    scientific["endpoints"][0]["likelihood"] =
        json!({"kind": "additive_normal", "sigma_add": "SIGMA_PROP"});
    if !group {
        scientific["random_effects"].as_array_mut().unwrap().pop();
        scientific["individual_parameters"][0]["expression"] = json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": {"op": "add", "args": [
                {"op": "random_effect", "id": "ETA_CL"},
                {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
    }
    plan_of(&model)
}

fn assert_identity(block: &BlockCurvature) {
    let curvature = block.outcome.as_ref().unwrap();
    for value in &curvature.curvature.eigenvalues {
        assert!(
            (value - 1.0).abs() < 1e-8,
            "{}: {:?}",
            block.block,
            curvature.curvature.eigenvalues
        );
    }
}

fn assert_matches_reported(block: &BlockCurvature, expected_width: usize) {
    let curvature = block.outcome.as_ref().unwrap();
    assert_eq!(curvature.curvature.eigenvalues.len(), expected_width);
    assert_eq!(block.coordinate_labels.len(), expected_width);
    let reported = block.reported_log_determinant.unwrap();
    let recomputed = curvature.hessian_log_determinant.unwrap();
    assert!(
        (recomputed - reported).abs() < 1e-9 * reported.abs().max(1.0),
        "{}: {recomputed} vs {reported}",
        block.block
    );
}

/// Occasion-aware subjects: `[eta; kappa_0..]` against `Omega` and one `Pi` per occasion group.
/// With data that say nothing the Hessian is the prior precision and the whitened spectrum is
/// the identity; `Pi` placed on the `eta` row, or `Omega` on a `kappa` row, gives 0.44 or 2.25.
#[test]
fn occasion_blocks_whiten_each_tier_by_its_own_covariance() {
    let population = events(WeightSource::Covariate, None);
    let settings = OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: 1e-10,
        max_iterations: 200,
        generic_ode_solver: solver(),
        population_carry_over_budget: None,
    };
    for (sigma, uninformative) in [(0.3, false), (1e6, true)] {
        let plan = additive_plan(sigma, false);
        let evaluation = evaluate_population_occasion_aware(&plan, &population, &settings).unwrap();
        let blocks = occasion_block_curvatures(&plan, &population, &evaluation, solver());
        assert_eq!(blocks.len(), 2);
        for (block, width) in blocks.iter().zip([3, 2]) {
            assert_matches_reported(block, width);
            if uninformative {
                assert_identity(block);
            } else {
                // Every direction is informed or, at worst, left at the prior's own curvature.
                assert!(block.outcome.as_ref().unwrap().curvature.smallest() > 1.0 - 1e-9);
            }
        }
        assert_eq!(
            blocks[0].coordinate_labels,
            [
                "ETA_CL",
                "KAPPA_CL[occasion group 0]",
                "KAPPA_CL[occasion group 1]"
            ]
        );
    }
}

/// One group above occasion-aware members: `[kappa_g; latent_a; latent_b]`, widths 1, 3 and 2,
/// against `Sigma_group`, then each member's own `Omega` and `Pi` blocks.
#[test]
fn group_occasion_blocks_whiten_each_tier_by_its_own_covariance() {
    let population = events(WeightSource::Covariate, None);
    let policy = RuntimePolicy::default();
    for (sigma, uninformative) in [(0.3, false), (1e6, true)] {
        let plan = additive_plan(sigma, true);
        let closure =
            population_group_occasion_laplace_nll_closure(&plan, &population, &policy, 1e-4, None)
                .unwrap();
        let blocks =
            group_occasion_block_curvatures(&plan, &population, &policy, &closure.group_closures);
        assert_eq!(blocks.len(), 1);
        assert_matches_reported(&blocks[0], 6);
        if uninformative {
            assert_identity(&blocks[0]);
        }
        assert_eq!(
            blocks[0].coordinate_labels,
            [
                "KAPPA_GROUP",
                "ETA_CL of a",
                "KAPPA_CL[occasion group 0] of a",
                "KAPPA_CL[occasion group 1] of a",
                "ETA_CL of b",
                "KAPPA_CL[occasion group 0] of b"
            ]
        );
    }
}
