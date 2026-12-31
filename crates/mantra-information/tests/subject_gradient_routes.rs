//! The three routes of a subject's joint gradient (issues #55, #177) are one derivative: each
//! agrees with the forward pass, and the forward pass with central differences of a value computed
//! by the engine's value-only pass. A weight block that dropped a call, an output or a shared
//! slot, or an adjoint that kept the eta prior the composition adds, shows as a disagreement.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::subject_gradient::{
    PopulationPoint, SharedGradients, SubjectGradientRoute,
};
use mantra_information::{theta_parameter_names, MovingBasis, SubjectGradientProgram};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
};
use mantra_types::math;
use serde_json::{json, Value};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

fn plan_of(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn document(name: &str) -> Value {
    serde_json::from_slice(&fixture(name)).unwrap()
}

fn population(name: &str) -> SegmentedPopulation {
    compile_event_document(&load_event_document(&fixture(name)).unwrap().document).unwrap()
}

fn latent(k: usize, s: usize) -> Vec<f64> {
    (0..k)
        .map(|j| 0.7 * math::sin(1.1 * (j + 3 * s) as f64 + 0.3))
        .collect()
}

/// Every subject's `(value, [theta; c; w] gradient)` by `route`.
fn gradients(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    route: Option<SubjectGradientRoute>,
    solver: GenericOdeSolverPolicy,
) -> (SubjectGradientRoute, Vec<(f64, Vec<f64>)>) {
    let point = PopulationPoint::new(plan, route, solver).unwrap();
    let k = point.basis().latent_dimension();
    let out = population
        .subjects
        .iter()
        .take(4)
        .enumerate()
        .map(|(s, subject)| {
            let at = point.subject(subject).unwrap();
            let mut program = SubjectGradientProgram::default();
            // Two points per subject: the second reads what the first left in the seat.
            at.joint_gradient(&vec![0.1; k], &mut program)
                .unwrap_or_else(|e| panic!("{}: {e}", point.route().name()));
            let g = at.joint_gradient(&latent(k, s), &mut program).unwrap();
            let mut all = g.theta_gradient;
            all.extend(g.latent_gradient);
            (g.conditional_nll, all)
        })
        .collect();
    (point.route(), out)
}

fn assert_agree(label: &str, a: &[(f64, Vec<f64>)], b: &[(f64, Vec<f64>)], tolerance: f64) {
    for (s, ((va, ga), (vb, gb))) in a.iter().zip(b).enumerate() {
        assert!(
            (va - vb).abs() <= tolerance * (1.0 + vb.abs()),
            "{label} subject {s}: value {va} vs {vb}"
        );
        assert_eq!(ga.len(), gb.len());
        let scale = gb.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (c, (x, y)) in ga.iter().zip(gb).enumerate() {
            assert!(
                (x - y).abs() <= tolerance * scale,
                "{label} subject {s} coordinate {c}: {x} vs {y}"
            );
        }
    }
}

/// The covariate network with a random effect as an input, so the weights' sweep depends on `w`.
fn effect_input() -> Value {
    let mut model = document("neural_covariate.model.json");
    let network = &mut model["scientific_model"]["networks"][0];
    network["inputs"][1] =
        json!({"id": "ETA", "unit": {"symbol": "1"}, "center": 0.0, "scale": 0.3});
    let expression = &mut model["scientific_model"]["individual_parameters"][0]["expression"];
    let call = expression["args"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|arg| arg["op"] == "network")
        .unwrap();
    call["inputs"][1] = json!({"op": "random_effect", "id": "ETA_V"});
    model
}

#[test]
fn the_network_reverse_route_is_the_forward_gradient_and_is_the_structural_choice() {
    let population = population("neural_covariate.events.json");
    let solver = GenericOdeSolverPolicy::default();
    for (label, model) in [
        ("covariates", document("neural_covariate.model.json")),
        ("effect input", effect_input()),
    ] {
        let plan = plan_of(&model);
        let (route, reverse) = gradients(&plan, &population, None, solver);
        assert_eq!(route, SubjectGradientRoute::NetworkReverse);
        let (_, forward) = gradients(
            &plan,
            &population,
            Some(SubjectGradientRoute::Forward),
            solver,
        );
        assert_agree(label, &reverse, &forward, 1e-11);
        // The weights carry a gradient: the agreement is not of zeros.
        let network = &plan.model.networks[0];
        let names = theta_parameter_names(&plan);
        for weight in network.parameters() {
            let c = names.iter().position(|n| n.contains(&weight.0)).unwrap();
            assert!(
                reverse.iter().any(|(_, g)| g[c] != 0.0),
                "{label}: {weight:?} has no gradient in any subject"
            );
        }
    }
}

#[test]
fn the_checkpointed_adjoint_route_is_the_forward_gradient_of_a_neural_ode() {
    let population = population("neural_hybrid_ode.events.json");
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        plan_of(&document("neural_hybrid_ode.model.json")),
        &population.declarations,
    )
    .unwrap();
    let mut solver = GenericOdeSolverPolicy::default();
    solver.tolerances.rtol = 1e-10;
    solver.tolerances.atol = 1e-12;
    let (route, forward) = gradients(&plan, &population, None, solver);
    // The network reads the state, so the plan has no reduction; the adjoint is never assumed.
    assert_eq!(route, SubjectGradientRoute::Forward);
    let (_, adjoint) = gradients(
        &plan,
        &population,
        Some(SubjectGradientRoute::CheckpointedAdjoint),
        solver,
    );
    assert_agree("adjoint", &adjoint, &forward, 1e-6);
    let error = PopulationPoint::new(&plan, Some(SubjectGradientRoute::NetworkReverse), solver)
        .err()
        .expect("refused");
    assert!(error.to_string().contains("network_reverse"), "{error}");
}

/// The hybrid model with 24 hidden units, past the width from which the adjoint sweeps its
/// right-hand side in reverse instead of probing it once per parameter.
fn wide_neural_ode() -> Value {
    let width = 24;
    let mut wide = document("neural_hybrid_ode.model.json");
    let model = &mut wide["scientific_model"];
    let mut slot = |name: String, value: f64| {
        let parameter = serde_json::json!({"id": name, "value": value, "domain": "real",
            "unit": {"symbol": "1"}, "role": "structural"});
        let parameters = model["parameters"].as_array_mut().unwrap();
        parameters.push(parameter);
        serde_json::json!({ "parameter": name })
    };
    let mut draw = |name: &str, count: usize, size: f64| -> serde_json::Value {
        (0..count)
            .map(|i| {
                slot(
                    format!("WIDE_{name}_{i}"),
                    size * mantra_types::math::sin(1.7 * i as f64 + 0.4),
                )
            })
            .collect()
    };
    let (w1, b1) = (draw("W1", 2 * width, 0.8), draw("B1", width, 0.3));
    let (w2, b2) = (draw("W2", width, 0.2), draw("B2", 1, 0.1));
    let network = &mut model["networks"][0];
    network.as_object_mut().unwrap().remove("initialization");
    let layers = &mut network["layers"];
    layers[0]["width"] = width.into();
    layers[0]["weights"] = w1;
    layers[0]["bias"] = b1;
    layers[1]["weights"] = w2;
    layers[1]["bias"] = b2;
    let parameters = model["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| !p["id"].as_str().unwrap().starts_with("FLUX_"));
    wide
}

#[test]
fn the_adjoint_s_reverse_sweep_is_the_forward_gradient_of_a_wide_neural_ode() {
    let wide = wide_neural_ode();
    let population = population("neural_hybrid_ode.events.json");
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        plan_of(&wide),
        &population.declarations,
    )
    .unwrap();
    assert!(plan.fixed_parameter_ids.len() >= 64);
    let mut solver = GenericOdeSolverPolicy::default();
    solver.tolerances.rtol = 1e-10;
    solver.tolerances.atol = 1e-12;
    let (_, forward) = gradients(&plan, &population, None, solver);
    let route = Some(SubjectGradientRoute::CheckpointedAdjoint);
    let (_, adjoint) = gradients(&plan, &population, route, solver);
    assert_agree("reverse sweep", &adjoint, &forward, 1e-6);
}

/// On an explicit stepper the adjoint transposes the very steps the forward pass takes, so the two
/// agree far below the solver's tolerance: a sweep that dropped a stage, a dose, a record inside a
/// step or a random effect's own path would not.
#[test]
fn the_explicit_steppers_adjoint_is_the_forward_gradient_on_the_same_steps() {
    let population = population("neural_hybrid_ode.events.json");
    for (label, model) in [
        ("narrow", document("neural_hybrid_ode.model.json")),
        ("wide", wide_neural_ode()),
    ] {
        let plan = mantra_engine::covariates::bind_series_backed_covariates(
            plan_of(&model),
            &population.declarations,
        )
        .unwrap();
        for method in [
            GenericOdeSolverMethod::Tsit45Jet,
            GenericOdeSolverMethod::Vern7Jet,
        ] {
            let solver = GenericOdeSolverPolicy {
                first_order: method,
                ..GenericOdeSolverPolicy::default()
            };
            let (_, forward) = gradients(&plan, &population, None, solver);
            let route = Some(SubjectGradientRoute::CheckpointedAdjoint);
            let (_, adjoint) = gradients(&plan, &population, route, solver);
            assert_agree(&format!("{label} {method:?}"), &adjoint, &forward, 1e-10);
            assert!(forward
                .iter()
                .all(|(_, g)| g.iter().any(|v| v.abs() > 1e-3)));
        }
    }
}

/// A latent neural ODE starts at an amount its parameters and random effects set, and a reset
/// restores it. A sweep that took either as a constant, or let the state before a reset through it,
/// would miss the forward gradient.
#[test]
fn the_explicit_adjoint_carries_a_parameter_s_initial_amount_and_its_resets() {
    let mut model = document("neural_hybrid_ode.model.json");
    let scientific = &mut model["scientific_model"];
    let individuals = scientific["individual_parameters"].as_array_mut().unwrap();
    individuals.push(json!({"id": "ONE_MG_PER_L", "unit": {"symbol": "mg/L"},
        "expression": {"op": "constant", "value": 1.0}}));
    individuals.push(
        json!({"id": "A0_i", "unit": {"symbol": "mg"}, "expression": {"op": "multiply",
        "args": [{"op": "individual", "id": "ONE_MG_PER_L"},
                 {"op": "fixed", "id": "V1"},
                 {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KA"}}]}}),
    );
    let compartment = scientific["components"][0]["compartments"][0].clone();
    scientific["components"][0]["initial_state"] =
        json!({compartment.as_str().unwrap(): {"source": "individual", "id": "A0_i"}});
    let mut population = population("neural_hybrid_ode.events.json");
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        plan_of(&model),
        &population.declarations,
    )
    .unwrap();
    // The second subject alone is reset, between two of its records.
    let events = &mut population.subjects[1].events;
    let at = events.len() / 2;
    let mut reset = events[at].clone();
    reset.time = 0.5 * (events[at - 1].time + events[at].time);
    assert!(reset.time > events[at - 1].time);
    reset.endpoint = None;
    reset.event = mantra_data::EventKind::Reset {
        compartments: Vec::new(),
        assignment: None,
        steady_state: None,
    };
    events.insert(at, reset);
    for method in [
        GenericOdeSolverMethod::Tsit45Jet,
        GenericOdeSolverMethod::Vern7Jet,
    ] {
        let solver = GenericOdeSolverPolicy {
            first_order: method,
            ..GenericOdeSolverPolicy::default()
        };
        let (_, forward) = gradients(&plan, &population, None, solver);
        let route = Some(SubjectGradientRoute::CheckpointedAdjoint);
        let (_, adjoint) = gradients(&plan, &population, route, solver);
        assert_agree(&format!("{method:?}"), &adjoint, &forward, 1e-10);
    }
}

#[test]
fn the_explicit_adjoint_refuses_what_its_sweep_does_not_cover_by_name() {
    let solver = GenericOdeSolverPolicy {
        first_order: GenericOdeSolverMethod::Vern7Jet,
        ..GenericOdeSolverPolicy::default()
    };
    let plan = plan_of(&document("neural_covariate.model.json"));
    let error = PopulationPoint::new(
        &plan,
        Some(SubjectGradientRoute::CheckpointedAdjoint),
        solver,
    )
    .err()
    .expect("refused")
    .to_string();
    assert!(
        error.contains("checkpointed adjoint") && error.contains("not a generic_ode"),
        "{error}"
    );
}

#[test]
fn the_forward_route_is_the_central_difference_of_the_value_pass() {
    let plan = plan_of(&effect_input());
    let population = population("neural_covariate.events.json");
    let solver = GenericOdeSolverPolicy::default();
    let (_, analytic) = gradients(&plan, &population, None, solver);
    let basis = MovingBasis::for_omega(&plan).unwrap();
    let k = basis.latent_dimension();
    let subject = &population.subjects[0];
    let w = latent(k, 0);
    let value = |w: &[f64]| {
        let bound = mantra_engine::covariates::bind_subject_covariates(&plan, subject).unwrap();
        let at = bound.as_ref().unwrap_or(&plan);
        mantra_engine::observation_nll_at_eta(at, subject, &basis.eta(w), solver).unwrap()
            + 0.5 * w.iter().map(|v| v * v).sum::<f64>()
    };
    let offset = analytic[0].1.len() - k;
    for j in 0..k {
        let h = 1e-5;
        let (mut up, mut down) = (w.clone(), w.clone());
        up[j] += h;
        down[j] -= h;
        let difference = (value(&up) - value(&down)) / (2.0 * h);
        let got = analytic[0].1[offset + j];
        assert!(
            (difference - got).abs() <= 1e-6 * (1.0 + got.abs()),
            "w[{j}]: {got} vs {difference}"
        );
    }
}

/// The pass a posterior search takes at held shared parameters is the joint gradient's latent
/// block on a neural ODE, and is not offered where it would carry more columns or where nothing is
/// integrated.
#[test]
fn the_latent_pass_is_the_joint_gradients_latent_block_of_a_neural_ode() {
    let population = population("neural_hybrid_ode.events.json");
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        plan_of(&document("neural_hybrid_ode.model.json")),
        &population.declarations,
    )
    .unwrap();
    let mut solver = GenericOdeSolverPolicy::default();
    solver.tolerances.rtol = 1e-10;
    solver.tolerances.atol = 1e-12;
    let point = PopulationPoint::new(&plan, None, solver).unwrap();
    for (s, subject) in population.subjects.iter().take(4).enumerate() {
        let at = point.subject(subject).unwrap();
        assert!(at.has_latent_pass());
        let w = latent(point.basis().latent_dimension(), s);
        let joint = at
            .joint_gradient(&w, &mut SubjectGradientProgram::default())
            .unwrap();
        let (value, gradient) = at.latent_gradient(&w).unwrap();
        assert!(joint.latent_gradient.iter().any(|g| g.abs() > 1e-2));
        assert_agree(
            "latent pass",
            &[(value, gradient)],
            &[(joint.conditional_nll, joint.latent_gradient)],
            1e-6,
        );
    }
    let closed_form = plan_of(&document("neural_covariate.model.json"));
    let point = PopulationPoint::new(&closed_form, None, solver).unwrap();
    let covariates = self::population("neural_covariate.events.json");
    assert!(!point
        .subject(&covariates.subjects[0])
        .unwrap()
        .has_latent_pass());
}

/// Callers that ask a back end together get its answer or its refusal, never a pass of another
/// route in its place: with none installed each of them is refused, and none waits for the other.
#[test]
fn gradients_asked_of_a_back_end_that_is_not_there_are_refused_to_every_caller() {
    let plan = plan_of(&document("one_compartment_oral.model.json"));
    let population = population("one_compartment_oral.events.json");
    let solver = GenericOdeSolverPolicy::default();
    let point = PopulationPoint::new(&plan, None, solver).unwrap();
    let subject = &population.subjects[0];
    let at = point.subject(subject).unwrap();
    let w = vec![0.1; point.basis().latent_dimension()];
    let shared = SharedGradients::default();
    std::thread::scope(|scope| {
        let callers: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| point.gradients_among(&shared, &[(&at, subject, &w[..])])))
            .collect();
        for caller in callers {
            let error = caller.join().unwrap().unwrap_err().to_string();
            assert!(error.contains("no back end is installed"), "{error}");
        }
    });
    assert!(point.gradients_together(&[(&at, w)]).unwrap().is_none());
}

/// A route is reported under the name a request gives it.
#[test]
fn a_route_is_named_as_it_is_written() {
    for route in [
        SubjectGradientRoute::Forward,
        SubjectGradientRoute::NetworkReverse,
        SubjectGradientRoute::CheckpointedAdjoint,
    ] {
        assert_eq!(serde_json::to_value(route).unwrap(), json!(route.name()));
    }
}

/// Issue #494: a FREM subject's gradient has its covariates' density whichever pass the records'
/// term comes from, and its value is the value pass's. A route that left the term out would lose
/// the FREM block's coordinates, or their gradient.
#[test]
fn every_route_carries_a_frem_plan_s_covariates() {
    let plan = plan_of(&document("frem/one_compartment_oral_frem.model.json"));
    let population = population("frem/one_compartment_oral_frem.events.json");
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let forward = PopulationPoint::new(&plan, Some(SubjectGradientRoute::Forward), solver).unwrap();
    let w = vec![0.2; forward.basis().latent_dimension()];
    let block = plan.frem().unwrap().coordinate_dimension();
    for subject in &population.subjects {
        let at = forward.subject(subject).unwrap();
        let joint = at.joint_gradient(&w, &mut Default::default()).unwrap();
        let prior: f64 = 0.5 * w.iter().map(|w| w * w).sum::<f64>();
        let value = at.observation_value(&w).unwrap() + prior;
        assert!((joint.conditional_nll - value).abs() < 1e-10 * value.abs().max(1.0));
        let records = plan.fixed_parameter_ids.len()
            + plan.residual_parameter_count()
            + plan.omega_free_coordinate_entries().len();
        assert_eq!(joint.theta_gradient.len(), records + block);
        // S05 has neither covariate recorded, so the block has nothing to say of it.
        let of_block = &joint.theta_gradient[records..];
        if subject.subject.0 == "S05" {
            assert!(of_block.iter().all(|g| *g == 0.0), "{of_block:?}");
        } else {
            assert!(of_block.iter().any(|g| g.abs() > 1e-3), "{of_block:?}");
        }
        let (of_w, by_w) = at.latent_gradient(&w).unwrap();
        assert!((of_w - value).abs() < 1e-10 * value.abs().max(1.0));
        for (a, b) in by_w.iter().zip(&joint.latent_gradient) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} {b}");
        }
    }
}
