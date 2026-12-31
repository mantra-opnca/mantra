//! Issue #455: a fit under the declared contracted-adjoint gradient
//! (`OdeGradientRealization::ContractedAdjoint`) takes the forward realization's steps on the same
//! stepper, names its gradient, gives the same bytes at every thread count, and is refused by name
//! wherever the gradient would not be read.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::global_search::{CoordinateBox, CoordinateRange};
use mantra_fit::uncertainty::NetworkWeightTreatment;
use mantra_fit::{
    estimate_parameter_uncertainty, fit_with_optimizer, ConventionalTrustRegion, FitConfig,
    FitResult, GradientRealization, OptimizerKind, ParameterUncertaintyRequest, TrustRegionStep,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, LaplaceGradientBackend,
    MarginalApproximation, RuntimePolicy,
};
use mantra_types::{JointPassRealization, OdeGradientRealization};
use serde_json::Value;

/// The hybrid neural ODE on its first four subjects.
fn hybrid() -> (ExecutableModelPlan, SegmentedPopulation) {
    let read = |kind: &str| {
        std::fs::read(format!(
            "{}/../../fixtures/neural_hybrid_ode.{kind}.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let plan = load_model_package(&read("model"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut events: Value = serde_json::from_slice(&read("events")).unwrap();
    let mut kept: Vec<String> = Vec::new();
    events["records"].as_array_mut().unwrap().retain(|record| {
        let id = record["subject"].as_str().unwrap().to_string();
        if !kept.contains(&id) && kept.len() < 4 {
            kept.push(id.clone());
        }
        kept.contains(&id)
    });
    let events = load_event_document(&serde_json::to_vec(&events).unwrap()).unwrap();
    (plan, compile_event_document(&events.document).unwrap())
}

fn policy(ode_gradient: OdeGradientRealization) -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.higher_order = GenericOdeSolverMethod::Tsit45Jet;
    policy.execution.ode_gradient = ode_gradient;
    policy
}

fn config() -> FitConfig {
    FitConfig {
        max_iterations: 6,
        ..FitConfig::default()
    }
}

/// A result's bytes without what a clock is recorded in.
fn bytes(fit: &FitResult) -> String {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.retain(|key, _| !key.ends_with("wall_seconds"));
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(fit).unwrap();
    strip(&mut value);
    serde_json::to_string(&value).unwrap()
}

#[test]
fn the_contracted_fit_takes_the_forward_fits_steps_and_names_its_gradient() {
    let (plan, population) = hybrid();
    let run = |policy: &RuntimePolicy| {
        fit_with_optimizer(OptimizerKind::Lbfgs, &plan, &population, policy, &config()).unwrap()
    };
    let forward = run(&policy(OdeGradientRealization::Forward));
    let contracted = run(&policy(OdeGradientRealization::ContractedAdjoint));
    assert_eq!(
        forward.gradient_realization,
        Some(GradientRealization::NetworkForward)
    );
    assert!(forward.execution.is_none());
    assert_eq!(
        contracted.gradient_realization,
        Some(GradientRealization::ContractedAdjoint)
    );
    assert_eq!(
        contracted.execution.as_ref().map(|e| e.ode_gradient),
        Some(OdeGradientRealization::ContractedAdjoint)
    );
    assert!(forward.iterations.len() > 2);
    assert_eq!(forward.iterations.len(), contracted.iterations.len());
    for (a, b) in forward.iterations.iter().zip(&contracted.iterations) {
        assert!(
            (a.objective - b.objective).abs() < 1e-7 * a.objective.abs(),
            "{} {}",
            a.objective,
            b.objective
        );
    }
    assert!(contracted.objective < contracted.iterations[0].objective);
    for threads in [1, 2, 8] {
        let mut policy = policy(OdeGradientRealization::ContractedAdjoint);
        policy.num_threads = Some(threads);
        assert_eq!(bytes(&contracted), bytes(&run(&policy)), "{threads}");
    }
}

/// A plan whose states start at amounts of the parameters and the random effects (issue #480), on its
/// first three subjects: every optimizer that reads the declared derivatives takes the forward
/// realization's steps, `rtr` under its own step and under the conventional one.
#[test]
fn every_reader_takes_the_forward_fits_steps_from_declared_starts() {
    let read = |file: &str| {
        std::fs::read(format!(
            "{}/../../examples/models/friberg-myelosuppression/{file}.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap()
    };
    let plan = load_model_package(&read("model"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(plan.declares_state_values());
    let events = load_event_document(&read("events")).unwrap();
    let mut population = compile_event_document(&events.document).unwrap();
    population.subjects.truncate(3);
    let short = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let bounds = plan
        .chart_coordinates(&plan.theta_blocks())
        .into_iter()
        .map(|coordinate| CoordinateBox {
            target: coordinate.target,
            range: CoordinateRange::chart_offset(-3.0, 3.0),
            scale: None,
        })
        .collect();
    let conventional = FitConfig {
        trust_region_step: TrustRegionStep::Conventional(ConventionalTrustRegion {
            bounds,
            scales: Vec::new(),
        }),
        ..short.clone()
    };
    for (optimizer, config) in [
        (OptimizerKind::Bfgs, &short),
        (OptimizerKind::Lbfgs, &short),
        (OptimizerKind::Rbfgs, &short),
        (OptimizerKind::Rtr, &short),
        (OptimizerKind::Rtr, &conventional),
    ] {
        let run = |ode_gradient| {
            let mut policy = policy(ode_gradient);
            policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
            fit_with_optimizer(optimizer, &plan, &population, &policy, config).unwrap()
        };
        let forward = run(OdeGradientRealization::Forward);
        let contracted = run(OdeGradientRealization::ContractedAdjoint);
        let label = &contracted.optimizer;
        assert_eq!(
            contracted.execution.as_ref().map(|e| e.ode_gradient),
            Some(OdeGradientRealization::ContractedAdjoint),
            "{label}"
        );
        assert!(
            contracted.objective < contracted.iterations[0].objective,
            "{label}"
        );
        assert_eq!(
            forward.iterations.len(),
            contracted.iterations.len(),
            "{label}"
        );
        for (a, b) in forward.iterations.iter().zip(&contracted.iterations) {
            assert!(
                (a.objective - b.objective).abs() < 1e-7 * a.objective.abs(),
                "{label}: {} {}",
                a.objective,
                b.objective
            );
        }
    }
}

#[test]
fn a_fit_that_would_not_read_the_contracted_gradient_is_refused_by_name() {
    let (plan, population) = hybrid();
    let contracted = policy(OdeGradientRealization::ContractedAdjoint);
    let refusal = |optimizer, policy: &RuntimePolicy, config: &FitConfig| {
        let error = fit_with_optimizer(optimizer, &plan, &population, policy, config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("contracted_adjoint"), "{error}");
        error
    };
    for optimizer in [
        OptimizerKind::NaturalGradient,
        OptimizerKind::Saem,
        OptimizerKind::Variational,
    ] {
        let error = refusal(optimizer, &contracted, &config());
        assert!(
            error.contains("only bfgs, lbfgs and rbfgs, which"),
            "{error}"
        );
    }
    let other = FitConfig {
        marginal_approximation: MarginalApproximation::LaplaceExpectedCurvatureContinuous,
        ..config()
    };
    let error = refusal(OptimizerKind::Lbfgs, &contracted, &other);
    assert!(error.contains("not LaplaceContinuous"), "{error}");
    let changed = |change: &dyn Fn(&mut RuntimePolicy)| {
        let mut policy = contracted.clone();
        change(&mut policy);
        refusal(OptimizerKind::Lbfgs, &policy, &config())
    };
    let error =
        changed(&|p| p.laplace_gradient_backend = LaplaceGradientBackend::FullImplicitClosure);
    assert!(error.contains("full implicit closure"), "{error}");
    let error = changed(&|p| p.execution.joint_pass = JointPassRealization::Factored);
    assert!(error.contains("factored joint pass"), "{error}");
    let error = changed(&|p| p.generic_ode_solver.higher_order = GenericOdeSolverMethod::Bdf);
    assert!(error.contains("higher-order method is Bdf"), "{error}");
}

/// `network_weights: included` reads the contracted adjoint's Hessian where the fit declares it: the
/// closure's matrix on the same stepper. The default report, conditional on the weights, keeps its bytes.
#[test]
fn a_report_that_includes_the_weights_reads_the_declared_hessian() {
    let (plan, population) = hybrid();
    let package = load_model_package(
        &std::fs::read(format!(
            "{}/../../fixtures/neural_hybrid_ode.model.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap()
    .package;
    let mut contracted = policy(OdeGradientRealization::ContractedAdjoint);
    contracted.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
    let mut forward = contracted.clone();
    forward.execution.ode_gradient = OdeGradientRealization::Forward;
    let fit = fit_with_optimizer(
        OptimizerKind::Lbfgs,
        &plan,
        &population,
        &contracted,
        &config(),
    )
    .unwrap();
    let report = |policy: &RuntimePolicy, network_weights| {
        estimate_parameter_uncertainty(
            &package,
            &fit,
            &population,
            policy,
            &ParameterUncertaintyRequest {
                network_weights,
                ..ParameterUncertaintyRequest::default()
            },
        )
        .unwrap()
    };
    let metric = |policy: &RuntimePolicy, weights| {
        let report = report(policy, weights);
        assert_eq!(
            report.conditional_on_network_weights.is_some(),
            weights == NetworkWeightTreatment::Conditional
        );
        report.metric_spectrum.unregularized_values.concat()
    };
    let ours = metric(&contracted, NetworkWeightTreatment::Included);
    let closure = metric(&forward, NetworkWeightTreatment::Included);
    assert_eq!(ours.len(), closure.len());
    let weights: usize = package.scientific_model.networks[0].parameters().len();
    assert!(
        ours.len() > weights * weights,
        "the weights are coordinates"
    );
    let largest = closure.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    for (a, b) in ours.iter().zip(&closure) {
        assert!((a - b).abs() < 1e-9 * largest, "{a} {b}");
    }
    assert_ne!(ours, closure, "the two routes are the same numbers' bits");
    assert_eq!(
        metric(&contracted, NetworkWeightTreatment::Conditional),
        metric(&forward, NetworkWeightTreatment::Conditional)
    );
}

/// `rtr` steps on the declared Hessian: the closure's steps on the same stepper.
#[test]
fn a_trust_region_steps_on_the_declared_hessian() {
    let (plan, population) = hybrid();
    let run = |ode_gradient, threads| {
        let mut policy = policy(ode_gradient);
        policy.generic_ode_solver.second_order = GenericOdeSolverMethod::Tsit45Jet;
        policy.num_threads = threads;
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config()).unwrap()
    };
    let forward = run(OdeGradientRealization::Forward, None);
    let contracted = run(OdeGradientRealization::ContractedAdjoint, None);
    assert_eq!(
        contracted.gradient_realization,
        Some(GradientRealization::ContractedAdjoint)
    );
    assert!(forward.iterations.len() > 2);
    assert_eq!(forward.iterations.len(), contracted.iterations.len());
    for (a, b) in forward.iterations.iter().zip(&contracted.iterations) {
        assert!(
            (a.objective - b.objective).abs() < 1e-7 * a.objective.abs(),
            "{} {}",
            a.objective,
            b.objective
        );
    }
    let one = run(OdeGradientRealization::ContractedAdjoint, Some(1));
    assert_eq!(bytes(&contracted), bytes(&one));
}

/// Under `--laplace-gradient-backend implicit-adjoint` the inner solves read the Hessian by its
/// products (issue #58): the steps are the formed Hessian's to the asymmetry the forming takes off,
/// at every thread count the same bytes. Fails for a product in the operator's own coordinate order
/// (residual before Omega), and for a backend that is asked for and not read.
#[test]
fn a_trust_region_steps_on_the_hessian_s_products() {
    let (plan, population) = hybrid();
    let run = |backend, threads| {
        let mut policy = policy(OdeGradientRealization::ContractedAdjoint);
        policy.laplace_gradient_backend = backend;
        policy.num_threads = Some(threads);
        fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy, &config()).unwrap()
    };
    let formed = run(LaplaceGradientBackend::Auto, 4);
    let products = run(LaplaceGradientBackend::ImplicitAdjoint, 4);
    assert!(formed.iterations.len() > 2);
    assert_eq!(formed.iterations.len(), products.iterations.len());
    for (a, b) in formed.iterations.iter().zip(&products.iterations) {
        assert!(
            (a.objective - b.objective).abs() < 1e-7 * a.objective.abs(),
            "{} {}",
            a.objective,
            b.objective
        );
    }
    assert_ne!(
        formed.objective.to_bits(),
        products.objective.to_bits(),
        "the products were not read"
    );
    assert_eq!(
        bytes(&products),
        bytes(&run(LaplaceGradientBackend::ImplicitAdjoint, 1))
    );
}
