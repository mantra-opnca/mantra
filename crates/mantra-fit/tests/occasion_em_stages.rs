//! Issue #308: the EM stages and the importance evaluation on a plan with occasion effects.
//!
//! The first fixture is linear and Gaussian: `y = A_i + integral (B_i + kappa(t)) dt + e`, one
//! slope deviation per occasion, so its marginal likelihood is a normal density written out here,
//! `N(X theta, Z D Z' + sigma^2 I)`, apart from every production path. Its last subject has fewer
//! occasions than the rest.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
};
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_iterative_two_stage, fit_saem,
    fit_with_optimizer, FitConfig, ImportanceEmPolicy, ImportanceSamplingPolicy,
    IterativeTwoStagePolicy, OptimizerKind, PopulationObjective, SaemPolicy,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::math;
use serde_json::{json, Value};

#[path = "support/occasion_kernel_recovery.rs"]
mod kernels;
#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{root, Normals, LMM_MODEL};

const TIMES: [f64; 7] = [0.5, 1.5, 2.5, 4.0, 5.5, 7.0, 8.5];
/// The records that declare each occasion.
const OCCASIONS: [f64; 3] = [0.0, 3.0, 6.0];
/// Where the engine switches to its effects: the first observation of the occasion, since a series
/// record executes nothing (`occasions::lower_for_execution`).
const SWITCHES: [f64; 3] = [0.0, 4.0, 7.0];

struct Subject {
    occasions: usize,
    y: Vec<f64>,
}

/// The time a subject has spent in `occasion` by `t`.
fn spent(occasions: usize, occasion: usize, t: f64) -> f64 {
    if occasion >= occasions {
        return 0.0;
    }
    let end = if occasion + 1 < occasions {
        SWITCHES[occasion + 1]
    } else {
        f64::INFINITY
    };
    (t.min(end) - SWITCHES[occasion]).max(0.0)
}

fn data(n: usize) -> (Vec<Subject>, SegmentedPopulation) {
    data_of(n, |i| if i + 1 == n { 2 } else { 3 })
}

/// `n` subjects, the `i`th with `occasions_of(i)` occasions.
fn data_of(n: usize, occasions_of: impl Fn(usize) -> usize) -> (Vec<Subject>, SegmentedPopulation) {
    let mut z = Normals(308);
    let (mut records, mut subjects, mut row) = (Vec::new(), Vec::new(), 0);
    for i in 0..n {
        let occasions = occasions_of(i);
        let (a, b) = (10.0 + z.next(), 0.5 + 0.2 * z.next());
        let kappa: Vec<f64> = (0..3).map(|_| 0.4 * z.next()).collect();
        let id = format!("s{i:03}");
        for (k, start) in OCCASIONS.iter().enumerate().take(occasions) {
            records.push(
                json!({"subject": id, "time": start, "order": 1, "source_row": row,
                "kind": "series_event", "series": "period", "value": format!("{}", k + 1)}),
            );
            row += 1;
        }
        let mut y = Vec::new();
        for &t in &TIMES {
            let slope: f64 = (0..3).map(|k| kappa[k] * spent(occasions, k, t)).sum();
            let value = a + b * t + slope + 0.3 * z.next();
            y.push(value);
            records.push(
                json!({"subject": id, "time": t, "order": null, "source_row": row,
                "kind": "observation", "value": value}),
            );
            row += 1;
        }
        subjects.push(Subject { occasions, y });
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "period", "value": {"type": "categorical", "levels": ["1", "2", "3"]},
                    "missingness": {"policy": "forbidden"}}],
        "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (subjects, compile_event_document(&events.document).unwrap())
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn plan() -> ExecutableModelPlan {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_B"], "covariance": [[0.09]],
        "level": {"occasion": {"trigger": {"kind": "series_change", "series": "period"},
                  "sharing": {"mode": "independent"}, "before_first_boundary": "reject"}}}));
    model["individual_parameters"][1]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "random_effect", "id": "KAPPA_B"}));
    compile(&document)
}

/// `-ln p(y)` of the fixture at `model`, written out as a normal density.
fn exact(model: &ScientificModel, subjects: &[Subject]) -> f64 {
    let value = |id: &str| {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    };
    let block = |id: &str| {
        let found = model.random_effects.iter().find(|b| b.id.0 == id).unwrap();
        found.covariance.clone()
    };
    let (a, b, s2) = (value("A"), value("B"), value("SIGMA_ADD").powi(2));
    let (omega, pi) = (block("IIV"), block("IOV")[0][0]);
    let n = TIMES.len();
    let mut total = 0.0;
    for subject in subjects {
        let mut v = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let (s, t) = (TIMES[i], TIMES[j]);
                v[i][j] = omega[0][0] + omega[0][1] * (s + t) + omega[1][1] * s * t;
                for k in 0..3 {
                    v[i][j] += pi * spent(subject.occasions, k, s) * spent(subject.occasions, k, t);
                }
            }
            v[i][i] += s2;
        }
        // Gaussian elimination: the pivots give the determinant, the reduced residual the form.
        let mut r: Vec<f64> = (0..n).map(|i| subject.y[i] - a - b * TIMES[i]).collect();
        for i in 0..n {
            let pivot = v[i][i];
            total += 0.5 * (math::ln(2.0 * std::f64::consts::PI * pivot) + r[i] * r[i] / pivot);
            for j in i + 1..n {
                let factor = v[j][i] / pivot;
                let above = v[i].clone();
                for (entry, above) in v[j].iter_mut().zip(&above).skip(i) {
                    *entry -= factor * above;
                }
                r[j] -= factor * r[i];
            }
        }
    }
    total
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn config(objective: PopulationObjective) -> FitConfig {
    FitConfig {
        population_objective: objective,
        max_iterations: 60,
        ..FitConfig::default()
    }
}

fn two_stage(iterations: usize) -> FitConfig {
    FitConfig {
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        max_iterations: iterations,
        ..config(PopulationObjective::IterativeTwoStageGaussian)
    }
}

fn optimum(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> mantra_model::ScientificModel {
    match mantra_fit::fit_any(
        OptimizerKind::Rtr,
        plan,
        population,
        &policy(4),
        &FitConfig {
            max_iterations: 100,
            gradient_tolerance: 1e-7,
            ..FitConfig::default()
        },
        &Default::default(),
    )
    .unwrap()
    {
        mantra_fit::AnyFitResult::Occasion(fit) => fit.model.clone(),
        _ => panic!("an occasion fit"),
    }
}

fn variational(schedule: mantra_fit::VariationalSchedule) -> FitConfig {
    FitConfig {
        variational: Some(mantra_fit::VariationalPolicy {
            schedule,
            iterations: 400,
            draws: 40,
            gradient_tolerance: 1e-4,
            ..mantra_fit::VariationalPolicy::default()
        }),
        ..config(PopulationObjective::GaussianVariationalBound)
    }
}

/// Issue #494: with a linear-Gaussian likelihood each subject's posterior is Gaussian, so the
/// structured bound is the marginal and its minimum the exact optimum, on an occasion plan and
/// under either way of moving the population. A start or an Omega step that took the replicas'
/// basis for the plan's lower factor would leave the posteriors of the later occasions wrong and
/// the bound above the marginal.
#[test]
fn the_variational_bound_reaches_the_exact_optimum_with_occasion_effects() {
    use mantra_fit::variational::PopulationOptimizer;
    use mantra_fit::{fit_variational, VariationalSchedule};
    let (subjects, population) = data(24);
    let plan = plan();
    let best = exact(&optimum(&plan, &population), &subjects);
    for schedule in [
        VariationalSchedule::Profiled { posterior_steps: 4 },
        VariationalSchedule::Alternating {
            posterior_steps: 4,
            population_steps: 1,
            population_optimizer: PopulationOptimizer::Lbfgs,
            closed_form: true,
        },
    ] {
        let fit = fit_variational(&plan, &population, &policy(4), &variational(schedule)).unwrap();
        let excess = exact(&fit.model, &subjects) - best;
        // The run's own draws have the noise's first two moments, so this one has no Monte Carlo
        // error where the observation term is quadratic.
        let gap = fit.training_objective.unwrap() - exact(&fit.model, &subjects);
        let closing = fit.objective.unwrap() - exact(&fit.model, &subjects);
        assert!(closing.abs() < 4.0 * fit.objective_standard_error.unwrap());
        eprintln!(
            "{:?}: {excess:.2e} above, bound gap {gap:.2e}, {:?}",
            fit.rules.schedule, fit.stop
        );
        assert!((-1e-6..1e-3).contains(&excess), "{:?}: {excess}", fit.stop);
        assert!(gap.abs() < 1e-4, "the bound is {gap} from the marginal");
        // The package's own form, coordinates and names.
        assert_eq!(fit.model.random_effects.len(), 2);
        assert!(fit.single_level_form.is_some());
        assert_eq!(
            fit.parameters,
            mantra_information::theta_parameter_names(&plan)
        );
        // A subject without a third occasion keeps the prior of the effect it does not have.
        let last = &fit.posteriors.last().unwrap();
        let absent = last.mean.len() - 1;
        assert!(last.mean[absent].abs() < 1e-3, "{:?}", last.mean);
        assert!((last.covariance[absent][absent] - 1.0).abs() < 1e-3);
    }
}

/// The marginal optimum is a fixed point of the stage's exact M-step only where the copies of one
/// occasion block share their covariance and a subject's absent occasion adds its prior alone.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_exact_optimum_is_the_moment_steps_fixed_point() {
    let (subjects, population) = data(80);
    let plan = plan();
    let best = optimum(&plan, &population);
    let start = plan.with_model_values(best.clone()).unwrap();
    let moved = fit_iterative_two_stage(&start, &population, &policy(4), &two_stage(1)).unwrap();
    let change = moved.iterations[0].chart_change.expect("an iteration");
    assert!(change < 1e-4, "the optimum moved by {change}");
    // The stage's own Laplace value is exact here, and is the occasion plan's.
    let value = moved.iterations[0].laplace_objective;
    let direct = exact(&best, &subjects);
    assert!((value - direct).abs() < 1e-4 * direct, "{value} {direct}");
    // The result is in the package's own form.
    assert_eq!(moved.model.random_effects.len(), 2);
    assert!(moved.single_level_form.is_some());
    plan.with_model_values(moved.model).unwrap();

    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(60)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    assert!((-1e-3..0.1).contains(&excess), "it ends {excess} above");
}

#[test]
fn the_importance_evaluation_is_the_exact_likelihood() {
    let (subjects, population) = data(30);
    let plan = plan();
    let request = FitConfig {
        importance_sampling: Some(ImportanceSamplingPolicy {
            draws: 400,
            ..ImportanceSamplingPolicy::default()
        }),
        ..config(PopulationObjective::ImportanceSamplingContinuous)
    };
    let found = evaluate_importance_sampling(&plan, &population, &policy(4), &request).unwrap();
    let direct = exact(&plan.model, &subjects);
    let (value, error) = (found.objective, found.standard_error);
    assert!(
        (value - direct).abs() < 4.0 * error + 1e-5 * direct.abs(),
        "{value} (se {error}) against {direct}"
    );
    assert_eq!(found.model, plan.model);
}

/// Issue #494: a prior names the package's blocks, which the single-level form does not have. With an
/// inverse-Wishart on each level and a scalar prior the exact M-step's fixed point is the structured
/// fitter's posterior mode. Fails if the occasion block's prior is dropped or counted once per
/// occasion, if its copies are not all counted as draws, or if a level reads the other's prior.
/// Issue #494: where no subject has a second occasion the effect has one copy, and a sum of one
/// term is not in the grammar: every stage failed.
#[test]
fn a_population_with_one_occasion_each_is_evaluated() {
    let (subjects, population) = data_of(12, |_| 1);
    let plan = plan();
    let request = FitConfig {
        importance_sampling: Some(ImportanceSamplingPolicy {
            draws: 400,
            ..ImportanceSamplingPolicy::default()
        }),
        ..config(PopulationObjective::ImportanceSamplingContinuous)
    };
    let found = evaluate_importance_sampling(&plan, &population, &policy(4), &request).unwrap();
    let direct = exact(&plan.model, &subjects);
    let (value, error) = (found.objective, found.standard_error);
    assert!(
        (value - direct).abs() < 4.0 * error + 1e-5 * direct.abs(),
        "{value} (se {error}) against {direct}"
    );
}

#[test]
fn a_prior_on_each_level_has_the_structured_fitters_mode_as_its_fixed_point() {
    let (_, population) = data(24);
    let plan = plan();
    let prior: mantra_fit::population_prior::PopulationPriorDocument =
        serde_json::from_value(json!({
            "schema_version": "mantra.population-prior/v1alpha1",
            "factors": [
                {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_A", "ETA_B"],
                 "input": {"convention": "mode", "matrix": [[0.4, 0.0], [0.0, 0.05]], "df": 20.0}},
                {"kind": "inverse_wishart", "block": "IOV", "effects": ["KAPPA_B"],
                 "input": {"convention": "mode", "matrix": [[0.4]], "df": 30.0}},
                {"kind": "scalar", "parameter": "A", "measure": "natural",
                 "family": {"kind": "normal", "mean": 9.0, "dispersion": {"sd": 0.05}}}
            ]
        }))
        .unwrap();
    let with = |config: FitConfig| FitConfig {
        population_prior: Some(Box::new(prior.clone())),
        ..config
    };
    let marginal = with(FitConfig {
        max_iterations: 100,
        gradient_tolerance: 1e-7,
        ..FitConfig::default()
    });
    let fit = |config: &FitConfig| {
        let settings = &Default::default();
        match mantra_fit::fit_any(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy(4),
            config,
            settings,
        ) {
            Ok(mantra_fit::AnyFitResult::Occasion(fit)) => fit.model.clone(),
            other => panic!("an occasion fit: {:?}", other.err()),
        }
    };
    let mode = fit(&marginal);
    let start = plan.with_model_values(mode.clone()).unwrap();
    let step = |config: &FitConfig| {
        let moved = fit_iterative_two_stage(&start, &population, &policy(4), config).unwrap();
        moved.iterations[0].chart_change.expect("an iteration")
    };
    let change = step(&with(two_stage(1)));
    assert!(change < 1e-4, "the posterior mode moved by {change}");
    // The prior is what holds it there: the likelihood's own step leaves it.
    assert!(step(&two_stage(1)) > 1e-2);
    // Every evaluator of the form reads the same prior value.
    let evaluated = mantra_fit::evaluate_importance_sampling(
        &start,
        &population,
        &policy(4),
        &with(config(PopulationObjective::ImportanceSamplingContinuous)),
    )
    .unwrap();
    let record = evaluated.population_prior.unwrap();
    let direct =
        mantra_fit::population_prior::population_prior_term_at_plan(&prior, &start).unwrap();
    assert!(
        (record.components.population_prior - direct.value).abs()
            < 1e-10 * direct.value.abs().max(1.0)
    );
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_reach_the_exact_optimum() {
    let (subjects, population) = data(80);
    let plan = plan();
    let direct = exact(&optimum(&plan, &population), &subjects);
    // Sixteen chains, because two are too noisy for the limit below: with two, eight seeds ended
    // 0.18 to 0.49 above the optimum, 0.33 on average, and the average of their estimates 0.05
    // above it, where noise alone leaves 0.33 / 8 = 0.04.
    let saem = FitConfig {
        saem: Some(SaemPolicy {
            chains: 16,
            adaptation_iterations: 50,
            burn_in_iterations: 150,
            accumulation_iterations: 300,
            ..SaemPolicy::default()
        }),
        ..config(PopulationObjective::StochasticApproximationEm)
    };
    let fit = fit_saem(&plan, &population, &policy(8), &saem).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("SAEM {excess} {:?}", fit.stop);
    assert!((-1e-3..0.15).contains(&excess), "SAEM ends {excess} above");

    let importance = FitConfig {
        importance_em: Some(ImportanceEmPolicy::default()),
        ..config(PopulationObjective::ImportanceSamplingEm)
    };
    let fit = fit_importance_em(&plan, &population, &policy(8), &importance).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("importance EM {excess} {:?}", fit.stop);
    assert!((-1e-3..0.15).contains(&excess), "it ends {excess} above");
}

/// A closed-form kernel, a dose carried across occasions and an occasion key that comes back
/// (tablet, solution, tablet): the lowered plan is the occasion plan's Laplace value.
#[test]
fn a_pooled_occasion_plan_keeps_its_laplace_value() {
    let read = |path: &str| std::fs::read(root().join("fixtures").join(path)).unwrap();
    let plan = load_model_package(&read("one_compartment_oral_iov_formulation.model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(&read("one_compartment_oral_iov.events.json")).unwrap();
    let mut population = compile_event_document(&events.document).unwrap();
    // The lowered block's variances need more subjects than the fixture's.
    let own = population.subjects.clone();
    for copy in 1..4 {
        for subject in &own {
            let mut subject = subject.clone();
            subject.subject.0 = format!("{}-{copy}", subject.subject.0);
            for record in &mut subject.events {
                record.subject = subject.subject.clone();
            }
            population.total_records += subject.events.len();
            population.subjects.push(subject);
        }
    }
    let tight = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..policy(1)
    };
    let found = fit_iterative_two_stage(&plan, &population, &tight, &two_stage(1)).unwrap();
    let direct = evaluate_population_occasion_aware(
        &plan,
        &population,
        &OccasionPopulationSettings {
            treatment: OccasionPopulationTreatment::JointLaplace,
            tolerance: 1e-9,
            max_iterations: 100,
            generic_ode_solver: Default::default(),
            population_carry_over_budget: None,
        },
    )
    .unwrap()
    .objective
    .unwrap();
    let value = found.iterations[0].laplace_objective;
    assert!((value - direct).abs() < 1e-7, "{value} against {direct}");
}

/// Lumped occasion effects (#183) are the same law declared by hand, evaluated by the engine's own
/// occasion schedule: on every closed-form kernel the two plans take the same EM steps.
#[test]
fn a_lumped_plan_and_an_occasion_plan_take_the_same_steps() {
    use kernels::{Kernel, Mode};
    for kernel in Kernel::ALL {
        let population = kernels::population(kernel, kernels::SEED, 6);
        let fit = |mode| {
            let start = kernels::start_of(kernel);
            let mut model = kernel.model(&start, 0.2, 2.0 * kernel.sigma(), mode);
            if matches!(mode, Mode::Lumped) {
                // An occasion effect is independent of the subject's, which the lumped fixture's
                // one full block would fit a covariance to.
                let block = &mut model["scientific_model"]["random_effects"][0];
                let effects = block["effects"].as_array().unwrap().clone();
                block["structure"] = json!({"kind": "block_diagonal",
                    "blocks": effects.iter().map(|e| json!([e])).collect::<Vec<_>>()});
            }
            let plan = kernels::plan(&model);
            fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(4)).unwrap()
        };
        let (occasion, lumped) = (fit(Mode::Occasion), fit(Mode::Lumped));
        assert!(occasion.single_level_form.is_some() && lumped.single_level_form.is_none());
        let steps = |r: &mantra_fit::IterativeTwoStageFitResult| -> Vec<f64> {
            r.iterations.iter().map(|i| i.laplace_objective).collect()
        };
        for (a, b) in steps(&occasion).iter().zip(&steps(&lumped)) {
            assert!(
                (a - b).abs() < 1e-6 * a.abs().max(1.0),
                "{}: {a} {b}",
                kernel.label()
            );
        }
        let pi = kernels::variance(&occasion.model, "IOV");
        let tied = lumped.model.random_effects[0].covariance[1][1];
        assert!(
            (pi - tied).abs() < 1e-6 * tied,
            "{}: {pi} {tied}",
            kernel.label()
        );
    }
}

/// With model event rules an occasion plan of a closed form is integrated, while its single-level
/// form runs the rules on the kernel (issue #332): the two agree to the solver's error, and the
/// stage takes the steps of the lumped plan declared by hand.
#[test]
fn an_occasion_plan_with_rules_takes_the_lumped_plans_steps() {
    use kernels::{Kernel, Mode};
    let kernel = Kernel::MichaelisMenten;
    let population = kernels::population(kernel, kernels::SEED, 6);
    let fit = |mode| {
        let mut model = kernel.model(&kernels::start_of(kernel), 0.2, 2.0 * kernel.sigma(), mode);
        let science = &mut model["scientific_model"];
        if matches!(mode, Mode::Lumped) {
            let block = &mut science["random_effects"][0];
            let effects = block["effects"].as_array().unwrap().clone();
            block["structure"] = json!({"kind": "block_diagonal",
                "blocks": effects.iter().map(|e| json!([e])).collect::<Vec<_>>()});
        }
        science["model_events"] = json!([{"id": "extra", "trigger": {"kind": "state_start"},
            "events": [{"delay": {"source": "literal", "value": 3.217}, "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": "iv",
                                   "amount": {"source": "literal", "value": 40.0}}}]}]);
        let plan = kernels::plan(&model);
        assert_eq!(
            matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_)),
            matches!(mode, Mode::Occasion)
        );
        fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(3)).unwrap()
    };
    let (occasion, lumped) = (fit(Mode::Occasion), fit(Mode::Lumped));
    assert!(occasion.single_level_form.is_some() && lumped.single_level_form.is_none());
    assert_eq!(occasion.iterations.len(), lumped.iterations.len());
    for (a, b) in occasion.iterations.iter().zip(&lumped.iterations) {
        let (a, b) = (a.laplace_objective, b.laplace_objective);
        assert!((a - b).abs() < 1e-6 * a.abs().max(1.0), "{a} {b}");
    }
}

/// A sampler's target on lumped occasion effects is the model written out: two compartments solved
/// by RK4 with each occasion's own clearance. The gradient is the target's own derivative, so an
/// effect read in another occasion shows in both.
#[test]
fn a_samplers_target_reads_each_lumped_effect_in_its_own_occasion() {
    use kernels::{Kernel, Mode};
    let kernel = Kernel::Mammillary;
    let population = kernels::population(kernel, kernels::SEED, 4);
    let start = kernels::start_of(kernel);
    let mut model = kernel.model(&start, 0.2, 2.0 * kernel.sigma(), Mode::Lumped);
    let block = &mut model["scientific_model"]["random_effects"][0];
    let id = block["id"].as_str().unwrap().to_string();
    let effects = block["effects"].as_array().unwrap().clone();
    block["structure"] = json!({"kind": "block_diagonal",
        "blocks": effects.iter().map(|e| json!([e])).collect::<Vec<_>>()});
    let plan = kernels::plan(&model);
    let mut factors: Vec<Value> = plan
        .model
        .parameters
        .iter()
        .map(|p| {
            json!({"kind": "scalar", "parameter": p.id.0, "measure": "chart",
                "chart": "log_positive",
                "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 3.0}}})
        })
        .collect();
    // The occasions' copies share the first one's variance and take no factor of their own.
    for effect in &effects[..2] {
        factors.push(
            json!({"kind": "inverse_wishart", "block": id, "effects": [effect],
            "input": {"convention": "mode", "matrix": [[0.06]], "df": 6.0}}),
        );
    }
    let prior = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": factors}))
    .unwrap();
    let policy = RuntimePolicy::default();
    let target = mantra_fit::posterior_sampling::PosteriorTarget::new(
        &plan,
        &population,
        &policy,
        &prior,
        "nuts",
    )
    .unwrap();
    let (first, width) = (target.population_dimension(), target.latent_dimension());
    // The two free effects have a column each. Each of the two copies has the source's row in two
    // columns of its own, whose first is zero because the source does not vary with the subject's
    // effect.
    let column = [0, 1, 3, 5];
    assert_eq!((width, effects.len()), (6, column.len()));
    let mut state = target.start().unwrap();
    for (i, z) in state[first..].iter_mut().enumerate() {
        *z = 0.9 - 0.37 * ((i * 5) % 7) as f64;
    }
    let sd: Vec<f64> = (0..column.len()).map(|j| plan.omega[j][j].sqrt()).collect();
    let sigma = kernels::parameter(&plan.model, "SIGMA");
    let mut exact = 0.0;
    for (i, subject) in population.subjects.iter().enumerate() {
        let eta: Vec<f64> = (0..column.len())
            .map(|j| sd[j] * state[first + i * width + column[j]])
            .collect();
        let (mut amounts, mut last, mut occasion) = (vec![0.0; kernel.state_width()], 0.0, 0);
        for record in &subject.events {
            let multiplier = |k: usize| math::exp(eta[0] + eta[k]);
            let read = if record.time > last {
                kernel.concentration(
                    &start,
                    multiplier(occasion),
                    &mut amounts,
                    record.time - last,
                )
            } else {
                0.0
            };
            last = record.time;
            match &record.event {
                mantra_data::EventKind::Dose { .. } => {
                    occasion += 1;
                    amounts[0] += kernels::DOSE;
                }
                mantra_data::EventKind::Observation { value } => {
                    let r = (value - read) / sigma;
                    exact +=
                        0.5 * r * r + math::ln(sigma) + 0.5 * math::ln(2.0 * std::f64::consts::PI);
                }
                other => panic!("{other:?}"),
            }
        }
    }
    let found = target.potential_with_gradient(&state).unwrap();
    assert!(
        (found.parts.likelihood - exact).abs() < 1e-7 * exact.abs(),
        "{} against {exact}",
        found.parts.likelihood
    );
    for (i, slope) in found.gradient.iter().enumerate() {
        let at = |h: f64| {
            let mut y = state.clone();
            y[i] += h;
            target.potential(&y).unwrap().total()
        };
        let difference = (at(1e-5) - at(-1e-5)) / 2e-5;
        assert!(
            (difference - slope).abs() < 1e-5 * (1.0 + slope.abs()),
            "coordinate {i}: {difference} against {slope}"
        );
    }
}

#[test]
fn the_stages_are_thread_invariant() {
    let (_, population) = data(9);
    let plan = plan();
    let saem = FitConfig {
        saem: Some(SaemPolicy {
            adaptation_iterations: 2,
            burn_in_iterations: 4,
            accumulation_iterations: 4,
            ..SaemPolicy::default()
        }),
        ..config(PopulationObjective::StochasticApproximationEm)
    };
    let run = |threads: usize| {
        let fit = fit_saem(&plan, &population, &policy(threads), &saem).unwrap();
        serde_json::to_string(&fit.model).unwrap()
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

#[test]
fn a_marginal_single_level_entry_still_refuses_an_occasion_plan() {
    let (_, population) = data(4);
    let error = fit_with_optimizer(
        OptimizerKind::Rtr,
        &plan(),
        &population,
        &policy(1),
        &FitConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fits single-level plans"), "{error}");
}

/// Issue #494: both samplers on an occasion plan give the posterior its written-out density has.
/// The occasion variance and the residual SD are free, so their posterior is a two-dimensional
/// quadrature of the exact marginal likelihood under the declared prior: a copy of an occasion
/// effect with a covariance of its own, or a prior bound to another coordinate, moves it.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_samplers_give_the_exact_posterior_in_the_packages_own_coordinates() {
    use mantra_fit::posterior_sampling::{fit_posterior_sampling, PosteriorSamplingPolicy};
    use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
    use mantra_model::SemanticId;
    let (subjects, population) = data(12);
    let free = plan();
    let id = |s: &str| SemanticId(s.into());
    let request = HeldParameterRequest::new(vec![
        HeldTarget::Parameter { id: id("A") },
        HeldTarget::Parameter { id: id("B") },
        HeldTarget::RandomEffectGroup {
            block: id("IIV"),
            effects: vec![id("ETA_A"), id("ETA_B")],
        },
    ]);
    let held = resolve_held_parameters(&free.model, &request).unwrap();
    let plan = free.with_held_parameters(&held).unwrap();

    let (centre, spread) = (math::ln(0.3), 0.5);
    let (mode, df) = (0.09, 6.0);
    let prior = json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": [
        {"kind": "scalar", "parameter": "SIGMA_ADD", "measure": "chart", "chart": "log_positive",
         "family": {"kind": "normal", "mean": centre, "dispersion": {"sd": spread}}},
        {"kind": "inverse_wishart", "block": "IOV", "effects": ["KAPPA_B"],
         "input": {"convention": "mode", "matrix": [[mode]], "df": df}}]});

    // The posterior of s = ln sigma and c = ln sd(kappa) on a grid. The inverse-Wishart density of
    // the variance v is v^-(df/2 + 1) exp(-psi / 2v) with its mode at psi / (df + 2), and
    // dv = 2 v dc.
    let psi = mode * (df + 2.0);
    let grid: Vec<(f64, f64, f64)> = (0..61)
        .flat_map(|i| (0..61).map(move |j| (i, j)))
        .map(|(i, j)| {
            let s = centre - 0.8 + 1.6 * f64::from(i) / 60.0;
            let c = 0.5 * math::ln(mode) - 1.2 + 2.4 * f64::from(j) / 60.0;
            let v = math::exp(2.0 * c);
            let mut model = plan.model.clone();
            for p in &mut model.parameters {
                if p.id.0 == "SIGMA_ADD" {
                    p.value = math::exp(s);
                }
            }
            for block in &mut model.random_effects {
                if block.id.0 == "IOV" {
                    block.covariance = vec![vec![v]];
                }
            }
            let minus_log = exact(&model, &subjects)
                + 0.5 * ((s - centre) / spread).powi(2)
                + (0.5 * df + 1.0) * 2.0 * c
                + psi / (2.0 * v)
                - 2.0 * c;
            (s, c, minus_log)
        })
        .collect();
    let least = grid.iter().map(|g| g.2).fold(f64::INFINITY, f64::min);
    let weight: Vec<f64> = grid.iter().map(|g| math::exp(least - g.2)).collect();
    let total: f64 = weight.iter().sum();
    let mean = |of: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
        grid.iter()
            .zip(&weight)
            .map(|(g, w)| of(g) * w)
            .sum::<f64>()
            / total
    };
    let means = [mean(&|g| g.0), mean(&|g| g.1)];
    let sds = [
        mean(&|g| (g.0 - means[0]).powi(2)).sqrt(),
        mean(&|g| (g.1 - means[1]).powi(2)).sqrt(),
    ];

    for kernel in [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs] {
        let request = FitConfig {
            population_prior: Some(serde_json::from_value(prior.clone()).unwrap()),
            posterior_sampling: Some(PosteriorSamplingPolicy {
                chains: 2,
                warmup: 400,
                draws: 1500,
                retain_latent: true,
                ..PosteriorSamplingPolicy::default()
            }),
            ..config(PopulationObjective::BayesianJointContinuous)
        };
        let run = |threads| {
            fit_posterior_sampling(kernel, &plan, &population, &policy(threads), &request).unwrap()
        };
        let found = run(8);
        let name = kernel.name();
        assert_eq!(
            found.parameters,
            mantra_information::theta_parameter_names(&plan),
            "{name}"
        );
        assert_eq!(found.parameters.len(), 2);
        for (k, summary) in found.coordinates.iter().enumerate() {
            let (error, sd_error) = (summary.mcse_mean.unwrap(), summary.mcse_sd.unwrap());
            eprintln!(
                "{name} {}: {} +- {error} against {}, sd {} +- {sd_error} against {}",
                summary.name, summary.mean, means[k], summary.sd, sds[k]
            );
            assert!(error < 0.15 * sds[k], "{name}: too few effective draws");
            assert!(
                (summary.mean - means[k]).abs() < 4.0 * error,
                "{name} mean {k}"
            );
            assert!(
                (summary.sd - sds[k]).abs() < 4.0 * sd_error,
                "{name} sd {k}"
            );
        }
        // The package's own model, and every occasion's effect named in the retained draws.
        assert_eq!(found.model, plan.model);
        assert!(found.single_level_form.is_some());
        let effects = &found.draws_artifact.header.effects;
        assert_eq!(effects.len(), 5, "{effects:?}");
        assert!(effects.contains(&"KAPPA_B__occasion_3".to_string()));
        assert_eq!(found.draws_artifact.sha256, run(1).draws_artifact.sha256);
    }
}

/// Issue #494: a posterior predictive simulation of an occasion plan. New subjects take a fresh
/// effect in every occasion, with the draw's own occasion variance; sampled subjects are simulated
/// at the effects their draw holds, each in its own occasion.
#[test]
fn a_posterior_predictive_simulation_reads_each_occasions_effect() {
    use mantra_fit::posterior_sampling::{
        fit_posterior_sampling, posterior_predictive, PosteriorPredictiveRequest,
        PosteriorSamplingPolicy, PredictiveSubjects,
    };
    let (subjects, population) = data(12);
    let plan = plan();
    let scalar = |id: &str, chart: &str, mean: f64| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": chart,
            "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": 2.0}}})
    };
    let prior = json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": [
        scalar("A", "identity_euclidean", 10.0), scalar("B", "identity_euclidean", 0.5),
        scalar("SIGMA_ADD", "log_positive", math::ln(0.3)),
        {"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_A", "ETA_B"],
         "input": {"convention": "mode", "matrix": [[1.0, 0.0], [0.0, 0.05]], "df": 6.0}},
        {"kind": "inverse_wishart", "block": "IOV", "effects": ["KAPPA_B"],
         "input": {"convention": "mode", "matrix": [[0.09]], "df": 6.0}}]});
    let request = FitConfig {
        population_prior: Some(serde_json::from_value(prior).unwrap()),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            chains: 2,
            warmup: 60,
            draws: 40,
            retain_latent: true,
            ..PosteriorSamplingPolicy::default()
        }),
        ..config(PopulationObjective::BayesianJointContinuous)
    };
    let sample = fit_posterior_sampling(
        OptimizerKind::MetropolisGibbs,
        &plan,
        &population,
        &policy(4),
        &request,
    )
    .unwrap();
    let draws = sample.verified_draws(None).unwrap();
    let run = |subjects| {
        posterior_predictive(
            &sample,
            &draws,
            &plan,
            &population,
            &policy(4),
            &mantra_engine::SimulationConfig {
                frem_experiment: None,
                follow_up_ends_at: None,
                grid_rows: Default::default(),
                seed: 494,
                replicates: 1,
                with_random_effects: true,
                with_residual_noise: false,
                run_id: None,
                capture_failures: false,
                generic_ode_solver: Default::default(),
            },
            &PosteriorPredictiveRequest { subjects, thin: 1 },
            "hash",
        )
        .unwrap()
    };
    let named = |report: &mantra_fit::posterior_sampling::PosteriorPredictiveReport, id: &str| {
        report
            .natural_parameters
            .iter()
            .position(|name| name.contains(id))
            .unwrap_or_else(|| panic!("{id} in {:?}", report.natural_parameters))
    };

    let sampled = run(PredictiveSubjects::Sampled);
    let header = &sample.draws_artifact.header;
    let effect = |id: &str| header.effects.iter().position(|e| e == id).unwrap();
    let (a, b) = (named(&sampled, "A"), named(&sampled, "B"));
    for record in &sampled.simulation.records {
        let picked = &sampled.replicate_draws[record.replicate];
        let draw = draws
            .iter()
            .find(|d| d.chain == picked.chain && d.draw == picked.draw)
            .unwrap();
        let i = header
            .subjects
            .iter()
            .position(|s| *s == record.subject)
            .unwrap();
        let eta = &draw.eta.as_ref().unwrap()[i];
        let slope: f64 = (0..subjects[i].occasions)
            .map(|k| {
                eta[effect(&format!("KAPPA_B__occasion_{}", k + 1))]
                    * spent(subjects[i].occasions, k, record.time)
            })
            .sum();
        let expected = picked.natural[a]
            + eta[effect("ETA_A")]
            + (picked.natural[b] + eta[effect("ETA_B")]) * record.time
            + slope;
        assert!(
            (record.prediction - expected).abs() < 1e-6 * (1.0 + expected.abs()),
            "{} at {}: {} against {expected}",
            record.subject.0,
            record.time,
            record.prediction
        );
    }

    // Two slopes of one subject differ by two independent occasion effects: their squared
    // difference over twice the draw's variance is a chi-square of one degree.
    let fresh = run(PredictiveSubjects::New);
    let variance = named(&fresh, "KAPPA_B");
    let mut path = std::collections::BTreeMap::<(usize, String), Vec<(f64, f64)>>::new();
    for record in &fresh.simulation.records {
        path.entry((record.replicate, record.subject.0.clone()))
            .or_default()
            .push((record.time, record.prediction));
    }
    let slope_in = |points: &[(f64, f64)], occasion: usize| {
        let end = SWITCHES.get(occasion + 1).copied().unwrap_or(f64::INFINITY);
        let inside: Vec<_> = points
            .iter()
            .filter(|(t, _)| *t >= SWITCHES[occasion] && *t <= end)
            .collect();
        let (first, last) = (inside.first()?, inside.last()?);
        (last.0 > first.0).then(|| (last.1 - first.1) / (last.0 - first.0))
    };
    let squares: Vec<f64> = path
        .iter()
        .filter_map(|((replicate, _), points)| {
            let apart = slope_in(points, 1)? - slope_in(points, 0)?;
            Some(apart * apart / (2.0 * fresh.replicate_draws[*replicate].natural[variance]))
        })
        .collect();
    let n = squares.len() as f64;
    let mean = squares.iter().sum::<f64>() / n;
    assert!(n > 500.0, "{n} pairs");
    assert!(
        (mean - 1.0).abs() < 4.0 * (2.0 / n).sqrt(),
        "{mean} over {n} pairs"
    );
}
