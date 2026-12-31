//! Issue #494: a plan with group-level effects runs in a stage as a single-level plan whose subjects
//! are its groups (`mantra_engine::subject_unit`). The references are the engine's own group
//! closures, which share no evaluator with a unit above the members' passes, and the exact
//! marginal likelihood of a linear Gaussian hierarchy.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/structured_cohorts.rs"]
mod cohorts;
#[path = "support/group_hub_recovery.rs"]
mod group_hub;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;
#[path = "support/group_occasion_hub_recovery.rs"]
mod group_occasion_hub;

use mantra_fit::expectation_maximization::single_level_form;
use mantra_fit::{
    evaluate_importance_sampling, fit_variational, FitConfig, ImportanceSamplingPolicy,
    PopulationObjective, VariationalPolicy,
};
use mantra_information::{
    population_group_chain_laplace_nll_closure, population_group_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{ExecutableModelPlan, GradingPolicy, RuntimePolicy};

fn group_cases() -> Vec<cohorts::Case> {
    (cohorts::cases().into_iter())
        .filter(|case| !case.plan.group_chain.is_empty())
        .collect()
}

fn form(case: &cohorts::Case) -> (ExecutableModelPlan, mantra_data::SegmentedPopulation) {
    single_level_form(&case.plan, &case.population, &cohorts::policy())
        .unwrap_or_else(|error| panic!("{}: {error}", case.name))
        .unwrap()
}

/// Fails under: a member's effects placed at another's, a tier instance shared by two groups, a
/// replica whose covariance is not its source's, a spare copy that is not integrated out, or a
/// covariance coordinate out of the package's order.
#[test]
fn a_unit_s_laplace_value_and_gradient_are_the_group_closure_s() {
    for case in group_cases() {
        let policy = cohorts::policy();
        let (plan, population) = form(&case);
        let (unit, _) =
            population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let objective = mantra_engine::evaluate_population(&plan, &population, &policy)
            .unwrap()
            .objective
            .unwrap();
        let (own, data, step) = (&case.plan, &case.population, 1e-4);
        let (value, gradient) = match case.name {
            "group" => {
                let c = population_group_laplace_nll_closure(own, data, &policy, step, None);
                c.map(|c| (c.objective, c.gradient))
            }
            "group_chain" => {
                let c = population_group_chain_laplace_nll_closure(own, data, &policy, step, None);
                c.map(|c| (c.objective, c.gradient))
            }
            _ => {
                let c =
                    population_group_occasion_laplace_nll_closure(own, data, &policy, step, None);
                c.map(|c| (c.objective, c.gradient))
            }
        }
        .unwrap();
        assert!(
            (objective - value).abs() < 1e-8 * value.abs(),
            "{}: {objective} against {value}",
            case.name,
        );
        assert_eq!(unit.gradient.values.len(), gradient.len(), "{}", case.name);
        // The group closures difference the log-determinant's gradient.
        let size = gradient.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
        for (i, (a, b)) in unit.gradient.values.iter().zip(&gradient).enumerate() {
            assert!(
                (a - b).abs() < 1e-5 * size,
                "{}, {i}: {a} against {b}",
                case.name
            );
        }
    }
}

/// Fails under: a derivative placed by another map than the value's, at any order.
#[test]
fn a_unit_s_joint_derivatives_are_the_differences_of_the_order_below() {
    let solver = RuntimePolicy::default().generic_ode_solver;
    for case in group_cases() {
        let (plan, population) = form(&case);
        let unit = &population.subjects[0];
        let q = plan.eta_dimension();
        let latent: Vec<f64> = (0..q).map(|i| 0.1 - 0.03 * (i % 7) as f64).collect();
        let joint = |latent: &[f64]| {
            mantra_engine::observation_nll_joint_gradient_hessian(&plan, unit, latent, solver)
                .unwrap()
        };
        let (value, gradient, hessian) = joint(&latent);
        let at = mantra_engine::observation_nll_at_eta(&plan, unit, &latent, solver).unwrap();
        assert!((value - at).abs() < 1e-10 * at.abs().max(1.0));
        let (first, by_first) =
            mantra_engine::observation_nll_joint_gradient(&plan, unit, &latent, solver).unwrap();
        assert!((first - value).abs() < 1e-10 * value.abs().max(1.0));
        let third = mantra_engine::conditional_nll_joint_third_order_derivatives(
            &plan,
            unit,
            &latent,
            GradingPolicy::Dense,
            solver,
        )
        .unwrap();
        let shared = gradient.len() - q;
        let h = 1e-5;
        for k in 0..q {
            let moved = |by: f64| {
                let mut latent = latent.clone();
                latent[k] += by;
                joint(&latent)
            };
            let (up, down) = (moved(h), moved(-h));
            let c = shared + k;
            let close = |a: f64, b: f64, what: &str| {
                let scale = 1.0 + a.abs().max(b.abs());
                assert!(
                    (a - b).abs() < 1e-5 * scale,
                    "{} {what} {k}: {a} {b}",
                    case.name
                );
            };
            close(gradient[c], (up.0 - down.0) / (2.0 * h), "gradient");
            for i in 0..gradient.len() {
                close(by_first[i], gradient[i], "first-order pass");
                close(hessian[i][c], (up.1[i] - down.1[i]) / (2.0 * h), "hessian");
                let slope = (up.2[i][c] - down.2[i][c]) / (2.0 * h);
                close(third.d3[[i, c, c]], slope, "third order");
            }
        }
    }
}

fn importance(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    threads: usize,
) -> mantra_fit::ImportanceEvaluationResult {
    let policy = RuntimePolicy {
        num_threads: Some(threads),
        ..cohorts::policy()
    };
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(ImportanceSamplingPolicy {
            draws: 400,
            ..Default::default()
        }),
        ..FitConfig::default()
    };
    evaluate_importance_sampling(plan, population, &policy, &config).unwrap()
}

/// On a linear Gaussian hierarchy each group's posterior is Gaussian, so the importance estimate
/// and the variational bound are both the exact marginal likelihood. Fails under a member counted
/// twice or left out, or an effect integrated under another block's covariance.
#[test]
fn the_linear_hierarchies_have_their_exact_marginal_likelihood() {
    let group = group_hub::exact_group_reference(0.2, 0.3, 1.5, 4, 3);
    let both = group_occasion_hub::exact_group_occasion_reference(0.2, 0.15, 0.3, 1.5, 3, 2);
    let nested =
        group_occasion_hub::exact_group_occasion_period_reference(0.2, 0.15, 0.1, 0.3, 1.5, 3, 2);
    for (name, plan, population, exact) in [
        ("group", group.plan, group.population, group.reference_nll),
        ("both", both.plan, both.population, both.reference_nll),
        (
            "periods",
            nested.plan,
            nested.population,
            nested.reference_nll,
        ),
    ] {
        let found = importance(&plan, &population, 4);
        assert!(
            (found.laplace_objective - exact).abs() < 1e-4 * exact.abs(),
            "{name}: Laplace {} against {exact}",
            found.laplace_objective
        );
        assert!(
            (found.objective - exact).abs() < 4.0 * found.standard_error + 1e-4 * exact.abs(),
            "{name}: {} (SE {}) against {exact}",
            found.objective,
            found.standard_error
        );
        assert!(found.single_level_form.is_some());
        assert_eq!(found.model, plan.model);
    }
}

/// On a linear Gaussian hierarchy the first-order law is the marginal likelihood itself, so its value
/// is the exact one, its score is the Laplace score, and its fit ends where the score is zero. Fails
/// under a member's derivative placed at another's, records of two groups tied together or of one
/// group left independent, and a coordinate named by the form instead of the plan.
#[test]
fn the_first_order_law_of_linear_hierarchies_is_their_marginal_likelihood() {
    use mantra_information::FirstOrderInformationVariant;
    let group = group_hub::exact_group_reference(0.2, 0.3, 1.5, 4, 3);
    let both = group_occasion_hub::exact_group_occasion_reference(0.2, 0.15, 0.3, 1.5, 3, 2);
    let nested =
        group_occasion_hub::exact_group_occasion_period_reference(0.2, 0.15, 0.1, 0.3, 1.5, 3, 2);
    for (name, plan, population, exact) in [
        ("group", group.plan, group.population, group.reference_nll),
        ("both", both.plan, both.population, both.reference_nll),
        (
            "periods",
            nested.plan,
            nested.population,
            nested.reference_nll,
        ),
    ] {
        let config = FitConfig {
            population_objective: PopulationObjective::FirstOrderGaussianContinuous {
                information: FirstOrderInformationVariant::Full,
            },
            max_iterations: 0,
            allow_fewer_subjects_than_omega_coordinates: true,
            ..FitConfig::default()
        };
        let policy = cohorts::policy();
        let at_start =
            mantra_fit::fit_first_order_gaussian(&plan, &population, &policy, &config).unwrap();
        assert!(
            (at_start.objective - exact).abs() < 1e-8 * exact.abs(),
            "{name}: {} against {exact}",
            at_start.objective
        );
        let (form, units) = single_level_form(&plan, &population, &policy)
            .unwrap()
            .unwrap();
        let (laplace, _) =
            population_laplace_nll_implicit_function_theorem_closure(&form, &units, &policy)
                .unwrap();
        let score = at_start.evaluation.score.as_ref().unwrap();
        assert_eq!(score.len(), laplace.gradient.values.len());
        for (a, b) in score.iter().zip(&laplace.gradient.values) {
            assert!(
                (a - b).abs() < 1e-6 * b.abs().max(1.0),
                "{name}: {a} against {b}"
            );
        }
        assert_eq!(at_start.model.parameters, plan.model.parameters, "{name}");
        // The covariances are written back from their charts, to rounding.
        let blocks = |model: &mantra_model::ScientificModel| model.random_effects.clone();
        for (found, own) in blocks(&at_start.model).iter().zip(&blocks(&plan.model)) {
            assert_eq!((&found.id, &found.effects), (&own.id, &own.effects));
            assert_eq!(found.level, own.level);
            for (a, b) in found
                .covariance
                .iter()
                .flatten()
                .zip(own.covariance.iter().flatten())
            {
                assert!((a - b).abs() < 1e-14, "{name}: {a} against {b}");
            }
        }
        assert!(at_start.single_level_form.is_some());
        assert_eq!(
            at_start.evaluation.layout.parameters,
            mantra_fit::geometric_uncertainty::coordinate_labels_of(&plan).unwrap(),
            "{name}"
        );
        assert_eq!(at_start.evaluation.subjects.len(), units.subjects.len());
        let of = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..cohorts::policy()
            };
            let config = FitConfig {
                max_iterations: 60,
                ..config.clone()
            };
            mantra_fit::fit_first_order_gaussian(&plan, &population, &policy, &config).unwrap()
        };
        let fitted = of(1);
        assert!(fitted.objective < exact, "{name}");
        let one = serde_json::to_string(&fitted).unwrap();
        for threads in [2, 8] {
            assert!(
                serde_json::to_string(&of(threads)).unwrap() == one,
                "{name}"
            );
        }
    }
}

/// A conjugate prior on each level's variance and a normal one on each fixed effect.
fn prior_of(plan: &ExecutableModelPlan) -> mantra_fit::population_prior::PopulationPriorDocument {
    let mut factors = Vec::new();
    for parameter in &plan.model.parameters {
        let (chart, mean) = match parameter.domain {
            mantra_model::ParameterDomain::Real => ("identity_euclidean", parameter.value),
            _ => ("log_positive", mantra_types::math::ln(parameter.value)),
        };
        factors.push(serde_json::json!({
            "kind": "scalar", "parameter": parameter.id, "measure": "chart", "chart": chart,
            "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": 0.2}}}));
    }
    for block in &plan.model.random_effects {
        let twice: Vec<Vec<f64>> = (block.covariance.iter())
            .map(|row| row.iter().map(|v| 2.0 * v).collect())
            .collect();
        factors.push(serde_json::json!({
            "kind": "inverse_wishart", "block": block.id, "effects": block.effects,
            "input": {"convention": "mode", "matrix": twice, "df": 12.0}}));
    }
    serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": factors}))
    .unwrap()
}

/// The exact M-step's fixed point under a prior on both levels is the group fitter's posterior
/// mode. Fails if the group level's prior is dropped, if it is counted once per copy, or if a
/// member's draws are not all counted.
#[test]
fn a_prior_on_each_level_has_the_group_fitters_mode_as_its_fixed_point() {
    use mantra_fit::OptimizerKind;
    let oracle = group_hub::exact_group_reference(0.2, 0.3, 1.5, 6, 3);
    let (plan, population) = (oracle.plan, oracle.population);
    let with = |config: FitConfig| FitConfig {
        population_prior: Some(Box::new(prior_of(&plan))),
        ..config
    };
    let marginal = with(FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-8,
        ..FitConfig::default()
    });
    let policy = cohorts::policy();
    let fit = mantra_fit::fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &marginal,
        &Default::default(),
    );
    let mode = match fit {
        Ok(mantra_fit::AnyFitResult::Group(fit)) => fit.model.clone(),
        other => panic!("a group fit: {:?}", other.err()),
    };
    let start = plan.with_model_values(mode).unwrap();
    let two_stage = |iterations| FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        max_iterations: iterations,
        allow_fewer_subjects_than_omega_coordinates: true,
        ..FitConfig::default()
    };
    let step = |config: &FitConfig| {
        let moved =
            mantra_fit::fit_iterative_two_stage(&start, &population, &policy, config).unwrap();
        moved.iterations[0].chart_change.expect("an iteration")
    };
    let change = step(&with(two_stage(1)));
    assert!(change < 1e-4, "the posterior mode moved by {change}");
    assert!(step(&two_stage(1)) > 1e-2);
}

/// Period effects inside occasions, without a group level: the importance estimate is the occasion
/// fitter's objective at its optimum, which the exact M-step does not leave. Fails if a period's
/// copy is read in another period, if the copies are not all counted as draws of `Rho`, or if a
/// level's covariance comes back as another's.
#[test]
fn period_effects_have_the_occasion_fitters_optimum_as_their_fixed_point() {
    use mantra_fit::OptimizerKind;
    let oracle =
        group_occasion_hub::exact_group_occasion_period_reference(0.2, 0.3, 0.25, 0.3, 0.8, 8, 4);
    let mut model = serde_json::to_value(&oracle.plan.model).unwrap();
    model["random_effects"].as_array_mut().unwrap().pop();
    let reads = &mut model["individual_parameters"][0]["expression"]["args"];
    reads.as_array_mut().unwrap().pop();
    let model: mantra_model::ScientificModel = serde_json::from_value(model).unwrap();
    let (plan, population) = (model.compile().unwrap(), oracle.population);
    let policy = cohorts::policy();
    let marginal = FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-8,
        ..FitConfig::default()
    };
    let fit = mantra_fit::fit_any(
        OptimizerKind::Rtr,
        &plan,
        &population,
        &policy,
        &marginal,
        &Default::default(),
    );
    let fit = match fit {
        Ok(mantra_fit::AnyFitResult::Occasion(fit)) => fit,
        other => panic!("an occasion fit: {:?}", other.err()),
    };
    let optimum = plan.with_model_values(fit.model.clone()).unwrap();
    let step = |start: &ExecutableModelPlan| {
        let config = FitConfig {
            population_objective: PopulationObjective::IterativeTwoStageGaussian,
            max_iterations: 1,
            ..FitConfig::default()
        };
        let moved =
            mantra_fit::fit_iterative_two_stage(start, &population, &policy, &config).unwrap();
        moved.iterations[0].chart_change.expect("an iteration")
    };
    let change = step(&optimum);
    assert!(change < 1e-4, "the optimum moved by {change}");
    assert!(step(&plan) > 1e-2);
    let found = importance(&optimum, &population, 4);
    assert!(
        (found.objective - fit.objective).abs()
            < 4.0 * found.standard_error + 1e-6 * fit.objective.abs(),
        "{} (SE {}) against {}",
        found.objective,
        found.standard_error,
        fit.objective
    );
    assert_eq!(found.model.random_effects.len(), 3);
}

/// A posterior predictive simulation of a group-level sample: at the sampled groups every member is
/// predicted at its own effect plus its group's in that draw, and in new groups the members of one
/// group share a new effect. Fails if a member reads another's effect, if the groups' effects are
/// not redrawn, or if each member draws its own.
#[test]
fn a_posterior_predictive_simulation_reads_the_groups_effects() {
    use mantra_fit::posterior_sampling::{
        fit_posterior_sampling, posterior_predictive, PosteriorPredictiveRequest,
        PosteriorSamplingPolicy, PredictiveSubjects,
    };
    use mantra_fit::OptimizerKind;
    let oracle = group_hub::exact_group_reference(0.2, 0.3, 1.5, 4, 3);
    let (plan, population) = (oracle.plan, oracle.population);
    let policy = cohorts::policy();
    let request = FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(prior_of(&plan))),
        posterior_sampling: Some(PosteriorSamplingPolicy {
            chains: 2,
            warmup: 60,
            draws: 20,
            retain_latent: true,
            ..PosteriorSamplingPolicy::default()
        }),
        ..FitConfig::default()
    };
    let sample = fit_posterior_sampling(
        OptimizerKind::MetropolisGibbs,
        &plan,
        &population,
        &policy,
        &request,
    )
    .unwrap();
    let draws = sample.verified_draws(None).unwrap();
    let run = |subjects, threads| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy.clone()
        };
        posterior_predictive(
            &sample,
            &draws,
            &plan,
            &population,
            &policy,
            &mantra_engine::SimulationConfig {
                seed: 494,
                with_random_effects: true,
                with_residual_noise: false,
                ..Default::default()
            },
            &PosteriorPredictiveRequest { subjects, thin: 1 },
            "hash",
        )
        .unwrap()
    };
    let rate = plan.model.parameters.iter().position(|p| p.id.0 == "RATE");
    let header = &sample.draws_artifact.header;
    let (form, _) = single_level_form(&plan, &population, &policy)
        .unwrap()
        .unwrap();
    let units = mantra_engine::subject_unit::of(&form).unwrap();
    // The prediction is `5 doses + (RATE + eta + kappa) t`: each record gives its subject's effect.
    let effect = |report: &mantra_fit::posterior_sampling::PosteriorPredictiveReport,
                  record: &mantra_engine::SimulatedRecord| {
        let doses = (0..3)
            .filter(|d| 24.0 * f64::from(*d) <= record.time)
            .count() as f64;
        let rate = report.replicate_draws[record.replicate].natural[rate.unwrap()];
        (record.prediction - 5.0 * doses) / record.time - rate
    };

    let sampled = run(PredictiveSubjects::Sampled, 1);
    let all = population.subjects.iter();
    let observed: usize = all
        .map(|s| {
            let seen = |e: &&mantra_data::EventRecord| {
                matches!(e.event, mantra_data::EventKind::Observation { .. })
            };
            s.events.iter().filter(seen).count()
        })
        .sum();
    assert_eq!(
        sampled.simulation.records.len(),
        observed * sampled.replicate_draws.len()
    );
    for record in &sampled.simulation.records {
        let picked = &sampled.replicate_draws[record.replicate];
        let draw = (draws.iter())
            .find(|d| d.chain == picked.chain && d.draw == picked.draw)
            .unwrap();
        let (unit, member) = (header.subjects.iter().enumerate())
            .find_map(|(i, unit)| {
                let at = units
                    .members_of(unit)
                    .position(|m| m.subject == record.subject);
                at.map(|member| (i, member))
            })
            .unwrap();
        let eta = &draw.eta.as_ref().unwrap()[unit];
        // `u = [eta of each of three members; kappa]`.
        assert_eq!(eta.len(), 4);
        let found = effect(&sampled, record);
        let expected = eta[member] + eta[3];
        assert!(
            (found - expected).abs() < 1e-9,
            "{found} against {expected}"
        );
    }

    let new = run(PredictiveSubjects::New, 1);
    let mut by_group: std::collections::BTreeMap<(usize, usize), Vec<f64>> = Default::default();
    for record in new.simulation.records.iter().filter(|r| r.time == 6.0) {
        let unit = (header.subjects.iter())
            .position(|unit| units.members_of(unit).any(|m| m.subject == record.subject))
            .unwrap();
        let members = by_group.entry((record.replicate, unit)).or_default();
        members.push(effect(&new, record));
    }
    // Members of one group covary by the group's variance, those of two groups not at all.
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let within: Vec<f64> = by_group.values().map(|m| m[0] * m[1]).collect();
    let between: Vec<f64> = (by_group.iter())
        .filter_map(|((r, g), m)| Some(m[0] * by_group.get(&(*r, g + 1))?[0]))
        .collect();
    let expected = mean(
        &(draws.iter())
            .map(|draw| {
                let labels = &header.parameters;
                let at = labels.iter().position(|l| l.contains("group")).unwrap();
                mantra_types::math::exp(2.0 * draw.population[at])
            })
            .collect::<Vec<_>>(),
    );
    eprintln!(
        "within {}, between {}, sigma^2 {expected}",
        mean(&within),
        mean(&between)
    );
    assert!((mean(&within) / expected - 1.0).abs() < 0.5);
    assert!(mean(&between).abs() < 0.3 * expected);
    for (subjects, one) in [
        (PredictiveSubjects::New, &new),
        (PredictiveSubjects::Sampled, &sampled),
    ] {
        let eight = run(subjects, 8);
        assert!(eight.simulation.records == one.simulation.records);
    }
}

#[test]
fn a_stage_on_groups_is_the_same_bits_at_every_thread_count() {
    for case in group_cases() {
        let of = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..cohorts::policy()
            };
            let config = FitConfig {
                population_objective: PopulationObjective::GaussianVariationalBound,
                allow_fewer_subjects_than_omega_coordinates: true,
                variational: Some(VariationalPolicy {
                    iterations: 2,
                    draws: 64,
                    ..VariationalPolicy::default()
                }),
                ..FitConfig::default()
            };
            let bound = fit_variational(&case.plan, &case.population, &policy, &config)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
            let mut evaluation = importance(&case.plan, &case.population, threads);
            evaluation.rules = Default::default();
            (
                serde_json::to_string(&bound).unwrap(),
                serde_json::to_string(&evaluation).unwrap(),
            )
        };
        let one = of(1);
        for threads in [2, 8] {
            assert!(of(threads) == one, "{}: {threads} threads", case.name);
        }
    }
}
