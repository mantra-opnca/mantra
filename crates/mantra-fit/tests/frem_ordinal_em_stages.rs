//! Issue #494: the EM stages on a FREM plan with ordinal covariates (`docs/frem.md`).
//!
//! The fixture's likelihood is exact (`support/ordinal_frem.rs`): normal densities times rectangle
//! probabilities, by `mantra-reference`. `src/expectation_maximization/frem_ordinal_tests.rs` holds
//! the M-step itself to it under an exact E-step; here the stages run with their own.

use mantra_data::{compile_event_document, load_event_document};
use mantra_fit::{
    fit_importance_em, fit_iterative_two_stage, fit_saem, FitConfig, ImportanceEmPolicy,
    IterativeTwoStagePolicy, PopulationObjective, SaemPolicy,
};
use mantra_model::{load_model_package, RuntimePolicy, ScientificModel};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "support/ordinal_frem.rs"]
mod ordinal_frem;
use linear_gaussian::root;
use ordinal_frem::{data, data_without_levels, exact, excess, plan, value};

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn two_stage(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

fn saem(burn_in: usize, accumulation: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            chains: 2,
            adaptation_iterations: burn_in / 2,
            burn_in_iterations: burn_in,
            accumulation_iterations: accumulation,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn importance_em(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

/// The stage's E-step is a Gaussian at each subject's mode, where the exact one is that Gaussian's
/// times its intervals' probability: it ends near the exact optimum, not at it. A fit that never
/// read a level ends far away.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_two_stage_stage_ends_near_the_exact_optimum() {
    let (subjects, population) = data(50);
    let plan = plan();
    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(200)).unwrap();
    let above = excess(&fit.model, &subjects);
    eprintln!("two-stage {above} {:?} {}", fit.stop, fit.iterations.len());
    assert!(above < 1e-3, "it ends {above} above");
    let (_, unread) = data_without_levels(50);
    let without = fit_iterative_two_stage(&plan, &unread, &policy(4), &two_stage(200)).unwrap();
    let far = exact(&without.model, &subjects) - exact(&fit.model, &subjects);
    eprintln!("without the levels {far}");
    assert!(far > 1.0, "only {far} above");
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_reach_the_exact_optimum() {
    let (subjects, population) = data(50);
    let plan = plan();
    let fit = fit_saem(&plan, &population, &policy(4), &saem(150, 300)).unwrap();
    let above = excess(&fit.model, &subjects);
    eprintln!("SAEM {above} {:?}", fit.stop);
    assert!(above < 0.2, "SAEM ends {above} above");
    let fit = fit_importance_em(&plan, &population, &policy(4), &importance_em(100)).unwrap();
    let above = excess(&fit.model, &subjects);
    eprintln!("importance EM {above} {:?}", fit.stop);
    assert!(above < 0.2, "importance EM ends {above} above");
}

/// `stage`'s model as bytes, equal at 1, 2 and 8 threads.
fn is_the_same_at_any_thread_count(stage: impl Fn(&RuntimePolicy) -> ScientificModel) {
    let run = |threads| serde_json::to_string(&stage(&policy(threads))).unwrap();
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

#[test]
fn the_stages_are_the_same_at_any_thread_count() {
    let (_, population) = data(8);
    let plan = plan();
    is_the_same_at_any_thread_count(|policy| {
        let fit = fit_iterative_two_stage(&plan, &population, policy, &two_stage(2));
        fit.unwrap().model
    });
    is_the_same_at_any_thread_count(|policy| {
        let fit = fit_saem(&plan, &population, policy, &saem(2, 2));
        fit.unwrap().model
    });
    is_the_same_at_any_thread_count(|policy| {
        let fit = fit_importance_em(&plan, &population, policy, &importance_em(1));
        fit.unwrap().model
    });
}

/// A prior the closed form cannot carry is refused before any step, and one on a mean is taken.
#[test]
fn a_prior_on_the_latent_scale_is_refused_by_name() {
    let (_, population) = data(12);
    let plan = plan();
    let block = plan.frem().unwrap();
    let k = block.free_thresholds()[0];
    let covariate = &block.covariates[k];
    let ordinal = covariate.ordinal.as_ref().unwrap();
    let ones = vec![1.0; ordinal.thresholds.len()];
    let under = |factor: serde_json::Value, config: FitConfig| FitConfig {
        population_prior: Some(Box::new(
            serde_json::from_value(serde_json::json!({
                "schema_version": "mantra.population-prior/v1alpha1", "factors": [factor]}))
            .unwrap(),
        )),
        ..config
    };
    let thresholds = serde_json::json!({"kind": "ordered_normal",
        "parameters": ordinal.thresholds, "mean": ordinal.values, "sd": ones});
    let loadings = serde_json::json!({"kind": "latent_loadings",
        "effects": [covariate.effect], "sd": 1.0});
    for factor in [thresholds, loadings] {
        let policy = policy(4);
        let refusals = [
            fit_iterative_two_stage(
                &plan,
                &population,
                &policy,
                &under(factor.clone(), two_stage(1)),
            )
            .map(|_| ()),
            fit_saem(
                &plan,
                &population,
                &policy,
                &under(factor.clone(), saem(1, 1)),
            )
            .map(|_| ()),
            fit_importance_em(
                &plan,
                &population,
                &policy,
                &under(factor, importance_em(1)),
            )
            .map(|_| ()),
        ];
        for refusal in refusals {
            let message = refusal.unwrap_err().to_string();
            assert!(
                message.contains("thresholds or latent loadings"),
                "{message}"
            );
        }
    }
    let mean = &block.covariates[block.free_means()[0]].mean;
    let prior = serde_json::json!({"kind": "scalar", "parameter": mean, "measure": "natural",
        "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 1e-5}}});
    let config = under(prior, two_stage(1));
    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &config).unwrap();
    assert!(value(&fit.model, &mean.0).abs() < 1e-4);
}

/// The capability matrix's plan: every stage takes it and moves its thresholds.
#[test]
fn the_capability_matrix_plan_runs_in_every_stage() {
    let read = |what: &str| {
        let name = format!("fixtures/frem/linear_ordinal.{what}.json");
        std::fs::read(root().join(name)).unwrap()
    };
    let package = load_model_package(&read("model")).unwrap().package;
    let plan = package.compile().unwrap();
    let events = load_event_document(&read("events")).unwrap();
    let population = compile_event_document(&events.document).unwrap();
    // This asks whether the stages run, not what so few subjects say.
    let fewer = |config: FitConfig| FitConfig {
        allow_fewer_subjects_than_omega_coordinates: true,
        ..config
    };
    let policy = policy(4);
    let models = [
        fit_iterative_two_stage(&plan, &population, &policy, &fewer(two_stage(2)))
            .unwrap()
            .model,
        fit_saem(&plan, &population, &policy, &fewer(saem(4, 4)))
            .unwrap()
            .model,
        fit_importance_em(&plan, &population, &policy, &fewer(importance_em(2)))
            .unwrap()
            .model,
    ];
    for model in models {
        for id in ["TAU_SEV1", "TAU_SEV2", "TAU_GRADE", "MU_WT"] {
            assert_ne!(value(&model, id), value(&plan.model, id), "{id} stayed");
        }
    }
}
