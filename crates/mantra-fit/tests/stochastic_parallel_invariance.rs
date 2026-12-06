//! Issue #54's parallel-invariance smoke: every stochastic path (the SAEM stage, the Louis
//! information, the importance-sampling evaluation, importance-sampling EM, the two posterior
//! samplers and NPAG (issue #304), and a pipeline of them) gives the same bytes at 1, 2 and 8 threads, on
//! the failure paths as on the clean ones, and on left-censored and count records (issue #355).
//!
//! It is one small test target (a few seconds) so that it can run on every change, and in a CI
//! job of its own once there is one: `just stochastic-invariance-smoke`. A thread count is
//! runtime policy and changes no bit of a result. What makes that true here is that every random
//! number comes from a stream keyed by `(seed, run, iteration, subject, chain, kernel)`, never by
//! a worker or an order of arrival; a stream seeded from anything a schedule decides fails every
//! test below.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{lmm_data, plan, root, Normals, LMM_MODEL, TIMES};
#[path = "support/linear_gaussian_posterior.rs"]
mod linear_gaussian_posterior;
#[path = "support/record_families.rs"]
mod record_families;
#[path = "support/tail_posterior.rs"]
mod tail_posterior;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::expectation_maximization::{latent_centering, MuDesign};
use mantra_fit::pipeline::{
    run_pipeline, ContinuationPolicy, PipelineRequest, StageFailurePolicy, StageRequest,
    FIT_PIPELINE_REQUEST_SCHEMA,
};
use mantra_fit::{
    evaluate_importance_sampling, fit_saem, FitConfig, ImportanceSamplingPolicy, OptimizerKind,
    PopulationObjective, SaemPolicy, SaemStop,
};
use mantra_information::louis::{complete_data_louis_information, LouisRequest};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

const THREADS: [usize; 3] = [1, 2, 8];

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

/// A result as bytes, without the one thing a thread count is recorded in.
fn bytes(value: &impl serde::Serialize) -> String {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.remove("execution");
                // What a request for lanes reached depends on the threads (issue #362).
                map.remove("lanes");
                map.remove("wall_seconds");
                map.remove("total_wall_seconds");
                map.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut value = serde_json::to_value(value).unwrap();
    strip(&mut value);
    serde_json::to_string(&value).unwrap()
}

/// The same bytes at every thread count.
fn invariant(run: impl Fn(&RuntimePolicy) -> String) -> String {
    let one = run(&threads(THREADS[0]));
    for count in &THREADS[1..] {
        assert_eq!(one, run(&threads(*count)), "{count} threads");
    }
    one
}

fn saem_rules() -> SaemPolicy {
    SaemPolicy {
        adaptation_iterations: 6,
        burn_in_iterations: 8,
        accumulation_iterations: 6,
        ..SaemPolicy::default()
    }
}

fn saem_config(rules: SaemPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(rules),
        ..FitConfig::default()
    }
}

fn importance_config(rules: ImportanceSamplingPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(rules),
        ..FitConfig::default()
    }
}

/// The linear-Gaussian plan with its intercept at `value`.
fn with_intercept(value: f64) -> ExecutableModelPlan {
    let base = plan(LMM_MODEL);
    let mut coordinates = base.free_fixed_coordinates();
    coordinates[0] = value;
    base.with_free_fixed_coordinates(&coordinates).unwrap()
}

/// Ten subjects of the linear-Gaussian model, the last with every record far below zero.
fn population_with_a_negative_subject() -> SegmentedPopulation {
    let mut normals = Normals(54);
    let mut records = Vec::new();
    let mut row = 0;
    for i in 0..10 {
        let shift = normals.next();
        for &t in &TIMES {
            let value = if i == 9 {
                -6.0 - 0.2 * t
            } else {
                10.0 + shift + 0.5 * t + 0.3 * normals.next()
            };
            records.push(
                json!({"subject": format!("s{i:03}"), "time": t, "order": null,
                                "source_row": row, "kind": "observation", "value": value}),
            );
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&events.document).unwrap()
}

#[test]
fn the_saem_stage_is_thread_invariant() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let one = invariant(|policy| {
        bytes(&fit_saem(&plan, &population, policy, &saem_config(saem_rules())).unwrap())
    });
    // And a function of its seed: the comparison above is not of two constants.
    let other = bytes(
        &fit_saem(
            &plan,
            &population,
            &threads(1),
            &saem_config(SaemPolicy {
                seed: 7,
                ..saem_rules()
            }),
        )
        .unwrap(),
    );
    assert_ne!(one, other);
}

#[test]
fn failed_proposals_are_counted_the_same_at_every_thread_count() {
    // An intercept near zero: a proposal from the prior puts the individual intercept below zero
    // about a third of the time, where the model has no prediction (a negative initial amount).
    // Each such proposal is a counted failure, and the counts are part of the bytes compared.
    let plan = with_intercept(0.4);
    let (_, population) = lmm_data(10);
    let one = invariant(|policy| {
        let result = fit_saem(&plan, &population, policy, &saem_config(saem_rules())).unwrap();
        assert!(result
            .chains
            .proposals
            .iter()
            .any(|kernel| kernel.failed > 0));
        assert!(!result.chains.failed_proposals.is_empty());
        bytes(&result)
    });
    assert!(one.contains("initial amount"));
}

#[test]
fn a_failed_subject_is_named_the_same_at_every_thread_count() {
    // A negative intercept: the model has no prediction at the prior mean (a negative initial
    // amount). Nine subjects are handed a conditional mode to start from, where their individual
    // intercepts are positive; the tenth is not, so its mode search fails where it starts and it
    // has no state to start a chain at. The SAEM stage stops and names it, and the
    // importance-sampling evaluation has no proposal to place for it and names it too; the
    // others' order of evaluation must not change either report.
    let plan = with_intercept(-1.0);
    let population = population_with_a_negative_subject();
    let seeded = |config: FitConfig| FitConfig {
        latent_start: Some(std::sync::Arc::new(mantra_fit::pipeline::LatentStart {
            modes: population.subjects[..9]
                .iter()
                .map(|subject| (subject.subject.clone(), vec![11.0, 0.0]))
                .collect(),
        })),
        ..config
    };
    let one = invariant(|policy| {
        let result = fit_saem(
            &plan,
            &population,
            policy,
            &seeded(saem_config(saem_rules())),
        )
        .unwrap();
        assert_eq!(result.stop, SaemStop::FailedSubjectUpdate);
        let failed = &result.iterations[0].failed_subjects;
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].subject.0, "s009");
        assert_eq!(failed[0].stage, "chain_start");
        assert!(!result.finite_accepted_point && result.latent_seed.is_none());
        bytes(&result)
    });
    assert!(one.contains("s009"));
    invariant(|policy| {
        let result = evaluate_importance_sampling(
            &plan,
            &population,
            policy,
            &seeded(importance_config(ImportanceSamplingPolicy {
                draws: 40,
                minimum_effective_sample_size: 1.0,
                ..ImportanceSamplingPolicy::default()
            })),
        )
        .unwrap();
        assert!(!result.finite_accepted_point && !result.qualified);
        assert_eq!(result.failures.len(), 1);
        assert_eq!(result.failures[0].subject.0, "s009");
        assert_eq!(result.subjects.len(), 9);
        bytes(&result)
    });
}

#[test]
fn the_louis_information_is_thread_invariant() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let design = MuDesign::new(
        &plan,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let centering = latent_centering(&plan, &design).unwrap();
    let request = LouisRequest {
        seed: 3,
        chains: 2,
        burn_in_sweeps: 8,
        draws: 10,
        ..LouisRequest::default()
    };
    invariant(|policy| {
        bytes(
            &complete_data_louis_information(&plan, &population, policy, &centering, &request)
                .unwrap(),
        )
    });
}

/// Issue #213: the Louis information of a FREM plan, whose chains target `p(eta | y, c_O)` and
/// whose blocks carry each subject's covariate term, on subjects with every covariate, with one
/// missing and with none.
#[test]
fn the_louis_information_of_a_frem_plan_is_thread_invariant() {
    let population = compile_event_document(
        &load_event_document(
            include_str!("../../../fixtures/frem/one_compartment_oral_frem.events.json").as_bytes(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        load_model_package(
            include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json").as_bytes(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap(),
        &population.declarations,
    )
    .unwrap();
    let design = MuDesign::new(
        &plan,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let centering = latent_centering(&plan, &design).unwrap();
    assert!(!centering.coordinates.is_empty());
    let request = LouisRequest {
        seed: 5,
        chains: 2,
        burn_in_sweeps: 8,
        draws: 10,
        ..LouisRequest::default()
    };
    let report = invariant(|policy| {
        bytes(
            &complete_data_louis_information(&plan, &population, policy, &centering, &request)
                .unwrap(),
        )
    });
    assert!(report.contains("frem_log_cholesky"));
}

#[test]
fn the_importance_sampling_evaluation_is_thread_invariant_with_failed_draws() {
    // A proposal thirty times too wide: some draws fail numerically and are counted.
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let rules = ImportanceSamplingPolicy {
        draws: 60,
        proposal_scale: 30.0,
        minimum_effective_sample_size: 1.0,
        ..ImportanceSamplingPolicy::default()
    };
    invariant(|policy| {
        let result = evaluate_importance_sampling(
            &plan,
            &population,
            policy,
            &importance_config(rules.clone()),
        )
        .unwrap();
        assert!(result.failed_draws > 0);
        bytes(&result)
    });
}

/// Issue #355: SAEM, importance-sampling EM, the importance-sampling evaluation and the Louis
/// information on left-censored records and on counts, at every thread count, with the counts'
/// failed draws and proposals (a rate that underflows to zero far in a tail) in the bytes.
#[test]
fn the_draw_stages_on_censored_and_count_records_are_thread_invariant() {
    use record_families::{simulate, Family};
    for family in [Family::Censored, Family::Poisson] {
        let (population, _) = simulate(family, 12, 355);
        let start = record_families::plan(family, family.start());
        invariant(|policy| {
            bytes(&fit_saem(&start, &population, policy, &saem_config(saem_rules())).unwrap())
        });
        let wide = ImportanceSamplingPolicy {
            draws: 100,
            proposal_scale: 6.0,
            minimum_effective_sample_size: 1.0,
            ..ImportanceSamplingPolicy::default()
        };
        let evaluation = invariant(|policy| {
            bytes(
                &evaluate_importance_sampling(
                    &start,
                    &population,
                    policy,
                    &importance_config(wide.clone()),
                )
                .unwrap(),
            )
        });
        if family == Family::Poisson {
            // The wide proposal's far-tail draws reach rates below `f64`'s range. They used to fail
            // (`log expression received a non-positive value`); each is now its subject's log-space
            // rerun (issue #357), at every thread count, and none fails.
            assert!(
                !evaluation.contains("non-positive value")
                    && evaluation.contains("\"failed_draws\":0"),
                "{evaluation}"
            );
        }
        let design = MuDesign::new(
            &start,
            population
                .subjects
                .iter()
                .map(mantra_engine::covariates::resolve_subject_covariates)
                .collect(),
        );
        let centering = latent_centering(&start, &design).unwrap();
        let request = LouisRequest {
            seed: 3,
            chains: 2,
            burn_in_sweeps: 8,
            draws: 10,
            ..LouisRequest::default()
        };
        invariant(|policy| {
            bytes(
                &complete_data_louis_information(&start, &population, policy, &centering, &request)
                    .unwrap(),
            )
        });
        // Importance-sampling EM on both (issue #356 lifted its refusal of the counts).
        let rules = mantra_fit::ImportanceEmPolicy {
            draws: 40,
            iterations: 3,
            ..mantra_fit::ImportanceEmPolicy::default()
        };
        invariant(|policy| {
            bytes(
                &mantra_fit::fit_importance_em(
                    &start,
                    &population,
                    policy,
                    &importance_em_config(rules.clone()),
                )
                .unwrap(),
            )
        });
    }
}

fn importance_em_config(rules: mantra_fit::ImportanceEmPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(rules),
        ..FitConfig::default()
    }
}

/// Issue #304: the importance-sampling EM stage at every thread count, on each path that draws:
/// a sample grown by appending, failed draws counted, moment-adapted proposals refreshed from
/// their modes, and the final evaluation; another seed gives another run.
#[test]
fn the_importance_em_stage_is_thread_invariant_with_appended_and_failed_draws() {
    use mantra_fit::{AscentRule, ImportanceEmPolicy, ProposalPolicy};
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let evaluation = ImportanceSamplingPolicy {
        draws: 40,
        minimum_effective_sample_size: 1.0,
        ..ImportanceSamplingPolicy::default()
    };
    let appending = ImportanceEmPolicy {
        draws: 12,
        iterations: 6,
        ascent: AscentRule {
            alpha: 0.05,
            beta: 0.45,
            maximum_draws: 400,
            ..AscentRule::default()
        },
        final_evaluation: evaluation.clone(),
        ..ImportanceEmPolicy::default()
    };
    let first = invariant(|policy| {
        let result = mantra_fit::fit_importance_em(
            &plan,
            &population,
            policy,
            &importance_em_config(appending.clone()),
        )
        .unwrap();
        assert!(result.iterations.iter().any(|i| i.ascents.len() > 1));
        bytes(&result)
    });
    let reseeded = ImportanceEmPolicy {
        seed: appending.seed + 1,
        ..appending.clone()
    };
    let other = bytes(
        &mantra_fit::fit_importance_em(
            &plan,
            &population,
            &threads(2),
            &importance_em_config(reseeded),
        )
        .unwrap(),
    );
    assert_ne!(first, other);

    // A proposal thirty times too wide: some draws fail numerically and are counted.
    let wide = ImportanceEmPolicy {
        draws: 60,
        iterations: 2,
        proposal_scale: 30.0,
        final_evaluation: evaluation.clone(),
        ..ImportanceEmPolicy::default()
    };
    invariant(|policy| {
        let result = mantra_fit::fit_importance_em(
            &plan,
            &population,
            policy,
            &importance_em_config(wide.clone()),
        )
        .unwrap();
        assert!(result.iterations.iter().any(|i| i.failed_draws > 0));
        bytes(&result)
    });

    // Moment-adapted proposals, every subject below a high floor refreshed from its mode.
    let moments = ImportanceEmPolicy {
        draws: 40,
        iterations: 3,
        proposal_policy: ProposalPolicy::MomentAdaptation {
            refresh_below_effective_sample_size: 30.0,
        },
        final_evaluation: evaluation,
        ..ImportanceEmPolicy::default()
    };
    invariant(|policy| {
        bytes(
            &mantra_fit::fit_importance_em(
                &plan,
                &population,
                policy,
                &importance_em_config(moments.clone()),
            )
            .unwrap(),
        )
    });
}

/// Issue #304: the evaluation's diagnostics (each probe on its own stream) and a population prior
/// at every thread count, with a failed draw among them.
#[test]
fn the_importance_sampling_diagnostics_and_prior_are_thread_invariant() {
    use mantra_fit::{ImportanceDiagnosticsRequest, TailProbe};
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    let rules = ImportanceSamplingPolicy {
        draws: 60,
        proposal_scale: 30.0,
        minimum_effective_sample_size: 1.0,
        diagnostics: ImportanceDiagnosticsRequest {
            pareto_k: true,
            tail_probe: Some(TailProbe {
                degrees_of_freedom: 3.0,
            }),
            mode_probe: true,
        },
        ..ImportanceSamplingPolicy::default()
    };
    let prior = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [{"kind": "multivariate_normal", "parameters": ["A", "B"],
                     "measure": "natural", "mean": [9.0, 0.6],
                     "covariance": [[4.0, 0.0], [0.0, 0.25]]}]
    }))
    .unwrap();
    let config = FitConfig {
        population_prior: Some(Box::new(prior)),
        ..importance_config(rules)
    };
    let first = invariant(|policy| {
        let result = evaluate_importance_sampling(&plan, &population, policy, &config).unwrap();
        assert!(result.failed_draws > 0 && result.diagnostics.is_some());
        assert!(result.population_prior.is_some());
        bytes(&result)
    });
    // Another seed is another estimate and other probes.
    let other = FitConfig {
        importance_sampling: config.importance_sampling.clone().map(|rules| {
            ImportanceSamplingPolicy {
                seed: rules.seed + 1,
                ..rules
            }
        }),
        ..config.clone()
    };
    let moved =
        bytes(&evaluate_importance_sampling(&plan, &population, &threads(2), &other).unwrap());
    assert_ne!(first, moved);
}

#[test]
fn a_pipeline_of_saem_then_importance_sampling_is_thread_invariant() {
    let package: ModelPackage = load_model_package(&std::fs::read(root().join(LMM_MODEL)).unwrap())
        .unwrap()
        .package;
    let (_, population) = lmm_data(10);
    let stage =
        |id: &str, optimizer: OptimizerKind, config: FitConfig, from: Option<&str>| StageRequest {
            id: id.into(),
            optimizer,
            config,
            from: from.map(str::to_string),
            on_failure: StageFailurePolicy::Stop,
            continuation: ContinuationPolicy::AllowFiniteSeed,
            transfer: Default::default(),
            latent_seed: Default::default(),
            latent_structure: Default::default(),
        };
    let request = PipelineRequest {
        schema_version: FIT_PIPELINE_REQUEST_SCHEMA.into(),
        stages: vec![
            stage("saem", OptimizerKind::Saem, saem_config(saem_rules()), None),
            stage(
                "importance",
                OptimizerKind::ImportanceSampling,
                importance_config(ImportanceSamplingPolicy {
                    draws: 60,
                    minimum_effective_sample_size: 1.0,
                    ..ImportanceSamplingPolicy::default()
                }),
                Some("saem"),
            ),
        ],
    };
    invariant(|policy| {
        let result = run_pipeline(
            &package,
            &population,
            policy,
            &request,
            &|p: &ModelPackage| p.compile(),
        )
        .unwrap();
        assert_eq!(result.ran, 2);
        bytes(&result)
    });
}

fn posterior_rules() -> mantra_fit::PosteriorSamplingPolicy {
    mantra_fit::PosteriorSamplingPolicy {
        seed: 304,
        chains: 2,
        warmup: 12,
        draws: 8,
        retain_latent: true,
        ..mantra_fit::PosteriorSamplingPolicy::default()
    }
}

fn posterior_config(rules: mantra_fit::PosteriorSamplingPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(linear_gaussian_posterior::prior())),
        posterior_sampling: Some(rules),
        ..FitConfig::default()
    }
}

fn posterior_stage(
    kernel: OptimizerKind,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    rules: mantra_fit::PosteriorSamplingPolicy,
) -> mantra_fit::stage::StageResult {
    mantra_fit::stage::fit_stage(
        "posterior",
        kernel,
        plan,
        population,
        policy,
        &posterior_config(rules),
    )
    .unwrap()
}

const SAMPLERS: [OptimizerKind; 2] = [OptimizerKind::Nuts, OptimizerKind::MetropolisGibbs];

/// Every draw, retained effect, summary and chain statistic of both samplers' stages, each chain on
/// the chain axis and every potential's subjects inside its worker.
#[test]
fn the_posterior_samplers_are_thread_invariant() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    for kernel in SAMPLERS {
        let one = invariant(|policy| {
            let result = posterior_stage(kernel, &plan, &population, policy, posterior_rules());
            assert!(result.posterior_sample().unwrap().draws.is_some());
            bytes(&result)
        });
        let other = bytes(&posterior_stage(
            kernel,
            &plan,
            &population,
            &threads(1),
            mantra_fit::PosteriorSamplingPolicy {
                seed: 7,
                ..posterior_rules()
            },
        ));
        assert_ne!(one, other, "{kernel:?}");
    }
}

/// Issue #362: NUTS with its gradients' engine passes in lanes, on the calibration study's
/// posterior (eight subjects of one shape, a one-compartment kernel): the same bytes at every lane
/// count and every thread count as with no lanes, and Metropolis-within-Gibbs, which takes no
/// gradient, the same with lanes asked for and none offered.
#[test]
fn the_posterior_samplers_are_the_same_bytes_with_their_passes_in_lanes() {
    let root = root();
    let plan = mantra_model::load_model_package(
        &std::fs::read(root.join("validation/posterior_sbc/fixtures/iv_bolus.model.json")).unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_event_document(
        &load_event_document(
            &std::fs::read(root.join("validation/first_order_cost/fixtures/sbc.events.json"))
                .unwrap(),
        )
        .unwrap()
        .document,
    )
    .unwrap();
    let prior: mantra_fit::population_prior::PopulationPriorDocument = serde_json::from_slice(
        &std::fs::read(root.join("validation/first_order_cost/fixtures/sbc.prior.json")).unwrap(),
    )
    .unwrap();
    let config = FitConfig {
        population_prior: Some(Box::new(prior)),
        ..posterior_config(posterior_rules())
    };
    for kernel in SAMPLERS {
        let run = |policy: &RuntimePolicy| {
            mantra_fit::stage::fit_stage("posterior", kernel, &plan, &population, policy, &config)
                .unwrap()
        };
        let reference = run(&threads(1));
        assert!(reference.posterior_sample().unwrap().lanes.is_none());
        let reference = bytes(&reference);
        let mut in_lanes = 0;
        for lanes in [2, 4, 8] {
            for count in THREADS {
                let result = run(&RuntimePolicy {
                    lanes: Some(lanes),
                    ..threads(count)
                });
                let used = result.posterior_sample().unwrap().lanes.unwrap();
                assert_eq!(used.requested, lanes);
                in_lanes += used.passes_in_lanes;
                if kernel == OptimizerKind::MetropolisGibbs {
                    assert_eq!(used.passes_offered, 0);
                }
                assert_eq!(
                    bytes(&result),
                    reference,
                    "{kernel:?}: {lanes} lanes, {count} threads"
                );
            }
        }
        // Control: NUTS took passes in lanes.
        assert_eq!(in_lanes > 0, kernel == OptimizerKind::Nuts, "{kernel:?}");
    }
}

/// NUTS from an intercept near zero, with a declared step of 0.5 and no warm-up to shrink it: a
/// trajectory that crosses an individual intercept below zero, where the model has no prediction,
/// ends on a failed gradient, and one whose energy error passes the threshold diverges. Both are
/// counted apart, unqualify the run, and are the same at every thread count.
#[test]
fn nuts_divergences_and_failed_gradients_are_counted_the_same_at_every_thread_count() {
    let plan = with_intercept(0.4);
    let (_, population) = lmm_data(10);
    let rules = mantra_fit::PosteriorSamplingPolicy {
        warmup: 0,
        nuts: Some(mantra_fit::posterior_sampling::nuts::NutsSettings {
            initial_step_size: 0.5,
            ..Default::default()
        }),
        ..posterior_rules()
    };
    let one = invariant(|policy| {
        let result = posterior_stage(
            OptimizerKind::Nuts,
            &plan,
            &population,
            policy,
            rules.clone(),
        );
        let sample = result.posterior_sample().unwrap();
        assert!(sample.counts.divergences > 0);
        assert!(sample.counts.failed_transitions > 0);
        assert!(!sample.qualified());
        assert!(sample
            .qualification
            .reasons
            .iter()
            .any(|why| why.contains("numerically failed gradient")));
        bytes(&result)
    });
    assert!(one.contains("initial amount"));
}

/// Metropolis-within-Gibbs from an intercept near zero: a subject proposal that puts its
/// individual intercept below zero cannot be evaluated, is rejected, counted and named.
#[test]
fn failed_gibbs_proposals_are_counted_the_same_at_every_thread_count() {
    let plan = with_intercept(0.4);
    let (_, population) = lmm_data(10);
    let one = invariant(|policy| {
        let result = posterior_stage(
            OptimizerKind::MetropolisGibbs,
            &plan,
            &population,
            policy,
            posterior_rules(),
        );
        let sample = result.posterior_sample().unwrap();
        // Counted in the phase they fell in (here warm-up, which does not unqualify), and named.
        assert!(sample.counts.failed_proposals + sample.counts.warmup_failed_proposals > 0);
        bytes(&result)
    });
    assert!(one.contains("initial amount"));
}

/// Metropolis-within-Gibbs where a third of the subject proposals put a sample's prediction so
/// far in the tail that its proportional variance underflows to zero (gate GB): each is a
/// rejection of zero density, counted as such and never a failure, and the run is the same at
/// every thread count.
#[test]
fn zero_density_proposals_are_rejections_counted_the_same_at_every_thread_count() {
    let plan = tail_posterior::plan();
    let population = tail_posterior::population();
    let config = FitConfig {
        population_prior: Some(Box::new(tail_posterior::prior())),
        ..posterior_config(mantra_fit::PosteriorSamplingPolicy {
            start: mantra_fit::posterior_sampling::StartPolicy::Package { jitter: 0.0 },
            ..posterior_rules()
        })
    };
    let one = invariant(|policy| {
        let result = mantra_fit::stage::fit_stage(
            "posterior",
            OptimizerKind::MetropolisGibbs,
            &plan,
            &population,
            policy,
            &config,
        )
        .unwrap();
        let sample = result.posterior_sample().unwrap();
        let zero: usize = sample
            .chains
            .iter()
            .map(|chain| match chain {
                mantra_fit::posterior_sampling::ChainReport::MetropolisGibbs {
                    warmup,
                    sampling,
                    ..
                } => (0..3)
                    .map(|k| warmup.subjects[k].zero_density + sampling.subjects[k].zero_density)
                    .sum(),
                _ => 0,
            })
            .sum();
        assert!(zero > 0);
        assert_eq!(
            sample.counts.failed_proposals + sample.counts.warmup_failed_proposals,
            0
        );
        assert!(!sample
            .qualification
            .reasons
            .iter()
            .any(|why| why.contains("could not be evaluated")));
        bytes(&result)
    });
    assert!(one.contains("zero_density"));
}

fn npag_config(bootstrap: &str, seed: u64) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: Some(
            serde_json::from_value(json!({
                // ETA_A below -10 puts the intercept below zero: those points fail.
                "box": {"lower": [-14.0, -0.6], "upper": [4.0, 0.6]},
                "initial_points": 64,
                "seed": seed,
                "probes": 16,
                "grid": {"max_cycles": 6},
                "shared": {"max_rounds": 2},
                "bootstrap": {"replicates": 3, "seed": 9, "mode": bootstrap},
            }))
            .unwrap(),
        ),
        ..FitConfig::default()
    }
}

/// NPAG's stage (issue #304): its grid, interior point, shared parameters' EM step, off-grid
/// probes and both bootstraps, with support points that fail to evaluate (recorded, never
/// weighted), are the same bytes at every thread count, and another Sobol' seed moves them.
#[test]
fn the_npag_stage_is_thread_invariant_with_failed_support_points() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    for bootstrap in ["fixed_support", "adaptive"] {
        let one = invariant(|policy| {
            let result = mantra_fit::stage::fit_stage(
                "npag",
                OptimizerKind::Npag,
                &plan,
                &population,
                policy,
                &npag_config(bootstrap, 304),
            )
            .unwrap();
            let fit = result.support_distribution().unwrap();
            assert!(!fit.failed_points.is_empty());
            assert!(fit.failed_points.iter().all(|f| f.eta[0] < -10.0));
            assert!(fit.support.iter().all(|p| p.eta[0] >= -10.0));
            assert_eq!(fit.bootstrap.as_ref().unwrap().replicates.len(), 3);
            assert!(!fit.shared_parameters.is_empty());
            bytes(&result)
        });
        let other = bytes(
            &mantra_fit::stage::fit_stage(
                "npag",
                OptimizerKind::Npag,
                &plan,
                &population,
                &threads(1),
                &npag_config(bootstrap, 305),
            )
            .unwrap(),
        );
        assert_ne!(one, other, "{bootstrap}");
    }
}

/// Each sampler's stage interrupted inside its chains (every segment after the second removed)
/// resumes from its checkpoints to the bytes of a run never checkpointed, at another thread count.
#[test]
fn an_interrupted_posterior_stage_resumes_to_the_same_bytes() {
    let plan = plan(LMM_MODEL);
    let (_, population) = lmm_data(10);
    for kernel in SAMPLERS {
        let root = std::env::temp_dir().join(format!(
            "mantra-posterior-resume-{}-{}",
            kernel.name(),
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let run = |policy: &RuntimePolicy, checkpointed: bool| {
            let work = || posterior_stage(kernel, &plan, &population, policy, posterior_rules());
            if checkpointed {
                let store = mantra_jobs::Checkpoint::new(&root, "request").unwrap();
                mantra_fit::checkpointing::Checkpointing::new(store, 4)
                    .unwrap()
                    .install(work)
            } else {
                work()
            }
        };
        let plain = bytes(&run(&threads(1), false));
        assert_eq!(bytes(&run(&threads(2), true)), plain, "{kernel:?}");
        let mut removed = 0;
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else if let Some(k) = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_prefix("segment-"))
                    .and_then(|rest| rest.strip_suffix(".json"))
                    .and_then(|k| k.parse::<usize>().ok())
                {
                    if k >= 2 {
                        std::fs::remove_file(&path).unwrap();
                        removed += 1;
                    }
                }
            }
        }
        // 20 transitions per chain in segments of 4: five each, three of them removed per chain.
        assert_eq!(removed, 6, "{kernel:?}");
        assert_eq!(bytes(&run(&threads(8), true)), plain, "{kernel:?}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
