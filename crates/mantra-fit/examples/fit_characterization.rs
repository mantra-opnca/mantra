//! Issue #231: characterization harness for the optimizer-plumbing consolidation.
//!
//! Runs every production `OptimizerKind`, the experimental trust-region variants, the
//! occasion/group/group+occasion/group-chain fitters and their uncertainty reports on small
//! fixtures, and writes one JSON document per case. The documents hold the *whole* serialized
//! result (fitted model, objective, convergence flag, iteration trace with rejection reasons and
//! evaluation counts, boundary diagnostics, failures) or the error text, so two builds of this
//! example can be compared byte for byte: `just consolidation-invariance <baseline>` builds it at a
//! baseline commit and at the working tree and requires every case file to be identical.
//!
//! A committed snapshot is deliberately not used: `exp`/`ln`/`pow` come from the platform libm, so
//! exact floats are a property of one machine. Same machine, two builds is the comparison that
//! means "the refactor changed nothing".
//!
//! Each case runs at 1 and 4 threads and the two documents must agree, which is the fit-level
//! thread-count invariance contract for every path at once.
//!
//! Uses only the public API, so the same source builds against the baseline and the refactored
//! crate.

#[path = "../tests/support/group_chain.rs"]
mod group_chain;
#[path = "../tests/support/population_mixture.rs"]
mod population_mixture;

use std::collections::BTreeMap;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use mantra_data::SegmentedPopulation;
use mantra_fit::group_chain_fit::{fit_trust_region_group_chain_experimental, GroupChainFitConfig};
use mantra_fit::group_chain_uncertainty::{
    estimate_group_chain_parameter_uncertainty, GroupChainParameterUncertaintyRequest,
};
use mantra_fit::group_fit::{fit_trust_region_group_experimental, GroupFitConfig};
use mantra_fit::group_occasion_fit::{
    fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion_experimental, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{
    estimate_group_occasion_parameter_uncertainty, estimate_group_parameter_uncertainty,
    estimate_occasion_parameter_uncertainty, estimate_parameter_uncertainty,
    fit_rtr_block_diagonal_masked_experimental, fit_rtr_intrinsic_experimental, fit_with_optimizer,
    DofvQualificationPolicy, DrawConstruction, FitConfig, FixedEffectMetric,
    GroupOccasionParameterUncertaintyRequest, GroupParameterUncertaintyRequest,
    OccasionParameterUncertaintyRequest, OptimizerKind, ParameterUncertaintyRequest,
    UncertaintyDrawRequest,
};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{
    load_model_package, EtaPredictorMode, ExecutableModelPlan, LaplaceGradientBackend,
    ModelPackage, RtrCurvature, RuntimePolicy,
};
use mantra_types::Result;
use serde::Serialize;
use serde_json::{json, Value};

/// Every production optimizer, by its public name. Hand-written on purpose: the harness must build
/// unchanged against the pre-consolidation baseline, which has no catalog to iterate.
const OPTIMIZERS: [(OptimizerKind, &str); 8] = [
    (OptimizerKind::NaturalGradient, "natural-gradient"),
    (OptimizerKind::Fisher, "fisher"),
    (OptimizerKind::Euclidean, "euclidean"),
    (OptimizerKind::Bfgs, "bfgs"),
    (OptimizerKind::Lbfgs, "lbfgs"),
    (OptimizerKind::Rbfgs, "rbfgs"),
    (OptimizerKind::Rtr, "rtr"),
    (OptimizerKind::JointSimultaneous, "joint-simultaneous"),
];

const THREAD_COUNTS: [usize; 2] = [1, 4];
const LOGDET_STEP: f64 = 1e-4;

struct Inputs {
    package: ModelPackage,
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Loads and compiles the way the CLI's `load` + `compile_checked` do.
fn load(model: &str, events: &str) -> Inputs {
    let package = load_model_package(&fs::read(root().join(model)).expect("model fixture"))
        .expect("model fixture loads")
        .package;
    let document =
        mantra_data::load_event_document(&fs::read(root().join(events)).expect("event fixture"))
            .expect("event fixture loads")
            .document;
    let population = mantra_data::compile_event_document(&document).expect("events compile");
    let plan = package.compile().expect("model fixture compiles");
    if let Some(occasion_block) = plan.occasion_block.as_ref() {
        mantra_engine::occasions::validate_rule_against_declarations(
            &occasion_block.rule,
            &population.declarations,
        )
        .expect("occasion rule matches the events");
    }
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .expect("covariates bind");
    Inputs {
        package,
        plan,
        population,
    }
}

fn package_for(plan: &ExecutableModelPlan) -> ModelPackage {
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": plan.model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
}

fn threads(count: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(count),
        ..RuntimePolicy::default()
    }
}

fn iterations(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        ..FitConfig::default()
    }
}

fn draws(construction: DrawConstruction) -> Option<UncertaintyDrawRequest> {
    Some(UncertaintyDrawRequest {
        count: 16,
        construction,
        ..UncertaintyDrawRequest::default()
    })
}

const CONSTRUCTIONS: [(DrawConstruction, &str); 2] = [
    (DrawConstruction::Affine, "affine"),
    (DrawConstruction::ConnectionAware, "connection-aware"),
];

struct Harness {
    out: PathBuf,
    filter: Option<String>,
    written: usize,
    thread_mismatches: Vec<String>,
}

impl Harness {
    /// Runs `case` once per thread count, writes the single-thread document, and records a
    /// mismatch if any thread count produced a different one. An `Err` or a panic is part of the
    /// characterized behavior, not a harness failure.
    fn record<T: Serialize>(&mut self, name: &str, case: impl Fn(&RuntimePolicy) -> Result<T>) {
        if self
            .filter
            .as_ref()
            .is_some_and(|filter| !name.contains(filter.as_str()))
        {
            return;
        }
        let documents: Vec<String> = THREAD_COUNTS
            .iter()
            .map(|&count| {
                let policy = threads(count);
                // Only `fit_with_optimizer` resets the thread-local evaluation counters; a fitter
                // called directly would otherwise report the previous case's leftovers in its
                // first trace entry.
                mantra_engine::eval_counts::reset();
                let value = match catch_unwind(AssertUnwindSafe(|| case(&policy))) {
                    Ok(Ok(result)) => serde_json::to_value(&result).expect("result serializes"),
                    Ok(Err(error)) => json!({ "error": error.to_string() }),
                    Err(panic) => json!({
                        "panic": panic
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_else(|| "non-string panic payload".into())
                    }),
                };
                serde_json::to_string_pretty(&sorted(value)).expect("document serializes")
            })
            .collect();
        let file = format!("{}.json", name.replace('/', "__"));
        if documents
            .iter()
            .any(|document| without_thread_count(document) != without_thread_count(&documents[0]))
        {
            self.thread_mismatches.push(name.to_string());
            // Keep the disagreeing document beside the case files, for diffing.
            let directory = self.out.join("thread-mismatch");
            fs::create_dir_all(&directory).expect("mismatch directory");
            fs::write(directory.join(&file), &documents[1]).expect("mismatch document writes");
        }
        let path = self.out.join(file);
        fs::write(&path, &documents[0]).expect("case document writes");
        self.written += 1;
        eprintln!("  {name}");
    }
}

/// Uncertainty reports record the policy's `num_threads` as provenance; that line is the one
/// legitimate difference between the 1- and 4-thread documents.
fn without_thread_count(document: &str) -> String {
    document
        .lines()
        .filter(|line| !line.trim_start().starts_with("\"num_threads\":"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Key-sorted copy, so the document does not depend on whether `serde_json` preserves insertion
/// order in this build.
fn sorted(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| (key, sorted(value)))
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(sorted).collect()),
        other => other,
    }
}

fn eta_only_cases(harness: &mut Harness) {
    let base = load(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
    );
    for (kind, name) in OPTIMIZERS {
        for max_iterations in [0, 1, 6] {
            harness.record(
                &format!("base/{name}/iterations-{max_iterations}"),
                |policy| {
                    fit_with_optimizer(
                        kind,
                        &base.plan,
                        &base.population,
                        policy,
                        &iterations(max_iterations),
                    )
                },
            );
        }
        for (mode, mode_name) in [
            (EtaPredictorMode::AcceptedStep, "accepted-step"),
            (
                EtaPredictorMode::AcceptedStepAndLineSearch,
                "accepted-step-and-line-search",
            ),
        ] {
            harness.record(&format!("predictor/{name}/{mode_name}"), |policy| {
                let policy = RuntimePolicy {
                    eta_predictor: mode,
                    ..policy.clone()
                };
                fit_with_optimizer(kind, &base.plan, &base.population, &policy, &iterations(6))
            });
        }
        for (metric, metric_name) in [
            (FixedEffectMetric::EtaZeroExpected, "eta-zero"),
            (
                FixedEffectMetric::ConditionalGaussNewton,
                "conditional-gauss-newton",
            ),
        ] {
            harness.record(&format!("fixed-metric/{name}/{metric_name}"), |policy| {
                let config = FitConfig {
                    fixed_effect_metric: metric,
                    ..iterations(4)
                };
                fit_with_optimizer(kind, &base.plan, &base.population, policy, &config)
            });
        }
    }
    harness.record("base/rtr-intrinsic", |policy| {
        fit_rtr_intrinsic_experimental(&base.plan, &base.population, policy, &iterations(4))
    });
    harness.record("base/rtr-block-diagonal-masked", |policy| {
        fit_rtr_block_diagonal_masked_experimental(
            &base.plan,
            &base.population,
            policy,
            &iterations(4),
        )
    });
    harness.record("base/rtr/adaptive-curvature", |policy| {
        let policy = RuntimePolicy {
            rtr_curvature: RtrCurvature::Adaptive,
            ..policy.clone()
        };
        fit_with_optimizer(
            OptimizerKind::Rtr,
            &base.plan,
            &base.population,
            &policy,
            &iterations(8),
        )
    });
    for (backend, backend_name) in [
        (
            LaplaceGradientBackend::FullImplicitClosure,
            "full-implicit-closure",
        ),
        (LaplaceGradientBackend::ImplicitAdjoint, "implicit-adjoint"),
    ] {
        for (kind, name) in OPTIMIZERS {
            harness.record(&format!("backend/{name}/{backend_name}"), |policy| {
                let policy = RuntimePolicy {
                    laplace_gradient_backend: backend,
                    ..policy.clone()
                };
                fit_with_optimizer(kind, &base.plan, &base.population, &policy, &iterations(4))
            });
        }
    }

    let held_request: mantra_model::held::HeldParameterRequest = serde_json::from_slice(
        &fs::read(root().join("validation/basic/fixtures/simple_initial.held-request.json"))
            .expect("held request fixture"),
    )
    .expect("held request parses");
    let held =
        mantra_model::held::resolve_held_parameters(&base.package.scientific_model, &held_request)
            .expect("held request resolves");
    let held_plan = base
        .plan
        .with_held_parameters(&held)
        .expect("held parameters apply");

    let failures = load(
        "validation/error-handling/fixtures/oral_1eta_lognormal.model.json",
        "validation/error-handling/fixtures/mixed_population.events.json",
    );
    let lumped = load(
        "fixtures/one_compartment_oral_iov_lumped.model.json",
        "fixtures/one_compartment_oral_iov_lumped.events.json",
    );
    // A `nonnegative` fixed effect is the one domain whose square chart needs canonicalizing after
    // a step (`canonicalize_fixed_coordinates`); no committed population fixture declares one.
    let canonical_plan = {
        let mut document: Value = serde_json::from_slice(
            &fs::read(root().join("validation/basic/fixtures/simple_initial.model.json"))
                .expect("model fixture"),
        )
        .expect("model fixture parses");
        let parameters = document["scientific_model"]["parameters"]
            .as_array_mut()
            .expect("parameters");
        let ka = parameters
            .iter_mut()
            .find(|parameter| parameter["id"] == "Ka")
            .expect("Ka");
        ka["domain"] = json!("nonnegative");
        ka["value"] = json!(0.05);
        load_model_package(&serde_json::to_vec(&document).unwrap())
            .expect("nonnegative-Ka model loads")
            .package
            .compile()
            .expect("nonnegative-Ka model compiles")
    };
    let mixture_population = population_mixture::truth_population(7);
    let mixture = |fixture: &str| {
        load_model_package(
            &fs::read(
                root()
                    .join("validation/population_mixture/fixtures")
                    .join(fixture),
            )
            .expect("mixture fixture"),
        )
        .expect("mixture fixture loads")
        .package
        .compile()
        .expect("mixture fixture compiles")
    };
    let mixture_fixed = mixture("two_class_recovery.model.json");
    let mixture_fit_weights = mixture("two_class_recovery_fit_weights.model.json");

    for (kind, name) in OPTIMIZERS {
        harness.record(&format!("held/{name}"), |policy| {
            fit_with_optimizer(kind, &held_plan, &base.population, policy, &iterations(6))
        });
        for (retry, retry_name) in [(true, "retry"), (false, "no-retry")] {
            harness.record(&format!("failures/{name}/{retry_name}"), |policy| {
                let policy = RuntimePolicy {
                    capture_subject_failures: true,
                    retry_captured_subjects: retry,
                    ..policy.clone()
                };
                fit_with_optimizer(
                    kind,
                    &failures.plan,
                    &failures.population,
                    &policy,
                    &iterations(6),
                )
            });
        }
        harness.record(&format!("failures/{name}/uncaptured"), |policy| {
            fit_with_optimizer(
                kind,
                &failures.plan,
                &failures.population,
                policy,
                &iterations(3),
            )
        });
        harness.record(&format!("iov-lumped/{name}"), |policy| {
            fit_with_optimizer(
                kind,
                &lumped.plan,
                &lumped.population,
                policy,
                &iterations(4),
            )
        });
        harness.record(&format!("canonicalize/{name}"), |policy| {
            fit_with_optimizer(
                kind,
                &canonical_plan,
                &base.population,
                policy,
                &iterations(6),
            )
        });
        harness.record(&format!("mixture/{name}/fixed-weights"), |policy| {
            fit_with_optimizer(
                kind,
                &mixture_fixed,
                &mixture_population,
                policy,
                &iterations(6),
            )
        });
        harness.record(&format!("mixture/{name}/fit-weights"), |policy| {
            fit_with_optimizer(
                kind,
                &mixture_fit_weights,
                &mixture_population,
                policy,
                &iterations(6),
            )
        });
        harness.record(&format!("mixture/{name}/fit-weights-predictor"), |policy| {
            let policy = RuntimePolicy {
                eta_predictor: EtaPredictorMode::AcceptedStep,
                ..policy.clone()
            };
            fit_with_optimizer(
                kind,
                &mixture_fit_weights,
                &mixture_population,
                &policy,
                &iterations(4),
            )
        });
        // A structure the eta-only fitters reject: the error text is characterized too.
        harness.record(&format!("rejected-occasion/{name}"), |policy| {
            let occasion = load(
                "fixtures/one_compartment_oral_iov_formulation.model.json",
                "fixtures/one_compartment_oral_iov.events.json",
            );
            fit_with_optimizer(
                kind,
                &occasion.plan,
                &occasion.population,
                policy,
                &iterations(1),
            )
        });
    }

    // Eight subjects keep a `generic_ode` fit of every optimizer inside the harness's time budget.
    let generic_ode = {
        let mut inputs = load(
            "validation/transit_absorption/fixtures/transit_population_initial.model.json",
            "validation/transit_absorption/fixtures/transit_population.events.json",
        );
        inputs.population.subjects.truncate(8);
        inputs.population.total_records = inputs
            .population
            .subjects
            .iter()
            .map(|subject| subject.events.len())
            .sum();
        inputs
    };
    for (kind, name) in OPTIMIZERS {
        harness.record(&format!("generic-ode/{name}"), |policy| {
            fit_with_optimizer(
                kind,
                &generic_ode.plan,
                &generic_ode.population,
                policy,
                &iterations(2),
            )
        });
    }

    for (construction, construction_name) in CONSTRUCTIONS {
        harness.record(
            &format!("uncertainty/eta-only/{construction_name}"),
            |policy| {
                let fit = fit_with_optimizer(
                    OptimizerKind::Rtr,
                    &base.plan,
                    &base.population,
                    policy,
                    &iterations(30),
                )?;
                let request = ParameterUncertaintyRequest {
                    draws: draws(construction),
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..ParameterUncertaintyRequest::default()
                };
                estimate_parameter_uncertainty(
                    &base.package,
                    &fit,
                    &base.population,
                    policy,
                    &request,
                )
            },
        );
    }
    harness.record("uncertainty/eta-only/held", |policy| {
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &held_plan,
            &base.population,
            policy,
            &iterations(30),
        )?;
        estimate_parameter_uncertainty(
            &base.package,
            &fit,
            &base.population,
            policy,
            &ParameterUncertaintyRequest::default(),
        )
    });
}

/// The stopping rules. Short iteration budgets never converge, so without these the gradient test,
/// each optimizer's plateau rule, the already-converged trace entry and the radius-collapse exit
/// would go uncharacterized.
fn stopping_configs() -> [(&'static str, FitConfig); 4] {
    [
        (
            "to-convergence",
            FitConfig {
                max_iterations: 200,
                ..FitConfig::default()
            },
        ),
        (
            "loose-gradient",
            FitConfig {
                max_iterations: 200,
                gradient_tolerance: 1e-1,
                ..FitConfig::default()
            },
        ),
        (
            "already-converged",
            FitConfig {
                max_iterations: 5,
                gradient_tolerance: 1e9,
                ..FitConfig::default()
            },
        ),
        (
            "plateau",
            FitConfig {
                max_iterations: 200,
                gradient_tolerance: 1e-12,
                objective_tolerance: 1e-3,
                plateau_gradient_multiplier: 1e15,
                ..FitConfig::default()
            },
        ),
    ]
}

fn stopping_cases(harness: &mut Harness) {
    let base = load(
        "validation/basic/fixtures/simple_initial.model.json",
        "validation/basic/fixtures/simple_population.events.json",
    );
    for (stop, config) in stopping_configs() {
        for (kind, name) in OPTIMIZERS {
            harness.record(&format!("stopping/{name}/{stop}"), |policy| {
                fit_with_optimizer(kind, &base.plan, &base.population, policy, &config)
            });
        }
        harness.record(&format!("stopping/rtr-intrinsic/{stop}"), |policy| {
            fit_rtr_intrinsic_experimental(&base.plan, &base.population, policy, &config)
        });

        let occasion = load(
            "fixtures/one_compartment_oral_iov_formulation.model.json",
            "fixtures/one_compartment_oral_iov.events.json",
        );
        harness.record(&format!("stopping/occasion/{stop}"), |policy| {
            fit_trust_region_occasion_experimental(
                &occasion.plan,
                &occasion.population,
                policy,
                &OccasionFitConfig {
                    fit: config.clone(),
                    inner: OccasionInnerTreatment::WarmStartWithPredictor,
                    logdet_gradient:
                        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                            step: LOGDET_STEP,
                        },
                },
            )
        });
        // The two-subject IOV fixture stalls at the minimum radius; the period-recovery cohort is
        // the occasion fit that actually reaches its gradient and plateau exits.
        let period = load(
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
            "validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json",
        );
        harness.record(&format!("stopping/occasion-period/{stop}"), |policy| {
            fit_trust_region_occasion_experimental(
                &period.plan,
                &period.population,
                policy,
                &OccasionFitConfig {
                    fit: FitConfig {
                        max_iterations: config.max_iterations.min(60),
                        ..config.clone()
                    },
                    inner: OccasionInnerTreatment::WarmStartWithPredictor,
                    logdet_gradient:
                        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                            step: LOGDET_STEP,
                        },
                },
            )
        });
        let group = load(
            "fixtures/one_compartment_iv_bolus_group_only.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        );
        harness.record(&format!("stopping/group/{stop}"), |policy| {
            fit_trust_region_group_experimental(
                &group.plan,
                &group.population,
                policy,
                &GroupFitConfig {
                    fit: config.clone(),
                    logdet_step: LOGDET_STEP,
                },
            )
        });
        let group_occasion = load(
            "fixtures/one_compartment_iv_bolus_group_iov.model.json",
            "fixtures/one_compartment_iv_bolus_group_iov.events.json",
        );
        harness.record(&format!("stopping/group-occasion/{stop}"), |policy| {
            fit_trust_region_group_occasion_experimental(
                &group_occasion.plan,
                &group_occasion.population,
                policy,
                &GroupOccasionFitConfig {
                    fit: config.clone(),
                    logdet_step: LOGDET_STEP,
                },
            )
        });
        let chain_population = group_chain::generate_population(0x81_0081_0081_0D51);
        let chain_plan =
            group_chain::group_chain_model(4.0, group_chain::TRUE_V, 0.4, 0.06, 0.04, Some(0.13))
                .compile()
                .expect("group-chain model compiles");
        harness.record(&format!("stopping/group-chain/{stop}"), |policy| {
            fit_trust_region_group_chain_experimental(
                &chain_plan,
                &chain_population,
                &RuntimePolicy {
                    num_threads: policy.num_threads,
                    ..group_chain::eta_policy()
                },
                &GroupChainFitConfig {
                    fit: FitConfig {
                        max_iterations: config.max_iterations.min(40),
                        ..config.clone()
                    },
                    logdet_step: LOGDET_STEP,
                },
            )
        });
    }
}

fn occasion_cases(harness: &mut Harness) {
    let occasion = load(
        "fixtures/one_compartment_oral_iov_formulation.model.json",
        "fixtures/one_compartment_oral_iov.events.json",
    );
    let period = load(
        "validation/nested_random_effects/fixtures/one_compartment_period_recovery.model.json",
        "validation/nested_random_effects/fixtures/one_compartment_period_recovery.events.json",
    );
    let config = |inner, max_iterations| OccasionFitConfig {
        fit: iterations(max_iterations),
        inner,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: LOGDET_STEP,
        },
    };
    for (inner, name) in [
        (OccasionInnerTreatment::ColdStart, "cold-start"),
        (OccasionInnerTreatment::WarmStart, "warm-start"),
        (
            OccasionInnerTreatment::WarmStartWithPredictor,
            "warm-start-with-predictor",
        ),
        (
            OccasionInnerTreatment::InexactInner {
                max_inner_iterations: 1,
            },
            "inexact-inner",
        ),
    ] {
        harness.record(&format!("occasion/{name}"), |policy| {
            fit_trust_region_occasion_experimental(
                &occasion.plan,
                &occasion.population,
                policy,
                &config(inner, 6),
            )
        });
    }
    harness.record("occasion/period", |policy| {
        fit_trust_region_occasion_experimental(
            &period.plan,
            &period.population,
            policy,
            &config(OccasionInnerTreatment::WarmStartWithPredictor, 4),
        )
    });
    for (construction, construction_name) in CONSTRUCTIONS {
        harness.record(
            &format!("uncertainty/occasion/{construction_name}"),
            |policy| {
                let fit = fit_trust_region_occasion_experimental(
                    &occasion.plan,
                    &occasion.population,
                    policy,
                    &config(OccasionInnerTreatment::WarmStartWithPredictor, 12),
                )?;
                let request = OccasionParameterUncertaintyRequest {
                    draws: draws(construction),
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..OccasionParameterUncertaintyRequest::default()
                };
                estimate_occasion_parameter_uncertainty(
                    &occasion.package,
                    &fit,
                    &occasion.population,
                    policy,
                    &request,
                )
            },
        );
    }
}

fn group_cases(harness: &mut Harness) {
    let group = load(
        "fixtures/one_compartment_iv_bolus_group_only.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    );
    let group_config = |max_iterations| GroupFitConfig {
        fit: iterations(max_iterations),
        logdet_step: LOGDET_STEP,
    };
    harness.record("group/fit", |policy| {
        fit_trust_region_group_experimental(
            &group.plan,
            &group.population,
            policy,
            &group_config(6),
        )
    });
    for (construction, construction_name) in CONSTRUCTIONS {
        harness.record(
            &format!("uncertainty/group/{construction_name}"),
            |policy| {
                let fit = fit_trust_region_group_experimental(
                    &group.plan,
                    &group.population,
                    policy,
                    &group_config(12),
                )?;
                let request = GroupParameterUncertaintyRequest {
                    draws: draws(construction),
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..GroupParameterUncertaintyRequest::default()
                };
                estimate_group_parameter_uncertainty(
                    &group.package,
                    &fit,
                    &group.population,
                    policy,
                    &request,
                )
            },
        );
    }

    let group_occasion = load(
        "fixtures/one_compartment_iv_bolus_group_iov.model.json",
        "fixtures/one_compartment_iv_bolus_group_iov.events.json",
    );
    let group_occasion_config = |max_iterations| GroupOccasionFitConfig {
        fit: iterations(max_iterations),
        logdet_step: LOGDET_STEP,
    };
    harness.record("group-occasion/fit", |policy| {
        fit_trust_region_group_occasion_experimental(
            &group_occasion.plan,
            &group_occasion.population,
            policy,
            &group_occasion_config(6),
        )
    });
    for (construction, construction_name) in CONSTRUCTIONS {
        harness.record(
            &format!("uncertainty/group-occasion/{construction_name}"),
            |policy| {
                let fit = fit_trust_region_group_occasion_experimental(
                    &group_occasion.plan,
                    &group_occasion.population,
                    policy,
                    &group_occasion_config(12),
                )?;
                let request = GroupOccasionParameterUncertaintyRequest {
                    draws: draws(construction),
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..GroupOccasionParameterUncertaintyRequest::default()
                };
                estimate_group_occasion_parameter_uncertainty(
                    &group_occasion.package,
                    &fit,
                    &group_occasion.population,
                    policy,
                    &request,
                )
            },
        );
    }

    let chain_population = group_chain::generate_population(0x81_0081_0081_0D51);
    let chain_plan =
        group_chain::group_chain_model(4.0, group_chain::TRUE_V, 0.4, 0.06, 0.04, Some(0.13))
            .compile()
            .expect("group-chain model compiles");
    let chain_package = package_for(&chain_plan);
    let chain_policy = |policy: &RuntimePolicy| RuntimePolicy {
        num_threads: policy.num_threads,
        ..group_chain::eta_policy()
    };
    let chain_config = |max_iterations| GroupChainFitConfig {
        fit: FitConfig {
            max_iterations,
            ..group_chain::fit_config().fit
        },
        logdet_step: LOGDET_STEP,
    };
    harness.record("group-chain/fit", |policy| {
        fit_trust_region_group_chain_experimental(
            &chain_plan,
            &chain_population,
            &chain_policy(policy),
            &chain_config(6),
        )
    });
    for (construction, construction_name) in CONSTRUCTIONS {
        harness.record(
            &format!("uncertainty/group-chain/{construction_name}"),
            |policy| {
                let policy = chain_policy(policy);
                let fit = fit_trust_region_group_chain_experimental(
                    &chain_plan,
                    &chain_population,
                    &policy,
                    &chain_config(12),
                )?;
                let request = GroupChainParameterUncertaintyRequest {
                    draws: draws(construction),
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..GroupChainParameterUncertaintyRequest::default()
                };
                estimate_group_chain_parameter_uncertainty(
                    &chain_package,
                    &fit,
                    &chain_population,
                    &policy,
                    &request,
                )
            },
        );
    }
}

fn main() {
    let mut out = None;
    let mut filter = None;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--filter" => {
                filter = Some(args[i + 1].clone());
                i += 2;
            }
            other => panic!("unknown argument {other}; expected --out DIR [--filter SUBSTRING]"),
        }
    }
    let out = out.expect("--out DIR is required");
    fs::create_dir_all(&out).expect("output directory");
    // A case that panics is recorded as such; keep its backtrace out of the log.
    std::panic::set_hook(Box::new(|_| {}));

    let mut harness = Harness {
        out,
        filter,
        written: 0,
        thread_mismatches: Vec::new(),
    };
    eta_only_cases(&mut harness);
    stopping_cases(&mut harness);
    occasion_cases(&mut harness);
    group_cases(&mut harness);

    eprintln!("{} case documents written", harness.written);
    if !harness.thread_mismatches.is_empty() {
        eprintln!(
            "thread-count mismatch (1 vs 4 threads) in {} case(s):",
            harness.thread_mismatches.len()
        );
        for name in &harness.thread_mismatches {
            eprintln!("  {name}");
        }
        std::process::exit(1);
    }
}
