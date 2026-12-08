//! A fit lowers each subject's event stream once (issue #17, stage 3).
//!
//! Every kernel pass used to lower its subject's records and put them in step order, and a fit
//! runs thousands of passes over each subject. A population-level operation now opens its region
//! through `mantra_engine::prepared::region`, the outermost one keeps the streams, and a pass
//! reads its subject's. This holds every fit family to one lowering per subject, with a count of
//! passes as the control.

#[path = "support/group_chain.rs"]
mod chain;
#[path = "support/group_occasion_recovery_fixture.rs"]
mod group_occasion;
#[path = "support/population_mixture.rs"]
mod mixture;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::telemetry;
use mantra_fit::group_chain_fit::fit_trust_region_group_chain;
use mantra_fit::group_fit::{fit_trust_region_group, GroupFitConfig};
use mantra_fit::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};

fn plan(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

/// The event-stream lowerings and the conditional-objective calls of `operation`.
fn lowered(operation: impl FnOnce()) -> (u64, u64) {
    let snapshot = telemetry::record(operation).1.execution();
    (
        snapshot.event_stream_lowerings,
        snapshot.conditional_nll_value_calls
            + snapshot.conditional_nll_gradient_calls
            + snapshot.conditional_nll_hessian_calls
            + snapshot.conditional_nll_joint_calls
            + snapshot.conditional_nll_joint_higher_calls,
    )
}

#[test]
fn every_fit_family_lowers_each_subjects_stream_once() {
    let policy = RuntimePolicy {
        num_threads: Some(2),
        ..RuntimePolicy::default()
    };
    let short = FitConfig {
        max_iterations: 3,
        ..FitConfig::default()
    };
    let basic_plan = plan(include_bytes!(
        "../../../validation/basic/fixtures/simple_initial.model.json"
    ));
    let basic = population(include_bytes!(
        "../../../validation/basic/fixtures/simple_population.events.json"
    ));
    // (family, subjects, (lowerings, conditional-objective calls)).
    let mut rows: Vec<(String, usize, (u64, u64))> = Vec::new();

    // Control: two evaluations that share no region each lower every subject, so the counter
    // counts, and one lowering per subject is not what any amount of work gives.
    let apart = lowered(|| {
        for _ in 0..2 {
            mantra_engine::evaluate_population(&basic_plan, &basic, &policy).unwrap();
        }
    });
    assert_eq!(apart.0 as usize, 2 * basic.subjects.len());

    // Every optimizer, under the Laplace objective and, where the optimizer accepts it, under
    // adaptive Gauss-Hermite quadrature.
    for optimizer in OptimizerKind::ALL {
        // The first-order recovery step optimizes another objective and returns a stage
        // result, not a marginal fit (issue #305; `tests/first_order_recovery.rs`).
        if !optimizer.fits_marginal_objective() {
            continue;
        }
        // A penalized fit needs coefficients to penalize (issue #368): `tests/group_lasso_catalog.rs`.
        if optimizer.is_penalized() {
            continue;
        }
        let short = mantra_fit::global_search::probe_config(optimizer, &basic_plan, &short);
        let laplace = lowered(|| {
            fit_with_optimizer(optimizer, &basic_plan, &basic, &policy, &short).unwrap();
        });
        rows.push((format!("{optimizer:?}"), basic.subjects.len(), laplace));
        let adaptive = FitConfig {
            marginal_approximation: MarginalApproximation::from_nodes(3).unwrap(),
            ..short.clone()
        };
        if fit_with_optimizer(optimizer, &basic_plan, &basic, &policy, &adaptive).is_ok() {
            let quadrature = lowered(|| {
                fit_with_optimizer(optimizer, &basic_plan, &basic, &policy, &adaptive).unwrap();
            });
            rows.push((
                format!("{optimizer:?}, adaptive Gauss-Hermite"),
                basic.subjects.len(),
                quadrature,
            ));
        }
    }

    // A population mixture, with fixed and with fitted class weights.
    let mixture_population = mixture::balanced_truth_population();
    for weights in [
        serde_json::json!({"kind": "fixed", "values": [0.5, 0.5]}),
        serde_json::json!({"kind": "fit", "initial": [0.5, 0.5]}),
    ] {
        let mixture_plan = mixture::two_class_mixture_model(3.0, 6.0, weights.clone());
        let count = lowered(|| {
            fit_with_optimizer(
                OptimizerKind::Rtr,
                &mixture_plan,
                &mixture_population,
                &policy,
                &short,
            )
            .unwrap();
        });
        rows.push((
            format!("mixture, weights {}", weights["kind"]),
            mixture_population.subjects.len(),
            count,
        ));
    }

    // An occasion block.
    let occasion_plan = plan(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    ));
    let occasion_population = population(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/population.events.json"
    ));
    let occasion = lowered(|| {
        fit_trust_region_occasion(
            &occasion_plan,
            &occasion_population,
            &policy,
            &OccasionFitConfig {
                fit: short.clone(),
                inner: OccasionInnerTreatment::WarmStart,
                logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                    step: 1e-4,
                },
                metric_density: Default::default(),
            },
        )
        .unwrap();
    });
    rows.push((
        "occasion fit".into(),
        occasion_population.subjects.len(),
        occasion,
    ));

    // One group tier, two chained group tiers, and a group tier with an occasion block.
    let chain_population = chain::generate_population(0x81_0081_0081_0D51);
    let group_plan = chain::group_chain_model(4.0, chain::TRUE_V, 0.4, 0.06, 0.04, None)
        .compile()
        .unwrap();
    let group = lowered(|| {
        fit_trust_region_group(
            &group_plan,
            &chain_population,
            &policy,
            &GroupFitConfig {
                fit: short.clone(),
                logdet_step: 1e-4,
            },
        )
        .unwrap();
    });
    rows.push(("group fit".into(), chain_population.subjects.len(), group));

    let chain_plan = chain::group_chain_model(4.0, chain::TRUE_V, 0.4, 0.06, 0.04, Some(0.13))
        .compile()
        .unwrap();
    let mut chain_config = chain::fit_config();
    chain_config.fit.max_iterations = 3;
    let chained = lowered(|| {
        fit_trust_region_group_chain(&chain_plan, &chain_population, &policy, &chain_config)
            .unwrap();
    });
    rows.push((
        "group-chain fit".into(),
        chain_population.subjects.len(),
        chained,
    ));

    let group_occasion_population = group_occasion::generate_population(0x81_0C0D_E081_0C0D, 4, 3);
    let group_occasion_plan =
        group_occasion::group_occasion_model(3.0, group_occasion::TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let grouped_occasions = lowered(|| {
        fit_trust_region_group_occasion(
            &group_occasion_plan,
            &group_occasion_population,
            &policy,
            &GroupOccasionFitConfig {
                fit: short.clone(),
                logdet_step: 1e-4,
            },
        )
        .unwrap();
    });
    rows.push((
        "group-and-occasion fit".into(),
        group_occasion_population.subjects.len(),
        grouped_occasions,
    ));

    for (family, subjects, (lowerings, passes)) in &rows {
        println!("{family}: {subjects} subjects, {lowerings} lowerings, {passes} objective calls");
    }
    let mut simulated = 0;
    for (family, subjects, (lowerings, passes)) in &rows {
        let lowerings = *lowerings as usize;
        if family.starts_with("mixture") {
            // A mixture's metric is a Monte Carlo score: it simulates populations and evaluates
            // each once. Their subjects are new subjects, lowered once each as well, so the count
            // is a whole number of populations, the run's own among them.
            assert_eq!(lowerings % subjects, 0, "{family}");
            assert!(
                lowerings > *subjects,
                "{family}: no simulated population was counted"
            );
            simulated += lowerings / subjects - 1;
            assert!(20 * lowerings < *passes as usize, "{family}");
        } else {
            assert_eq!(lowerings, *subjects, "{family}");
        }
    }
    assert!(simulated > 0);
    // Every family the fitters have was run: a row per optimizer and per approximation it takes.
    assert!(rows.len() >= 20, "{} rows", rows.len());
}
