//! A fit reads an operator's numbers, never its report (issue #17, stage 2).
//!
//! Every closure and metric block used to enumerate one report entry per source record on every
//! call, a matrix each, and the caller freed them on one thread however many threads computed the
//! numbers. This holds every fit family to zero entries, with the report of one operator as the
//! positive control of the counter.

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

/// The report entries `operation` enumerated.
fn entries(operation: impl FnOnce()) -> u64 {
    telemetry::record(operation)
        .1
        .execution()
        .record_report_entries
}

#[test]
fn no_fit_family_enumerates_a_record_report_entry() {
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

    // The positive control: the report of one closure enumerates every record of the population.
    let report = entries(|| {
        mantra_information::population_laplace_nll_implicit_function_theorem_closure(
            &basic_plan,
            &basic,
            &policy,
        )
        .unwrap();
    });
    assert_eq!(report, basic.total_records as u64);

    // Every optimizer, under the Laplace objective and, where the optimizer accepts it, under
    // adaptive Gauss-Hermite quadrature.
    let mut quadrature_fits = 0;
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
        let laplace = entries(|| {
            fit_with_optimizer(optimizer, &basic_plan, &basic, &policy, &short).unwrap();
        });
        assert_eq!(laplace, 0, "{optimizer:?}");
        let adaptive = FitConfig {
            marginal_approximation: MarginalApproximation::from_nodes(3).unwrap(),
            ..short.clone()
        };
        if fit_with_optimizer(optimizer, &basic_plan, &basic, &policy, &adaptive).is_ok() {
            let quadrature = entries(|| {
                fit_with_optimizer(optimizer, &basic_plan, &basic, &policy, &adaptive).unwrap();
            });
            assert_eq!(quadrature, 0, "{optimizer:?}, adaptive Gauss-Hermite");
            quadrature_fits += 1;
        }
    }
    assert!(quadrature_fits >= 4, "{quadrature_fits}");

    // A population mixture, with fixed and with fitted class weights.
    let mixture_population = mixture::balanced_truth_population();
    for weights in [
        serde_json::json!({"kind": "fixed", "values": [0.5, 0.5]}),
        serde_json::json!({"kind": "fit", "initial": [0.5, 0.5]}),
    ] {
        let mixture_plan = mixture::two_class_mixture_model(3.0, 6.0, weights.clone());
        let count = entries(|| {
            fit_with_optimizer(
                OptimizerKind::Rtr,
                &mixture_plan,
                &mixture_population,
                &policy,
                &short,
            )
            .unwrap();
        });
        assert_eq!(count, 0, "mixture, weights {weights}");
    }

    // An occasion block.
    let occasion_plan = plan(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
    ));
    let occasion_population = population(include_bytes!(
        "../../../validation/iov_lumped_eta/fixtures/population.events.json"
    ));
    let occasion = entries(|| {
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
    assert_eq!(occasion, 0, "occasion fit");

    // One group tier, two chained group tiers, and a group tier with an occasion block.
    let chain_population = chain::generate_population(0x81_0081_0081_0D51);
    let group_plan = chain::group_chain_model(4.0, chain::TRUE_V, 0.4, 0.06, 0.04, None)
        .compile()
        .unwrap();
    let group = entries(|| {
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
    assert_eq!(group, 0, "group fit");

    let chain_plan = chain::group_chain_model(4.0, chain::TRUE_V, 0.4, 0.06, 0.04, Some(0.13))
        .compile()
        .unwrap();
    let mut chain_config = chain::fit_config();
    chain_config.fit.max_iterations = 3;
    let chained = entries(|| {
        fit_trust_region_group_chain(&chain_plan, &chain_population, &policy, &chain_config)
            .unwrap();
    });
    assert_eq!(chained, 0, "group-chain fit");

    let group_occasion_population = group_occasion::generate_population(0x81_0C0D_E081_0C0D, 4, 3);
    let group_occasion_plan =
        group_occasion::group_occasion_model(3.0, group_occasion::TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let grouped_occasions = entries(|| {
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
    assert_eq!(grouped_occasions, 0, "group-and-occasion fit");
}
