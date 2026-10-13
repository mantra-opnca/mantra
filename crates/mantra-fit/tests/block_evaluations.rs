//! Issue #276: what a structured fit does with a block it could not evaluate exactly, for each of
//! the four fitters.
//!
//! - A block whose Hessian has no Cholesky factor where its mode search ended has no Laplace
//!   term. A fit started on one fails and names it; a trial that lands on one is refused and
//!   names it in the trace, and the fit carries on from where it was. No fit reads a Laplace
//!   term from a shifted factor.
//! - A block whose search stopped short where its Hessian does have a factor is evaluated, and
//!   the fit says so: the block, and in how many of the evaluations it used.
//!
//! The constructed population is `crates/support/indefinite_start.rs`'s: with mode searches
//! capped at one step, one block's search stops where its Hessian has the eigenvalue -0.317 in
//! closed form, although the Hessian is positive definite where the search starts and at the
//! mode. The refused trial is the committed three-subject occasion fixture's, whose
//! warm-started fits meet one.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, Layout, LAYOUTS};
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::group_chain_fit::{fit_trust_region_group_chain_experimental, GroupChainFitConfig};
use mantra_fit::group_fit::{fit_trust_region_group_experimental, GroupFitConfig};
use mantra_fit::group_occasion_fit::{
    fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion_experimental, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{load_model_package, RuntimePolicy};
use serde_json::Value;

const LOGDET_STEP: f64 = 1e-4;

/// A fit of `population` by the fitter of `layout`: its result, or the error it failed with.
fn fit(
    population: &SegmentedPopulation,
    layout: Layout,
    policy: &RuntimePolicy,
    config: FitConfig,
    inner: OccasionInnerTreatment,
) -> Result<Value, String> {
    let plan = indefinite_start::plan(layout);
    let value = |result: Result<Value, mantra_types::MantraError>| {
        result.map_err(|error| error.to_string())
    };
    match layout {
        Layout::Occasion => value(
            fit_trust_region_occasion_experimental(
                &plan,
                population,
                policy,
                &OccasionFitConfig {
                    fit: config,
                    inner,
                    logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference {
                        step: LOGDET_STEP,
                    },
                },
            )
            .map(|fit| serde_json::to_value(fit).unwrap()),
        ),
        Layout::Group => value(
            fit_trust_region_group_experimental(
                &plan,
                population,
                policy,
                &GroupFitConfig {
                    fit: config,
                    logdet_step: LOGDET_STEP,
                },
            )
            .map(|fit| serde_json::to_value(fit).unwrap()),
        ),
        Layout::GroupOccasion => value(
            fit_trust_region_group_occasion_experimental(
                &plan,
                population,
                policy,
                &GroupOccasionFitConfig {
                    fit: config,
                    logdet_step: LOGDET_STEP,
                },
            )
            .map(|fit| serde_json::to_value(fit).unwrap()),
        ),
        Layout::GroupChain => value(
            fit_trust_region_group_chain_experimental(
                &plan,
                population,
                policy,
                &GroupChainFitConfig {
                    fit: config,
                    logdet_step: LOGDET_STEP,
                },
            )
            .map(|fit| serde_json::to_value(fit).unwrap()),
        ),
    }
}

fn iterations(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        ..FitConfig::default()
    }
}

/// A fit whose start has a block with no Laplace term has no objective to start from. It fails,
/// whatever its budget, and the error names the block and where its search stopped.
#[test]
fn a_fit_started_on_a_block_with_no_laplace_term_fails_and_names_it() {
    for layout in LAYOUTS {
        let population = indefinite_start::population(layout);
        for budget in [0, 30] {
            let error = fit(
                &population,
                layout,
                &capped(1),
                iterations(budget),
                OccasionInnerTreatment::WarmStart,
            )
            .expect_err("a fit that read a Laplace term from a shifted factor");
            assert!(
                error.contains(
                    "not positive definite where its mode search ended (IterationLimit after 1 \
                     iterations), so the block has no Laplace term"
                ),
                "{layout:?}: {error}"
            );
            assert!(
                error.contains(layout.outlying_block()),
                "{layout:?}: {error}"
            );
        }
        // The same start with its searches let run is a fit.
        assert!(fit(
            &population,
            layout,
            &capped(400),
            iterations(0),
            OccasionInnerTreatment::WarmStart
        )
        .is_ok());
    }
}

/// A trial that lands where a block has no Laplace term is refused by name, and the fit goes on
/// from the point it had. The committed three-subject occasion fixture's default fit meets such
/// trials: seeded from the last adopted modes, a subject's search stops short at a point where
/// its Hessian has no factor. Before this issue those trials returned an objective read from a
/// shifted matrix; they were refused then too, for that number's poor agreement with the
/// model, and the fit ends where it did. What it says of them is new.
#[test]
fn a_trial_on_a_block_with_no_laplace_term_is_refused_by_name_and_the_fit_goes_on() {
    let read = |path: &str| {
        std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
    };
    let plan = load_model_package(&read(
        "../../fixtures/one_compartment_oral_iov_formulation.model.json",
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let population = compile_event_document(
        &load_event_document(&read("../../fixtures/one_compartment_oral_iov.events.json"))
            .unwrap()
            .document,
    )
    .unwrap();
    let result = serde_json::to_value(
        fit_trust_region_occasion_experimental(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &OccasionFitConfig {
                fit: FitConfig {
                    max_iterations: 12,
                    // Lists every subject's block at the reported point.
                    conditional_hessian_flag_below: Some(1e300),
                    ..FitConfig::default()
                },
                inner: OccasionInnerTreatment::WarmStartWithPredictor,
                logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                    step: LOGDET_STEP,
                },
            },
        )
        .unwrap(),
    )
    .unwrap();

    let trace = result["iterations"].as_array().unwrap();
    let refused: Vec<usize> = trace
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry["rejection_reason"] == "candidate-evaluation-error")
        .map(|(index, _)| index)
        .collect();
    assert!(!refused.is_empty(), "no trial was refused: {trace:?}");
    for &index in &refused {
        let detail = trace[index]["rejection_detail"].as_str().unwrap();
        assert!(
            detail.contains("subjects failed evaluation at this point: subject-")
                && detail.contains("not positive definite where its mode search ended"),
            "{detail}"
        );
    }
    // The fit went on: a step was adopted after a refusal.
    assert!(
        trace[refused[0]..]
            .iter()
            .any(|entry| entry["rejection_reason"].is_null()),
        "{trace:?}"
    );
    // Every block of the reported point has a factor of its own: nothing the fit reports was
    // read from a shifted matrix.
    let audit = &result["conditional_hessian_audit"];
    assert_eq!(audit["total_blocks"], 3);
    for block in audit["flagged"].as_array().unwrap() {
        assert_eq!(block["finding"], "nearly_singular", "{block}");
        assert!(block["hessian_log_determinant"].is_f64(), "{block}");
    }
    // And no sentence claims a regularised block.
    for line in result["boundary_diagnostics"].as_array().unwrap() {
        assert!(
            !line.as_str().unwrap().contains("required damping"),
            "{line}"
        );
    }
}

/// A search capped at one step has not converged in any evaluation, and the fit says that of
/// every block, with the count: the ordinary blocks, none of which stops on a Hessian without
/// a factor.
#[test]
fn a_search_that_stopped_short_is_counted_in_every_evaluation_it_did() {
    for layout in LAYOUTS {
        let population = indefinite_start::ordinary_population(layout);
        let blocks = layout.blocks() - 1;
        let result = fit(
            &population,
            layout,
            &capped(1),
            FitConfig {
                // Lists every block, so the audit's finding is among the diagnostics.
                conditional_hessian_flag_below: Some(1e300),
                ..iterations(4)
            },
            OccasionInnerTreatment::WarmStart,
        )
        .unwrap();
        let record = &result["block_evaluations"];
        assert_eq!(record["total_blocks"], blocks, "{layout:?}");
        assert_eq!(
            record["unconverged_block_evaluations"], record["block_evaluations"],
            "{layout:?}"
        );
        assert_eq!(record["damped_block_evaluations"], 0, "{layout:?}");
        let named = record["blocks"].as_array().unwrap();
        assert_eq!(named.len(), blocks, "{layout:?}");
        let each = record["block_evaluations"].as_u64().unwrap() / blocks as u64;
        assert!(each >= 2, "{layout:?}: the start and at least one trial");
        for entry in named {
            assert_eq!(
                entry["unconverged_evaluations"], each,
                "{layout:?}: {entry}"
            );
            assert_eq!(
                entry["unconverged_at_the_reported_point"], true,
                "{layout:?}"
            );
            assert!(
                entry.get("damped_evaluations").is_none(),
                "{layout:?}: {entry}"
            );
        }
        // One sentence among the diagnostics, the record's own, before the audit's finding.
        let diagnostics: Vec<&str> = result["boundary_diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|line| line.as_str().unwrap())
            .collect();
        let stopped: Vec<usize> = diagnostics
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                line.contains("had at least one unconverged conditional-mode search")
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(stopped.len(), 1, "{layout:?}: {diagnostics:?}");
        assert_eq!(record["messages"][0], diagnostics[stopped[0]], "{layout:?}");
        let audit = &result["conditional_hessian_audit"];
        assert_eq!(
            diagnostics.last().copied(),
            audit["message"].as_str(),
            "{layout:?}: the audit's finding stays last"
        );
        assert!(stopped[0] < diagnostics.len() - 1, "{layout:?}");
    }
}

/// A fit none of whose evaluations stopped short has nothing to report: no record in its result
/// and no sentence among its diagnostics. The ordinary blocks with searches let run; and the
/// whole population at its start, where every search converges from the prior mean, the
/// outlying block's included.
#[test]
fn a_fit_whose_searches_converge_reports_nothing() {
    for layout in LAYOUTS {
        let ordinary = indefinite_start::ordinary_population(layout);
        let whole = indefinite_start::population(layout);
        for (population, budget) in [(&ordinary, 0), (&ordinary, 8), (&whole, 0)] {
            let result = fit(
                population,
                layout,
                &capped(400),
                iterations(budget),
                OccasionInnerTreatment::WarmStart,
            )
            .unwrap();
            let at = format!(
                "{layout:?}, {} subjects, {budget} iterations",
                population.subjects.len()
            );
            assert!(
                result.get("block_evaluations").is_none(),
                "{at}: {}",
                result["block_evaluations"]
            );
            for line in result["boundary_diagnostics"].as_array().unwrap() {
                let line = line.as_str().unwrap();
                assert!(
                    !line.contains("required damping") && !line.contains("unconverged"),
                    "{at}: {line}"
                );
            }
        }
    }
}

/// The occasion fitter's record counts one block evaluation per subject for each objective and
/// each closure it evaluated, which its own counters state.
#[test]
fn the_occasion_fitters_count_is_its_counters() {
    let result = fit(
        &indefinite_start::ordinary_population(Layout::Occasion),
        Layout::Occasion,
        &capped(1),
        iterations(8),
        OccasionInnerTreatment::WarmStart,
    )
    .unwrap();
    let counters = &result["counters"];
    let evaluations = counters["objective_evaluations"].as_u64().unwrap()
        + counters["closure_evaluations"].as_u64().unwrap();
    assert!(evaluations > 8);
    assert_eq!(
        result["block_evaluations"]["block_evaluations"],
        evaluations * result["total_subjects"].as_u64().unwrap()
    );
}

/// The inexact-inner treatment caps the closure's searches by declaration and its `optimizer`
/// names the cap, so a closure search that stopped at it is not a finding. The population is the
/// ordinary blocks, where nothing else is: the fit reports nothing.
#[test]
fn a_search_capped_by_the_inexact_inner_treatment_is_not_reported_as_stopped_short() {
    let result = fit(
        &indefinite_start::ordinary_population(Layout::Occasion),
        Layout::Occasion,
        &capped(400),
        iterations(8),
        OccasionInnerTreatment::InexactInner {
            max_inner_iterations: 1,
        },
    )
    .unwrap();
    assert_eq!(
        result["optimizer"],
        "trust_region_occasion_experimental[inexact_inner_1]"
    );
    assert!(
        result["counters"]["closure_evaluations"].as_u64().unwrap() > 1,
        "the fit adopted a step, so a closure ran from a predicted seed under the cap"
    );
    assert!(
        result.get("block_evaluations").is_none(),
        "{}",
        result["block_evaluations"]
    );
}
