//! Issue #276: a structured closure never reads a block's Laplace term from a shifted factor,
//! and says what its log-determinant re-solves did, for every layout of latent block.
//!
//! The population is `crates/support/indefinite_start.rs`'s. With mode searches capped at one
//! step, the outlying block's search stops where its Hessian has the eigenvalue -0.317: the
//! block has no Laplace term there, and the closure fails by name. The ordinary blocks alone
//! evaluate under the same cap, each with every log-determinant re-solve stopped short, and say
//! how many.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, Layout, LAYOUTS};
use mantra_data::SegmentedPopulation;
use mantra_information::{
    population_group_chain_laplace_nll_closure, population_group_chain_laplace_nll_closure_batched,
    population_group_laplace_nll_closure, population_group_laplace_nll_closure_batched,
    population_group_occasion_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure_batched, population_occasion_laplace_nll_closure,
    population_occasion_laplace_nll_closure_batched, BlockRegularization, LogdetGradientCandidate,
    OccasionClosureSettings,
};
use mantra_model::RuntimePolicy;
use serde_json::Value;

const LOGDET_STEP: f64 = 1e-4;

/// One block of a closure: its name, what it reports, whether its search converged, and how it
/// serializes where the closure is a serialized type.
struct Block {
    name: String,
    regularization: BlockRegularization,
    converged: bool,
    json: Option<Value>,
}

fn occasion_settings() -> OccasionClosureSettings {
    OccasionClosureSettings {
        logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference { step: LOGDET_STEP },
    }
}

/// The closure of `population`, and of the same population through the batched entry: its
/// blocks, or the error it stopped on.
fn blocks(
    layout: Layout,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> [Result<Vec<Block>, String>; 2] {
    let plan = indefinite_start::plan(layout);
    let one = std::slice::from_ref(population);
    macro_rules! grouped {
        ($block:ty, $closure:expr, $batched:expr, $blocks:ident, $label:ident) => {{
            let of = |closure: Vec<$block>| -> Vec<Block> {
                closure
                    .into_iter()
                    .map(|block| Block {
                        json: Some(serde_json::to_value(&block).unwrap()),
                        name: block.$label,
                        regularization: block.regularization,
                        converged: block.converged,
                    })
                    .collect()
            };
            [
                $closure(&plan, population, policy, LOGDET_STEP, None)
                    .map(|closure| of(closure.$blocks))
                    .map_err(|error| error.to_string()),
                $batched(&plan, one, policy, LOGDET_STEP, None)
                    .unwrap()
                    .remove(0)
                    .map(|closure| of(closure.$blocks))
                    .map_err(|error| error.to_string()),
            ]
        }};
    }
    match layout {
        Layout::Occasion => {
            let of = |closure: mantra_information::OccasionPopulationClosure| -> Vec<Block> {
                closure
                    .subjects
                    .into_iter()
                    .map(|subject| Block {
                        name: subject.subject.0,
                        regularization: subject.regularization,
                        converged: subject.converged,
                        json: None,
                    })
                    .collect()
            };
            [
                population_occasion_laplace_nll_closure(
                    &plan,
                    population,
                    policy,
                    &occasion_settings(),
                    None,
                )
                .map(of)
                .map_err(|error| error.to_string()),
                population_occasion_laplace_nll_closure_batched(
                    &plan,
                    one,
                    policy,
                    &occasion_settings(),
                    None,
                )
                .unwrap()
                .remove(0)
                .map(of)
                .map_err(|error| error.to_string()),
            ]
        }
        Layout::Group => grouped!(
            mantra_information::GroupLaplaceClosure,
            population_group_laplace_nll_closure,
            population_group_laplace_nll_closure_batched,
            group_closures,
            group_label
        ),
        Layout::GroupOccasion => grouped!(
            mantra_information::GroupOccasionLaplaceClosure,
            population_group_occasion_laplace_nll_closure,
            population_group_occasion_laplace_nll_closure_batched,
            group_closures,
            group_label
        ),
        Layout::GroupChain => grouped!(
            mantra_information::GroupChainLaplaceClosure,
            population_group_chain_laplace_nll_closure,
            population_group_chain_laplace_nll_closure_batched,
            unit_closures,
            root_label
        ),
    }
}

/// A closure with a block whose Hessian has no factor where its search ended does not return
/// that block's Laplace term, or anyone else's: it fails, and the error says which block.
#[test]
fn a_closure_refuses_a_block_with_no_laplace_term_by_name() {
    for layout in LAYOUTS {
        let population = indefinite_start::population(layout);
        for (entry, closure) in blocks(layout, &population, &capped(1))
            .into_iter()
            .enumerate()
        {
            let message = match closure {
                Ok(_) => panic!("{layout:?} entry {entry}: a Laplace term from a shifted factor"),
                Err(message) => message,
            };
            assert!(
                message.contains(
                    "not positive definite where its mode search ended (IterationLimit after 1 \
                     iterations), so the block has no Laplace term"
                ),
                "{layout:?} entry {entry}: {message}"
            );
            assert!(
                message.contains(layout.outlying_block()),
                "{layout:?} entry {entry}: {message}"
            );
        }
    }
}

/// The ordinary blocks under the same cap: every search stops short, none on a Hessian without
/// a factor. Each block says how many of its log-determinant re-solves stopped short (one on
/// each side of every theta coordinate) and that its elimination needed no shift.
#[test]
fn a_blocks_record_counts_the_re_solves_that_stopped_short() {
    for layout in LAYOUTS {
        let theta_dim = 3 + layout.variances().len();
        let population = indefinite_start::ordinary_population(layout);
        for (entry, closure) in blocks(layout, &population, &capped(1))
            .into_iter()
            .enumerate()
        {
            let closure = closure.unwrap_or_else(|error| panic!("{layout:?}: {error}"));
            assert_eq!(closure.len(), layout.blocks() - 1, "{layout:?}");
            for block in closure {
                let at = format!("{layout:?} entry {entry} block {}", block.name);
                assert!(!block.converged, "{at}");
                assert_eq!(
                    block.regularization,
                    BlockRegularization {
                        latent_hessian_damping: 0.0,
                        logdet_gradient_unconverged: 2 * theta_dim,
                    },
                    "{at}"
                );
                if let Some(json) = block.json {
                    assert_eq!(
                        json["regularization"],
                        serde_json::json!({"logdet_gradient_unconverged": 2 * theta_dim}),
                        "{at}"
                    );
                }
            }
        }
    }
}

/// Let run, every search reaches a mode, the outlying block's included: nothing is reported,
/// and a serialized closure has no such key, so it is what it was before the record existed.
#[test]
fn a_closure_at_converged_modes_reports_nothing() {
    for layout in LAYOUTS {
        let population = indefinite_start::population(layout);
        for closure in blocks(layout, &population, &capped(400)) {
            let closure = closure.unwrap_or_else(|error| panic!("{layout:?}: {error}"));
            assert_eq!(closure.len(), layout.blocks(), "{layout:?}");
            for block in closure {
                let at = format!("{layout:?} block {}", block.name);
                assert!(block.converged, "{at}");
                assert!(
                    block.regularization.is_none(),
                    "{at}: {:?}",
                    block.regularization
                );
                if let Some(json) = block.json {
                    assert!(json.get("regularization").is_none(), "{at}");
                }
            }
        }
    }
}

/// The occasion closure's default log-determinant candidate re-solves nothing: it evaluates the
/// log-determinant off the mode, along the mode's own sensitivity, so it has no search of its
/// own to count, capped or not.
#[test]
fn the_linearized_mode_differences_count_no_search_of_their_own() {
    assert!(matches!(
        OccasionClosureSettings::default().logdet_gradient,
        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { .. }
    ));
    let plan = indefinite_start::plan(Layout::Occasion);
    let population = indefinite_start::ordinary_population(Layout::Occasion);
    let closure = population_occasion_laplace_nll_closure(
        &plan,
        &population,
        &capped(1),
        &OccasionClosureSettings::default(),
        None,
    )
    .unwrap();
    assert_eq!(closure.subjects.len(), 4);
    for subject in &closure.subjects {
        assert!(!subject.converged);
        assert!(
            subject.regularization.is_none(),
            "{:?}",
            subject.regularization
        );
    }
    assert!(closure.damped_subjects.is_empty());
    assert_eq!(closure.unconverged_subjects.len(), 4);
}
