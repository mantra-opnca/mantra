//! Issue #276: each structured closure says what the factorizations and re-solves behind one
//! block's terms needed, for every layout of latent block.
//!
//! The population is `crates/support/indefinite_start.rs`'s. With mode searches capped at one
//! step, the outlying block's search stops where its Hessian has the eigenvalue -0.317, and the
//! closure reads three things there: the Laplace term (the engine's factor), the conditional
//! gradient and Hessian (the factor the latent vector is eliminated with) and the
//! log-determinant differences (one more capped search per side of every coordinate). The first
//! two are factors of the same closed-form matrix.

#[path = "../../support/indefinite_start.rs"]
mod indefinite_start;

use indefinite_start::{capped, first_step, gershgorin_shift, Layout, LAYOUTS};
use mantra_information::{
    population_group_chain_laplace_nll_closure, population_group_chain_laplace_nll_closure_batched,
    population_group_laplace_nll_closure, population_group_laplace_nll_closure_batched,
    population_group_occasion_laplace_nll_closure,
    population_group_occasion_laplace_nll_closure_batched, population_occasion_laplace_nll_closure,
    population_occasion_laplace_nll_closure_batched, BlockRegularization, LogdetGradientCandidate,
    OccasionClosureSettings,
};
use mantra_model::{RuntimePolicy, DAMPING_FLOOR_MARGIN};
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

/// The closure of `layout`'s population, and of the same population through the batched entry.
fn blocks(layout: Layout, policy: &RuntimePolicy) -> [Vec<Block>; 2] {
    let plan = indefinite_start::plan(layout);
    let population = indefinite_start::population(layout);
    let one = std::slice::from_ref(&population);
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
                of($closure(&plan, &population, policy, LOGDET_STEP, None)
                    .unwrap()
                    .$blocks),
                of($batched(&plan, one, policy, LOGDET_STEP, None)
                    .unwrap()
                    .remove(0)
                    .unwrap()
                    .$blocks),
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
                of(population_occasion_laplace_nll_closure(
                    &plan,
                    &population,
                    policy,
                    &occasion_settings(),
                    None,
                )
                .unwrap()),
                of(population_occasion_laplace_nll_closure_batched(
                    &plan,
                    one,
                    policy,
                    &occasion_settings(),
                    None,
                )
                .unwrap()
                .remove(0)
                .unwrap()),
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

/// The block whose search stopped where its Hessian has no factor reports the shift of both
/// factors of it, and they are the closed form's; a block whose Hessian has one reports neither.
/// Every block's log-determinant differences were taken over searches that stopped short, and
/// each says how many.
#[test]
fn a_block_stopped_where_its_hessian_has_no_factor_reports_each_shift() {
    for layout in LAYOUTS {
        let theta_dim = 3 + layout.variances().len();
        let expected = gershgorin_shift(layout, first_step()) + DAMPING_FLOOR_MARGIN;
        for (entry, closure) in blocks(layout, &capped(1)).into_iter().enumerate() {
            assert_eq!(closure.len(), layout.blocks(), "{layout:?}");
            for block in closure {
                let at = format!("{layout:?} entry {entry} block {}", block.name);
                let reported = block.regularization;
                assert!(!block.converged, "{at}");
                // One capped re-solve on each side of every theta coordinate.
                assert_eq!(reported.logdet_gradient_unconverged, 2 * theta_dim, "{at}");
                if block.name == layout.outlying_block() {
                    for (what, damping) in [
                        ("Laplace term", reported.laplace_hessian_damping),
                        ("elimination", reported.latent_hessian_damping),
                    ] {
                        assert!(
                            (damping - expected).abs() < 1e-9,
                            "{at} {what}: {damping} against {expected}"
                        );
                    }
                    assert!(reported.largest_damping() >= expected - 1e-9, "{at}");
                } else {
                    assert_eq!(reported.largest_damping(), 0.0, "{at}");
                }
                if let Some(json) = block.json {
                    let written = &json["regularization"];
                    assert_eq!(
                        written["logdet_gradient_unconverged"],
                        2 * theta_dim,
                        "{at}"
                    );
                    assert_eq!(
                        written.get("laplace_hessian_damping").is_some(),
                        block.name == layout.outlying_block(),
                        "{at}: {written}"
                    );
                }
            }
        }
    }
}

/// Let run, every search reaches a mode: nothing is reported, and a serialized closure has no
/// such key, so it is what it was before the record existed.
#[test]
fn a_closure_at_converged_modes_reports_nothing() {
    for layout in LAYOUTS {
        for closure in blocks(layout, &capped(400)) {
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
/// log-determinant off the mode, along the mode's own sensitivity, so it has no search of its own
/// to report as unconverged. (What it reports of a factorization is held where the closed form
/// is, on `occasion_aware_whitened_hessian_logdet` itself, in the engine's
/// `laplace_term_damping` tests: along a sensitivity read from a shifted factor the perturbed
/// point is not near the mode at all.)
#[test]
fn the_linearized_mode_differences_count_no_search_of_their_own() {
    assert!(matches!(
        OccasionClosureSettings::default().logdet_gradient,
        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { .. }
    ));
    let plan = indefinite_start::plan(Layout::Occasion);
    let population = indefinite_start::population(Layout::Occasion);
    let closure = population_occasion_laplace_nll_closure(
        &plan,
        &population,
        &capped(400),
        &OccasionClosureSettings::default(),
        None,
    )
    .unwrap();
    assert_eq!(closure.subjects.len(), 5);
    for subject in &closure.subjects {
        assert!(subject.converged);
        assert!(
            subject.regularization.is_none(),
            "{:?}",
            subject.regularization
        );
    }
    assert!(closure.damped_subjects.is_empty());
    assert!(closure.unconverged_subjects.is_empty());

    // The re-solving candidate at the same modes, for contrast with the capped case above.
    let resolved = population_occasion_laplace_nll_closure(
        &plan,
        &population,
        &capped(400),
        &occasion_settings(),
        None,
    )
    .unwrap();
    assert!(resolved
        .subjects
        .iter()
        .all(|subject| subject.regularization.is_none()));

    // Capped at one step, the population closure names the damped subject.
    let capped_closure = population_occasion_laplace_nll_closure(
        &plan,
        &population,
        &capped(1),
        &occasion_settings(),
        None,
    )
    .unwrap();
    let names = |subjects: &[mantra_types::SubjectId]| -> Vec<String> {
        subjects.iter().map(|subject| subject.0.clone()).collect()
    };
    assert_eq!(names(&capped_closure.damped_subjects), ["odd"]);
    assert_eq!(names(&capped_closure.unconverged_subjects).len(), 5);
}

/// Why the record matters: a regularised block is not a small perturbation of an exact one. In
/// the group layout the two effects have equal variances, so the Gershgorin shift is exactly
/// what lifts the negative eigenvalue to zero and the factor the latent vector is eliminated
/// with has an eigenvalue of the damping margin, `1e-8`. The block's `Q_tx Q_xx^-1 Q_xt` is
/// divided by it, and the population's conditional Hessian, of order `1e5` at converged modes,
/// is of order `1e10` with that one block in it.
#[test]
fn a_block_eliminated_through_a_shifted_factor_dominates_the_population_hessian() {
    let plan = indefinite_start::plan(Layout::Group);
    let population = indefinite_start::population(Layout::Group);
    let largest = |steps: usize| {
        population_group_laplace_nll_closure(&plan, &population, &capped(steps), LOGDET_STEP, None)
            .unwrap()
            .hessian
            .iter()
            .flatten()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()))
    };
    let (regularised, exact) = (largest(1), largest(400));
    assert!(exact < 1e6, "{exact:e}");
    assert!(regularised > 1e9, "{regularised:e}");
}
