//! The occasion-aware metric field on a likelihood with no per-record Fisher weight (a hidden
//! Markov chain with an occasion-level effect): its metric is the Monte Carlo score outer product
//! of the occasion closure, reordered into the field's own coordinate order, and its provenance
//! says so instead of naming an expected information.

#![allow(clippy::needless_range_loop)]

#[path = "../../mantra-engine/tests/support/hidden_markov_scenarios.rs"]
mod support;

use mantra_data::{compile_events, SegmentedPopulation};
use mantra_fit::geometric_uncertainty_occasion::{
    OccasionExperimentalMetricKind, OccasionMetricField, MONTE_CARLO_UNCERTAINTY_SAMPLES,
};
use mantra_fit::MONTE_CARLO_METRIC_SEED;
use mantra_information::monte_carlo_occasion_score_information;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use support::occasion;

const SUBJECTS: usize = 6;

fn plan() -> ExecutableModelPlan {
    occasion::compile_plan(&occasion::document(false))
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    for i in 0..SUBJECTS {
        for mut record in occasion::subject().events {
            record.subject = SubjectId(format!("S{i:02}"));
            records.push(record);
        }
    }
    compile_events(&records).unwrap()
}

fn field<'a>(
    plan: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
) -> OccasionMetricField<'a> {
    OccasionMetricField::new(
        plan,
        population,
        policy,
        OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
        1e-4,
        1e-6,
    )
    .unwrap()
}

#[test]
fn a_chain_with_an_occasion_effect_reports_the_monte_carlo_score_metric_as_such() {
    let (plan, population, policy) = (plan(), population(), RuntimePolicy::default());
    let field = field(&plan, &population, &policy);
    assert!(plan.uses_monte_carlo_information());
    let provenance = field.provenance().unwrap();
    assert_eq!(
        provenance.expectation,
        format!(
            "Monte Carlo score outer product of the occasion-aware closure over \
             {MONTE_CARLO_UNCERTAINTY_SAMPLES} simulated population replicates (fixed keyed \
             seed): E[score score^T] estimated subject by subject; the likelihood has no usable \
             per-record Fisher weight (a latent chain, or a family with no closed form)"
        )
    );
    assert!(provenance
        .block_treatment
        .ends_with("a noisy estimate, not an exact information"));
    // There is no separate fixed block to switch to a conditional one.
    assert!(!field.fixed_block_is_conditional().unwrap());
}

/// The closure's own layout is `[fixed; residual; omega; pi]` and the field's is
/// `[fixed; omega; pi; residual]`: entry `(a, b)` of the field's metric is the closure's entry at
/// the two coordinates' places in its layout. The reference is the closure's matrix read through
/// that permutation, written out here.
#[test]
fn the_field_metric_is_the_closure_score_information_in_the_fields_coordinate_order() {
    let (plan, population, policy) = (plan(), population(), RuntimePolicy::default());
    let field = field(&plan, &population, &policy);
    let coordinates = field.coordinates().unwrap();
    let (metric, units) = field.unregularized_metric_at(&coordinates).unwrap();
    assert_eq!(metric.len(), coordinates.len());
    assert_eq!(units.len(), coordinates.len());

    let closure = monte_carlo_occasion_score_information(
        &plan,
        &population,
        &policy,
        MONTE_CARLO_UNCERTAINTY_SAMPLES,
        MONTE_CARLO_METRIC_SEED,
    )
    .unwrap();
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_ids().len();
    let n = coordinates.len();
    assert_eq!(closure.values.len(), n);
    let place_in_closure = |index: usize| {
        if index < p {
            index // fixed
        } else if index < n - r {
            index + r // omega and pi come after the residual block in the closure
        } else {
            index - (n - r) + p // residual
        }
    };
    for a in 0..n {
        for b in 0..n {
            // The field evaluates at the plan rebuilt from its log-chart coordinates, which
            // differs from the plan itself by rounding.
            let expected = closure.values[place_in_closure(a)][place_in_closure(b)];
            assert!(
                (metric[a][b] - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                "({a}, {b}): {} vs {expected}",
                metric[a][b]
            );
        }
    }
    // A score outer product is symmetric with a nonnegative diagonal.
    for a in 0..n {
        assert!(metric[a][a] >= 0.0);
        for b in 0..a {
            assert!((metric[a][b] - metric[b][a]).abs() <= 1e-12 * metric[a][a].max(1.0));
        }
    }
    // The field's metric is that matrix with the ridge on its diagonal.
    let ridged = field.metric_at(&coordinates).unwrap();
    for a in 0..n {
        assert!(ridged.values()[a][a] >= metric[a][a]);
    }
}
