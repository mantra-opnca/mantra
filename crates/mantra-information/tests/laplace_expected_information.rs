//! Issue #49: the Laplace expected information by Monte Carlo over record-keyed virtual subjects.
//!
//! On a linear mixed model the Laplace objective is the exact marginal likelihood and its law is the
//! first-order law, so both expected forms (the score outer product and the expected observed
//! Hessian) must equal the exact Fisher information — the first-order Fisher-Rao information, by a
//! different algorithm — within their own Monte Carlo error.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::simulate::{simulate_subject_stochastic_record_keyed, SimulationConfig};
use mantra_information::{
    first_order_fisher_rao_information, laplace_expected_information, FirstOrderInformationVariant,
    LaplaceDraws, LaplaceInformationForm,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(events).unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

fn lmm() -> (ExecutableModelPlan, SegmentedPopulation) {
    load(
        include_bytes!("../../../validation/design_information/fixtures/lmm.model.json"),
        include_bytes!("../../../validation/design_information/fixtures/lmm.events.json"),
    )
}

#[test]
fn on_a_linear_mixed_model_both_forms_are_the_exact_fisher_information() {
    let (plan, population) = lmm();
    let policy = RuntimePolicy::default();
    let exact = first_order_fisher_rao_information(
        &plan,
        &population,
        FirstOrderInformationVariant::Full,
        &policy,
    )
    .unwrap()
    .information
    .values;
    let draws = LaplaceDraws {
        virtual_subjects: 400,
        seed: 49,
        run_id: None,
    };
    let information = laplace_expected_information(&plan, &population, &draws, &policy).unwrap();
    assert!(
        information.failures.is_empty(),
        "{:?}",
        information.failures
    );
    for form in [
        LaplaceInformationForm::ScoreOuterProduct,
        LaplaceInformationForm::ExpectedObservedHessian,
    ] {
        let values = information.values(form).unwrap();
        let error = information.standard_error(form).unwrap();
        let scale = exact.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        for a in 0..values.len() {
            for b in 0..values.len() {
                let gap = (values[a][b] - exact[a][b]).abs();
                assert!(
                    gap <= 4.5 * error[a][b] + 1e-6 * scale,
                    "{form:?} [{a}][{b}] {}: {} vs exact {} (MC SE {})",
                    information.parameters[a],
                    values[a][b],
                    exact[a][b],
                    error[a][b]
                );
            }
        }
    }
    // The diagonal of the score form is not reproduced by chance: it is many standard errors away
    // from a quarter of itself.
    let s = information
        .values(LaplaceInformationForm::ScoreOuterProduct)
        .unwrap();
    let e = information
        .standard_error(LaplaceInformationForm::ScoreOuterProduct)
        .unwrap();
    assert!((s[0][0] - 0.25 * exact[0][0]).abs() > 10.0 * e[0][0]);
}

/// A record's draw does not depend on its time or on the subject's other records.
#[test]
fn draws_are_common_to_designs_that_share_a_record() {
    let (plan, population) = lmm();
    let subject = &population.subjects[0];
    let config = SimulationConfig {
        seed: 7,
        replicates: 1,
        ..SimulationConfig::default()
    };
    let base = simulate_subject_stochastic_record_keyed(&plan, subject, 3, &config).unwrap();
    // Move the last observation and drop the first.
    let mut moved = subject.clone();
    moved.events.remove(0);
    let last = moved.events.len() - 1;
    moved.events[last].time += 1.5;
    let other = simulate_subject_stochastic_record_keyed(&plan, &moved, 3, &config).unwrap();
    for record in &other {
        let original = base
            .iter()
            .find(|r| r.source_row == record.source_row)
            .unwrap();
        let residual = record.simulated_observation.unwrap() - record.prediction;
        let original_residual = original.simulated_observation.unwrap() - original.prediction;
        // Additive error: the residual itself is the draw (random effects move the prediction,
        // and they are drawn on the subject's own stream, unchanged).
        assert!(
            (residual - original_residual).abs() < 1e-12,
            "row {}",
            record.source_row
        );
        assert_eq!(record.eta, original.eta);
    }
}

/// A draw that cannot be simulated is listed and leaves the design with no total.
#[test]
fn a_failed_draw_is_listed_and_leaves_no_total() {
    let (plan, mut population) = load(
        include_bytes!("../../../validation/design_information/fixtures/oral_lognormal.model.json"),
        include_bytes!("../../../validation/design_information/fixtures/oral.events.json"),
    );
    // An observation at the dose time predicts zero, which a log-normal law cannot draw.
    let subject = &mut population.subjects[1];
    let row = subject
        .events
        .iter()
        .position(|e| matches!(e.event, EventKind::Observation { .. }))
        .unwrap();
    subject.events[row].time = 0.0;
    let draws = LaplaceDraws {
        virtual_subjects: 3,
        seed: 1,
        run_id: None,
    };
    let information =
        laplace_expected_information(&plan, &population, &draws, &RuntimePolicy::default())
            .unwrap();
    assert_eq!(information.failures.len(), 3);
    assert!(information
        .failures
        .iter()
        .all(|f| f.status == "simulation_failed" && f.subject == population.subjects[1].subject));
    assert!(information.score.is_none() && information.hessian.is_none());
    assert!(information.subjects[0].score.is_some());
    assert!(information.subjects[1].score.is_none());
}
