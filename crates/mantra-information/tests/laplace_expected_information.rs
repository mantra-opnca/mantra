//! Issue #49: the Laplace expected information by Monte Carlo over record-keyed virtual subjects.
//!
//! On a linear mixed model the Laplace objective is the exact marginal likelihood and its law is the
//! first-order law, so both expected forms (the score outer product and the expected observed
//! Hessian) must equal the exact Fisher information — the first-order Fisher-Rao information, by a
//! different algorithm — within their own Monte Carlo error.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::simulate::{simulate_subject_stochastic_record_keyed, SimulationConfig};
use mantra_information::{
    first_order_fisher_rao_information, laplace_expected_information,
    laplace_expected_information_with_rule, FirstOrderInformationVariant, FlaggedDraws,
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
    let information =
        laplace_expected_information(&plan, &population, &draws, 0.3, &policy).unwrap();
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
        laplace_expected_information(&plan, &population, &draws, 0.3, &RuntimePolicy::default())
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

/// A draw whose conditional mode is near a fold (issue #271's audit: the smallest eigenvalue of the
/// prior-whitened conditional Hessian below its threshold) is a failed draw, never averaged. This
/// is the draw a Laplace design search steered a sample time onto (`validation/design_simest`):
/// draw 138 of these keys, at the oral model's first sample 0.0287 h, has eigenvalue 0.016 and a
/// score that alone outweighs the other 138 draws' by orders of magnitude.
#[test]
fn a_draw_near_a_fold_of_its_conditional_mode_is_a_failed_draw() {
    let plan = load_model_package(include_bytes!(
        "../../../validation/design_information/fixtures/oral_combined.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let times = [
        0.028699442021010997,
        1.7578377476477556,
        2.2925353044553747,
        15.774660473588447,
    ];
    let mut records = vec![serde_json::json!({"subject": "g", "time": 0.0, "order": 0,
        "source_row": 0, "kind": "dose", "administration": "extravascular", "amount": 100.0})];
    for (i, t) in times.iter().enumerate() {
        records.push(serde_json::json!({"subject": "g", "time": t, "order": null,
            "source_row": i + 1, "kind": "observation", "value": 1.0}));
    }
    let document: mantra_data::CanonicalEventDocument = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}))
    .unwrap();
    let population = compile_events(&document.records).unwrap();
    let draws = LaplaceDraws {
        virtual_subjects: 139,
        seed: 49,
        run_id: Some("design-simest".into()),
    };
    let policy = RuntimePolicy::default();
    let audited = laplace_expected_information(&plan, &population, &draws, 0.3, &policy).unwrap();
    // Draw 138 (eigenvalue 0.016) fails, and draw 10 (0.299, just under the threshold) with it.
    assert!(audited
        .failures
        .iter()
        .all(|f| f.status == "nearly_singular_conditional_hessian"));
    assert!(
        audited.failures.iter().any(|f| f.draw == 138),
        "{:?}",
        audited.failures
    );
    assert!(audited.score.is_none() && audited.hessian.is_none());
    assert!(audited.smallest_prior_whitened_eigenvalue.unwrap() < 0.05);
    // Unaudited, the one draw dominates: the 139-draw average is far above the 138-draw one.
    let unaudited = laplace_expected_information(&plan, &population, &draws, 0.0, &policy).unwrap();
    let without = laplace_expected_information(
        &plan,
        &population,
        &LaplaceDraws {
            virtual_subjects: 138,
            ..draws.clone()
        },
        0.0,
        &policy,
    )
    .unwrap();
    let trace = |m: &Vec<Vec<f64>>| (0..m.len()).map(|i| m[i][i]).sum::<f64>();
    let (with_draw, without_draw) = (
        trace(unaudited.score.as_ref().unwrap()),
        trace(without.score.as_ref().unwrap()),
    );
    assert!(
        with_draw > 100.0 * without_draw,
        "{with_draw} vs {without_draw}"
    );
}

/// Issue #366: under a counted rule a flagged draw keeps its score, so the total is the unaudited
/// one; it is qualified only while the flagged draws' share of the score outer product
/// in every direction is within the declared bound. The near-fold draw 138 carries almost all of
/// it (a count of draws would have passed it), while draw 10 alone (0.299) carries little.
#[test]
fn a_counted_flagged_draw_stays_in_the_total_and_unqualifies_it_by_its_share() {
    let plan = load_model_package(include_bytes!(
        "../../../validation/design_information/fixtures/oral_combined.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let times = [
        0.028699442021010997,
        1.7578377476477556,
        2.2925353044553747,
        15.774660473588447,
    ];
    let mut records = vec![serde_json::json!({"subject": "g", "time": 0.0, "order": 0,
        "source_row": 0, "kind": "dose", "administration": "extravascular", "amount": 100.0})];
    for (i, t) in times.iter().enumerate() {
        records.push(serde_json::json!({"subject": "g", "time": t, "order": null,
            "source_row": i + 1, "kind": "observation", "value": 1.0}));
    }
    let document: mantra_data::CanonicalEventDocument = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}))
    .unwrap();
    let population = compile_events(&document.records).unwrap();
    let policy = RuntimePolicy::default();
    let draws = |virtual_subjects| LaplaceDraws {
        virtual_subjects,
        seed: 49,
        run_id: Some("design-simest".into()),
    };
    let counted = FlaggedDraws::Counted {
        max_information_share: 0.2,
    };
    let form = LaplaceInformationForm::ExpectedObservedHessian;
    let unaudited =
        laplace_expected_information(&plan, &population, &draws(139), 0.0, &policy).unwrap();
    let all = laplace_expected_information_with_rule(
        &plan,
        &population,
        &draws(139),
        0.3,
        counted,
        &policy,
        form,
    )
    .unwrap();
    assert!(all.failures.is_empty(), "{:?}", all.failures);
    assert!(all.flagged.iter().any(|f| f.draw == 138) && all.flagged.iter().any(|f| f.draw == 10));
    // The same draws, the audit's modes seeding the closure's searches (which the unaudited run
    // starts cold): equal to the searches' tolerance, not bit for bit.
    let close = |a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .all(|(x, y)| (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0))
    };
    assert!(close(
        all.score.as_ref().unwrap(),
        unaudited.score.as_ref().unwrap()
    ));
    assert!(close(
        all.hessian.as_ref().unwrap(),
        unaudited.hessian.as_ref().unwrap()
    ));
    let share = all.flagged_information_share.unwrap();
    assert!(share > 0.9 && share <= 1.0, "{share}");
    assert_eq!(
        all.unqualified_because.len(),
        1,
        "{:?}",
        all.unqualified_because
    );
    assert!(all.unqualified_because[0].contains("of 139 virtual subjects flagged"));
    // Without draw 138 the flagged draw 10 is kept and the total is qualified.
    let mild = laplace_expected_information_with_rule(
        &plan,
        &population,
        &draws(138),
        0.3,
        counted,
        &policy,
        form,
    )
    .unwrap();
    assert!(mild.flagged.iter().all(|f| f.draw != 138) && !mild.flagged.is_empty());
    let share = mild.flagged_information_share.unwrap();
    assert!(share < 0.2, "{share}");
    assert!(mild.unqualified_because.is_empty() && mild.score.is_some());
    // The default rule still fails the draw, and a share outside [0, 1) is refused by name.
    let failed = laplace_expected_information_with_rule(
        &plan,
        &population,
        &draws(138),
        0.3,
        FlaggedDraws::Fail,
        &policy,
        form,
    )
    .unwrap();
    assert!(failed.score.is_none() && failed.flagged.is_empty() && !failed.failures.is_empty());
    for bad in [1.0, -0.1, f64::NAN] {
        let error = laplace_expected_information_with_rule(
            &plan,
            &population,
            &draws(4),
            0.3,
            FlaggedDraws::Counted {
                max_information_share: bad,
            },
            &policy,
            form,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("max_information_share must be in [0, 1)"),
            "{error}"
        );
    }
}

/// A threshold that is not a nonnegative number, or fewer than two virtual subjects per template
/// subject (no Monte Carlo error could be reported), is refused by name before anything is drawn.
#[test]
fn a_bad_flag_threshold_or_too_few_draws_is_refused_by_name() {
    let (plan, population) = lmm();
    let policy = RuntimePolicy::default();
    let draws = |virtual_subjects| LaplaceDraws {
        virtual_subjects,
        seed: 49,
        run_id: None,
    };
    for flag in [-0.1, f64::NAN] {
        let error = laplace_expected_information(&plan, &population, &draws(4), flag, &policy)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("conditional_hessian_flag_below must be finite and nonnegative"),
            "{error}"
        );
    }
    let error = laplace_expected_information(&plan, &population, &draws(1), 0.3, &policy)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("needs at least two virtual subjects per template subject"),
        "{error}"
    );
}
