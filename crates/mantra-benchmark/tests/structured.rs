//! Structured plans (issue #86): the occasion, group and group+occasion fitters report the same
//! attempted-iteration boundary, so they are timed the same way; an optimizer a structure does not
//! list is refused by name, and a fit that fails keeps its slot with nothing measured.

use mantra_benchmark::*;
use serde_json::json;

mod support;
use support::*;

fn structured(model: &str, events: &str) -> Fixture {
    fixture_with(
        &std::fs::read(format!("{ROOT_FIXTURES}/{model}")).unwrap(),
        &format!("{ROOT_FIXTURES}/{events}"),
    )
}

fn with_optimizer(optimizer: &str) -> FitBenchmarkRequest {
    let mut request = request(json!({"threads": [1, 2], "budget": {"attempted_iterations": 3}}));
    request.fit.optimizer = optimizer.parse().unwrap();
    request
}

#[test]
fn an_occasion_fit_is_timed_at_the_boundary_its_optimizers_report() {
    let fixture = structured(
        "one_compartment_oral_iov_formulation.model.json",
        "one_compartment_oral_iov.events.json",
    );
    for optimizer in ["rtr", "bfgs", "lbfgs", "natural-gradient"] {
        let report = run(&with_optimizer(optimizer), &prepared(&fixture, 4));
        assert_eq!(
            report.status,
            ReportStatus::Completed,
            "{optimizer}: {report:#?}"
        );
        assert_eq!(report.fit.as_ref().unwrap().latent_structure, "occasion");
        for arm in &report.arms {
            assert_eq!(
                arm.status,
                ArmStatus::Completed,
                "{optimizer}: {:?}",
                arm.reason
            );
            assert!(arm.attempt_count.unwrap() >= 1);
        }
        // The objective of a structured fit is named too.
        assert_eq!(report.fit.unwrap().objective, "LaplaceContinuous");
    }
}

#[test]
fn a_group_and_occasion_fit_is_timed() {
    let fixture = structured(
        "one_compartment_iv_bolus_group_iov.model.json",
        "one_compartment_iv_bolus_group_iov.events.json",
    );
    let report = run(&with_optimizer("rtr"), &prepared(&fixture, 4));
    assert_eq!(report.status, ReportStatus::Completed, "{report:#?}");
    assert_eq!(report.fit.unwrap().latent_structure, "group_occasion");
}

#[test]
fn joint_simultaneous_is_timed_on_an_occasion_plan() {
    let fixture = structured(
        "one_compartment_oral_iov_formulation.model.json",
        "one_compartment_oral_iov.events.json",
    );
    let report = run(
        &with_optimizer("joint-simultaneous"),
        &prepared(&fixture, 4),
    );
    assert_eq!(report.status, ReportStatus::Completed);
    assert_eq!(report.arms.len(), 2);
}

#[test]
fn a_setting_a_structure_cannot_take_is_refused_by_name_before_timing() {
    let fixture = structured(
        "one_compartment_oral_iov_formulation.model.json",
        "one_compartment_oral_iov.events.json",
    );
    let mut request = with_optimizer("rtr");
    request.fit.latent_structure.logdet_step = Some(-1.0);
    let report = run(&request, &prepared(&fixture, 4));
    assert_eq!(report.status, ReportStatus::Refused);
    assert_eq!(report.refusals[0].code, "unsupported_for_structure");
    assert!(report.refusals[0].message.contains("occasion"));
    assert!(report.arms.is_empty());
}

#[test]
fn a_fit_that_fails_keeps_its_slot_with_its_reason_and_nothing_measured() {
    // Three subjects cannot support this model's six Omega coordinates: the fit refuses by name.
    let fixture = structured(
        "one_compartment_oral_iov_same.model.json",
        "one_compartment_oral_iov.events.json",
    );
    let report = run(&with_optimizer("rtr"), &prepared(&fixture, 4));
    assert_eq!(report.status, ReportStatus::NoUsableComparison);
    assert_eq!(report.arms.len(), 2);
    for arm in &report.arms {
        assert_eq!(arm.status, ArmStatus::Failed);
        assert!(arm.reason.as_deref().unwrap().starts_with("fit_failed:"));
        assert!(arm.attempts.is_none() && arm.attempt_count.is_none());
        assert!(arm.objective.is_none() && arm.work.is_none());
        // The subjects stay in the denominator of a failed slot.
        assert_eq!(arm.subjects_total, 3);
        assert!(arm.fit_seconds >= 0.0);
    }
    let summary = report.summary.unwrap();
    assert!(summary.per_threads.iter().all(|row| {
        row.speedup_vs_one_thread.is_none() && row.median_attempt_seconds.is_none()
    }));
}
