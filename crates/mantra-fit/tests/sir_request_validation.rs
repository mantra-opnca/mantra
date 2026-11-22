//! What a sampling-importance-resampling request is refused for. A request is an analysis
//! declaration, so each rule it breaks is named in the error and none is repaired quietly.

use mantra_fit::{
    SirAdaptation, SirFailedEvaluations, SirFirstProposalPolicy, SirProposalWidthPolicy,
    SirRequest, SirResampling, SirStage, SirStopping, SirTypeInflation,
};
use mantra_types::MantraError;

fn refusal(request: &SirRequest) -> String {
    match request.validate() {
        Err(MantraError::Validation(message)) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

fn stage(candidates: usize, resamples: usize) -> SirStage {
    SirStage {
        candidates,
        resamples,
    }
}

#[test]
fn the_default_request_and_a_fully_declared_one_are_valid() {
    SirRequest::default().validate().unwrap();
    let declared = SirRequest {
        resampling: SirResampling::CappedNoReplacement,
        adaptation: SirAdaptation::ResampleBoxCox {
            correlation_cap: Some(1.0),
        },
        proposal_width: SirProposalWidthPolicy::InflateWhenUnderDispersed {
            maximum_factor: 1.0,
        },
        first_proposal: SirFirstProposalPolicy::ScreenAndInflate {
            maximum_attempts: 1,
            maximum_factor: 1.25,
        },
        stopping: SirStopping::ResampledDofvAdequate {
            minimum_iterations: 2,
            consecutive: 1,
        },
        schedule: vec![stage(10, 10), stage(10, 5)],
        ..SirRequest::default()
    };
    declared.validate().unwrap();
}

#[test]
fn a_request_for_another_schema_or_an_empty_or_undersized_schedule_is_refused() {
    let request = SirRequest {
        schema_version: "mantra.sir-request/v0".into(),
        ..SirRequest::default()
    };
    assert_eq!(
        refusal(&request),
        "unsupported SIR request schema mantra.sir-request/v0"
    );
    let request = SirRequest {
        schedule: vec![],
        ..SirRequest::default()
    };
    assert_eq!(
        refusal(&request),
        "SIR schedule must contain at least one iteration"
    );
    // The iteration is named by its one-based position.
    for schedule in [
        vec![stage(1, 5)],
        vec![stage(5, 1)],
        vec![stage(100, 50), stage(1, 1)],
    ] {
        let position = schedule.len();
        let request = SirRequest {
            schedule,
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            format!("SIR iteration {position} needs at least two candidates and two resamples")
        );
    }
}

#[test]
fn capped_no_replacement_resampling_cannot_ask_for_more_resamples_than_candidates() {
    let schedule = vec![stage(10, 10), stage(10, 11)];
    let capped = SirRequest {
        resampling: SirResampling::CappedNoReplacement,
        schedule: schedule.clone(),
        ..SirRequest::default()
    };
    assert_eq!(
        refusal(&capped),
        "SIR iteration 2 requests more resamples than candidates under capped no-replacement \
         resampling"
    );
    // With replacement the same schedule is fine.
    let with_replacement = SirRequest {
        resampling: SirResampling::default(),
        schedule,
        ..SirRequest::default()
    };
    assert_ne!(
        with_replacement.resampling,
        SirResampling::CappedNoReplacement
    );
    with_replacement.validate().unwrap();
}

#[test]
fn the_inflation_policies_must_be_positive_finite_and_at_least_their_floors() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let request = SirRequest {
            initial_variance_inflation: bad,
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            "initial_variance_inflation must be positive and finite",
            "{bad}"
        );
    }
    for (fixed, residual, omega) in [
        (0.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, f64::NAN),
        (1.0, f64::INFINITY, 1.0),
    ] {
        let request = SirRequest {
            initial_inflation: SirTypeInflation {
                fixed_effect_sd: fixed,
                residual_sd: residual,
                omega_sd: omega,
            },
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            "initial_inflation multipliers must be positive and finite"
        );
    }
    let screening = "first proposal screening needs maximum_attempts >= 1 and maximum_factor >= \
                     1.25";
    for (attempts, factor) in [(0, 2.0), (3, 1.2), (3, f64::NAN), (3, f64::INFINITY)] {
        let request = SirRequest {
            first_proposal: SirFirstProposalPolicy::ScreenAndInflate {
                maximum_attempts: attempts,
                maximum_factor: factor,
            },
            ..SirRequest::default()
        };
        assert_eq!(refusal(&request), screening, "{attempts} {factor}");
    }
    for factor in [0.99, f64::NAN, f64::INFINITY] {
        let request = SirRequest {
            proposal_width: SirProposalWidthPolicy::InflateWhenUnderDispersed {
                maximum_factor: factor,
            },
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            "proposal width maximum_factor must be finite and at least one",
            "{factor}"
        );
    }
}

#[test]
fn the_box_cox_cap_and_the_stopping_rule_must_be_inside_their_ranges() {
    for cap in [0.0, -0.1, 1.5, f64::NAN] {
        let request = SirRequest {
            adaptation: SirAdaptation::ResampleBoxCox {
                correlation_cap: Some(cap),
            },
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            "Box-Cox correlation_cap must be in (0,1]",
            "{cap}"
        );
    }
    // No cap is a declaration of no cap.
    SirRequest {
        adaptation: SirAdaptation::ResampleBoxCox {
            correlation_cap: None,
        },
        ..SirRequest::default()
    }
    .validate()
    .unwrap();
    let stopping = "stopping requires 1 <= minimum_iterations <= schedule length and consecutive \
                    >= 1";
    // The default schedule has two iterations.
    for (minimum, consecutive) in [(0, 1), (3, 1), (1, 0)] {
        let request = SirRequest {
            stopping: SirStopping::ResampledDofvAdequate {
                minimum_iterations: minimum,
                consecutive,
            },
            ..SirRequest::default()
        };
        assert_eq!(refusal(&request), stopping, "{minimum} {consecutive}");
    }
}

#[test]
fn the_failure_bound_alpha_quantiles_step_and_ridge_schedule_must_be_usable() {
    for bad in [-0.1, 1.0, 2.0, f64::NAN] {
        let request = SirRequest {
            maximum_failure_fraction: bad,
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            "maximum_failure_fraction must be in [0,1)",
            "{bad}"
        );
    }
    for bad in [0.0, 1.0, f64::NAN] {
        let mut request = SirRequest::default();
        request.d_ofv.alpha = bad;
        assert_eq!(refusal(&request), "d_ofv alpha must be in (0,1)", "{bad}");
    }
    let quantiles = "quantile_probabilities must be non-empty, strictly increasing, and in (0,1)";
    for bad in [
        vec![],
        vec![0.0, 0.5],
        vec![0.5, 1.0],
        vec![0.5, 0.5],
        vec![0.9, 0.1],
        vec![f64::NAN],
    ] {
        let request = SirRequest {
            quantile_probabilities: bad.clone(),
            ..SirRequest::default()
        };
        assert_eq!(refusal(&request), quantiles, "{bad:?}");
    }
    for bad in [0.0, -1e-4, f64::NAN] {
        let request = SirRequest {
            finite_difference_step: bad,
            ..SirRequest::default()
        };
        assert_eq!(
            refusal(&request),
            "finite_difference_step must be positive and finite",
            "{bad}"
        );
    }
    let mut request = SirRequest::default();
    request.regularization.multiplier = 1.0;
    assert!(
        refusal(&request).starts_with("regularization requires a positive finite initial ridge")
    );
    let mut request = SirRequest::default();
    request.regularization.maximum_attempts = 0;
    assert!(
        refusal(&request).starts_with("regularization requires a positive finite initial ridge")
    );
}

#[test]
fn failed_evaluations_are_tested_at_one_percent_by_default_or_declared_out_of_the_test() {
    // A request that names neither reads the 1% default and tests the failures.
    let request: SirRequest = serde_json::from_value(serde_json::json!({
        "schema_version": mantra_fit::SIR_REQUEST_SCHEMA,
        "schedule": [{"candidates": 10, "resamples": 5}],
    }))
    .unwrap();
    assert_eq!(
        request.maximum_failure_fraction,
        mantra_fit::DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION
    );
    assert_eq!(mantra_fit::DEFAULT_SIR_MAXIMUM_FAILURE_FRACTION, 0.01);
    assert_eq!(request.failed_evaluations, SirFailedEvaluations::Tested);
    assert!(request.draw_qualification(0.01).failure_fraction_adequate);
    assert!(!request.draw_qualification(0.0101).failure_fraction_adequate);
    // The default policy is not written, so a request that never declared one keeps its bytes.
    let written = serde_json::to_value(&request).unwrap();
    assert!(written.get("failed_evaluations").is_none());
    assert!(!serde_json::to_string(&request.draw_qualification(0.5))
        .unwrap()
        .contains("failures_excluded"));

    // Declared out of the denominator: reported, never tested, and recorded as such.
    let excluded: SirRequest = serde_json::from_value(serde_json::json!({
        "schema_version": mantra_fit::SIR_REQUEST_SCHEMA,
        "schedule": [{"candidates": 10, "resamples": 5}],
        "maximum_failure_fraction": 0.0,
        "failed_evaluations": "excluded",
    }))
    .unwrap();
    let qualification = excluded.draw_qualification(0.3);
    assert_eq!(qualification.failure_fraction, 0.3);
    assert!(qualification.failure_fraction_adequate);
    assert!(qualification.failures_excluded);
    assert_eq!(
        serde_json::to_value(&excluded).unwrap()["failed_evaluations"],
        "excluded"
    );
    // The strictest setting refuses any failure.
    let strict = SirRequest {
        maximum_failure_fraction: 0.0,
        ..excluded.clone()
    };
    let strict = SirRequest {
        failed_evaluations: SirFailedEvaluations::Tested,
        ..strict
    };
    assert!(
        !strict
            .draw_qualification(1.0 / 12_000.0)
            .failure_fraction_adequate
    );
}
