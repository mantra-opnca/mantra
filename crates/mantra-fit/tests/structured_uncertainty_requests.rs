//! The uncertainty requests of the structured fitters (occasion, group, group+occasion,
//! group-chain) are validated for their own schema and step, then by the rules every geometric
//! request shares. Each refusal is checked by its message.

use mantra_fit::group_chain_uncertainty::GroupChainParameterUncertaintyRequest;
use mantra_fit::{
    DofvQualificationPolicy, GroupOccasionParameterUncertaintyRequest,
    GroupParameterUncertaintyRequest, MetricRegularizationPolicy,
    OccasionParameterUncertaintyRequest, UncertaintyDrawRequest,
};
use mantra_types::{MantraError, Result};

fn message(result: Result<()>) -> String {
    match result {
        Err(MantraError::Validation(message)) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

/// A request type's validation with one field set.
type Check<T> = Box<dyn Fn(T) -> Result<()>>;

/// The same rules over each request type, through closures that set one field and validate.
struct Case {
    label: &'static str,
    schema: Check<&'static str>,
    logdet_step: Option<Check<f64>>,
    step: Check<f64>,
    regularization: Check<MetricRegularizationPolicy>,
    draws: Check<UncertaintyDrawRequest>,
    d_ofv_without_draws: Box<dyn Fn() -> Result<()>>,
    schema_message: &'static str,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            label: "occasion",
            schema: Box::new(|schema| {
                OccasionParameterUncertaintyRequest {
                    schema_version: schema.into(),
                    ..Default::default()
                }
                .validate()
            }),
            logdet_step: None,
            step: Box::new(|step| {
                OccasionParameterUncertaintyRequest {
                    finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            }),
            regularization: Box::new(|regularization| {
                OccasionParameterUncertaintyRequest {
                    regularization,
                    ..Default::default()
                }
                .validate()
            }),
            draws: Box::new(|draws| {
                OccasionParameterUncertaintyRequest {
                    draws: Some(draws),
                    ..Default::default()
                }
                .validate()
            }),
            d_ofv_without_draws: Box::new(|| {
                OccasionParameterUncertaintyRequest {
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..Default::default()
                }
                .validate()
            }),
            schema_message: "unsupported occasion parameter uncertainty request schema",
        },
        Case {
            label: "group",
            schema: Box::new(|schema| {
                GroupParameterUncertaintyRequest {
                    schema_version: schema.into(),
                    ..Default::default()
                }
                .validate()
            }),
            logdet_step: Some(Box::new(|step| {
                GroupParameterUncertaintyRequest {
                    logdet_finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            })),
            step: Box::new(|step| {
                GroupParameterUncertaintyRequest {
                    finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            }),
            regularization: Box::new(|regularization| {
                GroupParameterUncertaintyRequest {
                    regularization,
                    ..Default::default()
                }
                .validate()
            }),
            draws: Box::new(|draws| {
                GroupParameterUncertaintyRequest {
                    draws: Some(draws),
                    ..Default::default()
                }
                .validate()
            }),
            d_ofv_without_draws: Box::new(|| {
                GroupParameterUncertaintyRequest {
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..Default::default()
                }
                .validate()
            }),
            schema_message: "unsupported group parameter uncertainty request schema",
        },
        Case {
            label: "group+occasion",
            schema: Box::new(|schema| {
                GroupOccasionParameterUncertaintyRequest {
                    schema_version: schema.into(),
                    ..Default::default()
                }
                .validate()
            }),
            logdet_step: Some(Box::new(|step| {
                GroupOccasionParameterUncertaintyRequest {
                    logdet_finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            })),
            step: Box::new(|step| {
                GroupOccasionParameterUncertaintyRequest {
                    finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            }),
            regularization: Box::new(|regularization| {
                GroupOccasionParameterUncertaintyRequest {
                    regularization,
                    ..Default::default()
                }
                .validate()
            }),
            draws: Box::new(|draws| {
                GroupOccasionParameterUncertaintyRequest {
                    draws: Some(draws),
                    ..Default::default()
                }
                .validate()
            }),
            d_ofv_without_draws: Box::new(|| {
                GroupOccasionParameterUncertaintyRequest {
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..Default::default()
                }
                .validate()
            }),
            schema_message: "unsupported group+occasion parameter uncertainty request schema",
        },
        Case {
            label: "group chain",
            schema: Box::new(|schema| {
                GroupChainParameterUncertaintyRequest {
                    schema_version: schema.into(),
                    ..Default::default()
                }
                .validate()
            }),
            logdet_step: Some(Box::new(|step| {
                GroupChainParameterUncertaintyRequest {
                    logdet_finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            })),
            step: Box::new(|step| {
                GroupChainParameterUncertaintyRequest {
                    finite_difference_step: step,
                    ..Default::default()
                }
                .validate()
            }),
            regularization: Box::new(|regularization| {
                GroupChainParameterUncertaintyRequest {
                    regularization,
                    ..Default::default()
                }
                .validate()
            }),
            draws: Box::new(|draws| {
                GroupChainParameterUncertaintyRequest {
                    draws: Some(draws),
                    ..Default::default()
                }
                .validate()
            }),
            d_ofv_without_draws: Box::new(|| {
                GroupChainParameterUncertaintyRequest {
                    d_ofv: Some(DofvQualificationPolicy::default()),
                    ..Default::default()
                }
                .validate()
            }),
            schema_message: "unsupported group-chain parameter uncertainty request schema",
        },
    ]
}

#[test]
fn every_structured_request_is_valid_by_default_and_refuses_a_foreign_schema_by_name() {
    for case in cases() {
        // The default step (1e-4) with everything else default is a valid request.
        (case.step)(1e-4).unwrap();
        assert_eq!(
            message((case.schema)("mantra.something-else/v0")),
            format!("{} mantra.something-else/v0", case.schema_message),
            "{}",
            case.label
        );
    }
}

#[test]
fn a_structured_request_refuses_a_bad_step_and_the_shared_rules_by_name() {
    for case in cases() {
        let label = case.label;
        for step in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
            assert_eq!(
                message((case.step)(step)),
                "finite_difference_step must be positive and finite",
                "{label} {step}"
            );
            if let Some(logdet_step) = &case.logdet_step {
                assert_eq!(
                    message(logdet_step(step)),
                    "logdet_finite_difference_step must be finite and positive",
                    "{label} {step}"
                );
            }
        }
        assert!(
            message((case.regularization)(MetricRegularizationPolicy {
                multiplier: 1.0,
                ..Default::default()
            }))
            .starts_with("regularization requires a positive finite initial ridge"),
            "{label}"
        );
        assert_eq!(
            message((case.draws)(UncertaintyDrawRequest {
                count: 1,
                ..Default::default()
            })),
            "parameter uncertainty draw count must be at least two",
            "{label}"
        );
        assert_eq!(
            message((case.d_ofv_without_draws)()),
            "d_ofv assessment requires uncertainty draws",
            "{label}"
        );
        // A valid draw request passes the shared rules.
        (case.draws)(UncertaintyDrawRequest {
            count: 10,
            ..Default::default()
        })
        .unwrap();
    }
}
