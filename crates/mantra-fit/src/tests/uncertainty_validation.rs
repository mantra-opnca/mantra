//! What an uncertainty request is refused for, and what a fitted result must still share with the
//! model it was fitted from before a report is built on it. Each refusal is checked by its
//! message, so a rule that is dropped or reworded is a failing test.

use super::support::*;
use crate::uncertainty::{
    validate_fit_structure, validate_regularization_and_draws, DofvQualificationPolicy,
    DrawConstruction, MetricRegularizationPolicy, UncertaintyDrawRequest, UncertaintyProvider,
};
use crate::*;
use mantra_model::held::{HeldParameterRequest, HeldTarget};
use mantra_model::ScientificModel;
use mantra_types::{MantraError, SemanticId};

fn message(error: MantraError) -> String {
    match error {
        MantraError::Validation(message) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

fn draws(edit: impl FnOnce(&mut UncertaintyDrawRequest)) -> Option<UncertaintyDrawRequest> {
    let mut request = UncertaintyDrawRequest {
        count: 50,
        ..UncertaintyDrawRequest::default()
    };
    edit(&mut request);
    Some(request)
}

fn check(
    step: f64,
    regularization: &MetricRegularizationPolicy,
    draws: &Option<UncertaintyDrawRequest>,
    d_ofv: &Option<DofvQualificationPolicy>,
) -> Result<(), String> {
    validate_regularization_and_draws(step, regularization, draws, d_ofv).map_err(message)
}

#[test]
fn a_request_is_valid_with_the_defaults_and_with_declared_draws_and_dofv() {
    let regularization = MetricRegularizationPolicy::default();
    assert_eq!(check(1e-4, &regularization, &None, &None), Ok(()));
    assert_eq!(
        check(
            1e-4,
            &regularization,
            &draws(|_| {}),
            &Some(DofvQualificationPolicy::default())
        ),
        Ok(())
    );
    let defaults = ParameterUncertaintyRequest::default();
    assert_eq!(defaults.validate().map_err(message), Ok(()));
}

#[test]
fn a_request_for_the_wrong_schema_or_provider_or_construction_is_refused_by_name() {
    let request = ParameterUncertaintyRequest {
        schema_version: "mantra.parameter-uncertainty-request/v0".into(),
        ..ParameterUncertaintyRequest::default()
    };
    assert_eq!(
        message(request.validate().unwrap_err()),
        "unsupported parameter uncertainty request schema mantra.parameter-uncertainty-request/v0"
    );

    let request = ParameterUncertaintyRequest {
        provider: UncertaintyProvider::Sir,
        ..ParameterUncertaintyRequest::default()
    };
    assert!(message(request.validate().unwrap_err())
        .starts_with("the geometry uncertainty request supports only provider `geometry`"));

    // A draw construction only the SIR provider produces cannot be asked of the geometry one.
    let request = ParameterUncertaintyRequest {
        draws: draws(|d| d.construction = DrawConstruction::SamplingImportanceResampling),
        ..ParameterUncertaintyRequest::default()
    };
    assert!(message(request.validate().unwrap_err())
        .starts_with("SamplingImportanceResampling draws are produced by the SIR provider"));
}

#[test]
fn the_finite_difference_step_and_the_ridge_schedule_must_be_usable() {
    let regularization = MetricRegularizationPolicy::default();
    for step in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
        assert_eq!(
            check(step, &regularization, &None, &None),
            Err("finite_difference_step must be positive and finite".to_string()),
            "{step}"
        );
    }
    let schedule = "regularization requires a positive finite initial ridge, multiplier greater \
                    than one, and at least one attempt";
    for bad in [
        MetricRegularizationPolicy {
            initial_relative_ridge: 0.0,
            ..MetricRegularizationPolicy::default()
        },
        MetricRegularizationPolicy {
            initial_relative_ridge: f64::NAN,
            ..MetricRegularizationPolicy::default()
        },
        MetricRegularizationPolicy {
            multiplier: 1.0,
            ..MetricRegularizationPolicy::default()
        },
        MetricRegularizationPolicy {
            multiplier: f64::INFINITY,
            ..MetricRegularizationPolicy::default()
        },
        MetricRegularizationPolicy {
            maximum_attempts: 0,
            ..MetricRegularizationPolicy::default()
        },
    ] {
        assert_eq!(
            check(1e-4, &bad, &None, &None),
            Err(schedule.to_string()),
            "{bad:?}"
        );
    }
}

#[test]
fn draws_need_at_least_two_a_usable_step_a_failure_bound_and_ordered_quantiles() {
    let regularization = MetricRegularizationPolicy::default();
    let run = |edit: Box<dyn FnOnce(&mut UncertaintyDrawRequest)>| {
        check(1e-4, &regularization, &draws(edit), &None)
    };
    for count in [0, 1] {
        assert_eq!(
            run(Box::new(move |d| d.count = count)),
            Err("parameter uncertainty draw count must be at least two".to_string())
        );
    }
    for step in [0.0, -1.0, f64::NAN] {
        assert_eq!(
            run(Box::new(move |d| d.metric_derivative_step = step)),
            Err("metric_derivative_step must be positive and finite".to_string())
        );
    }
    for fraction in [-0.1, 1.0, 1.5, f64::NAN] {
        assert_eq!(
            run(Box::new(move |d| d.maximum_failure_fraction = fraction)),
            Err("maximum_failure_fraction must be in [0,1)".to_string()),
            "{fraction}"
        );
    }
    assert_eq!(run(Box::new(|d| d.maximum_failure_fraction = 0.25)), Ok(()));
    let quantiles = "quantile_probabilities must be non-empty, strictly increasing, and in (0,1)";
    for bad in [
        vec![],
        vec![0.0, 0.5],
        vec![0.5, 1.0],
        vec![0.5, 0.5],
        vec![0.9, 0.1],
        vec![f64::NAN],
    ] {
        let case = bad.clone();
        assert_eq!(
            run(Box::new(move |d| d.quantile_probabilities = case)),
            Err(quantiles.to_string()),
            "{bad:?}"
        );
    }
}

#[test]
fn a_dofv_assessment_needs_draws_and_an_alpha_inside_the_unit_interval() {
    let regularization = MetricRegularizationPolicy::default();
    let alpha = |value| Some(DofvQualificationPolicy { alpha: value });
    assert_eq!(
        check(1e-4, &regularization, &None, &alpha(0.01)),
        Err("d_ofv assessment requires uncertainty draws".to_string())
    );
    for bad in [0.0, 1.0, -0.5, f64::NAN] {
        assert_eq!(
            check(1e-4, &regularization, &draws(|_| {}), &alpha(bad)),
            Err("d_ofv alpha must be in (0,1)".to_string()),
            "{bad}"
        );
    }
}

fn base() -> ScientificModel {
    perturbed_initial_model().model.clone()
}

/// A fit moves parameter values and covariances, and nothing else.
#[test]
fn a_fitted_result_may_differ_from_its_source_in_values_and_covariances_only() {
    let source = base();
    let mut fitted = source.clone();
    for parameter in &mut fitted.parameters {
        parameter.value *= 1.3;
    }
    for block in &mut fitted.random_effects {
        for row in &mut block.covariance {
            for cell in row {
                *cell *= 2.0;
            }
        }
    }
    assert!(validate_fit_structure(&source, &fitted, None).is_ok());

    // A parameter added, a block added, or any other field moved is not the same fit.
    let structure = "fit result does not match the supplied model package structure";
    let mut more_parameters = source.clone();
    more_parameters
        .parameters
        .push(more_parameters.parameters[0].clone());
    assert_eq!(
        message(validate_fit_structure(&source, &more_parameters, None).unwrap_err()),
        structure
    );
    let mut more_blocks = source.clone();
    more_blocks
        .random_effects
        .push(more_blocks.random_effects[0].clone());
    assert_eq!(
        message(validate_fit_structure(&source, &more_blocks, None).unwrap_err()),
        structure
    );
    let mut renamed = source.clone();
    renamed.id = SemanticId("another-model".into());
    assert_eq!(
        message(validate_fit_structure(&source, &renamed, None).unwrap_err()),
        "fit result differs from the supplied model package beyond fitted parameter values and \
         Omega"
    );
    let mut rebound = source.clone();
    rebound.parameters[0].domain = mantra_model::ParameterDomain::Real;
    assert!(
        message(validate_fit_structure(&source, &rebound, None).unwrap_err())
            .starts_with("fit result differs from the supplied model package beyond")
    );
}

/// A fitted count law (issue #458) is an estimate like Omega, inside its simplex or on a face; its
/// kind, its length and the process around it are not.
#[test]
fn a_fitted_count_law_may_move_and_its_kind_length_and_bound_may_not() {
    use mantra_model::{
        InadmissibleCount, InferredOccasionProcess, RandomEffectLevel, SegmentCountLaw,
        SegmentLocationLaw,
    };
    let with = |max_breakpoints: u32, count_law: SegmentCountLaw| {
        let mut model = base();
        model.random_effects[0].level =
            RandomEffectLevel::InferredOccasion(InferredOccasionProcess {
                max_breakpoints,
                count_law,
                location_law: SegmentLocationLaw::UniformOverAdmissibleCutSets,
                inadmissible_count: InadmissibleCount::Error,
            });
        model
    };
    let fitted = |initial: &[f64]| SegmentCountLaw::TruncatedCategorical {
        initial: initial.to_vec(),
    };
    let source = with(2, fitted(&[0.5, 0.3, 0.2]));
    for law in [[0.634, 0.3, 0.066], [0.0, 0.0, 1.0]] {
        validate_fit_structure(&source, &with(2, fitted(&law)), None).unwrap();
    }
    let fixed = |probabilities: &[f64]| SegmentCountLaw::Fixed {
        probabilities: probabilities.to_vec(),
    };
    for (what, other) in [
        ("kind", with(2, fixed(&[0.5, 0.3, 0.2]))),
        ("length", with(2, fitted(&[0.6, 0.4]))),
        ("max_breakpoints", with(3, fitted(&[0.5, 0.3, 0.2]))),
    ] {
        assert!(
            message(validate_fit_structure(&source, &other, None).unwrap_err())
                .starts_with("fit result differs from the supplied model package beyond"),
            "{what}"
        );
    }
    // A fixed law is not an estimate.
    let source = with(2, fixed(&[0.5, 0.3, 0.2]));
    assert!(
        validate_fit_structure(&source, &with(2, fixed(&[0.4, 0.4, 0.2])), None).is_err(),
        "a fixed law moved"
    );
}

/// A held entry must come back exactly as declared: the fit is allowed to move values, and a held
/// one not to.
#[test]
fn a_held_entry_that_moved_in_the_fit_is_refused_by_name() {
    let source = base();
    let eta_cl = source.random_effects[0].effects[0].clone();
    let block = source.random_effects[0].id.clone();
    let held_cl = HeldParameterRequest::new(vec![HeldTarget::Parameter {
        id: SemanticId("CL".into()),
    }]);

    // CL held and unmoved while V moved: fine.
    let mut fitted = source.clone();
    fitted
        .parameters
        .iter_mut()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value *= 1.5;
    assert!(validate_fit_structure(&source, &fitted, Some(&held_cl)).is_ok());
    // CL held and moved: refused with both values.
    let cl_value = fitted
        .parameters
        .iter()
        .position(|p| p.id.0 == "CL")
        .unwrap();
    fitted.parameters[cl_value].value *= 2.0;
    assert!(validate_fit_structure(&source, &fitted, None).is_ok());
    let drifted = message(validate_fit_structure(&source, &fitted, Some(&held_cl)).unwrap_err());
    assert!(
        drifted.starts_with("held parameter CL drifted from its declared value"),
        "{drifted}"
    );

    // A held random-effect row must keep its declared covariance row.
    let held_row = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: block.clone(),
        effects: vec![eta_cl.clone()],
    }]);
    let mut moved_row = source.clone();
    moved_row.random_effects[0].covariance[0][0] *= 3.0;
    let message_row =
        message(validate_fit_structure(&source, &moved_row, Some(&held_row)).unwrap_err());
    assert!(
        message_row.starts_with(&format!(
            "held random-effect group effect {} (block {}) drifted from its declared covariance row",
            eta_cl.0, block.0
        )),
        "{message_row}"
    );
    // The other row moving is allowed.
    let mut other_row = source.clone();
    other_row.random_effects[0].covariance[1][1] *= 3.0;
    assert!(validate_fit_structure(&source, &other_row, Some(&held_row)).is_ok());

    // A request naming a block or an effect the models do not have is refused, not skipped.
    let unknown_block = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: SemanticId("NO_SUCH_BLOCK".into()),
        effects: vec![eta_cl.clone()],
    }]);
    assert_eq!(
        message(validate_fit_structure(&source, &source, Some(&unknown_block)).unwrap_err()),
        "held-parameter request names random-effect block NO_SUCH_BLOCK, which the source model \
         does not declare"
    );
    let unknown_effect = HeldParameterRequest::new(vec![HeldTarget::RandomEffectGroup {
        block: block.clone(),
        effects: vec![SemanticId("NO_SUCH_EFFECT".into())],
    }]);
    assert_eq!(
        message(validate_fit_structure(&source, &source, Some(&unknown_effect)).unwrap_err()),
        format!(
            "held-parameter request names effect NO_SUCH_EFFECT, which is not one of block {}'s \
             own effects",
            block.0
        )
    );
}
