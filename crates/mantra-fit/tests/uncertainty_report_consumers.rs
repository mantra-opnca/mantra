//! What a parameter-uncertainty report must be before something else consumes it, and what the
//! consumers build from it: the draw axis of a derived-metrics request and the replicate models of
//! an uncertainty-aware simulation. A report that is not for this model, is unqualified without the
//! caller saying so, carries covariance only, or has draws that do not line up with the request is
//! refused by name; a draw the provider could not evaluate stays a failed draw and is never
//! replaced.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_engine::SimulationConfig;
use mantra_fit::{
    parameter_draws_from_uncertainty_report, simulate_population_with_uncertainty_report,
    DrawCounts, ParameterUncertaintyReport, UncertaintySimulationConfig,
};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, ModelPackage, RuntimePolicy};
use mantra_types::math;
use mantra_types::{MantraError, Status};

fn package() -> ModelPackage {
    load_model_package(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
    ))
    .unwrap()
    .package
}

fn population() -> SegmentedPopulation {
    let events = load_event_document(include_bytes!(
        "../../../validation/geometric_uncertainty/fixtures/population.events.json"
    ))
    .unwrap();
    compile_events(&events.document.records).unwrap()
}

/// The checked-in report, cut to `count` draws with its request and counts brought into line.
fn report(count: usize) -> ParameterUncertaintyReport {
    let mut report: ParameterUncertaintyReport = serde_json::from_slice(include_bytes!(
        "../../../validation/geometric_uncertainty/reports/positive_observed_affine.json"
    ))
    .unwrap();
    report.draws.truncate(count);
    report.request.draws.as_mut().unwrap().count = count;
    report.counts = DrawCounts {
        requested: count,
        evaluated: count,
        successful: count,
        failed: 0,
    };
    report
}

fn simulation_config(replicates: usize) -> UncertaintySimulationConfig {
    UncertaintySimulationConfig {
        simulation: SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 11,
            replicates,
            with_random_effects: false,
            with_residual_noise: false,
            run_id: Some("report-consumer-test".into()),
            capture_failures: false,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        },
        allow_unqualified_parameter_uncertainty: false,
    }
}

fn validation_message(error: MantraError) -> String {
    match error {
        MantraError::Validation(message) => message,
        other => panic!("expected a validation error, got {other:?}"),
    }
}

#[test]
fn a_report_draw_becomes_a_plan_at_that_draws_point_and_a_failed_draw_stays_failed() {
    let package = package();
    let mut report = report(3);
    report.draws[1].status = Status::Failed;
    report.draws[1].coordinates = None;
    report.draws[1].error = Some("mode search diverged".into());
    report.draws[2].status = Status::Failed;
    report.draws[2].error = None;
    let draws =
        parameter_draws_from_uncertainty_report(&package, &population(), &report, None, false)
            .unwrap();
    assert_eq!(draws.draws.len(), 3);
    assert_eq!(
        draws
            .draws
            .iter()
            .map(|d| d.source_draw)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    // Draw 0: the fixed effects are the exponentials of the draw's leading (log-chart) coordinates.
    let plan = draws.draws[0].model.as_ref().unwrap();
    let coordinates = report.draws[0].coordinates.as_ref().unwrap();
    let fixed = plan.fixed_parameter_values();
    assert_eq!(fixed.len(), 3);
    for (index, (_, value)) in fixed.iter().enumerate() {
        let expected = math::exp(coordinates[index]);
        assert!(
            (value - expected).abs() <= 1e-12 * expected,
            "{index}: {value} vs {expected}"
        );
    }
    // The draw is a different point from the fitted model's.
    let fitted = package.compile().unwrap().fixed_parameter_values();
    assert_ne!(fixed, fitted);

    // A failed draw keeps the provider's reason, or says there was none; it is not dropped.
    assert_eq!(
        draws.draws[1].model.as_ref().err().unwrap(),
        "mode search diverged"
    );
    assert_eq!(
        draws.draws[2].model.as_ref().err().unwrap(),
        "the provider reported this draw as unsuccessful"
    );

    // The consumer's statement of where the draws came from.
    assert_eq!(draws.source["report_schema_version"], report.schema_version);
    assert_eq!(draws.source["provider"], "Geometry");
    assert_eq!(draws.source["draw_construction"], "Affine");
    assert_eq!(draws.source["qualified"], "true");
    assert_eq!(draws.source["accepted_unqualified"], "false");
    assert_eq!(
        draws.source["source_model_hash"],
        package.semantic_hash().unwrap()
    );
    assert_eq!(draws.source["fitted_model_hash"], report.fitted_model_hash);
}

#[test]
fn an_unqualified_report_is_consumed_only_when_the_caller_says_so_and_it_is_recorded() {
    let package = package();
    let population = population();
    let mut report = report(2);
    report.qualification.qualified = false;
    assert_eq!(
        validation_message(
            parameter_draws_from_uncertainty_report(&package, &population, &report, None, false)
                .unwrap_err()
        ),
        "parameter uncertainty report is unqualified; explicit caller opt-in is required"
    );
    let accepted =
        parameter_draws_from_uncertainty_report(&package, &population, &report, None, true)
            .unwrap();
    assert_eq!(accepted.source["qualified"], "false");
    assert_eq!(accepted.source["accepted_unqualified"], "true");
    // Opting in on a qualified report accepts nothing unqualified.
    let qualified = self::report(2);
    let qualified_draws =
        parameter_draws_from_uncertainty_report(&package, &population, &qualified, None, true)
            .unwrap();
    assert_eq!(qualified_draws.source["accepted_unqualified"], "false");
}

#[test]
fn a_report_that_is_not_for_this_model_or_has_no_draws_to_consume_is_refused_by_name() {
    let package = package();
    let population = population();

    let mut wrong_schema = report(2);
    wrong_schema.schema_version = "mantra.parameter-uncertainty-report/v0".into();
    assert_eq!(
        validation_message(
            parameter_draws_from_uncertainty_report(
                &package,
                &population,
                &wrong_schema,
                None,
                false
            )
            .unwrap_err()
        ),
        "unsupported parameter uncertainty report schema mantra.parameter-uncertainty-report/v0"
    );

    let mut other_model = report(2);
    other_model.source_model_hash = "0".repeat(64);
    assert_eq!(
        validation_message(
            parameter_draws_from_uncertainty_report(
                &package,
                &population,
                &other_model,
                None,
                false
            )
            .unwrap_err()
        ),
        "parameter uncertainty report does not match the supplied model package"
    );

    let mut covariance_only = report(2);
    covariance_only.request.draws = None;
    assert_eq!(
        validation_message(
            parameter_draws_from_uncertainty_report(
                &package,
                &population,
                &covariance_only,
                None,
                false
            )
            .unwrap_err()
        ),
        "parameter uncertainty report contains covariance only; derived metrics need draws"
    );

    let mut empty = report(2);
    empty.draws.clear();
    assert_eq!(
        validation_message(
            parameter_draws_from_uncertainty_report(&package, &population, &empty, None, false)
                .unwrap_err()
        ),
        "parameter uncertainty report has no draw records"
    );
}

#[test]
fn a_draw_with_coordinates_of_the_wrong_length_is_a_failed_draw_not_a_truncated_point() {
    let package = package();
    let mut report = report(2);
    report.draws[0].coordinates.as_mut().unwrap().pop();
    let draws =
        parameter_draws_from_uncertainty_report(&package, &population(), &report, None, false)
            .unwrap();
    assert_eq!(
        draws.draws[0].model.as_ref().err().unwrap(),
        "validation error: uncertainty draw coordinate dimension mismatch: expected 8, got 7"
    );
    assert!(draws.draws[1].model.is_ok());
}

#[test]
fn simulation_consumes_one_report_draw_per_replicate_at_that_draws_fixed_effects() {
    let package = package();
    let report = report(2);
    let simulated = simulate_population_with_uncertainty_report(
        &package,
        &population(),
        &RuntimePolicy::default(),
        &simulation_config(2),
        &report,
        None,
    )
    .unwrap();
    assert_eq!(
        simulated.source.report_schema_version,
        report.schema_version
    );
    assert!(simulated.source.qualified);
    assert!(!simulated.source.accepted_unqualified);
    assert_eq!(simulated.source.fitted_model_hash, report.fitted_model_hash);
    assert_eq!(
        simulated.source.source_model_hash,
        package.semantic_hash().unwrap()
    );
    for (replicate, consumed) in simulated.consumed_draws.iter().enumerate() {
        assert_eq!(consumed.replicate, replicate);
        assert_eq!(consumed.source_draw, replicate);
        assert_eq!(
            &consumed.coordinates,
            report.draws[replicate].coordinates.as_ref().unwrap()
        );
        assert_eq!(
            &consumed.natural_values,
            report.draws[replicate].natural_values.as_ref().unwrap()
        );
    }
    // Without random effects or noise a replicate's prediction is the model at its draw: two
    // different draws predict differently, and each is the typical-subject prediction at its own
    // CL, which falls as CL rises (a 1-compartment model's concentration at a late time).
    let at = |replicate: usize| {
        simulated
            .simulation
            .records
            .iter()
            .filter(|row| row.replicate == replicate)
            .map(|row| row.prediction)
            .collect::<Vec<_>>()
    };
    assert!(!at(0).is_empty());
    assert_eq!(at(0).len(), at(1).len());
    assert_ne!(at(0), at(1));
}

#[test]
fn simulation_refuses_a_report_whose_draws_are_not_exactly_the_replicates_asked_for() {
    let package = package();
    let population = population();
    let policy = RuntimePolicy::default();
    let run = |report: &ParameterUncertaintyReport, config: &UncertaintySimulationConfig| {
        simulate_population_with_uncertainty_report(
            &package,
            &population,
            &policy,
            config,
            report,
            None,
        )
        .unwrap_err()
    };
    let config = simulation_config(2);

    let mut wrong_schema = report(2);
    wrong_schema.schema_version = "mantra.parameter-uncertainty-report/v0".into();
    assert_eq!(
        validation_message(run(&wrong_schema, &config)),
        "unsupported parameter uncertainty report schema mantra.parameter-uncertainty-report/v0"
    );

    let mut other_model = report(2);
    other_model.source_model_hash = "0".repeat(64);
    assert_eq!(
        validation_message(run(&other_model, &config)),
        "parameter uncertainty report does not match the supplied model package"
    );

    let mut unqualified = report(2);
    unqualified.qualification.qualified = false;
    assert_eq!(
        validation_message(run(&unqualified, &config)),
        "parameter uncertainty report is unqualified; explicit caller opt-in is required"
    );

    let mut covariance_only = report(2);
    covariance_only.request.draws = None;
    assert_eq!(
        validation_message(run(&covariance_only, &config)),
        "parameter uncertainty report contains covariance only; simulation requires draws"
    );

    // Asking for three replicates of a two-draw report is not met by reusing or inventing a draw.
    assert_eq!(
        validation_message(run(&report(2), &simulation_config(3))),
        "simulation requires exactly 3 evaluated successful uncertainty draws and no replacement; \
         report has 2 requested, 2 evaluated, 2 successful, 0 failed, and 2 draw records"
    );
    // A draw the provider failed on is not replaced either.
    let mut with_failure = report(2);
    with_failure.counts.successful = 1;
    with_failure.counts.failed = 1;
    assert!(validation_message(run(&with_failure, &config)).contains("1 successful, 1 failed"));
}

#[test]
fn simulation_refuses_a_draw_record_that_is_out_of_order_unsuccessful_or_incomplete() {
    let package = package();
    let population = population();
    let policy = RuntimePolicy::default();
    let config = simulation_config(2);
    let run = |report: &ParameterUncertaintyReport| {
        validation_message(
            simulate_population_with_uncertainty_report(
                &package,
                &population,
                &policy,
                &config,
                report,
                None,
            )
            .unwrap_err(),
        )
    };

    let mut out_of_order = report(2);
    out_of_order.draws[1].draw = 5;
    assert_eq!(
        run(&out_of_order),
        "uncertainty draw record 1 must have matching index and ok status"
    );

    let mut not_ok = report(2);
    not_ok.draws[1].status = Status::Warning;
    assert_eq!(
        run(&not_ok),
        "uncertainty draw record 1 must have matching index and ok status"
    );

    let mut no_coordinates = report(2);
    no_coordinates.draws[1].coordinates = None;
    assert_eq!(
        run(&no_coordinates),
        "uncertainty draw 1 has no successful coordinates"
    );

    let mut no_natural_values = report(2);
    no_natural_values.draws[0].natural_values = None;
    assert_eq!(
        run(&no_natural_values),
        "uncertainty draw 0 has no successful natural values"
    );

    let mut short_natural_values = report(2);
    let parameters = short_natural_values.parameters.len();
    short_natural_values.draws[0]
        .natural_values
        .as_mut()
        .unwrap()
        .pop();
    assert_eq!(
        run(&short_natural_values),
        format!(
            "uncertainty draw 0 natural-value dimension mismatch: expected {parameters}, got {}",
            parameters - 1
        )
    );

    let mut short_coordinates = report(2);
    short_coordinates.draws[0]
        .coordinates
        .as_mut()
        .unwrap()
        .pop();
    assert_eq!(
        run(&short_coordinates),
        "uncertainty draw coordinate dimension mismatch: expected 8, got 7"
    );
}

fn held(ids: &[&str]) -> mantra_model::held::HeldParameterRequest {
    mantra_model::held::HeldParameterRequest {
        schema_version: "mantra.held-parameter-request/v1alpha1".into(),
        held: ids
            .iter()
            .map(|id| mantra_model::held::HeldTarget::Parameter {
                id: mantra_model::SemanticId((*id).into()),
            })
            .collect(),
    }
}

/// Issue #421: a fit that held a parameter draws one coordinate per free parameter of its held
/// plan, and its report records the request. A reader applies the same request and reads each draw
/// on the held plan; without it, or with another, it is refused once, by name, before any draw is
/// read, never draw by draw as a dimension mismatch.
#[test]
fn a_report_from_a_held_fit_is_read_on_its_held_plan_and_refused_without_its_request() {
    use mantra_fit::geometric_uncertainty::coordinates_of;
    let package = package();
    let population = population();
    let ka = held(&["Ka"]);
    let held_plan = mantra_fit::compile_with_held(&package, Some(&ka), &population).unwrap();
    let free = coordinates_of(&held_plan).unwrap();
    let full = coordinates_of(&mantra_fit::compile_with_held(&package, None, &population).unwrap())
        .unwrap()
        .len();
    assert_eq!(free.len() + 1, full);
    let mut report = report(2);
    for (index, draw) in report.draws.iter_mut().enumerate() {
        let mut point = free.clone();
        point[0] += 0.01 * (index as f64 + 1.0);
        draw.coordinates = Some(point);
    }
    report.held = Some(ka.clone());
    let read = |report: &ParameterUncertaintyReport,
                request: Option<&mantra_model::held::HeldParameterRequest>| {
        parameter_draws_from_uncertainty_report(&package, &population, report, request, false)
    };

    let refused = validation_message(read(&report, None).unwrap_err());
    assert!(
        refused.contains("held Ka, and no held-parameter request was given")
            && refused.contains("--held-request"),
        "{refused}"
    );
    let cl = held(&["CL"]);
    let other = validation_message(read(&report, Some(&cl)).unwrap_err());
    assert!(
        other.contains("the held-parameter request given holds CL"),
        "{other}"
    );

    let draws = read(&report, Some(&ka)).unwrap();
    assert_eq!(draws.draws.len(), 2);
    for (draw, source) in draws.draws.iter().zip(&report.draws) {
        let model = draw.model.as_ref().expect("every draw is read");
        let read_back = coordinates_of(model).unwrap();
        let drawn = source.coordinates.as_ref().unwrap();
        assert_eq!(read_back.len(), drawn.len(), "the held plan's coordinates");
        // The point round-trips through the plan to its last bits (a log-Cholesky coordinate).
        for (got, want) in read_back.iter().zip(drawn) {
            assert!(
                (got - want).abs() <= 1e-14 * want.abs().max(1.0),
                "{got} != {want}"
            );
        }
    }

    // A report written before the field existed does not record the held set: the dimension then
    // tells it apart, once and by name, and the request reads it.
    report.held = None;
    let unrecorded = validation_message(read(&report, None).unwrap_err());
    assert!(
        unrecorded.contains(&format!(
            "draws have {} coordinates, and the model with nothing held has {full}",
            free.len()
        )) && unrecorded.contains("--held-request"),
        "{unrecorded}"
    );
    assert!(read(&report, Some(&ka)).is_ok());

    // The simulation reads it the same way.
    report.held = Some(ka.clone());
    let simulate = |request| {
        simulate_population_with_uncertainty_report(
            &package,
            &population,
            &RuntimePolicy::default(),
            &simulation_config(2),
            &report,
            request,
        )
    };
    assert!(validation_message(simulate(None).unwrap_err()).contains("held Ka"));
    let simulated = simulate(Some(&ka)).unwrap();
    assert_eq!(simulated.consumed_draws.len(), 2);
}
