//! What an experimental-design request and a schedule are refused for, by name (issue #45), and
//! what an explicit ridge does to a value it touches. The optimum itself is checked against an
//! independent analytical reference in `sampling_design.rs`.

use mantra_data::{CanonicalEventDocument, EventKind};
use mantra_design::sampling::*;
use mantra_information::InformationKind;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::math;
use mantra_types::SemanticId;
use nalgebra::DMatrix;
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../validation/design_sampling/fixtures")
}

fn load() -> (ModelPackage, CanonicalEventDocument) {
    let model = std::fs::read_to_string(fixtures().join("oral.model.json")).unwrap();
    let events = std::fs::read_to_string(fixtures().join("oral.events.json")).unwrap();
    (
        serde_json::from_str(&model).unwrap(),
        serde_json::from_str(&events).unwrap(),
    )
}

fn information() -> InformationSpec {
    let coordinate = |label: &str, natural_value| LocalCoordinate {
        label: label.into(),
        natural_value,
    };
    InformationSpec::eta_zero_fim(
        1e-6,
        LocalPoint {
            chart: "log-positive".into(),
            coordinates: vec![
                coordinate("log_CL", 4.0),
                coordinate("log_V", 20.0),
                coordinate("log_Ka", 1.2),
            ],
        },
    )
}

fn request() -> ExperimentalDesignRequest {
    ExperimentalDesignRequest {
        schema_version: EXPERIMENTAL_DESIGN_REQUEST_SCHEMA.into(),
        information: information(),
        observation_times: ObservationTimeSpec {
            max_time: 24.0,
            baseline: vec![2.0, 6.0, 12.0],
            slots: Vec::new(),
            endpoint: None,
        },
        criterion: DesignCriterion::LogDet,
        singularity: SingularityPolicy::default(),
        optimizer: OptimizerSpec {
            starts: 1,
            max_iterations: 3,
            ..OptimizerSpec::default()
        },
        comparator: ComparatorSpec { grid_points: 8 },
        reference: ReferenceSpec {
            kind: ReferenceKind::Analytical,
            source: "validation/scripts/design_sampling_oracle.py".into(),
            times: vec![1.0, 3.0, 9.0],
            log_det: None,
        },
        simulation_estimation: None,
    }
}

fn refusal(edit: impl FnOnce(&mut ExperimentalDesignRequest)) -> String {
    let (package, template) = load();
    let mut request = request();
    edit(&mut request);
    run_experimental_design(&package, &template, &request, &RuntimePolicy::default())
        .expect_err("the edited request must be refused")
        .to_string()
}

fn assert_refused(expected: &str, edit: impl FnOnce(&mut ExperimentalDesignRequest)) {
    let error = refusal(edit);
    assert!(error.contains(expected), "`{error}` lacks `{expected}`");
}

#[test]
fn the_base_request_runs_so_each_refusal_is_the_edit_alone() {
    let (package, template) = load();
    let report =
        run_experimental_design(&package, &template, &request(), &RuntimePolicy::default())
            .unwrap();
    assert_eq!(report.slots.len(), 3);
}

#[test]
fn request_settings_are_checked_before_anything_is_computed() {
    assert_refused(
        "schema_version must be mantra.experimental-design-request/v1alpha1",
        |r| r.schema_version = "v0".into(),
    );
    assert_refused(
        "sampling-design optimization supports only IndividualExpectedFimAtEtaZero",
        |r| r.information.kind = InformationKind::FixedEffectExpectedFimAtLatentZero,
    );
    let positive = "optimizer and information settings must be positive and finite";
    assert_refused(positive, |r| r.information.step = 0.0);
    assert_refused(positive, |r| r.information.step = f64::NAN);
    assert_refused(positive, |r| r.optimizer.starts = 0);
    assert_refused(positive, |r| r.optimizer.max_iterations = 0);
    assert_refused(positive, |r| r.optimizer.gradient_tolerance = 0.0);
    assert_refused(positive, |r| r.optimizer.gradient_step = 0.0);
    assert_refused(positive, |r| r.optimizer.hessian_step = -1.0);
    assert_refused(positive, |r| r.optimizer.start_spread = 0.0);
    assert_refused(positive, |r| r.optimizer.start_spread = f64::INFINITY);
    assert_refused("comparator.grid_points must be at least K", |r| {
        r.comparator.grid_points = 2
    });
    for ridge in [0.0, -1.0, f64::NAN] {
        assert_refused("singularity ridge must be positive and finite", |r| {
            r.singularity = SingularityPolicy::Ridge { ridge }
        });
    }
    assert_refused("reference.times must have K entries", |r| {
        r.reference.times = vec![1.0, 3.0]
    });
    assert_refused(
        "reference.source must say where the reference came from",
        |r| r.reference.source = "  ".into(),
    );
}

#[test]
fn the_movable_observations_must_be_well_defined_for_every_subject() {
    for max_time in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_refused(
            "observation_times.max_time must be finite and positive",
            |r| r.observation_times.max_time = max_time,
        );
    }
    assert_refused(
        "observation_times.baseline must name at least one time",
        |r| {
            r.observation_times.baseline = Vec::new();
            r.reference.times = Vec::new();
            r.comparator.grid_points = 1;
        },
    );

    // A subject with one fewer ordinary observation than the baseline has.
    let (package, mut template) = load();
    let victim = template.records[0].subject.0.clone();
    let position = template
        .records
        .iter()
        .position(|r| r.subject.0 == victim && matches!(r.event, EventKind::Observation { .. }))
        .unwrap();
    template.records.remove(position);
    let error = run_experimental_design(&package, &template, &request(), &RuntimePolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(&format!(
            "subject {victim} has 2 ordinary observations but the baseline has 3"
        )),
        "{error}"
    );

    // Observations of two endpoints: the one whose times move has to be named.
    let (package, mut template) = load();
    let mut seen = 0;
    for record in &mut template.records {
        if matches!(record.event, EventKind::Observation { .. }) {
            seen += 1;
            if seen % 2 == 0 {
                record.endpoint = Some(SemanticId("OTHER".into()));
            }
        }
    }
    let error = run_experimental_design(&package, &template, &request(), &RuntimePolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("the template observes several endpoints; observation_times.endpoint must name the one whose times move"),
        "{error}"
    );
}

#[test]
fn a_schedule_is_materialized_only_when_it_has_the_right_size_order_and_room() {
    let (_, template) = load();
    let spec = request().observation_times;
    let materializer = Materializer::new(&template, &spec).unwrap();
    assert_eq!(materializer.count(), 3);
    assert_eq!(materializer.max_time(), 24.0);
    let message = |times: &[f64]| {
        materializer
            .materialize(times)
            .expect_err("must be refused")
            .to_string()
    };
    assert_eq!(
        message(&[1.0, 2.0]),
        "validation error: schedule has 2 times, the design has 3 movable observations"
    );
    for bad in [
        vec![0.0, 1.0, 2.0],
        vec![3.0, 2.0, 5.0],
        vec![1.0, 1.0, 5.0],
        vec![1.0, 2.0, 24.0],
        vec![1.0, 2.0, 30.0],
        vec![1.0, f64::NAN, 5.0],
    ] {
        let error = message(&bad);
        assert!(
            error.contains("schedule times must be finite, strictly ascending and inside (0, 24)"),
            "{bad:?}: {error}"
        );
    }

    // Only the movable observations change: every other record is the template's own.
    let moved = materializer.materialize(&[1.0, 5.0, 20.0]).unwrap();
    assert_eq!(moved.records.len(), template.records.len());
    for (before, after) in template.records.iter().zip(&moved.records) {
        if matches!(before.event, EventKind::Observation { .. }) {
            assert_eq!(before.subject, after.subject);
            assert_eq!(before.source_row, after.source_row);
        } else {
            assert_eq!(before, after);
        }
    }
    let first_subject = &template.records[0].subject;
    let times: Vec<f64> = moved
        .records
        .iter()
        .filter(|r| &r.subject == first_subject && matches!(r.event, EventKind::Observation { .. }))
        .map(|r| r.time)
        .collect();
    assert_eq!(times, vec![1.0, 5.0, 20.0]);
}

#[test]
fn a_moved_observation_may_not_land_on_a_record_that_stays() {
    let (_, mut template) = load();
    // A dose at 5 h stays where it is; a slot moved onto it would be simultaneous.
    let mut retained = template
        .records
        .iter()
        .find(|r| matches!(r.event, EventKind::Dose { .. }))
        .unwrap()
        .clone();
    retained.time = 5.0;
    retained.source_row = 10_000;
    let subject = retained.subject.0.clone();
    template.records.push(retained);
    let spec = request().observation_times;
    let materializer = Materializer::new(&template, &spec).unwrap();
    let error = materializer
        .materialize(&[1.0, 5.0, 20.0])
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        format!("validation error: a moved observation collides with retained record at time 5 of subject {subject}")
    );
    assert!(materializer.materialize(&[1.0, 5.5, 20.0]).is_ok());
}

#[test]
fn an_explicit_ridge_is_added_to_the_information_before_the_log_determinant_and_is_echoed() {
    let ridge = 0.75;
    let (package, template) = load();
    let mut request = request();
    request.singularity = SingularityPolicy::Ridge { ridge };
    let report =
        run_experimental_design(&package, &template, &request, &RuntimePolicy::default()).unwrap();
    let selected = &report.selected.schedule;
    assert_eq!(selected.ridge_applied, Some(ridge));
    let information = selected.information.as_ref().unwrap();
    let n = information.values.len();
    // Independent route: nalgebra's own determinant and inverse of G + ridge I.
    let regularized = DMatrix::from_fn(n, n, |i, j| {
        information.values[i][j] + if i == j { ridge } else { 0.0 }
    });
    let log_det = math::ln(regularized.determinant());
    assert!((selected.log_det.unwrap() - log_det).abs() < 1e-9 * log_det.abs().max(1.0));
    let inverse = regularized.clone().try_inverse().unwrap();
    for (i, se) in selected.predicted_se.as_ref().unwrap().iter().enumerate() {
        assert!((se - inverse[(i, i)].sqrt()).abs() < 1e-9 * se.abs().max(1e-12));
    }
    // The unregularized information is reported as it is: the ridge is not folded into it.
    let plain = DMatrix::from_fn(n, n, |i, j| information.values[i][j]);
    assert!(
        math::ln(plain.determinant()) < log_det,
        "adding a ridge raises log det"
    );
}
