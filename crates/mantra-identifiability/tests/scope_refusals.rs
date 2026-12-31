//! What an assessment refuses, or reports as not run, once the request itself is valid (issue
//! #61): a realized-data operator outside post-fit mode, an evaluation point the chart cannot map
//! to a model, an alternative-solution probe with no valid anchor or on an occasion-aware plan, and
//! a matrix whose shape is not its labels'. Each refusal is checked against the valid neighbour.

mod support;

use mantra_identifiability::*;
use mantra_information::InformationKind;
use mantra_model::chart_coordinate::{ChartBlock, ScaledValue};
use mantra_types::Status;
use support::*;

const ORAL_MODEL: &str = include_str!("../../../fixtures/one_compartment_oral.model.json");
const ORAL_EVENTS: &str = include_str!("../../../fixtures/one_compartment_oral.events.json");

fn probe() -> AmbiguityProbeSpec {
    AmbiguityProbeSpec {
        starts: 2,
        seed: 1,
        chart_radius: 1.0,
        discrepancy_tolerance: 0.1,
        min_separation: 0.2,
        cluster_radius: 0.1,
        barrier_ratio: 2.0,
        max_iterations: 5,
        verification_points: 4,
        inner_solver: ProbeSolver::Bfgs,
    }
}

fn assess_error(request: &IdentifiabilityRequest) -> String {
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    assess(
        &plan_of(&package),
        &population,
        request,
        &mantra_model::RuntimePolicy::default(),
        lineage(),
    )
    .expect_err("the assessment is refused")
    .to_string()
}

#[test]
fn a_realized_data_operator_is_refused_in_pre_fit_design_mode() {
    for operator in [
        OperatorSpec::ConditionalGaussNewton,
        OperatorSpec::ScoreOuterProduct,
        OperatorSpec::LaplaceObservedHessian {
            block: HessianBlock::FullTheta,
        },
    ] {
        let message = assess_error(&request(operator.clone()));
        assert!(
            message.contains("are realized-data operators; they belong to mode post_fit"),
            "{operator:?}: {message}"
        );
    }
    // The expected-design operator on the same data is assessed.
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert!(report.points[0].spectrum.is_some());
    assert_ne!(report.points[0].status, Status::Failed);
}

#[test]
fn an_unmappable_evaluation_point_fails_and_leaves_the_probe_without_an_anchor() {
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    let plan = plan_of(&package);
    let target = plan.chart_coordinates(&[ChartBlock::Fixed])[0]
        .target
        .clone();
    let mut request = request(OperatorSpec::EtaZeroExpectedFim);
    // A finite chart value whose natural value is not: exp(1000) overflows.
    request.evaluation_points = vec![EvaluationPointSpec::Explicit {
        label: "overflow".into(),
        coordinates: vec![CoordinateValue {
            target,
            value: ScaledValue::Chart(1000.0),
        }],
    }];
    request.ambiguity_probe = Some(probe());
    let report = run(&package, &population, &request);

    let point = &report.points[0];
    assert_eq!(point.source, "explicit:overflow");
    assert_eq!(point.status, Status::Failed);
    assert!(point.spectrum.is_none());
    assert!(
        point
            .error
            .as_deref()
            .unwrap()
            .starts_with("evaluation point is not valid: "),
        "{:?}",
        point.error
    );
    assert_eq!(report.denominators.points_requested, 1);
    assert_eq!(report.denominators.points_failed, 1);
    assert_eq!(report.denominators.points_assessed, 0);
    // No point evaluated, so the declaration is the request's own operator, unevaluated.
    assert_eq!(
        report.operator.kind,
        InformationKind::IndividualExpectedFimAtEtaZero
    );
    assert!(report.ambiguity_probe.is_none());
    let not_run = report
        .diagnostics
        .iter()
        .find(|d| d.code == "ambiguity_probe_not_run")
        .expect("the probe is reported as not run");
    assert_eq!(not_run.status, Status::Failed);
    assert!(
        not_run.message.contains("the anchor point is not valid"),
        "{}",
        not_run.message
    );
}

#[test]
fn the_alternative_solution_probe_is_unsupported_on_an_occasion_aware_plan() {
    let (package, population) = load(
        include_str!("../../../fixtures/one_compartment_oral_iov_formulation.model.json"),
        include_str!("../../../fixtures/one_compartment_oral_iov.events.json"),
    );
    let mut request = request(OperatorSpec::LatentZeroExpectedFim);
    request.ambiguity_probe = Some(probe());
    let report = run(&package, &population, &request);
    // The operator itself is assessed; only the probe is not run, and says why.
    assert_eq!(report.points[0].status, Status::Ok);
    assert!(report.ambiguity_probe.is_none());
    let not_run = report
        .diagnostics
        .iter()
        .find(|d| d.code == "ambiguity_probe_not_run")
        .expect("the probe is reported as not run");
    assert_eq!(not_run.status, Status::Unsupported);
    assert!(
        not_run
            .message
            .contains("occasion- and group-aware plans are not supported"),
        "{}",
        not_run.message
    );
}

#[test]
fn a_matrix_whose_shape_is_not_its_labels_is_refused() {
    let labels = vec!["a".to_string(), "b".to_string()];
    let error = analyze_matrix(
        &[vec![1.0, 0.0]],
        &labels,
        None,
        &ThresholdSpec::default(),
        0.05,
        0.0,
        true,
    )
    .err()
    .expect("a 1x2 matrix for two labels is refused")
    .to_string();
    assert!(
        error.contains("operator has 2 named parameters but a 1x2 matrix"),
        "{error}"
    );
}

#[test]
fn a_cutoff_inside_a_numerical_eigenvalue_cluster_is_diagnosed() {
    let labels = vec!["a".to_string(), "b".to_string()];
    // Eigenvalues 1 and 1 + 4e-7: one numerical cluster (relative gap below 1e-6), with the weak
    // cutoff placed between them, so the two directions land in different classes.
    let spec = ThresholdSpec {
        null: Threshold {
            absolute: 1e-12,
            relative: 0.0,
        },
        weak: Threshold {
            absolute: 1.0 + 2e-7,
            relative: 0.0,
        },
    };
    let split = analyze_matrix(
        &[vec![1.0, 0.0], vec![0.0, 1.0 + 4e-7]],
        &labels,
        None,
        &spec,
        0.05,
        0.0,
        true,
    )
    .ok()
    .unwrap();
    let mut classes = split.classes.clone();
    classes.sort_by_key(|c| format!("{c:?}"));
    assert_eq!(
        classes,
        vec![DirectionClass::Informed, DirectionClass::Weak]
    );
    let cluster: Vec<_> = split
        .diagnostics
        .iter()
        .filter(|d| d.code == "threshold_splits_degenerate_cluster")
        .collect();
    assert_eq!(cluster.len(), 1, "{:?}", split.diagnostics);
    assert_eq!(cluster[0].status, Status::Warning);
    assert!(cluster[0].message.contains("are numerically equal"));

    // Well separated eigenvalues on the two sides of the same cutoff are not a cluster.
    let separated = analyze_matrix(
        &[vec![0.5, 0.0], vec![0.0, 2.0]],
        &labels,
        None,
        &spec,
        0.05,
        0.0,
        true,
    )
    .ok()
    .unwrap();
    assert!(!separated
        .diagnostics
        .iter()
        .any(|d| d.code == "threshold_splits_degenerate_cluster"));
}
