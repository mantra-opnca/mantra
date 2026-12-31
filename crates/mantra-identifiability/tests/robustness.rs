//! Point robustness (issue #61, stage 2): a null subspace is persistent across a seeded ensemble
//! when it is the same subspace everywhere, point-specific when it appears only at a special
//! point, and subspaces are compared with principal angles, not eigenvector signs or order.

use mantra_types::math;
mod support;

use mantra_identifiability::*;
use mantra_model::chart_coordinate::{CoordinateTarget, ScaledValue};
use support::*;

const ORAL_MODEL: &str =
    include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const ORAL_EVENTS: &str =
    include_str!("../../../validation/design_sampling/fixtures/oral.events.json");
const AMOUNT_MODEL: &str = include_str!(
    "../../../validation/identifiability_design/fixtures/amount_one_compartment.model.json"
);
const AMOUNT_EVENTS: &str = include_str!(
    "../../../validation/identifiability_design/fixtures/amount_one_compartment.events.json"
);

fn ensemble(count: usize, radius: f64) -> IdentifiabilityRequest {
    IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        evaluation_points: vec![
            EvaluationPointSpec::Anchor,
            EvaluationPointSpec::SobolEnsemble(EnsembleSpec {
                count,
                seed: 11,
                chart_radius: radius,
            }),
        ],
        ..request(OperatorSpec::EtaZeroExpectedFim)
    }
}

#[test]
fn an_exact_invariance_is_a_persistent_null_with_a_fixed_subspace() {
    let (package, population) = load(AMOUNT_MODEL, AMOUNT_EVENTS);
    let report = run(&package, &population, &ensemble(6, 0.6));
    assert_eq!(report.denominators.points_assessed, 7);
    assert_eq!(
        report.state,
        IdentifiabilityState::LocallyUnidentifiableUnderDesign
    );
    let robustness = report.robustness.as_ref().unwrap();
    let null = robustness
        .subspaces
        .iter()
        .find(|s| s.class == DirectionClass::Null)
        .unwrap();
    assert_eq!(null.verdict, RobustnessVerdict::Persistent);
    assert_eq!(null.dimension_by_point, vec![1; 7]);
    // the invariance is linear in the log chart, so the subspace does not rotate at all
    for angle in null.max_principal_angle_by_point.iter().flatten() {
        assert!(*angle < 1e-5, "{angle}");
    }
}

#[test]
fn rank_loss_at_a_special_point_is_point_specific_not_a_resolved_null() {
    // At Ka = CL/V the oral curve is symmetric in (Ka, k), so d/dlogCL and d/dlogKa become
    // proportional and the information drops rank at that one point; nearby points are regular.
    let (mut package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    package
        .scientific_model
        .parameters
        .iter_mut()
        .find(|p| p.id.0 == "Ka")
        .unwrap()
        .value = 0.2;
    let single = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let single_spectrum = single.points[0].spectrum.as_ref().unwrap();
    assert!(
        single_spectrum.null_dimension + single_spectrum.weak_dimension >= 1,
        "the special point should lose information: {:?}",
        single_spectrum.eigenvalues
    );

    let report = run(&package, &population, &ensemble(8, 0.5));
    let robustness = report.robustness.as_ref().unwrap();
    let anchor_deficient = report.points[0].spectrum.as_ref().unwrap().null_dimension > 0;
    let elsewhere_full = report.points[1..]
        .iter()
        .all(|p| p.spectrum.as_ref().unwrap().null_dimension == 0);
    assert!(
        elsewhere_full,
        "ensemble points away from Ka = CL/V are regular"
    );
    assert!(
        anchor_deficient,
        "the symmetric point Ka = CL/V must be rank deficient"
    );
    let null = robustness
        .subspaces
        .iter()
        .find(|s| s.class == DirectionClass::Null)
        .unwrap();
    assert_eq!(null.verdict, RobustnessVerdict::PointSpecific);
    // a null at one of several tested points is not a resolved design-level null
    assert_eq!(
        report.state,
        IdentifiabilityState::WeaklyInformedUnderDesign
    );
}

#[test]
fn ensemble_points_are_reproducible_and_inside_the_requested_box() {
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    let a = run(&package, &population, &ensemble(5, 0.4));
    let b = run(&package, &population, &ensemble(5, 0.4));
    let coordinates = |r: &IdentifiabilityReport| -> Vec<Vec<f64>> {
        r.points.iter().map(|p| p.coordinates.clone()).collect()
    };
    assert_eq!(coordinates(&a), coordinates(&b));
    let anchor = &a.points[0].coordinates;
    for point in &a.points[1..] {
        for (c, a) in point.coordinates.iter().zip(anchor) {
            assert!((c - a).abs() <= 0.4 + 1e-12);
        }
    }
    // distinct points: the ensemble is not the anchor repeated
    assert!(a.points[1..].iter().all(|p| &p.coordinates != anchor));
}

#[test]
fn explicit_points_replace_only_the_named_coordinates() {
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    let explicit = IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        evaluation_points: vec![EvaluationPointSpec::Explicit {
            label: "slow-absorption".into(),
            coordinates: vec![CoordinateValue {
                target: CoordinateTarget::parameter("Ka"),
                value: ScaledValue::Natural(0.3),
            }],
        }],
        ..request(OperatorSpec::EtaZeroExpectedFim)
    };
    let report = run(&package, &population, &explicit);
    let labels = &report.points[0].coordinate_labels;
    let ka = labels.iter().position(|l| l == "log_Ka").unwrap();
    assert!((report.points[0].coordinates[ka] - math::ln(0.3_f64)).abs() < 1e-12);
    assert_eq!(report.points[0].source, "explicit:slow-absorption");
    let unknown = IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        evaluation_points: vec![EvaluationPointSpec::Explicit {
            label: "bad".into(),
            coordinates: vec![CoordinateValue {
                target: CoordinateTarget::parameter("Nope"),
                value: ScaledValue::Chart(0.0),
            }],
        }],
        ..request(OperatorSpec::EtaZeroExpectedFim)
    };
    assert!(mantra_identifiability::assess(
        &plan_of(&package),
        &population,
        &unknown,
        &mantra_model::RuntimePolicy::default(),
        lineage()
    )
    .is_err());
}

#[test]
fn a_random_effect_on_a_deficient_fixed_effect_is_flagged_structurally() {
    // The amount readout makes CL and V each half-null, so ETA_CL (acting on CL) is on a
    // deficient fixed effect: its variance is not identified separately from that location.
    let (package, population) = load(AMOUNT_MODEL, AMOUNT_EVENTS);
    let flagged = IdentifiabilityRequest {
        marginal_approximation: Default::default(),
        deficient_membership_threshold: 0.4,
        ..request(OperatorSpec::EtaZeroExpectedFim)
    };
    let report = run(&package, &population, &flagged);
    assert_eq!(report.random_effect_flags.len(), 1);
    let flag = &report.random_effect_flags[0];
    assert_eq!(flag.random_effect, "ETA_CL");
    assert!(flag
        .fixed_effects
        .iter()
        .any(|f| f.parameter == "log_CL" && f.deficient_membership > 0.4));
    // a fully informed design raises none
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    let clean = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert!(clean.random_effect_flags.is_empty());
}
