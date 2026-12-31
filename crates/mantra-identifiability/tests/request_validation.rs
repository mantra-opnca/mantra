//! What an identifiability request is refused for, by name (issue #61). The request is a detachable
//! artifact whose thresholds, windows and probes are declared choices, so a malformed one is an
//! error naming the field, never a value silently clamped. Each case edits one field of a valid
//! request; the valid request is checked first so that a refusal is the edit and nothing else.

mod support;

use mantra_identifiability::*;
use mantra_model::chart_coordinate::{CoordinateTarget, ScaledValue};
use support::request;

fn valid() -> IdentifiabilityRequest {
    request(OperatorSpec::EtaZeroExpectedFim)
}

fn probe() -> AmbiguityProbeSpec {
    AmbiguityProbeSpec {
        starts: 4,
        seed: 1,
        chart_radius: 1.0,
        discrepancy_tolerance: 0.1,
        min_separation: 0.2,
        cluster_radius: 0.1,
        barrier_ratio: 2.0,
        max_iterations: 50,
        verification_points: 10,
        inner_solver: ProbeSolver::Bfgs,
    }
}

fn refusal(edit: impl FnOnce(&mut IdentifiabilityRequest)) -> String {
    let mut request = valid();
    edit(&mut request);
    request
        .validate()
        .expect_err("the edited request must be refused")
        .to_string()
}

fn assert_refused(expected: &str, edit: impl FnOnce(&mut IdentifiabilityRequest)) {
    let error = refusal(edit);
    assert!(
        error.starts_with("validation error: ") && error.contains(expected),
        "`{error}` lacks `{expected}`"
    );
}

#[test]
fn the_valid_request_passes_so_each_refusal_is_the_edit_alone() {
    valid().validate().unwrap();
    let mut with_everything = valid();
    with_everything.ambiguity_probe = Some(probe());
    with_everything.time_windows = vec![TimeWindow {
        label: "early".into(),
        start: 0.0,
        end: 4.0,
    }];
    with_everything.evaluation_points = vec![
        EvaluationPointSpec::Anchor,
        EvaluationPointSpec::SobolEnsemble(EnsembleSpec {
            count: 3,
            seed: 7,
            chart_radius: 0.5,
        }),
        EvaluationPointSpec::Explicit {
            label: "low".into(),
            coordinates: vec![CoordinateValue {
                target: CoordinateTarget::parameter("CL"),
                value: ScaledValue::Chart(-1.0),
            }],
        },
    ];
    with_everything.post_fit.directional_probe = Some(DirectionalProbeSpec {
        directions: 2,
        steps: vec![-0.5, 0.5],
    });
    with_everything.validate().unwrap();
}

#[test]
fn the_schema_version_and_the_threshold_terms_are_checked() {
    assert_refused(
        "identifiability request schema_version must be mantra.identifiability-request/v1alpha2, got v0",
        |r| r.schema_version = "v0".into(),
    );
    for (name, edit) in [
        (
            "thresholds.null.absolute",
            Box::new(|r: &mut IdentifiabilityRequest| r.thresholds.null.absolute = -1.0)
                as Box<dyn Fn(&mut IdentifiabilityRequest)>,
        ),
        (
            "thresholds.null.relative",
            Box::new(|r| r.thresholds.null.relative = f64::NAN),
        ),
        (
            "thresholds.weak.absolute",
            Box::new(|r| r.thresholds.weak.absolute = f64::INFINITY),
        ),
        (
            "thresholds.weak.relative",
            Box::new(|r| r.thresholds.weak.relative = -1e-3),
        ),
    ] {
        assert_refused(&format!("{name} must be finite and non-negative"), |r| {
            edit(r)
        });
    }
    // The weak cutoff may not be below the null cutoff in either term.
    assert_refused(
        "the weak threshold must be at least the null threshold in both terms",
        |r| {
            r.thresholds.null.relative = 1e-3;
            r.thresholds.weak.relative = 1e-6;
        },
    );
    assert_refused(
        "the weak threshold must be at least the null threshold in both terms",
        |r| {
            r.thresholds.null.absolute = 5.0;
            r.thresholds.weak.absolute = 1.0;
        },
    );
}

#[test]
fn display_threshold_windows_and_membership_threshold_are_checked() {
    for bad in [-0.1, 1.0, 2.0, f64::NAN] {
        assert_refused("loading_display_threshold must lie in [0, 1)", |r| {
            r.loading_display_threshold = bad
        });
    }
    for (start, end) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (0.0, f64::INFINITY),
    ] {
        assert_refused("time window late must have finite start < end", |r| {
            r.time_windows = vec![TimeWindow {
                label: "late".into(),
                start,
                end,
            }]
        });
    }
    for bad in [-0.1, 1.1, f64::NAN] {
        assert_refused("deficient_membership_threshold must lie in [0, 1]", |r| {
            r.deficient_membership_threshold = bad
        });
    }
    // Both ends of the closed interval are admitted.
    for edge in [0.0, 1.0] {
        let mut request = valid();
        request.deficient_membership_threshold = edge;
        request.validate().unwrap();
    }
}

#[test]
fn a_monte_carlo_operator_needs_two_samples_and_a_finite_interval_width() {
    let monte_carlo = |samples: usize, width: f64| OperatorSpec::MonteCarloExpectedFim {
        samples,
        seed: 3,
        interval_half_width_se: width,
    };
    assert_refused(
        "monte_carlo_expected_fim needs at least two samples to have a standard error",
        |r| r.operator = monte_carlo(1, 2.0),
    );
    for width in [-1.0, f64::NAN, f64::INFINITY] {
        assert_refused(
            "interval_half_width_se must be finite and non-negative",
            |r| r.operator = monte_carlo(50, width),
        );
    }
    let mut zero_width = valid();
    zero_width.operator = monte_carlo(2, 0.0);
    zero_width.validate().unwrap();
}

#[test]
fn robustness_and_post_fit_options_are_checked() {
    for bad in [-0.1, 1.6, f64::NAN] {
        assert_refused("robustness.angle_tolerance must lie in [0, pi/2]", |r| {
            r.robustness.angle_tolerance = bad
        });
    }
    let mut at_the_edge = valid();
    at_the_edge.robustness.angle_tolerance = std::f64::consts::FRAC_PI_2;
    at_the_edge.validate().unwrap();

    for bad in [1.0, 0.5, f64::NAN, f64::INFINITY] {
        assert_refused(
            "post_fit.boundary_ratio_factor must be finite and greater than 1",
            |r| r.post_fit.boundary_ratio_factor = bad,
        );
    }
    for bad in [-0.01, 1.01, f64::NAN] {
        assert_refused("post_fit.bounded_margin must lie in [0, 1]", |r| {
            r.post_fit.bounded_margin = bad
        });
        assert_refused(
            "post_fit.displacement_alignment_threshold must lie in [0, 1]",
            |r| r.post_fit.displacement_alignment_threshold = bad,
        );
    }
    for (directions, steps) in [
        (0, vec![0.5]),
        (1, vec![]),
        (1, vec![0.0]),
        (1, vec![0.5, f64::NAN]),
        (1, vec![f64::INFINITY]),
    ] {
        assert_refused(
            "post_fit.directional_probe needs directions >= 1 and finite non-zero steps",
            |r| r.post_fit.directional_probe = Some(DirectionalProbeSpec { directions, steps }),
        );
    }
}

#[test]
fn evaluation_points_are_checked_for_size_labels_and_coordinates() {
    for (count, radius) in [
        (0, 0.5),
        (3, 0.0),
        (3, -1.0),
        (3, f64::NAN),
        (3, f64::INFINITY),
    ] {
        assert_refused(
            "an ensemble needs count >= 1 and a positive finite chart_radius",
            |r| {
                r.evaluation_points = vec![EvaluationPointSpec::SobolEnsemble(EnsembleSpec {
                    count,
                    seed: 1,
                    chart_radius: radius,
                })]
            },
        );
    }
    let explicit = |label: &str, coordinates: Vec<(&str, f64)>| EvaluationPointSpec::Explicit {
        label: label.into(),
        coordinates: coordinates
            .into_iter()
            .map(|(coordinate, value)| CoordinateValue {
                target: CoordinateTarget::parameter(coordinate),
                value: ScaledValue::Chart(value),
            })
            .collect(),
    };
    assert_refused("evaluation point label low is repeated", |r| {
        r.evaluation_points = vec![
            explicit("low", vec![("CL", -1.0)]),
            explicit("low", vec![("V", 1.0)]),
        ]
    });
    assert_refused("evaluation point low: the value of CL is not finite", |r| {
        r.evaluation_points = vec![explicit("low", vec![("CL", f64::NAN)])]
    });
    assert_refused("evaluation point low overrides CL twice", |r| {
        r.evaluation_points = vec![explicit("low", vec![("CL", -1.0), ("CL", 1.0)])]
    });
    // The same coordinate in two different points is fine.
    let mut request = valid();
    request.evaluation_points = vec![
        explicit("low", vec![("CL", -1.0)]),
        explicit("high", vec![("CL", 1.0)]),
    ];
    request.validate().unwrap();
}

#[test]
fn an_ambiguity_probe_needs_positive_scales_a_separation_inside_its_radius_and_work_to_do() {
    for name in [
        "chart_radius",
        "discrepancy_tolerance",
        "min_separation",
        "cluster_radius",
        "barrier_ratio",
    ] {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_refused(
                &format!("ambiguity_probe.{name} must be finite and positive"),
                |r| {
                    let mut spec = probe();
                    match name {
                        "chart_radius" => spec.chart_radius = bad,
                        "discrepancy_tolerance" => spec.discrepancy_tolerance = bad,
                        "min_separation" => spec.min_separation = bad,
                        "cluster_radius" => spec.cluster_radius = bad,
                        _ => spec.barrier_ratio = bad,
                    }
                    r.ambiguity_probe = Some(spec);
                },
            );
        }
    }
    for separation in [1.0, 2.0] {
        assert_refused(
            "ambiguity_probe.min_separation must be smaller than chart_radius",
            |r| {
                r.ambiguity_probe = Some(AmbiguityProbeSpec {
                    min_separation: separation,
                    ..probe()
                })
            },
        );
    }
    for (starts, iterations, points) in [(0, 50, 10), (4, 0, 10), (4, 50, 0)] {
        assert_refused(
            "ambiguity_probe needs starts, max_iterations and verification_points >= 1",
            |r| {
                r.ambiguity_probe = Some(AmbiguityProbeSpec {
                    starts,
                    max_iterations: iterations,
                    verification_points: points,
                    ..probe()
                })
            },
        );
    }
}

#[test]
fn omitted_options_take_their_documented_defaults() {
    let request: IdentifiabilityRequest = serde_json::from_str(
        r#"{"schema_version": "mantra.identifiability-request/v1alpha1",
            "mode": "pre_fit_design", "operator": {"kind": "eta_zero_expected_fim"}}"#,
    )
    .unwrap();
    request.validate().unwrap();
    assert_eq!(request.loading_display_threshold, 0.05);
    assert_eq!(request.deficient_membership_threshold, 0.5);
    assert_eq!(request.censoring, CensoringTreatment::Reject);
    assert_eq!(request.thresholds, ThresholdSpec::default());
    assert_eq!(request.robustness.angle_tolerance, 0.2);
    assert_eq!(request.post_fit, PostFitSpec::default());
    assert!(request.ambiguity_probe.is_none());
    // The probe's own defaults: 200 iterations, 40 verification points, BFGS.
    let spec: AmbiguityProbeSpec = serde_json::from_str(
        r#"{"starts": 2, "seed": 1, "chart_radius": 1.0, "discrepancy_tolerance": 0.1,
            "min_separation": 0.2, "cluster_radius": 0.1, "barrier_ratio": 2.0}"#,
    )
    .unwrap();
    assert_eq!(spec.max_iterations, 200);
    assert_eq!(spec.verification_points, 40);
    assert_eq!(spec.inner_solver, ProbeSolver::Bfgs);
}
