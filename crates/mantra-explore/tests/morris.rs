//! Morris elementary effects (issue #329, slice 4) on functions whose effects are known: a linear
//! function's every effect is its coefficient times the axis's range (so `sigma` is zero and
//! `mu_star = |mu|`), an inert axis has `mu_star` zero, an interaction or curvature gives a
//! positive `sigma`, each trajectory step moves exactly one factor by the declared jump on the
//! grid, a group reports a size and no sign, a failed point fails the effects that read it and is
//! counted, and the result does not depend on the threads. The `supplied_quantity` evaluand it
//! runs on is refused wherever it would be minimized or read on a likelihood scale.

use mantra_explore::*;

type Obj = dyn Fn(&[f64]) -> Result<f64, String> + Sync;

fn lineage() -> Lineage {
    Lineage {
        model_sha256: "m".into(),
        events_sha256: "e".into(),
        request_sha256: "r".into(),
        runtime_policy_sha256: "p".into(),
        engine_version: "test".into(),
    }
}

const MIN: f64 = -1.0;
const MAX: f64 = 1.0;
const RANGE: f64 = MAX - MIN;

fn request(d: usize, design: DesignSpec, bootstrap: Option<BootstrapSpec>) -> ExplorationRequest {
    ExplorationRequest {
        schema_version: SURFACE_EXPLORATION_REQUEST_SCHEMA.into(),
        marginal_approximation: Default::default(),
        anchor: AnchorSpec::Model,
        axes: (0..d)
            .map(|i| AxisSpec {
                target: CoordinateTarget::parameter(format!("x{i}")),
                range: Some(CoordinateRange::chart(MIN, MAX)),
            })
            .collect(),
        nuisance_treatment: NuisanceTreatment::HeldAtAnchor,
        evaluands: vec![EvaluandSpec {
            id: "q".into(),
            kind: EvaluandKind::SuppliedQuantity,
            metric: None,
            derived_metric: None,
            supplied: Some(SuppliedObjective {
                name: "q".into(),
                likelihood_scale: false,
            }),
        }],
        design,
        summaries: vec![SummarySpec::MorrisElementaryEffects {
            evaluand: "q".into(),
            bootstrap,
        }],
    }
}

fn run(
    d: usize,
    request: &ExplorationRequest,
    f: &Obj,
    threads: usize,
) -> Result<Exploration, String> {
    let natural = |c: &[f64]| Ok(c.to_vec());
    let labels: Vec<String> = (0..d).map(|i| format!("x{i}")).collect();
    let ctx = SurfaceContext {
        anchor_kind: "model".into(),
        coordinates: labels.iter().map(ChartCoordinate::unmodelled).collect(),
        natural_parameter_names: labels,
        anchor: vec![0.0; d],
        plan: None,
        evaluand_description: "analytic".into(),
        gradient_objective: None,
        objective_name: Some("q".into()),
        random_effect_treatment: "none".into(),
        objective: f,
        blocks: None,
        natural: &natural,
        gradient: None,
        metric: None,
        metric_description: String::new(),
    };
    explore_surface_with(
        request,
        &ctx,
        lineage(),
        &ExploreOptions {
            threads: Some(threads),
            ..ExploreOptions::default()
        },
    )
}

fn trajectory(levels: usize, jump: usize, trajectories: usize) -> DesignSpec {
    DesignSpec::Morris {
        scheme: MorrisScheme::Trajectory { levels, jump },
        trajectories,
        seed: 11,
        groups: Vec::new(),
        max_candidates: 100_000,
    }
}

fn radial(trajectories: usize) -> DesignSpec {
    DesignSpec::Morris {
        scheme: MorrisScheme::Radial,
        trajectories,
        seed: 11,
        groups: Vec::new(),
        max_candidates: 100_000,
    }
}

fn morris(out: &Exploration) -> &MorrisResult {
    match &out.report.summaries[0] {
        SummaryResult::MorrisElementaryEffects(m) => m,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_linear_function_s_effects_are_its_coefficients_times_the_ranges() {
    const C: [f64; 4] = [3.0, -2.0, 0.0, 0.5];
    let c = C;
    let f = |x: &[f64]| Ok(x.iter().zip(&C).map(|(x, c)| x * c).sum());
    for design in [trajectory(4, 2, 20), radial(20)] {
        let out = run(4, &request(4, design, None), &f, 1).unwrap();
        let m = morris(&out);
        assert_eq!(m.measure, "independent_uniform_on_chart_box");
        for (factor, c) in m.factors.iter().zip(c) {
            assert_eq!(factor.effects_evaluated, 20);
            assert_eq!(factor.effects_failed, 0);
            let mu = factor.mu.unwrap();
            assert!((mu - c * RANGE).abs() < 1e-12, "{}: {mu}", factor.id);
            assert!((factor.mu_star.unwrap() - (c * RANGE).abs()).abs() < 1e-12);
            assert!(factor.sigma.unwrap() < 1e-12);
        }
    }
}

#[test]
fn each_trajectory_step_moves_one_axis_by_the_jump_on_the_grid() {
    let f = |x: &[f64]| Ok(x[0]);
    let (levels, jump) = (6, 3);
    let out = run(3, &request(3, trajectory(levels, jump, 15), None), &f, 1).unwrap();
    let points = &out.points;
    assert_eq!(points.len(), 15 * 4);
    let delta = RANGE * jump as f64 / (levels - 1) as f64;
    for r in 0..15 {
        let path = &points[r * 4..r * 4 + 4];
        let mut moved = Vec::new();
        for (step, pair) in path.windows(2).enumerate() {
            let changed: Vec<usize> = (0..3)
                .filter(|&i| pair[0].axis_values[i] != pair[1].axis_values[i])
                .collect();
            assert_eq!(changed.len(), 1, "trajectory {r} step {}", step + 1);
            let i = changed[0];
            assert!(
                ((pair[1].axis_values[i] - pair[0].axis_values[i]).abs() - delta).abs() < 1e-12
            );
            assert_eq!(pair[1].role.as_deref(), Some(format!("move:x{i}").as_str()));
            moved.push(i);
        }
        moved.sort_unstable();
        assert_eq!(moved, [0, 1, 2]);
        for p in path {
            for v in &p.axis_values {
                let level = (v - MIN) / RANGE * (levels - 1) as f64;
                assert!((level - level.round()).abs() < 1e-9 && (MIN..=MAX).contains(v));
            }
        }
    }
}

#[test]
fn an_inert_axis_has_no_effect_and_curvature_or_interaction_has_spread() {
    // x0 x1 interact, x2 is quadratic, x3 linear, x4 inert.
    let f = |x: &[f64]| Ok(x[0] * x[1] + x[2] * x[2] + 0.7 * x[3]);
    for design in [trajectory(4, 2, 40), radial(40)] {
        let out = run(5, &request(5, design, None), &f, 1).unwrap();
        let m = morris(&out);
        for i in 0..3 {
            assert!(m.factors[i].sigma.unwrap() > 0.1, "{}", m.factors[i].id);
        }
        assert!(m.factors[3].sigma.unwrap() < 1e-12);
        assert!((m.factors[3].mu.unwrap() - 0.7 * RANGE).abs() < 1e-12);
        assert_eq!(m.factors[4].mu_star, Some(0.0));
    }
}

#[test]
fn a_group_reports_a_size_and_no_sign() {
    let f = |x: &[f64]| Ok(x[0] + x[1] + 4.0 * x[2]);
    let design = DesignSpec::Morris {
        scheme: MorrisScheme::Trajectory { levels: 4, jump: 2 },
        trajectories: 30,
        seed: 5,
        groups: vec![
            MorrisGroup {
                id: "pair".into(),
                axes: vec![
                    CoordinateTarget::parameter("x0"),
                    CoordinateTarget::parameter("x1"),
                ],
            },
            MorrisGroup {
                id: "single".into(),
                axes: vec![CoordinateTarget::parameter("x2")],
            },
            MorrisGroup {
                id: "inert".into(),
                axes: vec![CoordinateTarget::parameter("x3")],
            },
        ],
        max_candidates: 1000,
    };
    let out = run(4, &request(4, design, None), &f, 1).unwrap();
    assert_eq!(out.points.len(), 30 * 4);
    let m = morris(&out);
    let pair = &m.factors[0];
    assert_eq!(pair.axes, ["x0", "x1"]);
    assert_eq!((pair.mu, pair.sigma), (None, None));
    // Each axis moves by the jump in its own direction: the pair's change is 0 or twice it.
    let mu_star = pair.mu_star.unwrap();
    assert!(mu_star > 0.0 && mu_star <= 2.0 * RANGE + 1e-12);
    assert!((m.factors[1].mu.unwrap() - 4.0 * RANGE).abs() < 1e-12);
    assert_eq!(m.factors[2].mu_star, Some(0.0));
}

#[test]
fn a_failed_point_fails_the_effects_that_read_it_and_is_counted() {
    let f = |x: &[f64]| {
        if x[0] > 0.6 {
            Err("outside the model's domain".to_string())
        } else {
            Ok(2.0 * x[0] + x[1])
        }
    };
    let out = run(2, &request(2, trajectory(4, 2, 40), None), &f, 1).unwrap();
    let m = morris(&out);
    for factor in &m.factors {
        assert_eq!(factor.effects_total, 40);
        assert_eq!(factor.effects_evaluated + factor.effects_failed, 40);
        assert!(factor.effects_failed > 0, "{}", factor.id);
    }
    // The effects that evaluated are still exact.
    assert!((m.factors[0].mu.unwrap() - 2.0 * RANGE).abs() < 1e-12);
}

#[test]
fn the_effects_and_their_intervals_do_not_depend_on_the_threads() {
    let f = |x: &[f64]| Ok(x[0] * x[1] + mantra_types::math::sin(x[2]));
    let boot = Some(BootstrapSpec {
        resamples: 200,
        seed: 3,
        level: 0.9,
    });
    for design in [trajectory(6, 3, 24), radial(24)] {
        let one = run(3, &request(3, design.clone(), boot.clone()), &f, 1).unwrap();
        let many = run(3, &request(3, design, boot.clone()), &f, 4).unwrap();
        assert_eq!(one.report.summaries, many.report.summaries);
        let m = morris(&one);
        for factor in &m.factors {
            let [low, high] = factor.mu_star_interval.unwrap();
            assert!(
                low <= factor.mu_star.unwrap() + 1e-12 && factor.mu_star.unwrap() <= high + 1e-12
            );
        }
    }
}

#[test]
fn a_morris_request_that_is_not_well_posed_is_refused_by_name() {
    let refused = |r: ExplorationRequest, needle: &str| {
        let error = r.validate().err().unwrap();
        assert!(error.contains(needle), "{error}");
    };
    refused(
        request(3, trajectory(4, 4, 10), None),
        "1 <= jump <= levels - 1",
    );
    refused(
        request(3, trajectory(4, 2, 1), None),
        "at least two trajectories",
    );
    let mut grouped_radial = request(2, radial(10), None);
    if let DesignSpec::Morris { groups, .. } = &mut grouped_radial.design {
        groups.push(MorrisGroup {
            id: "g".into(),
            axes: vec![
                CoordinateTarget::parameter("x0"),
                CoordinateTarget::parameter("x1"),
            ],
        });
    }
    refused(grouped_radial, "trajectory scheme");
    let mut partial = request(3, trajectory(4, 2, 10), None);
    if let DesignSpec::Morris { groups, .. } = &mut partial.design {
        groups.push(MorrisGroup {
            id: "g".into(),
            axes: vec![
                CoordinateTarget::parameter("x0"),
                CoordinateTarget::parameter("x1"),
            ],
        });
    }
    refused(partial, "partition of the axes");
    let mut wrong_design = request(2, trajectory(4, 2, 10), None);
    wrong_design.design = DesignSpec::ScrambledSobol {
        log2_points: 4,
        replicates: 1,
        seed: 1,
        max_candidates: 1000,
    };
    refused(wrong_design, "requires a morris design");
    let mut likelihood = request(2, trajectory(4, 2, 10), None);
    likelihood.evaluands[0]
        .supplied
        .as_mut()
        .unwrap()
        .likelihood_scale = true;
    refused(likelihood, "not an objective");
    let mut profiled = request(2, trajectory(4, 2, 10), None);
    profiled.nuisance_treatment = NuisanceTreatment::Profiled {
        profile: Default::default(),
    };
    refused(profiled, "profiled nuisance treatment minimizes");
    refused(
        request(2, trajectory(4, 2, 50_000), None),
        "exceed max_candidates",
    );
}

fn grouped(d: usize, groups: Vec<(&str, Vec<&str>)>) -> ExplorationRequest {
    request(
        d,
        DesignSpec::Morris {
            scheme: MorrisScheme::Trajectory { levels: 4, jump: 2 },
            trajectories: 10,
            seed: 5,
            groups: groups
                .into_iter()
                .map(|(id, axes)| MorrisGroup {
                    id: id.into(),
                    axes: axes.into_iter().map(CoordinateTarget::parameter).collect(),
                })
                .collect(),
            max_candidates: 1000,
        },
        None,
    )
}

#[test]
fn morris_groups_that_are_not_a_partition_and_an_ill_posed_bootstrap_are_refused_by_name() {
    let refused = |r: ExplorationRequest| r.validate().err().unwrap();
    assert_eq!(
        refused(grouped(2, vec![("g", vec![]), ("h", vec!["x0", "x1"])])),
        "morris group \"g\" is empty or its id is used twice"
    );
    assert_eq!(
        refused(grouped(2, vec![("g", vec!["x0"]), ("g", vec!["x1"])])),
        "morris group \"g\" is empty or its id is used twice"
    );
    assert_eq!(
        refused(grouped(2, vec![("g", vec!["x0", "y"])])),
        "morris group \"g\" names y, which is not an axis"
    );
    assert_eq!(
        refused(grouped(2, vec![("g", vec!["x0", "x1"]), ("h", vec!["x1"])])),
        "axis x1 is in two morris groups"
    );
    grouped(2, vec![("g", vec!["x0"]), ("h", vec!["x1"])])
        .validate()
        .unwrap();
    for (resamples, level) in [(99, 0.9), (100_001, 0.9), (200, 0.0), (200, 1.0)] {
        let r = request(
            2,
            trajectory(4, 2, 10),
            Some(BootstrapSpec {
                resamples,
                seed: 1,
                level,
            }),
        );
        assert_eq!(
            refused(r),
            "bootstrap needs 100 <= resamples <= 100000 and a level in (0, 1)"
        );
    }
    // The radial scheme's base and auxiliary points are halves of one Sobol' point: half the
    // sequence's dimensions are its axes' limit.
    let limit = 20 / 2;
    request(limit, radial(10), None).validate().unwrap();
    assert_eq!(
        refused(request(limit + 1, radial(10), None)),
        format!("this design supports 1..={limit} axes, got {}", limit + 1)
    );
    request(limit + 1, trajectory(4, 2, 10), None)
        .validate()
        .unwrap();
}

#[test]
fn a_supplied_quantity_is_named_and_takes_no_metric() {
    let mut unnamed = request(2, trajectory(4, 2, 10), None);
    unnamed.evaluands[0].supplied = None;
    assert_eq!(
        unnamed.validate().unwrap_err(),
        "a supplied_quantity evaluand needs `supplied`, naming it"
    );
    let mut with_metric = request(2, trajectory(4, 2, 10), None);
    with_metric.evaluands[0].metric = Some(Default::default());
    assert_eq!(
        with_metric.validate().unwrap_err(),
        "a supplied_quantity evaluand takes no `metric` or `derived_metric`"
    );
}

#[test]
fn every_effect_failed_leaves_no_statistic_and_no_interval() {
    let f = |_: &[f64]| -> Result<f64, String> { Err("never evaluates".into()) };
    let boot = Some(BootstrapSpec {
        resamples: 100,
        seed: 2,
        level: 0.9,
    });
    let out = run(2, &request(2, trajectory(4, 2, 5), boot), &f, 1).unwrap();
    let m = morris(&out);
    assert_eq!(
        m.scheme, "trajectory: levels 4, jump 2 (Delta 2/3)",
        "the scheme is stated with its grid"
    );
    let record = m.bootstrap.as_ref().unwrap();
    assert_eq!((record.resamples, record.seed, record.level), (100, 2, 0.9));
    for factor in &m.factors {
        assert_eq!((factor.effects_evaluated, factor.effects_failed), (0, 5));
        assert_eq!(
            (factor.mu, factor.mu_star, factor.sigma),
            (None, None, None)
        );
        assert_eq!(
            (
                factor.mu_interval,
                factor.mu_star_interval,
                factor.sigma_interval
            ),
            (None, None, None)
        );
    }
}

#[test]
fn a_group_has_an_interval_on_its_size_only_and_a_failed_end_fails_its_effect() {
    // x0 and x1 move together; the function fails wherever x2 is at its upper levels, so the
    // group's effect fails in some trajectories and its count says so.
    let f = |x: &[f64]| {
        if x[2] > 0.5 {
            Err("outside".to_string())
        } else {
            Ok(x[0] - x[1] + x[2])
        }
    };
    let design = DesignSpec::Morris {
        scheme: MorrisScheme::Trajectory { levels: 4, jump: 1 },
        trajectories: 40,
        seed: 9,
        groups: vec![
            MorrisGroup {
                id: "pair".into(),
                axes: vec![
                    CoordinateTarget::parameter("x0"),
                    CoordinateTarget::parameter("x1"),
                ],
            },
            MorrisGroup {
                id: "single".into(),
                axes: vec![CoordinateTarget::parameter("x2")],
            },
        ],
        max_candidates: 1000,
    };
    let boot = Some(BootstrapSpec {
        resamples: 200,
        seed: 4,
        level: 0.8,
    });
    let out = run(3, &request(3, design, boot), &f, 1).unwrap();
    let m = morris(&out);
    let pair = &m.factors[0];
    assert!(pair.effects_failed > 0 && pair.effects_evaluated > 0);
    assert_eq!(pair.effects_failed + pair.effects_evaluated, 40);
    assert_eq!((pair.mu_interval, pair.sigma_interval), (None, None));
    let [low, high] = pair.mu_star_interval.unwrap();
    assert!(low <= pair.mu_star.unwrap() && pair.mu_star.unwrap() <= high);
    // The single axis is linear where it evaluates: its effect is its coefficient.
    let single = &m.factors[1];
    assert!((single.mu.unwrap() - RANGE).abs() < 1e-12);
}
