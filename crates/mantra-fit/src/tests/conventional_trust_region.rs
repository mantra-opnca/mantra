//! The conventional trust-region step (issue #413): hand-derived cases that each fail under a
//! plausible wrong implementation of one of its parts.

use crate::conventional_trust_region::{
    accepts, agreement_ratio, conventional_step, next_radius, scaled_metric_gradient_norm,
    ConventionalStep, ProposalKind, StepGeometry, TrialOutcome,
};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

/// With no box and unit chart units the step is the exact trust-region step of the quadratic
/// model: the Newton step inside the radius, and on `H = a I` the scaled steepest-descent step
/// on it. A step taken in raw coordinates, or one stopped short (truncated CG), fails this.
#[test]
fn without_a_box_it_is_the_exact_euclidean_trust_region_step() {
    let geometry = StepGeometry::unbounded(2);
    let h = vec![vec![2.0, 0.0], vec![0.0, 2.0]];
    let g = [3.0, 4.0];
    let newton = conventional_step(&[0.0, 0.0], &g, &h, &geometry, 3.0).unwrap();
    assert!(close(newton.step[0], -1.5) && close(newton.step[1], -2.0));
    assert!(newton.interior);
    assert!(close(newton.predicted_reduction, 6.25));
    assert_eq!(newton.augmentation, 0.0);
    let limited = conventional_step(&[0.0, 0.0], &g, &h, &geometry, 1.0).unwrap();
    assert!((limited.step[0] + 0.6).abs() < 1e-9 && (limited.step[1] + 0.8).abs() < 1e-9);
    assert!(!limited.interior);
    // m(0) - m(s) = 5 - 1 for s = -g / |g| on H = 2 I.
    assert!((limited.predicted_reduction - 4.0).abs() < 1e-9);
}

/// A coordinate's unit scales it before the radius is measured: the same problem written with a
/// coordinate ten times larger gives the same step, ten times larger in that coordinate. A step
/// measured in raw chart coordinates fails this.
#[test]
fn a_coordinate_s_unit_does_not_move_the_step() {
    let h = vec![vec![2.0, 0.5], vec![0.5, 1.0]];
    let g = [1.0, -2.0];
    let unit = conventional_step(&[0.0, 0.0], &g, &h, &StepGeometry::unbounded(2), 0.7).unwrap();
    let u = [10.0, 1.0];
    let geometry = StepGeometry {
        unit: u.to_vec(),
        lower: vec![f64::NEG_INFINITY; 2],
        upper: vec![f64::INFINITY; 2],
    };
    let g_chart = [g[0] / u[0], g[1] / u[1]];
    let h_chart: Vec<Vec<f64>> = (0..2)
        .map(|i| (0..2).map(|j| h[i][j] / (u[i] * u[j])).collect())
        .collect();
    let written = conventional_step(&[0.0, 0.0], &g_chart, &h_chart, &geometry, 0.7).unwrap();
    for ((w, s), u) in written.step.iter().zip(&unit.step).zip(&u) {
        assert!((w - u * s).abs() < 1e-9 * u);
    }
    assert!((written.predicted_reduction - unit.predicted_reduction).abs() < 1e-12);
}

/// One coordinate in `[0, 1]` at `0.5` with the gradient `1` toward its lower side and no
/// curvature: `v = 0.5`, `dv = 1`, the scaled Hessian is the augmentation `|g| dv = 1`, the Newton
/// step `-sqrt(0.5)` reaches the side exactly and is stepped back to `theta = 0.95` of it. Without
/// the augmentation the model is linear and the step runs to the radius; without the scaling it
/// is the raw Newton step; without the step-back it lands on the side.
#[test]
fn a_bound_scales_the_model_and_the_step_stops_short_of_it() {
    let geometry = StepGeometry {
        unit: vec![1.0],
        lower: vec![0.0],
        upper: vec![1.0],
    };
    let step = conventional_step(&[0.5], &[1.0], &[vec![0.0]], &geometry, 1.0).unwrap();
    let ss: f64 = 0.95 * 0.5_f64.sqrt();
    assert!(close(step.step[0], -0.475), "{step:?}");
    assert!(close(step.augmentation, 0.5 * ss * ss));
    assert!(close(
        step.predicted_reduction,
        0.5_f64.sqrt() * ss - 0.5 * ss * ss
    ));
    assert!(step.interior);
    assert_eq!(step.kind, ProposalKind::Subspace);
}

/// The subspace step meets the box in its first coordinate; with that coordinate fixed at its
/// breakpoint the re-solve over the second gives a lower model value than the stepped-back step,
/// and wins. Without the truncation chain the stepped-back step is taken.
#[test]
fn a_step_that_meets_the_box_is_compared_with_the_truncated_re_solve() {
    let geometry = StepGeometry {
        unit: vec![1.0, 1.0],
        lower: vec![0.0, f64::NEG_INFINITY],
        upper: vec![10.0, f64::INFINITY],
    };
    let x = [0.1, 0.0];
    let g = [2.0, -1.0];
    let h = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let step = conventional_step(&x, &g, &h, &geometry, 10.0).unwrap();
    // By hand: v = (0.1, -1), dv = (1, 0), D = diag(sqrt(0.1), 1), sg = D g, Hs = diag(2.1, 1).
    let d0 = 0.1_f64.sqrt();
    let sg = [d0 * 2.0, -1.0];
    let hs = [0.1 + 2.0, 1.0];
    let newton = [-sg[0] / hs[0], -sg[1] / hs[1]];
    let br0 = -0.1 / (d0 * newton[0]);
    let alpha = 0.95 * br0;
    let model = |t: [f64; 2]| {
        sg[0] * t[0] + sg[1] * t[1] + 0.5 * (hs[0] * t[0] * t[0] + hs[1] * t[1] * t[1])
    };
    let stepped_back = model([alpha * newton[0], alpha * newton[1]]);
    let fixed = 0.95 * br0 * newton[0];
    let truncated = model([fixed, -sg[1] / hs[1]]);
    assert!(truncated < stepped_back);
    assert_eq!(step.kind, ProposalKind::Truncated, "{step:?}");
    assert!(
        close(step.predicted_reduction, -truncated),
        "{step:?} {truncated}"
    );
    assert!(close(step.step[0], d0 * fixed));
    assert!(close(step.step[1], 1.0));
    assert!(x[0] + step.step[0] > 0.0);
}

/// The gradient stop's measure: `rtr`'s metric gradient norm `sqrt(g' G^-1 g)` where nothing is
/// bounded, whatever the units, and, at an optimum on the box, the gradient pointing out of a
/// coordinate at its side weighted by that coordinate's distance to it, so it vanishes there
/// (where `rtr`'s does not). The plain gradient norm fails the first; the unscaled metric norm
/// fails the second.
#[test]
fn the_stop_reads_rtr_s_metric_norm_and_vanishes_at_an_optimum_on_the_box() {
    let metric = vec![vec![4.0, 1.0], vec![1.0, 2.0]];
    let g = [3.0, -1.0];
    // g' G^-1 g with G^-1 = [[2, -1], [-1, 4]] / 7.
    let expected = ((2.0 * 9.0 + 2.0 * 3.0 + 4.0) / 7.0_f64).sqrt();
    let n =
        scaled_metric_gradient_norm(&[0.0, 0.0], &g, &metric, &StepGeometry::unbounded(2)).unwrap();
    assert!(close(n, expected), "{n} {expected}");
    let u = [10.0, 0.5];
    let written = StepGeometry {
        unit: u.to_vec(),
        lower: vec![f64::NEG_INFINITY; 2],
        upper: vec![f64::INFINITY; 2],
    };
    let g_chart = [g[0] / u[0], g[1] / u[1]];
    let metric_chart: Vec<Vec<f64>> = (0..2)
        .map(|i| (0..2).map(|j| metric[i][j] / (u[i] * u[j])).collect())
        .collect();
    let n = scaled_metric_gradient_norm(&[0.0, 0.0], &g_chart, &metric_chart, &written).unwrap();
    assert!(close(n, expected), "{n} {expected}");
    let boxed = StepGeometry {
        unit: vec![1.0, 1.0],
        lower: vec![0.0, f64::NEG_INFINITY],
        upper: vec![1.0, f64::INFINITY],
    };
    let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    // Pushing out through the lower side of the first coordinate, at distance 1e-12 from it.
    let n = scaled_metric_gradient_norm(&[1e-12, 0.0], &[5.0, 0.0], &identity, &boxed).unwrap();
    assert!(n < 1e-5, "{n}");
    // The same gradient pointing into the box, toward the far side at distance about one: `sg = -5`
    // and `M = |v| + |g| dv = 1 + 5`, so the measure stays `5 / sqrt(6)`.
    let n = scaled_metric_gradient_norm(&[1e-12, 0.0], &[-5.0, 0.0], &identity, &boxed).unwrap();
    assert!((n - 5.0 / 6.0_f64.sqrt()).abs() < 1e-9, "{n}");
}

fn step(step_norm: f64, interior: bool) -> ConventionalStep {
    ConventionalStep {
        step: vec![step_norm],
        predicted_reduction: 1.0,
        augmentation: 0.25,
        step_norm,
        interior,
        kind: ProposalKind::Subspace,
    }
}

/// fides's rules: any decrease net of the augmentation is accepted; the radius shrinks to a
/// quarter (and below a quarter of the step) on poor agreement or a failed trial, doubles on good
/// agreement only where the step reached the radius, and stays otherwise.
#[test]
fn the_radius_and_acceptance_rules_are_fides_s() {
    let s = step(0.8, false);
    assert!(close(agreement_ratio(1.25, &s), 1.0));
    assert!(close(agreement_ratio(0.25, &s), 0.0));
    assert!(!accepts(TrialOutcome::Ratio(0.0)));
    assert!(accepts(TrialOutcome::Ratio(1e-9)));
    assert!(!accepts(TrialOutcome::Failed));
    assert!(close(
        next_radius(1.0, TrialOutcome::Ratio(0.9), &s, 100.0),
        2.0
    ));
    assert!(close(
        next_radius(1.0, TrialOutcome::Ratio(0.9), &step(0.8, true), 100.0),
        1.0
    ));
    assert!(close(
        next_radius(1.0, TrialOutcome::Ratio(0.9), &s, 1.5),
        1.5
    ));
    assert!(close(
        next_radius(1.0, TrialOutcome::Ratio(0.5), &s, 100.0),
        1.0
    ));
    assert!(close(
        next_radius(1.0, TrialOutcome::Ratio(0.25), &s, 100.0),
        0.2
    ));
    assert!(close(
        next_radius(1.0, TrialOutcome::Ratio(-3.0), &step(4.0, false), 100.0),
        0.25
    ));
    assert!(close(
        next_radius(1.0, TrialOutcome::Failed, &step(0.4, false), 100.0),
        0.1
    ));
}

/// Every step from a point strictly inside the box stays strictly inside it, whatever the
/// gradient, curvature and radius.
#[test]
fn every_step_stays_strictly_inside_the_box() {
    let geometry = StepGeometry {
        unit: vec![1.0, 2.0, 0.5],
        lower: vec![-1.0, 0.0, f64::NEG_INFINITY],
        upper: vec![1.0, 3.0, 0.0],
    };
    let mut count = 0;
    for (k, radius) in [0.01, 0.3, 5.0, 1e3].into_iter().enumerate() {
        for sign in [-1.0, 1.0] {
            let x = [0.9 * sign, 2.999, -1e-6];
            let g = [sign * 7.0, -3.0 + k as f64, -2.0];
            let h = vec![
                vec![1.0, 0.4 * sign, 0.0],
                vec![0.4 * sign, -0.5, 0.1],
                vec![0.0, 0.1, 2.0],
            ];
            let step = conventional_step(&x, &g, &h, &geometry, radius).unwrap();
            let trial: Vec<f64> = x.iter().zip(&step.step).map(|(a, b)| a + b).collect();
            assert!(geometry.strictly_contains(&trial), "{trial:?} {step:?}");
            assert!(step.predicted_reduction > 0.0, "{step:?}");
            count += 1;
        }
    }
    assert_eq!(count, 8);
}
