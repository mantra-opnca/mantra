use mantra_model::HigherOrderDual;

use super::*;

const UNIT: GeometricScales = GeometricScales {
    time: 1.0,
    response: 1.0,
};

fn curve(start: f64, end: f64, f: impl Fn(f64) -> f64) -> Curve {
    let values = knot_times(start, end).into_iter().map(f).collect();
    Curve::new(start, end, values).unwrap()
}

fn law(curve: &Curve, scales: GeometricScales, time: f64, dispersion: f64) -> Law<'_> {
    Law {
        curve,
        scales,
        time,
        dispersion,
    }
}

fn seeded(n: usize, index: usize, value: f64) -> HigherOrderDual {
    let mut d = HigherOrderDual::constant(value, n);
    d.d1[index] = 1.0;
    d
}

/// `f(u; parameters)` at the knots, on the carrier.
fn carried(
    start: f64,
    end: f64,
    parameters: &[HigherOrderDual],
    f: impl Fn(f64, &[HigherOrderDual]) -> HigherOrderDual,
) -> (Curve, Vec<HigherOrderDual>) {
    let knots: Vec<HigherOrderDual> = knot_times(start, end)
        .into_iter()
        .map(|u| f(u, parameters))
        .collect();
    let curve = Curve::new(start, end, knots.iter().map(|k| k.value).collect()).unwrap();
    (curve, knots)
}

fn entries(dual: &HigherOrderDual, n: usize) -> Vec<f64> {
    let mut out = vec![dual.value];
    out.extend(&dual.d1);
    for i in 0..n {
        for j in i..n {
            out.push(dual.d2[i][j]);
            for k in j..n {
                out.push(dual.d3[[i, j, k]]);
                for l in k..n {
                    out.push(dual.d4[[i, j, k, l]]);
                }
            }
        }
    }
    out
}

fn assert_near(left: &[f64], right: &[f64], tolerance: f64, what: &str) {
    assert_eq!(left.len(), right.len());
    for (k, (a, b)) in left.iter().zip(right).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{what}: entry {k} is {a}, expected {b}"
        );
    }
}

#[test]
fn a_foot_is_the_nearest_of_every_point_of_the_curve() {
    let absorbed = |u: f64| 8.0 * (math::exp(-0.15 * u) - math::exp(-1.4 * u));
    let curve = curve(0.0, 24.0, absorbed);
    let scales = GeometricScales {
        time: 1.3,
        response: 0.8,
    };
    for t in [0.0, 0.3, 1.7, 4.0, 11.0, 24.0] {
        for v in [-3.0, 0.1, 2.0, 5.5, 6.4, 9.0, 14.0] {
            let projection = curve.project(scales, t, v);
            let foot = projection.foot();
            let grid = (0..=240_000)
                .map(|k| {
                    let u = k as f64 * 1e-4;
                    ((t - u) / scales.time).powi(2) + ((v - absorbed(u)) / scales.response).powi(2)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                foot.squared_distance <= grid + 1e-7 && foot.squared_distance >= grid - 1e-6,
                "t {t} v {v}: {foot:?} against {grid}"
            );
            assert!(projection.gap <= 1e-9, "{projection:?}");
            if !foot.at_end {
                let slope = curve.at(foot.time).1;
                let normal = (foot.time - t) / scales.time.powi(2)
                    + (foot.ordinate - v) * slope / scales.response.powi(2);
                assert!(normal.abs() < 1e-9, "t {t} v {v}: {normal}");
            }
        }
    }
}

/// The two limbs of a parabola: a search started at the recorded time finds the wrong one.
#[test]
fn both_feet_of_a_tie_are_reported() {
    let parabola = curve(-3.0, 3.0, |u| u * u);
    let projection = parabola.project(UNIT, 0.0, 4.0);
    assert!(projection.is_tie());
    let at = (3.5f64).sqrt();
    assert!((projection.feet[0].time + at).abs() < 1e-9);
    assert!((projection.feet[1].time - at).abs() < 1e-9);
    assert!((projection.foot().squared_distance - 3.75).abs() < 1e-10);
    // Beside the axis the nearer limb is the only answer.
    let beside = parabola.project(UNIT, -0.01, 4.0);
    assert!(!beside.is_tie() && beside.foot().time < 0.0);
}

/// `Y | t ~ N(a + b t, s^2 (S^2 + b^2 T^2))` about a line, in every derivative to the fourth.
#[test]
fn a_line_gives_its_closed_form_and_every_derivative_of_it() {
    let n = 3;
    let parameters = [seeded(n, 0, 1.2), seeded(n, 1, 0.7), seeded(n, 2, 0.4)];
    let scales = GeometricScales {
        time: 1.5,
        response: 0.6,
    };
    let (curve, knots) = carried(-40.0, 40.0, &parameters, |u, p| p[0].add(&p[1].scale(u)));
    let (t, y) = (2.0, 3.4);
    let carrier = CarriedCurve {
        curve: &curve,
        knots: &knots,
        dimension: n,
    };
    let nll = carrier
        .record_nll(&law(&curve, scales, t, 0.4), y, &parameters[2])
        .unwrap();
    let slope2 = parameters[1].multiply(&parameters[1]);
    let variance = parameters[2].multiply(&parameters[2]).multiply(
        &slope2
            .scale(scales.time.powi(2))
            .add(&HigherOrderDual::constant(scales.response.powi(2), n)),
    );
    let miss = HigherOrderDual::constant(y, n)
        .subtract(&parameters[0])
        .subtract(&parameters[1].scale(t));
    let expected = miss.multiply(&miss).divide(&variance.scale(2.0)).add(
        &variance
            .scale(2.0 * std::f64::consts::PI)
            .log()
            .unwrap()
            .scale(0.5),
    );
    assert_near(&entries(&nll, n), &entries(&expected, n), 1e-7, "line");
}

#[test]
fn a_constant_curve_is_additive_normal_error() {
    let flat = curve(0.0, 10.0, |_| 5.0);
    let scales = GeometricScales {
        time: 2.0,
        response: 3.0,
    };
    let law = law(&flat, scales, 4.0, 0.5);
    let panels = law.panels().unwrap();
    let sd = 1.5;
    assert!((panels.normalizer / (sd * (2.0 * std::f64::consts::PI).sqrt()) - 1.0).abs() < 1e-12);
    assert!((law.cdf(&panels, 5.0) - 0.5).abs() < 1e-12);
    assert!((law.cdf(&panels, 5.0 + 1.96 * sd) - 0.975_002_104_851_779_5).abs() < 1e-11);
    assert!(
        (law.quantile(&panels, 0.975).unwrap() - (5.0 + sd * 1.959_963_984_540_054)).abs() < 1e-9
    );
}

/// A trapezoid sum over a fine grid, each ordinate projected on its own: no panel, edge or foot of
/// the production quadrature is read.
fn brute_normalizer(f: impl Fn(f64) -> f64, interval: (f64, f64), t: f64, s: f64) -> f64 {
    let points: Vec<(f64, f64)> = (0..=6000)
        .map(|k| interval.0 + (interval.1 - interval.0) * k as f64 / 6000.0)
        .map(|u| ((t - u).powi(2), f(u)))
        .collect();
    let (lo, hi, n) = (-12.0, 16.0, 7000);
    let step = (hi - lo) / n as f64;
    (0..=n)
        .map(|k| {
            let v = lo + k as f64 * step;
            let d2 = points
                .iter()
                .map(|(along, y)| along + (v - y).powi(2))
                .fold(f64::INFINITY, f64::min);
            step * math::exp(-0.5 * d2 / (s * s))
        })
        .sum()
}

/// A finite segment, a parabola whose feet compete and a sharp bend against a brute sum.
#[test]
fn normalizers_agree_with_a_brute_sum() {
    type Case = (&'static str, fn(f64) -> f64, (f64, f64), f64);
    let cases: [Case; 4] = [
        ("segment", |u| 1.0 + 2.0 * u, (0.0, 2.0), 0.4),
        ("parabola", |u| u * u, (-3.0, 3.0), 0.0),
        ("parabola beside", |u| u * u, (-3.0, 3.0), 0.3),
        (
            "bend",
            |u| 4.0 * math::exp(-(u - 1.0).powi(2) * 2.0),
            (0.0, 4.0),
            1.2,
        ),
    ];
    for (name, f, interval, t) in cases {
        let curve = curve(interval.0, interval.1, f);
        let law = law(&curve, UNIT, t, 1.0);
        let panels = law.panels().unwrap();
        let brute = brute_normalizer(f, interval, t, 1.0);
        assert!(
            (panels.normalizer / brute - 1.0).abs() < 2e-6,
            "{name}: {} against {brute}",
            panels.normalizer
        );
        let mass = law.expectation(&panels, None, |_| 1.0);
        assert!((mass - 1.0).abs() < 1e-12, "{name}: mass {mass}");
    }
}

/// Where feet compete, and where one reaches an end, the boundary between branches moves with the
/// parameters. Each derivative of `log Z` is the central difference of the one below it.
#[test]
fn derivatives_across_moving_boundaries_are_those_of_the_value() {
    let n = 3;
    // An asymmetric bend seen from beside its axis, cut at the left end of the interval.
    let f = |u: f64, p: &[HigherOrderDual]| {
        let x = HigherOrderDual::constant(u, n).subtract(&p[1]);
        p[0].multiply(&x).multiply(&x)
    };
    let at = [1.1, 0.2, 0.9];
    let log_z = |x: [f64; 3]| {
        let parameters: Vec<_> = (0..n).map(|i| seeded(n, i, x[i])).collect();
        let (curve, knots) = carried(-1.0, 3.0, &parameters, f);
        let law = law(&curve, UNIT, 0.1, x[2]);
        let panels = law.panels().unwrap();
        let kinds = panels
            .panels
            .iter()
            .fold((0, 0), |(s, e), p| match p.upper {
                Edge::Switch { .. } => (s + 1, e),
                Edge::End { .. } => (s, e + 1),
                Edge::Held(_) => (s, e),
            });
        let carrier = CarriedCurve {
            curve: &curve,
            knots: &knots,
            dimension: n,
        };
        (
            carrier
                .log_normalizer(&law, &panels, &parameters[2])
                .unwrap(),
            kinds,
        )
    };
    let (centre, kinds) = log_z(at);
    assert!(kinds.0 >= 1 && kinds.1 >= 1, "{kinds:?}");
    let step = 1e-3;
    for i in 0..n {
        let shifted = |k: f64| {
            let mut x = at;
            x[i] += k * step;
            log_z(x).0
        };
        let (a, b, c, d) = (shifted(-2.0), shifted(-1.0), shifted(1.0), shifted(2.0));
        let difference = |read: &dyn Fn(&HigherOrderDual) -> f64| {
            (read(&a) - 8.0 * read(&b) + 8.0 * read(&c) - read(&d)) / (12.0 * step)
        };
        let check = |name: &str, held: f64, read: &dyn Fn(&HigherOrderDual) -> f64| {
            let expected = difference(read);
            assert!(
                (held - expected).abs() <= 2e-6 * (1.0 + expected.abs()),
                "{name} along {i}: {held} against {expected}"
            );
        };
        check("first", centre.d1[i], &|x| x.value);
        for j in 0..n {
            check("second", centre.d2[i][j], &|x| x.d1[j]);
            for k in 0..n {
                check("third", centre.d3[[i, j, k]], &|x| x.d2[j][k]);
                for l in 0..n {
                    check("fourth", centre.d4[[i, j, k, l]], &|x| x.d3[[j, k, l]]);
                }
            }
        }
    }
}

/// Equal ordinate and slope at the recorded time, another curvature: another law.
#[test]
fn curvature_alone_changes_the_law() {
    let line = curve(-4.0, 4.0, |u| u);
    let bent = curve(-4.0, 4.0, |u| u + 0.6 * u * u);
    let normalizer = |curve: &Curve| law(curve, UNIT, 0.0, 0.5).panels().unwrap().normalizer;
    assert!((normalizer(&line) / normalizer(&bent) - 1.0).abs() > 0.02);
}

/// Changing the unit of time and of the response with their scales changes `Z` by the response's
/// factor alone, and the distance not at all.
#[test]
fn units_change_nothing_but_the_density_unit() {
    let f = |u: f64| 8.0 * (math::exp(-0.15 * u) - math::exp(-1.4 * u));
    let hours = curve(0.0, 24.0, f);
    let minutes = curve(0.0, 1440.0, |u| 1000.0 * f(u / 60.0));
    let small = GeometricScales {
        time: 1.3,
        response: 0.8,
    };
    let large = GeometricScales {
        time: 78.0,
        response: 800.0,
    };
    let (a, b) = (
        hours.project(small, 2.0, 7.0),
        minutes.project(large, 120.0, 7000.0),
    );
    assert!((a.foot().squared_distance / b.foot().squared_distance - 1.0).abs() < 1e-10);
    assert!((60.0 * a.foot().time / b.foot().time - 1.0).abs() < 1e-7);
    let z = |curve: &Curve, scales, t| law(curve, scales, t, 0.3).panels().unwrap().normalizer;
    assert!((1000.0 * z(&hours, small, 2.0) / z(&minutes, large, 120.0) - 1.0).abs() < 1e-10);
}

#[test]
fn a_curve_its_knots_do_not_resolve_is_refused() {
    let smooth = curve(0.0, 24.0, |u| {
        8.0 * (math::exp(-0.15 * u) - math::exp(-1.4 * u))
    });
    refuse_unresolved(&smooth, UNIT, 0.1).unwrap();
    let jump = curve(0.0, 24.0, |u| if u < 13.0 { 0.0 } else { 5.0 });
    let error = refuse_unresolved(&jump, UNIT, 0.1).unwrap_err().to_string();
    assert!(error.contains("not resolved"), "{error}");
}

/// At a curve's centre of curvature the squared distance is flat to third order, and about an
/// extreme absorption rate it nearly is for a range of responses. There is one foot, found at once:
/// a search on ranges alone halves without end there, and this test would not finish.
#[test]
fn a_flat_minimum_is_one_foot_found_at_once() {
    let parabola = curve(-2.0, 2.0, |u| u * u);
    for shift in [0.0, 1e-9, 1e-6, 1e-4] {
        let found = parabola.project(UNIT, 0.0, 0.5 - shift);
        assert_eq!(found.feet.len(), 1, "{shift}: {:?}", found.feet);
        let foot = found.foot();
        assert!(foot.time.abs() < 3e-3);
        assert!((foot.squared_distance - (0.5 - shift).powi(2)).abs() < 1e-11);
        assert!(!found.is_tie());
    }
    // Just past the centre there are two, a distance apart that grows as the root of the excess.
    let past = parabola.project(UNIT, 0.0, 0.5 + 1e-3);
    assert_eq!(past.feet.len(), 2);
    let scales = GeometricScales {
        time: 0.25,
        response: 0.3,
    };
    for ka in [0.1, 0.4, 1.0, 9.0, 20.0] {
        let oral = curve(0.0, 12.0, |u| {
            let rates = (
                mantra_types::math::exp(-0.2 * u),
                mantra_types::math::exp(-ka * u),
            );
            5.0 * ka / (ka - 0.2) * (rates.0 - rates.1)
        });
        for t in [0.1, 0.35, 1.0, 4.0, 12.0] {
            for k in 0..400 {
                let v = -4.0 + 0.03 * k as f64;
                let found = oral.project(scales, t, v);
                let brute = (0..=600)
                    .map(|i| {
                        let u = 0.02 * i as f64;
                        ((t - u) / scales.time).powi(2)
                            + ((v - oral.at(u).0) / scales.response).powi(2)
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    found.foot().squared_distance <= brute + 1e-9,
                    "{ka} {t} {v}"
                );
                assert!(found.gap <= 1e-9, "{ka} {t} {v}: {}", found.gap);
            }
        }
    }
}

#[test]
fn a_tie_has_a_density_and_no_derivative() {
    let parameters = [seeded(1, 0, 1.0)];
    let (curve, knots) = carried(-3.0, 3.0, &parameters, |u, p| p[0].scale(u * u));
    let carrier = CarriedCurve {
        curve: &curve,
        knots: &knots,
        dimension: 1,
    };
    let law = law(&curve, UNIT, 0.0, 1.0);
    let error = carrier
        .record_nll(&law, 4.0, &seeded(1, 0, 1.0))
        .unwrap_err()
        .to_string();
    assert!(error.contains("equally near"), "{error}");
    let value: Vec<_> = knots
        .iter()
        .map(|k| mantra_model::ForwardValue::constant(k.value, 0))
        .collect();
    let value = CarriedCurve {
        curve: &curve,
        knots: &value,
        dimension: 0,
    };
    assert!(value
        .record_nll(&law, 4.0, &mantra_model::ForwardValue::constant(1.0, 0))
        .unwrap()
        .value
        .is_finite());
}
