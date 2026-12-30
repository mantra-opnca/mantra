//! The shortest-distance law of issue #501 (`docs/geometric-residuals.md`) by routes that share
//! nothing with the engine's: a closed form where the curve is a straight segment, and for any
//! other curve the exact distance to a fine polyline with a fixed composite Simpson rule. The
//! engine instead interpolates the curve by Chebyshev panels, searches for the nearest point by
//! branch and bound and splits its quadrature where the nearest point switches.
//!
//! [`tangent_everywhere`], [`without_normalizer`] and [`foot_held`] are the wrong implementations
//! a check of the law has to be able to see.

use mantra_types::math;

/// One unit of distance along each axis.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub time_scale: f64,
    pub response_scale: f64,
}

const ROOT_TWO_PI: f64 = 2.506_628_274_631_000_7;

/// The mean and standard deviation of the response at `t` about the unbounded line `a + b u`.
pub fn line_law(a: f64, b: f64, t: f64, geometry: Geometry, s: f64) -> (f64, f64) {
    let across = b * geometry.time_scale;
    (
        a + b * t,
        s * (geometry.response_scale * geometry.response_scale + across * across).sqrt(),
    )
}

/// The curve `a + b u` on `[start, end]`, `b` not zero.
#[derive(Debug, Clone, Copy)]
pub struct Segment {
    pub a: f64,
    pub b: f64,
    pub start: f64,
    pub end: f64,
}

impl Segment {
    fn at(&self, u: f64) -> f64 {
        self.a + self.b * u
    }

    /// The response whose perpendicular foot is `u`: beyond it the nearest point is that end.
    fn edge(&self, u: f64, t: f64, geometry: Geometry) -> f64 {
        let ratio = geometry.response_scale / geometry.time_scale;
        self.at(u) + ratio * ratio * (u - t) / self.b
    }

    /// The squared distance and the nearest time.
    pub fn nearest(&self, t: f64, y: f64, geometry: Geometry) -> (f64, f64) {
        let slope = self.b * geometry.time_scale / geometry.response_scale;
        let across = (y - self.at(t)) / geometry.response_scale;
        let u = t + geometry.time_scale * slope * across / (1.0 + slope * slope);
        let u = u.clamp(self.start, self.end);
        (squared(t - u, y - self.at(u), geometry), u)
    }

    /// The integral of `exp(-d^2 / (2 s^2))` up to `y`: a normal piece about each end and one
    /// about the line between them.
    fn mass_to(&self, y: f64, t: f64, geometry: Geometry, s: f64, cdf: fn(f64) -> f64) -> f64 {
        let (low, high) = if self.b > 0.0 {
            (self.start, self.end)
        } else {
            (self.end, self.start)
        };
        let edges = (self.edge(low, t, geometry), self.edge(high, t, geometry));
        let normal = |from: f64, to: f64, mean: f64, sd: f64| {
            if to <= from {
                return 0.0;
            }
            sd * ROOT_TWO_PI * (cdf((to - mean) / sd) - cdf((from - mean) / sd))
        };
        let about_end = |u: f64, from: f64, to: f64| {
            let away = (t - u) / geometry.time_scale / s;
            math::exp(-0.5 * away * away)
                * normal(from, to, self.at(u), s * geometry.response_scale)
        };
        let (mean, sd) = line_law(self.a, self.b, t, geometry, s);
        about_end(low, f64::NEG_INFINITY, y.min(edges.0))
            + normal(edges.0, y.min(edges.1), mean, sd)
            + about_end(high, edges.1, y)
    }

    /// `-ln` of the density of `y`, and the probability of a response at or below it. `cdf` is the
    /// standard normal distribution function.
    pub fn law(
        &self,
        t: f64,
        y: f64,
        geometry: Geometry,
        s: f64,
        cdf: fn(f64) -> f64,
    ) -> (f64, f64) {
        let whole = self.mass_to(f64::INFINITY, t, geometry, s, cdf);
        let energy = 0.5 * self.nearest(t, y, geometry).0 / (s * s);
        (
            energy + math::ln(whole),
            self.mass_to(y, t, geometry, s, cdf) / whole,
        )
    }
}

fn squared(time: f64, response: f64, geometry: Geometry) -> f64 {
    let (x, y) = (
        time / geometry.time_scale,
        response / geometry.response_scale,
    );
    x * x + y * y
}

/// Any curve on `[start, end]`, as the polyline through `pieces + 1` equally spaced points.
#[derive(Debug, Clone)]
pub struct Polyline {
    points: Vec<(f64, f64)>,
    geometry: Geometry,
}

/// What a law's quadrature gives at one time.
#[derive(Debug, Clone, Copy)]
pub struct Moments {
    pub normalizer: f64,
    pub mean: f64,
    pub variance: f64,
}

impl Polyline {
    pub fn new(
        start: f64,
        end: f64,
        pieces: usize,
        geometry: Geometry,
        curve: impl Fn(f64) -> f64,
    ) -> Self {
        let points = (0..=pieces)
            .map(|i| start + (end - start) * i as f64 / pieces as f64)
            .map(|u| (u, curve(u)))
            .collect();
        Self { points, geometry }
    }

    /// The squared distance from `(t, y)` and the time of the nearest point.
    pub fn nearest(&self, t: f64, y: f64) -> (f64, f64) {
        let g = self.geometry;
        self.points
            .windows(2)
            .map(|ends| {
                let ((u0, f0), (u1, f1)) = (ends[0], ends[1]);
                let (dx, dy) = ((u1 - u0) / g.time_scale, (f1 - f0) / g.response_scale);
                let (px, py) = ((t - u0) / g.time_scale, (y - f0) / g.response_scale);
                let along = ((px * dx + py * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                let (ex, ey) = (px - along * dx, py - along * dy);
                (ex * ex + ey * ey, u0 + along * (u1 - u0))
            })
            .fold((f64::INFINITY, f64::NAN), |best, one| {
                if one.0 < best.0 {
                    one
                } else {
                    best
                }
            })
    }

    /// Composite Simpson over `[from, to]` of `g(v)` times the kernel.
    fn integral(
        &self,
        t: f64,
        s: f64,
        from: f64,
        to: f64,
        steps: usize,
        g: impl Fn(f64) -> f64,
    ) -> f64 {
        let h = (to - from) / (2 * steps) as f64;
        let mut sum = 0.0;
        for i in 0..=2 * steps {
            let v = from + h * i as f64;
            let weight = match i {
                _ if i == 0 || i == 2 * steps => 1.0,
                _ if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            sum += weight * g(v) * math::exp(-0.5 * self.nearest(t, v).0 / (s * s));
        }
        sum * h / 3.0
    }

    /// Responses beyond which the kernel is under `exp(-50)`: every point of the curve within ten
    /// dispersions in time, and ten more in response.
    fn window(&self, t: f64, s: f64) -> (f64, f64) {
        let reach = 10.0 * s;
        let near = |u: f64| (u - t).abs() <= reach * self.geometry.time_scale;
        let (low, high) = self
            .points
            .iter()
            .filter(|(u, _)| near(*u))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), (_, f)| {
                (low.min(*f), high.max(*f))
            });
        let margin = reach * self.geometry.response_scale;
        (low - margin, high + margin)
    }

    pub fn moments(&self, t: f64, s: f64, steps: usize) -> Moments {
        let (low, high) = self.window(t, s);
        let of = |g: &dyn Fn(f64) -> f64| self.integral(t, s, low, high, steps, g);
        let normalizer = of(&|_| 1.0);
        let mean = of(&|v| v) / normalizer;
        Moments {
            normalizer,
            mean,
            variance: of(&|v| (v - mean) * (v - mean)) / normalizer,
        }
    }

    /// `-ln` of the density of `y`.
    pub fn nll(&self, t: f64, y: f64, s: f64, steps: usize) -> f64 {
        0.5 * self.nearest(t, y).0 / (s * s) + math::ln(self.moments(t, s, steps).normalizer)
    }

    /// The probability of a response at or below `y`.
    pub fn cdf(&self, t: f64, y: f64, s: f64, steps: usize) -> f64 {
        let (low, high) = self.window(t, s);
        self.integral(t, s, low, y.clamp(low, high), steps, |_| 1.0)
            / self.integral(t, s, low, high, steps, |_| 1.0)
    }
}

/// Wrong: the energy alone. Its minimum moves toward steep curves, whose laws are wider.
pub fn without_normalizer(squared_distance: f64, s: f64) -> f64 {
    0.5 * squared_distance / (s * s)
}

/// Wrong away from a line: the law of the tangent at the recorded time.
pub fn tangent_everywhere(f: f64, slope: f64, y: f64, geometry: Geometry, s: f64) -> f64 {
    let (_, sd) = line_law(f, slope, 0.0, geometry, s);
    0.5 * ((y - f) / sd).powi(2) + math::ln(sd * ROOT_TWO_PI)
}

/// Wrong: the normalizer integrated with the observation's own foot `(u, f(u))` held for every
/// response.
pub fn foot_held(squared_distance: f64, away: f64, geometry: Geometry, s: f64) -> f64 {
    let along = away / geometry.time_scale / s;
    0.5 * squared_distance / (s * s) - 0.5 * along * along
        + math::ln(s * geometry.response_scale * ROOT_TWO_PI)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Geometry = Geometry {
        time_scale: 0.7,
        response_scale: 0.4,
    };

    fn cdf(x: f64) -> f64 {
        0.5 * (1.0 + mantra_model::special::erf(x / std::f64::consts::SQRT_2))
    }

    /// The two routes, which share no formula, agree on a clipped segment in either direction,
    /// with the record near an end where all three pieces carry mass.
    #[test]
    fn a_segment_and_its_polyline_give_one_law() {
        for b in [1.3, -0.8] {
            let segment = Segment {
                a: 0.5,
                b,
                start: 0.0,
                end: 2.0,
            };
            let polyline = Polyline::new(0.0, 2.0, 40, G, |u| segment.at(u));
            for (t, y) in [(0.1, 0.9), (1.0, 2.6), (1.9, -0.4)] {
                let (nll, probability) = segment.law(t, y, G, 0.9, cdf);
                assert!((nll - polyline.nll(t, y, 0.9, 4000)).abs() < 1e-7);
                assert!((probability - polyline.cdf(t, y, 0.9, 4000)).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn a_long_segment_is_the_unbounded_line() {
        let segment = Segment {
            a: 1.0,
            b: 2.0,
            start: -200.0,
            end: 200.0,
        };
        let (mean, sd) = line_law(1.0, 2.0, 3.0, G, 0.5);
        let (nll, probability) = segment.law(3.0, 7.9, G, 0.5, cdf);
        let z = (7.9 - mean) / sd;
        assert!((nll - (0.5 * z * z + math::ln(sd * ROOT_TWO_PI))).abs() < 1e-12);
        assert!((probability - cdf(z)).abs() < 1e-12);
        // On a line the tangent is the curve, so only there is that shortcut right.
        assert!((nll - tangent_everywhere(7.0, 2.0, 7.9, G, 0.5)).abs() < 1e-12);
    }

    /// Each wrong implementation is far from the law on a bent curve.
    #[test]
    fn the_wrong_implementations_are_seen() {
        let f = |u: f64| (u - 1.0) * (u - 1.0) * 3.0;
        let bent = Polyline::new(0.0, 2.0, 2000, G, f);
        let (t, y, s) = (1.3, 1.1, 0.6);
        let nll = bent.nll(t, y, s, 1000);
        let (d2, u) = bent.nearest(t, y);
        for wrong in [
            without_normalizer(d2, s),
            tangent_everywhere(f(t), 6.0 * (t - 1.0), y, G, s),
            foot_held(d2, t - u, G, s),
        ] {
            assert!((wrong - nll).abs() > 0.05, "{wrong} against {nll}");
        }
    }
}
