//! Closed-form oracles for a bounded one-dimensional reaction-diffusion equation (issue #22,
//! research spike E2): `u_t = D u_xx - k u (+ f)` on `[0, L]`.
//!
//! Nothing here integrates in time or discretizes in space. Every value is a closed form or a
//! Fourier series whose coefficients are derived by hand below, summed term by term:
//!
//! - [`HeatSeries`]: the heat equation with an optional linear decay `-k u`, from a smoothstep
//!   initial field under zero-flux boundaries (a cosine series) or a parabolic initial field under
//!   homogeneous Dirichlet boundaries (a sine series), with its value at a point, its average over
//!   a region and their exact derivatives in `D` and `k`.
//! - [`ManufacturedSmoothstep`]: `u(x, t) = exp(-a t) (c + g(x / L))`, `g(s) = 3 s^2 - 2 s^3`,
//!   which meets zero-flux boundaries at both ends, with the source term that makes it a solution
//!   under linear or Michaelis-Menten consumption.
//! - [`robin_decay_steady_state`]: the steady state with a Robin boundary at `x = 0`, zero flux at
//!   `x = L` and linear decay, `A cosh(m (L - x))`.
//!
//! The production side lowers the equation to a `generic_ode` package of cell-centred finite
//! volumes and solves it with the engine's integrators; this module shares no algorithm with it.

use mantra_types::math;
use std::f64::consts::PI;

/// The boundary condition of a [`HeatSeries`], the same at both ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeriesBoundary {
    /// `u_x = 0` at `0` and `L`: cosine modes.
    ZeroFlux,
    /// `u = 0` at `0` and `L`: sine modes.
    DirichletZero,
}

/// The series solution of `u_t = D u_xx - k u` on `[0, L]`.
#[derive(Debug, Clone)]
pub struct HeatSeries {
    pub length: f64,
    pub diffusivity: f64,
    pub decay: f64,
    pub boundary: SeriesBoundary,
    /// The constant (zeroth cosine) term; zero for Dirichlet.
    pub mean: f64,
    /// `(n, coefficient)` of the `n`-th mode, `cos(n pi x / L)` or `sin(n pi x / L)`.
    pub modes: Vec<(u32, f64)>,
}

/// The largest mode summed. The coefficients decay as `n^-4` (smoothstep) or `n^-3` (parabola),
/// so at `t = 0` the truncation is below `1e-10`; at any `t > 0` the exponential ends the sum far
/// sooner (see [`HeatSeries::terms`]).
const MAX_MODE: u32 = 20_001;

impl HeatSeries {
    /// Zero flux, `u(x, 0) = offset + amplitude (3 s^2 - 2 s^3)`, `s = x / L`.
    ///
    /// The cosine coefficients follow from two integrations by parts, using `g'(0) = g'(1) = 0`:
    /// `int_0^1 g cos(a s) ds = -(1/a^2) int_0^1 g'' cos(a s) ds = -12 (1 - (-1)^n) / a^4` with
    /// `a = n pi`, so `c_n = -48 / (n pi)^4` for odd `n`, `0` for even, and the mean is `1/2`.
    pub fn zero_flux_smoothstep(
        length: f64,
        diffusivity: f64,
        decay: f64,
        offset: f64,
        amplitude: f64,
    ) -> Self {
        let modes = (1..=MAX_MODE)
            .step_by(2)
            .map(|n| {
                let a = f64::from(n) * PI;
                (n, amplitude * -48.0 / (a * a * a * a))
            })
            .collect();
        Self {
            length,
            diffusivity,
            decay,
            boundary: SeriesBoundary::ZeroFlux,
            mean: offset + 0.5 * amplitude,
            modes,
        }
    }

    /// Homogeneous Dirichlet, `u(x, 0) = amplitude 4 s (1 - s)`.
    ///
    /// `int_0^1 s (1 - s) sin(a s) ds = 2 (1 - cos a) / a^3`, so the sine coefficient
    /// `b_n = 2 * 4 * 2 (1 - (-1)^n) / a^3 = 32 / (n pi)^3` for odd `n`, `0` for even.
    pub fn dirichlet_parabola(length: f64, diffusivity: f64, decay: f64, amplitude: f64) -> Self {
        let modes = (1..=MAX_MODE)
            .step_by(2)
            .map(|n| {
                let a = f64::from(n) * PI;
                (n, amplitude * 32.0 / (a * a * a))
            })
            .collect();
        Self {
            length,
            diffusivity,
            decay,
            boundary: SeriesBoundary::DirichletZero,
            mean: 0.0,
            modes,
        }
    }

    fn wavenumber(&self, n: u32) -> f64 {
        f64::from(n) * PI / self.length
    }

    /// The modes with their time factor `exp(-D q^2 t)` and wavenumber `q`, stopping where the
    /// factor times every later coefficient can no longer reach `1e-18` relative.
    fn terms(&self, time: f64) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.modes
            .iter()
            .map(move |&(n, c)| {
                let q = self.wavenumber(n);
                (c, q, math::exp(-self.diffusivity * q * q * time))
            })
            .take_while(move |&(c, _, factor)| time == 0.0 || (c * factor).abs() > 1e-22)
    }

    fn mode_at(&self, q: f64, x: f64) -> f64 {
        match self.boundary {
            SeriesBoundary::ZeroFlux => math::cos(q * x),
            SeriesBoundary::DirichletZero => math::sin(q * x),
        }
    }

    /// `(1 / (b - a)) int_a^b mode(q x) dx`.
    fn mode_average(&self, q: f64, a: f64, b: f64) -> f64 {
        let width = b - a;
        match self.boundary {
            SeriesBoundary::ZeroFlux => (math::sin(q * b) - math::sin(q * a)) / (q * width),
            SeriesBoundary::DirichletZero => (math::cos(q * a) - math::cos(q * b)) / (q * width),
        }
    }

    fn decay_factor(&self, time: f64) -> f64 {
        math::exp(-self.decay * time)
    }

    /// `u(x, t)`.
    pub fn value(&self, x: f64, time: f64) -> f64 {
        let sum: f64 = self
            .terms(time)
            .map(|(c, q, factor)| c * factor * self.mode_at(q, x))
            .sum();
        (self.mean + sum) * self.decay_factor(time)
    }

    /// `(1 / (b - a)) int_a^b u(x, t) dx`.
    pub fn average(&self, a: f64, b: f64, time: f64) -> f64 {
        let sum: f64 = self
            .terms(time)
            .map(|(c, q, factor)| c * factor * self.mode_average(q, a, b))
            .sum();
        (self.mean + sum) * self.decay_factor(time)
    }

    /// `int_0^L u(x, t) dx`, the total amount.
    pub fn total(&self, time: f64) -> f64 {
        self.average(0.0, self.length, time) * self.length
    }

    /// `du/dD` at a point: each mode's factor differentiated, `-q^2 t`.
    pub fn d_diffusivity(&self, x: f64, time: f64) -> f64 {
        let sum: f64 = self
            .terms(time)
            .map(|(c, q, factor)| c * factor * (-q * q * time) * self.mode_at(q, x))
            .sum();
        sum * self.decay_factor(time)
    }

    /// `d/dD` of the region average.
    pub fn d_diffusivity_average(&self, a: f64, b: f64, time: f64) -> f64 {
        let sum: f64 = self
            .terms(time)
            .map(|(c, q, factor)| c * factor * (-q * q * time) * self.mode_average(q, a, b))
            .sum();
        sum * self.decay_factor(time)
    }

    /// `du/dk = -t u`.
    pub fn d_decay(&self, x: f64, time: f64) -> f64 {
        -time * self.value(x, time)
    }
}

/// How the manufactured field is consumed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Consumption {
    /// `R(u) = -k u`.
    Linear { rate: f64 },
    /// `R(u) = -vmax u / (km + u)`.
    MichaelisMenten { vmax: f64, km: f64 },
}

impl Consumption {
    fn rate(self, u: f64) -> f64 {
        match self {
            Self::Linear { rate } => -rate * u,
            Self::MichaelisMenten { vmax, km } => -vmax * u / (km + u),
        }
    }
}

/// The manufactured solution `u(x, t) = exp(-a t) (c + g(x / L))`, `g(s) = 3 s^2 - 2 s^3`.
#[derive(Debug, Clone, Copy)]
pub struct ManufacturedSmoothstep {
    pub length: f64,
    pub diffusivity: f64,
    pub decay_rate: f64,
    pub offset: f64,
    pub consumption: Consumption,
}

impl ManufacturedSmoothstep {
    fn profile(&self, x: f64) -> f64 {
        let s = x / self.length;
        self.offset + s * s * (3.0 - 2.0 * s)
    }

    /// `u(x, t)`.
    pub fn value(&self, x: f64, time: f64) -> f64 {
        math::exp(-self.decay_rate * time) * self.profile(x)
    }

    /// `(1 / (b - a)) int_a^b u dx` from the antiderivative `G(s) = s^3 - s^4 / 2`.
    pub fn average(&self, a: f64, b: f64, time: f64) -> f64 {
        let antiderivative = |x: f64| {
            let s = x / self.length;
            self.length * (self.offset * s + s * s * s - 0.5 * s * s * s * s)
        };
        math::exp(-self.decay_rate * time) * (antiderivative(b) - antiderivative(a)) / (b - a)
    }

    /// The source `f = u_t - D u_xx - R(u)` that makes [`Self::value`] a solution.
    pub fn source(&self, x: f64, time: f64) -> f64 {
        let s = x / self.length;
        let envelope = math::exp(-self.decay_rate * time);
        let u = self.value(x, time);
        let u_xx = envelope * (6.0 - 12.0 * s) / (self.length * self.length);
        -self.decay_rate * u - self.diffusivity * u_xx - self.consumption.rate(u)
    }
}

/// The steady state of `0 = D u_xx - k u` on `[0, L]` with the Robin condition
/// `-D u_x(0) = h (u_ext - u(0))` (the inward flux at `x = 0` proportional to the jump) and zero
/// flux at `L`: `u = A cosh(m (L - x))`, `m = sqrt(k / D)`, and the Robin condition gives
/// `A = h u_ext / (D m sinh(m L) + h cosh(m L))`.
pub fn robin_decay_steady_state(
    length: f64,
    diffusivity: f64,
    decay: f64,
    transfer: f64,
    exterior: f64,
    x: f64,
) -> f64 {
    let m = (decay / diffusivity).sqrt();
    let amplitude = transfer * exterior
        / (diffusivity * m * math::sinh(m * length) + transfer * math::cosh(m * length));
    amplitude * math::cosh(m * (length - x))
}

/// The region average of [`robin_decay_steady_state`]:
/// `A (sinh(m (L - a)) - sinh(m (L - b))) / (m (b - a))`.
pub fn robin_decay_steady_state_average(
    length: f64,
    diffusivity: f64,
    decay: f64,
    transfer: f64,
    exterior: f64,
    a: f64,
    b: f64,
) -> f64 {
    let m = (decay / diffusivity).sqrt();
    let amplitude = transfer * exterior
        / (diffusivity * m * math::sinh(m * length) + transfer * math::cosh(m * length));
    amplitude * (math::sinh(m * (length - a)) - math::sinh(m * (length - b))) / (m * (b - a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_series_reproduce_their_initial_fields() {
        let neumann = HeatSeries::zero_flux_smoothstep(2.0, 0.05, 0.0, 1.0, 1.5);
        let dirichlet = HeatSeries::dirichlet_parabola(2.0, 0.05, 0.0, 1.5);
        for &x in &[0.0, 0.3, 1.0, 1.7, 2.0] {
            let s: f64 = x / 2.0;
            let smoothstep = 1.0 + 1.5 * s * s * (3.0 - 2.0 * s);
            assert!(
                (neumann.value(x, 0.0) - smoothstep).abs() < 1e-11,
                "x = {x}"
            );
            let parabola = 1.5 * 4.0 * s * (1.0 - s);
            assert!((dirichlet.value(x, 0.0) - parabola).abs() < 1e-8, "x = {x}");
        }
        // The mean of the smoothstep is offset + amplitude / 2 at every time without decay.
        assert!((neumann.total(3.0) / 2.0 - 1.75).abs() < 1e-14);
    }

    #[test]
    fn the_series_solve_the_equation_and_their_derivatives_are_exact() {
        let series = HeatSeries::zero_flux_smoothstep(1.0, 0.05, 0.2, 1.0, 1.0);
        let (x, t, h) = (0.3, 1.5, 1e-4);
        let u_t = (series.value(x, t + h) - series.value(x, t - h)) / (2.0 * h);
        let u_xx =
            (series.value(x + h, t) - 2.0 * series.value(x, t) + series.value(x - h, t)) / (h * h);
        assert!((u_t - (0.05 * u_xx - 0.2 * series.value(x, t))).abs() < 1e-6);
        let step = 1e-6;
        let mut plus = series.clone();
        plus.diffusivity += step;
        let mut minus = series.clone();
        minus.diffusivity -= step;
        let fd = (plus.value(x, t) - minus.value(x, t)) / (2.0 * step);
        assert!((fd - series.d_diffusivity(x, t)).abs() < 1e-8);
        let fd_average = (plus.average(0.1, 0.6, t) - minus.average(0.1, 0.6, t)) / (2.0 * step);
        assert!((fd_average - series.d_diffusivity_average(0.1, 0.6, t)).abs() < 1e-8);
    }

    #[test]
    fn the_manufactured_field_meets_its_source_and_the_robin_state_its_conditions() {
        let field = ManufacturedSmoothstep {
            length: 1.0,
            diffusivity: 0.05,
            decay_rate: 0.3,
            offset: 1.0,
            consumption: Consumption::MichaelisMenten { vmax: 0.5, km: 1.0 },
        };
        let (x, t, h) = (0.4, 0.7, 1e-4);
        let u_t = (field.value(x, t + h) - field.value(x, t - h)) / (2.0 * h);
        let u_xx =
            (field.value(x + h, t) - 2.0 * field.value(x, t) + field.value(x - h, t)) / (h * h);
        let u = field.value(x, t);
        let residual = u_t - 0.05 * u_xx + 0.5 * u / (1.0 + u) - field.source(x, t);
        assert!(residual.abs() < 1e-6, "{residual}");
        let (l, d, k, transfer, exterior) = (1.0, 0.05, 0.2, 0.3, 2.0);
        let u0 = robin_decay_steady_state(l, d, k, transfer, exterior, 0.0);
        let ux0 = (robin_decay_steady_state(l, d, k, transfer, exterior, h) - u0) / h;
        assert!((-d * ux0 - transfer * (exterior - u0)).abs() < 1e-4);
        let average = robin_decay_steady_state_average(l, d, k, transfer, exterior, 0.0, l);
        // At steady state the inflow balances the consumption: h (u_ext - u(0)) = k int u.
        assert!((transfer * (exterior - u0) - k * average * l).abs() < 1e-12);
    }
}
