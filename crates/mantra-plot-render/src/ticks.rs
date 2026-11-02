//! Tick positions and labels for a continuous scale.

use mantra_plot_spec::Transform;

/// A step of 1, 2, 2.5 or 5 times a power of ten near `raw`.
fn nice_step(raw: f64) -> f64 {
    let power = libm::pow(10.0, libm::log10(raw).floor());
    let fraction = raw / power;
    let nice = if fraction < 1.5 {
        1.0
    } else if fraction < 2.25 {
        2.0
    } else if fraction < 3.5 {
        2.5
    } else if fraction < 7.5 {
        5.0
    } else {
        10.0
    };
    nice * power
}

/// Ticks inside `[lo, hi]` (data units) for about `target` intervals, with the step used.
pub fn linear(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
    if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
        return (vec![lo], 1.0);
    }
    let step = nice_step((hi - lo) / target.max(1) as f64);
    let first = (lo / step).ceil();
    let last = (hi / step).floor();
    let mut ticks = Vec::new();
    let mut k = first;
    while k <= last + 1e-9 && ticks.len() < 1000 {
        let v = k * step;
        // A tick at zero is exactly zero, never -0 or a rounding residue.
        ticks.push(if v.abs() < step * 1e-9 { 0.0 } else { v });
        k += 1.0;
    }
    (ticks, step)
}

/// Ticks for a log10 scale over `[lo, hi]` in data units (both positive): the powers of ten,
/// with 2 and 5 between them when the range spans fewer than two decades.
pub fn log10(lo: f64, hi: f64) -> Vec<f64> {
    let (a, b) = (
        libm::log10(lo).floor() as i32,
        libm::log10(hi).ceil() as i32,
    );
    let decades = b - a;
    let span = libm::log10(hi / lo);
    let stride = ((decades as f64) / 6.0).ceil().max(1.0) as i32;
    let mut ticks = Vec::new();
    for e in a..=b {
        let base = 10f64.powi(e);
        if span < 2.0 {
            for m in [1.0, 2.0, 5.0] {
                ticks.push(m * base);
            }
        } else if (e - a) % stride == 0 {
            ticks.push(base);
        }
    }
    ticks.retain(|t| *t >= lo * (1.0 - 1e-9) && *t <= hi * (1.0 + 1e-9));
    if ticks.len() < 2 {
        let (t, _) = linear(lo, hi, 4);
        return t.into_iter().filter(|v| *v > 0.0).collect();
    }
    ticks
}

/// Ticks in data units for `transform` over the data range `[lo, hi]`, about `target` intervals.
pub fn ticks(transform: Transform, lo: f64, hi: f64, target: usize) -> Vec<f64> {
    match transform {
        Transform::Linear => linear(lo, hi, target).0,
        Transform::Log10 => log10(lo, hi),
        Transform::Sqrt => linear(lo.max(0.0), hi, target).0,
    }
}

/// A tick label: fixed notation with the step's decimals, scientific beyond `1e5` or below
/// `1e-3`.
pub fn label(value: f64, step: Option<f64>) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let magnitude = value.abs();
    if !(1e-3..1e5).contains(&magnitude) {
        let text = format!("{value:.1e}");
        return text.replace(".0e", "e");
    }
    let decimals = match step {
        Some(step) if step > 0.0 => {
            let mut d = 0usize;
            while d < 6
                && ((step * 10f64.powi(d as i32)).round() - step * 10f64.powi(d as i32)).abs()
                    > 1e-6
            {
                d += 1;
            }
            d
        }
        _ => {
            let mut d = 0usize;
            while d < 6
                && ((value * 10f64.powi(d as i32)).round() - value * 10f64.powi(d as i32)).abs()
                    > 1e-9 * magnitude.max(1.0)
            {
                d += 1;
            }
            d
        }
    };
    format!("{value:.decimals$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_ticks_are_nice_and_cover_the_range() {
        let (t, step) = linear(0.0, 288.0, 5);
        assert_eq!(step, 50.0);
        assert_eq!(t, [0.0, 50.0, 100.0, 150.0, 200.0, 250.0]);
        let (t, step) = linear(-2.3, 3.1, 5);
        assert_eq!(step, 1.0);
        assert_eq!(t.first(), Some(&-2.0));
        assert_eq!(linear(0.1, 0.35, 5).1, 0.05);
        assert_eq!(label(0.15000000000000002, Some(0.05)), "0.15");
        assert_eq!(label(250.0, Some(50.0)), "250");
        assert_eq!(label(2.5e-5, None), "2.5e-5");
        assert_eq!(label(1e6, None), "1e6");
    }

    #[test]
    fn log_ticks_are_decades_or_one_two_five() {
        assert_eq!(log10(1e-8, 1e2), [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0]);
        assert_eq!(log10(1.0, 20.0), [1.0, 2.0, 5.0, 10.0, 20.0]);
    }
}
