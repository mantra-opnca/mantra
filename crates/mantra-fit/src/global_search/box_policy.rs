//! What happens to a sampled point outside the box (issue #306): mirrored into it, or redrawn.

/// Mirrors `x` into `[low, high]`: the triangle wave of period `2 (high - low)`, so a point any
/// distance outside lands inside.
pub fn reflect(x: f64, low: f64, high: f64) -> f64 {
    if (low..=high).contains(&x) {
        return x;
    }
    let width = high - low;
    let period = 2.0 * width;
    let mut offset = (x - low) % period;
    if offset < 0.0 {
        offset += period;
    }
    let reflected = if offset <= width {
        low + offset
    } else {
        high - (offset - width)
    };
    reflected.clamp(low, high)
}

/// Mirrors every coordinate of `point` into its box; returns whether any moved.
pub fn reflect_point(point: &mut [f64], low: &[f64], high: &[f64]) -> bool {
    let mut moved = false;
    for (j, x) in point.iter_mut().enumerate() {
        let reflected = reflect(*x, low[j], high[j]);
        if reflected != *x {
            moved = true;
            *x = reflected;
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_is_mirrored_by_the_box_side_it_crossed_however_far_out() {
        assert_eq!(reflect(0.5, 0.0, 1.0), 0.5);
        assert!((reflect(1.25, 0.0, 1.0) - 0.75).abs() < 1e-15);
        assert!((reflect(-0.25, 0.0, 1.0) - 0.25).abs() < 1e-15);
        // Two widths out on the high side: back at the low side's mirror.
        assert!((reflect(2.25, 0.0, 1.0) - 0.25).abs() < 1e-15);
        assert!((reflect(-1.75, 0.0, 1.0) - 0.25).abs() < 1e-15);
        assert!((reflect(3.0, -1.0, 1.0) - (-1.0)).abs() < 1e-15);
    }
}
