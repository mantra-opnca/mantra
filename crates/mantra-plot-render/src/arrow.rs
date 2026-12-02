//! The one arrow construction (issue #363, `arrow_v1`): a vector's tail and tip on the page from
//! its anchor and its pixel vector, the shaft and head built from those two points, and whether
//! the panel shows it. Pure geometry in pixels; what the vector is, and how long it is drawn, is
//! decided before this.

use mantra_plot_spec::{GlyphDisplay, VectorAnchor};

/// An arrow shorter than this many pixels is not drawn: at the scene's two decimals its ends
/// would be one point.
pub(crate) const SHORTEST_DRAWN: f64 = 0.01;

/// The head's width as a share of its length.
pub(crate) const HEAD_ASPECT: f64 = 0.7;

/// The tail and tip of a pixel vector `p` whose `anchor` point sits at `base`.
pub(crate) fn ends(base: (f64, f64), p: (f64, f64), anchor: VectorAnchor) -> [(f64, f64); 2] {
    let back = match anchor {
        VectorAnchor::Tail => 0.0,
        VectorAnchor::Middle => 0.5,
        VectorAnchor::Tip => 1.0,
    };
    let tail = (base.0 - back * p.0, base.1 - back * p.1);
    [tail, (tail.0 + p.0, tail.1 + p.1)]
}

/// The shaft and head of one arrow.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Arrow {
    /// From the tail to the head's base (to the tip without a head); absent where the arrow is
    /// no longer than its head.
    pub shaft: Option<[(f64, f64); 2]>,
    /// The tip, then the two corners of the base.
    pub head: Option<[(f64, f64); 3]>,
}

/// `arrow_v1`: a straight shaft and, with a head, an isosceles triangle whose apex is the tip,
/// `head_px` long and [`HEAD_ASPECT`] of that wide. An arrow shorter than its head is the head
/// alone at the arrow's own length.
pub(crate) fn arrow_v1(tail: (f64, f64), tip: (f64, f64), head_px: f64, headed: bool) -> Arrow {
    let (dx, dy) = (tip.0 - tail.0, tip.1 - tail.1);
    let length = (dx * dx + dy * dy).sqrt();
    if !headed || head_px <= 0.0 || length <= 0.0 {
        return Arrow {
            shaft: Some([tail, tip]),
            head: None,
        };
    }
    let (ex, ey) = (dx / length, dy / length);
    let h = head_px.min(length);
    let base = (tip.0 - h * ex, tip.1 - h * ey);
    let half = 0.5 * HEAD_ASPECT * h;
    let (nx, ny) = (-ey * half, ex * half);
    Arrow {
        shaft: (length > head_px).then_some([tail, base]),
        head: Some([tip, (base.0 + nx, base.1 + ny), (base.0 - nx, base.1 - ny)]),
    }
}

/// Whether the segment from `a` to `b` is inside the rectangle (`x`, `y`, `w`, `h`), cut by its
/// edge, or wholly outside it (Liang-Barsky).
pub(crate) fn view(a: (f64, f64), b: (f64, f64), rect: (f64, f64, f64, f64)) -> GlyphDisplay {
    let (x0, y0, x1, y1) = (rect.0, rect.1, rect.0 + rect.2, rect.1 + rect.3);
    let inside = |p: (f64, f64)| p.0 >= x0 && p.0 <= x1 && p.1 >= y0 && p.1 <= y1;
    if inside(a) && inside(b) {
        return GlyphDisplay::Drawn;
    }
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    for (p, q) in [
        (-dx, a.0 - x0),
        (dx, x1 - a.0),
        (-dy, a.1 - y0),
        (dy, y1 - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return GlyphDisplay::OutsideView;
            }
        } else if p < 0.0 {
            enter = enter.max(q / p);
        } else {
            leave = leave.min(q / p);
        }
    }
    if enter <= leave {
        GlyphDisplay::Clipped
    } else {
        GlyphDisplay::OutsideView
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: (f64, f64), b: (f64, f64)) {
        assert!(
            (a.0 - b.0).abs() < 1e-12 && (a.1 - b.1).abs() < 1e-12,
            "{a:?} vs {b:?}"
        );
    }

    #[test]
    fn the_anchor_is_the_tail_the_middle_or_the_tip() {
        let (base, p) = ((10.0, 20.0), (6.0, -8.0));
        assert_eq!(
            ends(base, p, VectorAnchor::Tail),
            [(10.0, 20.0), (16.0, 12.0)]
        );
        assert_eq!(
            ends(base, p, VectorAnchor::Middle),
            [(7.0, 24.0), (13.0, 16.0)]
        );
        assert_eq!(
            ends(base, p, VectorAnchor::Tip),
            [(4.0, 28.0), (10.0, 20.0)]
        );
    }

    #[test]
    fn the_head_is_an_isosceles_triangle_at_the_tip_and_the_shaft_ends_at_its_base() {
        // A 3-4-5 direction, 50 px long, with a 10 px head.
        let arrow = arrow_v1((0.0, 0.0), (30.0, 40.0), 10.0, true);
        let [tail, base] = arrow.shaft.unwrap();
        close(tail, (0.0, 0.0));
        close(base, (24.0, 32.0));
        let [tip, left, right] = arrow.head.unwrap();
        close(tip, (30.0, 40.0));
        // Half the base is 3.5 px along the normal (-0.8, 0.6).
        close(left, (24.0 - 2.8, 32.0 + 2.1));
        close(right, (24.0 + 2.8, 32.0 - 2.1));
    }

    #[test]
    fn an_arrow_shorter_than_its_head_is_the_head_alone_at_its_own_length() {
        let arrow = arrow_v1((0.0, 0.0), (4.0, 0.0), 10.0, true);
        assert_eq!(arrow.shaft, None);
        let [tip, left, right] = arrow.head.unwrap();
        close(tip, (4.0, 0.0));
        close(left, (0.0, 1.4));
        close(right, (0.0, -1.4));
    }

    #[test]
    fn a_headless_axis_and_a_zero_head_are_a_shaft_alone() {
        for (head_px, headed) in [(10.0, false), (0.0, true)] {
            let arrow = arrow_v1((1.0, 2.0), (3.0, 2.0), head_px, headed);
            assert_eq!(arrow.shaft, Some([(1.0, 2.0), (3.0, 2.0)]));
            assert_eq!(arrow.head, None);
        }
        // No direction, no head.
        assert_eq!(arrow_v1((1.0, 1.0), (1.0, 1.0), 5.0, true).head, None);
    }

    #[test]
    fn a_segment_is_inside_cut_by_the_edge_or_outside() {
        let rect = (0.0, 0.0, 10.0, 10.0);
        assert_eq!(view((1.0, 1.0), (9.0, 9.0), rect), GlyphDisplay::Drawn);
        assert_eq!(view((5.0, 5.0), (15.0, 5.0), rect), GlyphDisplay::Clipped);
        // Both ends outside, the middle inside.
        assert_eq!(view((-5.0, 5.0), (15.0, 5.0), rect), GlyphDisplay::Clipped);
        assert_eq!(
            view((-5.0, -1.0), (15.0, -1.0), rect),
            GlyphDisplay::OutsideView
        );
        // Past a corner without touching it.
        assert_eq!(
            view((12.0, 9.0), (9.0, 12.0), rect),
            GlyphDisplay::OutsideView
        );
        // Vertical, left of the panel.
        assert_eq!(
            view((-1.0, 2.0), (-1.0, 8.0), rect),
            GlyphDisplay::OutsideView
        );
    }
}
