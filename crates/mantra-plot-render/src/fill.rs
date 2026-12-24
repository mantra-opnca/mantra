//! The `fill` aesthetic: a row's colour from the figure's fill scale. Continuous values go
//! through the theme's sequential or diverging palette over the declared limits or the data's
//! range (a diverging palette centred on its declared midpoint); categories take the qualitative
//! palette in level order.

use mantra_plot_spec::theme::{parse_hex, Theme};
use mantra_plot_spec::{
    ColorScale, DataTable, Figure, Layer, NumberFormat, OutOfRange, PaletteKind, Transform,
};

pub struct Fills {
    scale: Option<ColorScale>,
    lo: f64,
    hi: f64,
    mid: Option<f64>,
    /// The transform the palette is read on, and the limits and midpoint on it.
    transform: Transform,
    tlo: f64,
    thi: f64,
    tmid: Option<f64>,
    out_of_range: Option<OutOfRange>,
    stops: Vec<[u8; 3]>,
    qualitative: Vec<String>,
    /// How the colour bar's numbers are written: the scale's own format, or the theme's.
    numbers: NumberFormat,
}

/// `colour` mixed a fraction `t` of the way toward `toward` (both `#rrggbb`); `colour` itself
/// where either is not one.
pub(crate) fn shade(colour: &str, toward: &str, t: f64) -> String {
    match (parse_hex(colour), parse_hex(toward)) {
        (Some(a), Some(b)) => hex(mix(a, b, t)),
        _ => colour.to_string(),
    }
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2])
}

fn mix(a: [u8; 3], b: [u8; 3], t: f64) -> [u8; 3] {
    let channel = |i: usize| {
        (a[i] as f64 + (b[i] as f64 - a[i] as f64) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    [channel(0), channel(1), channel(2)]
}

impl Fills {
    pub fn new(figure: &Figure, theme: &Theme) -> Self {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for layer in &figure.layers {
            let (Some(name), Some(table)) = (
                &layer.mapping.fill,
                layer.table.as_ref().and_then(|t| figure.table(t)),
            ) else {
                continue;
            };
            if let Some(column) = table.column(name) {
                for row in 0..table.rows() {
                    if let Some(v) = column.values.number_at(row) {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
        }
        let (palette, mid, transform, out_of_range) = match &figure.fill {
            Some(ColorScale::Continuous {
                palette,
                limits,
                midpoint,
                transform,
                out_of_range,
                ..
            }) => {
                if let Some([a, b]) = limits {
                    lo = *a;
                    hi = *b;
                }
                (
                    match palette {
                        PaletteKind::Sequential => &theme.palette.sequential,
                        PaletteKind::Diverging => &theme.palette.diverging,
                    },
                    *midpoint,
                    *transform,
                    *out_of_range,
                )
            }
            _ => (&theme.palette.sequential, None, Transform::Linear, None),
        };
        let on = |v: f64| transform.apply(v).unwrap_or(f64::NAN);
        Self {
            scale: figure.fill.clone(),
            lo,
            hi,
            mid,
            transform,
            tlo: on(lo),
            thi: on(hi),
            tmid: mid.map(on),
            out_of_range,
            stops: palette.iter().filter_map(|c| parse_hex(c)).collect(),
            qualitative: theme.palette.qualitative.clone(),
            numbers: figure
                .fill
                .as_ref()
                .and_then(ColorScale::numbers)
                .unwrap_or(&theme.numbers)
                .clone(),
        }
    }

    /// The palette's stops as positions in [0, 1]: where the colour's piecewise-linear course
    /// bends.
    pub fn stop_positions(&self) -> Vec<f64> {
        let n = self.stops.len();
        if n < 2 {
            return Vec::new();
        }
        (0..n).map(|k| k as f64 / (n - 1) as f64).collect()
    }

    /// The transformed value at position `t` of the palette: the inverse of [`Self::position`] on
    /// the transformed scale.
    pub fn transformed_at(&self, t: f64) -> f64 {
        let (lo, hi) = (self.tlo, self.thi);
        match self.tmid {
            Some(m) if m > lo && m < hi => {
                if t < 0.5 {
                    lo + (m - lo) * t / 0.5
                } else {
                    m + (hi - m) * (t - 0.5) / 0.5
                }
            }
            _ => lo + (hi - lo) * t,
        }
    }

    /// The scale's transform.
    pub fn transform(&self) -> Transform {
        self.transform
    }

    /// The transformed limits and midpoint.
    pub fn transformed_range(&self) -> (f64, Option<f64>, f64) {
        (self.tlo, self.tmid, self.thi)
    }

    /// The declared out-of-range rule.
    pub fn out_of_range(&self) -> Option<OutOfRange> {
        self.out_of_range
    }

    /// Whether a value is outside the limits under a `clip` rule: it is left unfilled.
    pub fn clips(&self, v: f64) -> bool {
        self.out_of_range == Some(OutOfRange::Clip) && !(v >= self.lo && v <= self.hi)
    }

    /// Whether a row's mapped value is clipped (see [`Self::clips`]).
    pub fn row_clipped(&self, table: &DataTable, layer: &Layer, row: usize) -> bool {
        let Some(column) = layer.mapping.fill.as_ref().and_then(|f| table.column(f)) else {
            return false;
        };
        matches!(self.scale, Some(ColorScale::Continuous { .. }))
            && column.values.number_at(row).is_some_and(|v| self.clips(v))
    }

    /// The colour of a transformed value `w` (clamped to the palette's ends).
    pub fn transformed_color(&self, w: f64) -> String {
        self.at(self.position_transformed(w))
    }

    fn position_transformed(&self, v: f64) -> f64 {
        let (lo, hi, mid) = (self.tlo, self.thi, self.tmid);
        if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
            return 0.5;
        }
        match mid {
            Some(m) if m > lo && m < hi => {
                if v < m {
                    0.5 * (v - lo) / (m - lo)
                } else {
                    0.5 + 0.5 * (v - m) / (hi - m)
                }
            }
            _ => (v - lo) / (hi - lo),
        }
    }

    /// The colour at position `t` in [0, 1] of the continuous palette.
    pub fn at(&self, t: f64) -> String {
        let t = t.clamp(0.0, 1.0);
        let n = self.stops.len();
        if n == 1 {
            return hex(self.stops[0]);
        }
        let x = t * (n - 1) as f64;
        let i = (x.floor() as usize).min(n - 2);
        hex(mix(self.stops[i], self.stops[i + 1], x - i as f64))
    }

    /// Where a value falls on the continuous palette (on its transformed scale).
    pub fn position(&self, v: f64) -> f64 {
        self.position_transformed(self.transform.apply(v).unwrap_or(f64::NAN))
    }

    /// A row's fill colour, where the layer maps a fill and the row has a value.
    pub fn color(&self, table: &DataTable, layer: &Layer, row: usize) -> Option<String> {
        let column = table.column(layer.mapping.fill.as_ref()?)?;
        match self.scale.as_ref()? {
            ColorScale::Continuous { .. } => column
                .values
                .number_at(row)
                .filter(|v| !self.clips(*v))
                .map(|v| self.at(self.position(v))),
            ColorScale::Discrete { levels, .. } => {
                let level = column.values.text_at(row)?;
                let i = levels.iter().position(|l| l == level)?;
                Some(self.level_color(i))
            }
        }
    }

    pub fn scale(&self) -> Option<&ColorScale> {
        self.scale.as_ref()
    }

    /// The continuous range the colour bar labels: low, middle (where declared), high.
    pub fn range(&self) -> Option<(f64, Option<f64>, f64)> {
        (self.lo.is_finite() && self.hi.is_finite()).then_some((self.lo, self.mid, self.hi))
    }

    /// How the colour bar's numbers are written.
    pub fn numbers(&self) -> &NumberFormat {
        &self.numbers
    }

    /// A category's colour: the qualitative palette from its second entry, the first being the
    /// ink that text and observations are drawn in.
    pub fn level_color(&self, i: usize) -> String {
        let n = self.qualitative.len();
        if n == 1 {
            return self.qualitative[0].clone();
        }
        self.qualitative[1 + i % (n - 1)].clone()
    }
}
