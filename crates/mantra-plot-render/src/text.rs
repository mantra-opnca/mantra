//! The bundled font and its metrics. Layout measures text with the same font the rasterizer
//! draws it in, so a label fits where it was placed.

pub const REGULAR: &[u8] = include_bytes!("../fonts/DejaVuSans.ttf");
pub const BOLD: &[u8] = include_bytes!("../fonts/DejaVuSans-Bold.ttf");
pub const FAMILY: &str = "DejaVu Sans";

struct Metrics {
    units_per_em: f64,
    ascender: f64,
    descender: f64,
    advances: Vec<(char, f64)>,
    fallback: f64,
}

fn metrics(bytes: &[u8]) -> Metrics {
    let face = ttf_parser::Face::parse(bytes, 0).expect("the bundled font parses");
    let units_per_em = face.units_per_em() as f64;
    let advance = |c: char| {
        face.glyph_index(c)
            .and_then(|g| face.glyph_hor_advance(g))
            .map(|a| a as f64)
    };
    // The printable ASCII range and the glyphs MANTRA's labels use, cached once.
    let mut advances = Vec::new();
    for c in (' '..='~').chain("·−±µ°×≤≥–—…↑○△✕□◇●◆".chars()) {
        if let Some(a) = advance(c) {
            advances.push((c, a));
        }
    }
    let fallback = advance('M').unwrap_or(units_per_em * 0.6);
    Metrics {
        units_per_em,
        ascender: face.ascender() as f64,
        descender: face.descender() as f64,
        advances,
        fallback,
    }
}

fn regular() -> &'static Metrics {
    static CELL: std::sync::OnceLock<Metrics> = std::sync::OnceLock::new();
    CELL.get_or_init(|| metrics(REGULAR))
}

fn bold() -> &'static Metrics {
    static CELL: std::sync::OnceLock<Metrics> = std::sync::OnceLock::new();
    CELL.get_or_init(|| metrics(BOLD))
}

/// The advance width of `text` at `size` CSS pixels.
pub fn width(text: &str, size: f64, heavy: bool) -> f64 {
    let m = if heavy { bold() } else { regular() };
    let units: f64 = text
        .chars()
        .map(|c| {
            m.advances
                .iter()
                .find(|(k, _)| *k == c)
                .map(|(_, a)| *a)
                .unwrap_or(m.fallback)
        })
        .sum();
    units * size / m.units_per_em
}

/// The ascent above the baseline at `size`.
pub fn ascent(size: f64) -> f64 {
    let m = regular();
    m.ascender * size / m.units_per_em
}

/// The descent below the baseline at `size` (positive).
pub fn descent(size: f64) -> f64 {
    let m = regular();
    -m.descender * size / m.units_per_em
}

/// `text` broken at spaces into lines no wider than `limit`. A word longer than the limit is
/// broken too, after a `_`, `[`, `,` or `.` where one falls in the line, else between characters:
/// nothing is cut.
pub fn wrap(text: &str, size: f64, limit: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split(' ') {
        let candidate = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if width(&candidate, size, false) <= limit {
            line = candidate;
            continue;
        }
        if !line.is_empty() {
            lines.push(std::mem::take(&mut line));
        }
        let mut rest: Vec<char> = word.chars().collect();
        while width(&rest.iter().collect::<String>(), size, false) > limit && rest.len() > 1 {
            // The longest prefix that fits, ended at a break character where there is one.
            let mut fit = 1;
            while fit < rest.len()
                && width(&rest[..fit + 1].iter().collect::<String>(), size, false) <= limit
            {
                fit += 1;
            }
            let cut = rest[..fit]
                .iter()
                .rposition(|c| matches!(c, '_' | '[' | ',' | '.'))
                .map(|i| i + 1)
                .filter(|&i| i > 1)
                .unwrap_or(fit);
            lines.push(rest[..cut].iter().collect());
            rest = rest[cut..].to_vec();
        }
        line = rest.into_iter().collect();
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_word_breaks_at_an_underscore_and_nothing_is_cut() {
        let lines = wrap("parameter: omega_variance[ETA_CL]", 11.0, 90.0);
        assert!(lines.len() >= 3, "{lines:?}");
        assert_eq!(
            lines.concat().replace(' ', ""),
            "parameter:omega_variance[ETA_CL]"
        );
        assert!(
            lines.iter().all(|l| width(l, 11.0, false) <= 90.0),
            "{lines:?}"
        );
    }
}
