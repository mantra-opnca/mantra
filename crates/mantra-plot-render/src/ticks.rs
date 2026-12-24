//! Tick positions and labels for a continuous scale.

use mantra_plot_spec::{DigitRule, NumberFormat, Transform};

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

/// The decimals `value` needs: the fewest, up to six, at which it is itself to `tolerance`.
fn decimals_of(value: f64, tolerance: f64) -> usize {
    let off = |d: usize| {
        let scaled = value * 10f64.powi(d as i32);
        (scaled.round() - scaled).abs()
    };
    (0..6).find(|&d| off(d) <= tolerance).unwrap_or(6)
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
    format!("{value:.*}", step_decimals(value, step))
}

/// The decimals the default rule writes `value` with: the step's, or its own without one.
fn step_decimals(value: f64, step: Option<f64>) -> usize {
    match step {
        Some(step) if step > 0.0 => decimals_of(step, 1e-6),
        _ => decimals_of(value, 1e-9 * value.abs().max(1.0)),
    }
}

/// The labels of one axis's ticks or one colour bar's values, in order, as `format` writes them.
/// Where it would write two different values alike, every label takes the fewest more digits that
/// tell them apart.
pub fn labels(values: &[f64], step: Option<f64>, format: &NumberFormat) -> Vec<String> {
    if format.is_default() {
        return values.iter().map(|v| label(*v, step)).collect();
    }
    let written = |extra: usize| -> Vec<String> {
        values
            .iter()
            .map(|v| formatted(*v, step, format, extra))
            .collect()
    };
    let distinct = |texts: &[String]| {
        let mut seen = std::collections::BTreeMap::new();
        texts
            .iter()
            .zip(values)
            .all(|(text, value)| *seen.entry(text).or_insert(value) == value)
    };
    // Seventeen significant digits tell any two numbers apart.
    (0..=17)
        .map(written)
        .find(|texts| distinct(texts))
        .unwrap_or_else(|| written(17))
}

/// `value` as a declared format writes it, with `extra` digits more than it declares.
fn formatted(value: f64, step: Option<f64>, format: &NumberFormat, extra: usize) -> String {
    let magnitude = value.abs();
    let counted = format.digits.map(|d| (d.rule, d.count as usize + extra));
    let scientific = value != 0.0
        && (magnitude < format.scientific_below || magnitude >= format.scientific_from);
    let (mut number, exponent) = if scientific {
        let decimals = match counted {
            None => 1 + extra,
            Some((DigitRule::Fixed, n)) => n,
            Some((DigitRule::Significant, n)) => n.saturating_sub(1),
        };
        let text = format!("{value:.decimals$e}");
        let (mantissa, exponent) = text.split_once('e').expect("an exponent is written");
        (mantissa.to_string(), Some(exponent.to_string()))
    } else {
        let text = match counted {
            None if value == 0.0 && format.trailing_zeros.is_none() => "0".to_string(),
            None => format!("{value:.*}", step_decimals(value, step) + extra),
            Some((DigitRule::Fixed, n)) => format!("{value:.n$}"),
            Some((DigitRule::Significant, n)) => {
                // Rounded to its digits first, so 9.96 to two is 10 and 1234 is 1200.
                let digits = n.saturating_sub(1);
                let rounded = format!("{value:.digits$e}");
                let (_, exponent) = rounded.split_once('e').expect("an exponent is written");
                let exponent: i64 = exponent.parse().expect("the exponent is an integer");
                let decimals = (digits as i64 - exponent).max(0) as usize;
                let rounded: f64 = rounded.parse().expect("a written number is read back");
                format!("{rounded:.decimals$}")
            }
        };
        (text, None)
    };
    let keeps_zeros = format
        .trailing_zeros
        .unwrap_or(format.digits.is_some() || !scientific);
    if !keeps_zeros && number.contains('.') {
        number.truncate(number.trim_end_matches('0').trim_end_matches('.').len());
    }
    // A value rounded to zero is written as zero, not as minus zero.
    if !number.contains(|c: char| ('1'..='9').contains(&c)) {
        number = number.trim_start_matches('-').to_string();
    }
    if !format.thousands.is_empty() {
        number = grouped(&number, &format.thousands);
    }
    match exponent {
        Some(e) => format!("{number}e{e}"),
        None => number,
    }
}

/// A written number with `separator` between groups of three digits before its decimal point.
fn grouped(number: &str, separator: &str) -> String {
    let (sign, rest) = match number.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", number),
    };
    let (whole, decimals) = match rest.split_once('.') {
        Some((whole, decimals)) => (whole, format!(".{decimals}")),
        None => (rest, String::new()),
    };
    let mut out = String::from(sign);
    for (i, digit) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i).is_multiple_of(3) {
            out.push_str(separator);
        }
        out.push(digit);
    }
    out + &decimals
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

    fn format(json: &str) -> NumberFormat {
        let format: NumberFormat = serde_json::from_str(json).unwrap();
        assert_eq!(format.problems(), Vec::<String>::new(), "{json}");
        format
    }

    /// A format, the axis's values, its tick step and the labels expected.
    type Case = (
        &'static str,
        &'static [f64],
        Option<f64>,
        &'static [&'static str],
    );

    #[test]
    fn a_declared_format_says_the_digits_the_notation_the_zeros_and_the_groups() {
        let cases: [Case; 13] = [
            ("{}", &[0.0, 2.5, 5.0], Some(2.5), &["0", "2.5", "5.0"]),
            (
                r#"{"trailing_zeros": true}"#,
                &[0.0, 2.5, 5.0],
                Some(2.5),
                &["0.0", "2.5", "5.0"],
            ),
            (
                r#"{"trailing_zeros": false}"#,
                &[0.0, 2.5, 5.0],
                Some(2.5),
                &["0", "2.5", "5"],
            ),
            (
                r#"{"digits": {"rule": "fixed", "count": 2}}"#,
                &[0.0, 2.5, 1e6],
                None,
                &["0.00", "2.50", "1.00e6"],
            ),
            (
                r#"{"digits": {"rule": "fixed", "count": 0}}"#,
                &[10.0, 20.0],
                None,
                &["10", "20"],
            ),
            // Zeros before the point are never taken for trailing decimals.
            (
                r#"{"digits": {"rule": "fixed", "count": 0}, "trailing_zeros": false}"#,
                &[10.0, 200.0],
                None,
                &["10", "200"],
            ),
            (
                r#"{"digits": {"rule": "significant", "count": 2}}"#,
                &[0.0123, 9.96, 1234.0],
                None,
                &["0.012", "10", "1200"],
            ),
            (
                r#"{"digits": {"rule": "significant", "count": 3}, "trailing_zeros": false}"#,
                &[0.5, 25.0, 1.25],
                None,
                &["0.5", "25", "1.25"],
            ),
            (
                r#"{"scientific_from": 1e300, "thousands": ","}"#,
                &[-1234567.5, 999.0, 1000.0],
                None,
                &["-1,234,567.5", "999", "1,000"],
            ),
            (
                r#"{"scientific_from": 1000}"#,
                &[500.0, 1000.0, 1500.0],
                Some(500.0),
                &["500", "1e3", "1.5e3"],
            ),
            (
                r#"{"scientific_below": 0}"#,
                &[1e-5, 2e-5],
                Some(1e-5),
                &["0.00001", "0.00002"],
            ),
            (
                r#"{"scientific_below": 0.1}"#,
                &[0.0, 0.05, 0.1],
                Some(0.05),
                &["0", "5e-2", "0.10"],
            ),
            (
                r#"{"digits": {"rule": "fixed", "count": 1}}"#,
                &[-0.01, 4.0],
                None,
                &["0.0", "4.0"],
            ),
        ];
        for (json, values, step, expected) in cases {
            assert_eq!(labels(values, step, &format(json)), expected, "{json}");
        }
    }

    #[test]
    fn two_values_of_one_axis_never_get_one_label() {
        let whole = format(r#"{"digits": {"rule": "fixed", "count": 0}}"#);
        // Every label takes the digit that tells 2 from 2.5, not those two alone.
        assert_eq!(
            labels(&[2.0, 2.5, 3.0], None, &whole),
            ["2.0", "2.5", "3.0"]
        );
        assert_eq!(labels(&[2.0, 3.0], None, &whole), ["2", "3"]);
        let one = format(r#"{"digits": {"rule": "significant", "count": 1}}"#);
        assert_eq!(labels(&[110.0, 120.0], None, &one), ["110", "120"]);
        assert_eq!(labels(&[1.10e6, 1.14e6], None, &one), ["1.10e6", "1.14e6"]);
        // The default rule's six decimals are not enough here.
        let plain = format(r#"{"scientific_below": 0}"#);
        assert_eq!(
            labels(&[1e-8, 2e-8], Some(1e-8), &plain),
            ["0.00000001", "0.00000002"]
        );
        // One value written twice is one label twice, not a collision.
        assert_eq!(labels(&[2.0, 2.0], None, &whole), ["2", "2"]);
    }

    #[test]
    fn log_ticks_are_decades_or_one_two_five() {
        assert_eq!(log10(1e-8, 1e2), [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0]);
        assert_eq!(log10(1.0, 20.0), [1.0, 2.0, 5.0, 10.0, 20.0]);
    }
}
