//! Reading a document without losing what it says.
//!
//! serde_json reads an integer outside 64 bits as a double and keeps the last of two equal keys;
//! both lose what the bytes said without a word. Before the value is parsed, this scanner walks
//! the bytes once and refuses an integer no 64-bit integer holds (`integer_out_of_range`), a number
//! no double holds (`number_out_of_range`) and a repeated object key (`duplicate_key`), each at its
//! pointer. A decimal that a double holds only approximately is a notice (`number_not_exact`):
//! every MANTRA reader reads it as that double, so the document is the same to them, and the
//! notice says the text was not.

use crate::diagnostic::{Diagnostic, Layer};
use crate::pointer;
use serde_json::Value;
use std::collections::BTreeSet;

/// The parsed value and the notices, or every refusal found.
pub fn parse(bytes: &[u8]) -> Result<(Value, Vec<Diagnostic>), Vec<Diagnostic>> {
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            return Err(vec![Diagnostic::error(
                "not_utf8",
                Layer::ParseSchema,
                "",
                format!("the document is not UTF-8: {error}"),
            )])
        }
    };
    let mut scanner = Scanner {
        bytes: text.as_bytes(),
        at: 0,
        findings: Vec::new(),
    };
    let structural = scanner.document("");
    if let Err(message) = structural {
        // serde_json's own message carries the line and column.
        let message = serde_json::from_str::<Value>(text)
            .err()
            .map(|e| e.to_string())
            .unwrap_or(message);
        return Err(vec![Diagnostic::error(
            "json_syntax",
            Layer::ParseSchema,
            "",
            format!("not JSON: {message}"),
        )]);
    }
    if scanner.findings.iter().any(Diagnostic::is_error) {
        return Err(scanner.findings);
    }
    let value: Value = serde_json::from_str(text).map_err(|e| {
        vec![Diagnostic::error(
            "json_syntax",
            Layer::ParseSchema,
            "",
            format!("not JSON: {e}"),
        )]
    })?;
    Ok((value, scanner.findings))
}

struct Scanner<'a> {
    bytes: &'a [u8],
    at: usize,
    findings: Vec<Diagnostic>,
}

impl Scanner<'_> {
    fn document(&mut self, pointer: &str) -> Result<(), String> {
        self.whitespace();
        self.value(pointer)?;
        self.whitespace();
        if self.at != self.bytes.len() {
            return Err(format!("trailing characters at byte {}", self.at));
        }
        Ok(())
    }

    fn whitespace(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn value(&mut self, pointer: &str) -> Result<(), String> {
        match self.bytes.get(self.at) {
            Some(b'{') => self.object(pointer),
            Some(b'[') => self.array(pointer),
            Some(b'"') => self.string().map(|_| ()),
            Some(b't') => self.literal(b"true"),
            Some(b'f') => self.literal(b"false"),
            Some(b'n') => self.literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.number(pointer),
            Some(other) => Err(format!(
                "unexpected {:?} at byte {}",
                *other as char, self.at
            )),
            None => Err("unexpected end of input".into()),
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), String> {
        if self.bytes[self.at..].starts_with(word) {
            self.at += word.len();
            Ok(())
        } else {
            Err(format!("invalid literal at byte {}", self.at))
        }
    }

    fn object(&mut self, pointer: &str) -> Result<(), String> {
        self.at += 1;
        let mut seen = BTreeSet::new();
        self.whitespace();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(());
        }
        loop {
            self.whitespace();
            if self.bytes.get(self.at) != Some(&b'"') {
                return Err(format!("expected a key at byte {}", self.at));
            }
            let key = self.string()?;
            let child = pointer::child(pointer, &key);
            if !seen.insert(key.clone()) {
                self.findings.push(
                    Diagnostic::error(
                        "duplicate_key",
                        Layer::ParseSchema,
                        &child,
                        format!("the key {key:?} appears more than once; a reader would keep only the last"),
                    )
                    .with_repair("keep one entry for the key"),
                );
            }
            self.whitespace();
            if self.bytes.get(self.at) != Some(&b':') {
                return Err(format!("expected ':' at byte {}", self.at));
            }
            self.at += 1;
            self.whitespace();
            self.value(&child)?;
            self.whitespace();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(());
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.at)),
            }
        }
    }

    fn array(&mut self, pointer: &str) -> Result<(), String> {
        self.at += 1;
        self.whitespace();
        if self.bytes.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok(());
        }
        let mut index = 0usize;
        loop {
            self.whitespace();
            self.value(&format!("{pointer}/{index}"))?;
            index += 1;
            self.whitespace();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(());
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.at)),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        let start = self.at;
        self.at += 1;
        loop {
            match self.bytes.get(self.at) {
                Some(b'"') => {
                    self.at += 1;
                    break;
                }
                Some(b'\\') => self.at += 2,
                Some(_) => self.at += 1,
                None => return Err("unterminated string".into()),
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.at]).map_err(|e| e.to_string())?;
        serde_json::from_str::<String>(raw).map_err(|e| e.to_string())
    }

    fn number(&mut self, pointer: &str) -> Result<(), String> {
        let start = self.at;
        while matches!(
            self.bytes.get(self.at),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.at += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.at]).map_err(|e| e.to_string())?;
        if let Some(finding) = number_finding(text, pointer) {
            self.findings.push(finding);
        }
        Ok(())
    }
}

/// The refusal or notice a number literal earns, if any.
pub fn number_finding(text: &str, pointer: &str) -> Option<Diagnostic> {
    let integer = !text.contains(['.', 'e', 'E']);
    if integer {
        if text.parse::<i64>().is_ok() || text.parse::<u64>().is_ok() {
            return None;
        }
        return Some(
            Diagnostic::error(
                "integer_out_of_range",
                Layer::ParseSchema,
                pointer,
                format!(
                    "the integer {text} is outside the 64-bit range every reader holds exactly"
                ),
            )
            .with_repair(
                "write it as a string where the contract allows one, or use a smaller value",
            ),
        );
    }
    let value: f64 = text.parse().ok()?;
    if !value.is_finite() {
        return Some(Diagnostic::error(
            "number_out_of_range",
            Layer::ParseSchema,
            pointer,
            format!("the number {text} is outside the range of a double"),
        ));
    }
    if decimal_digits(text) != decimal_digits(&format!("{value:e}")) {
        return Some(Diagnostic::notice(
            "number_not_exact",
            Layer::ParseSchema,
            pointer,
            format!(
                "{text} is read as the nearest double, {}; the text says more than a double holds",
                serde_json::Number::from_f64(value).map_or(text.to_string(), |n| n.to_string())
            ),
        ));
    }
    None
}

/// The significant digits and decimal exponent a number literal states, normalized so `1.50e1`
/// and `15` agree.
fn decimal_digits(text: &str) -> (bool, String, i64) {
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (mantissa, exponent) = match unsigned.find(['e', 'E']) {
        Some(at) => (
            &unsigned[..at],
            unsigned[at + 1..].parse::<i64>().unwrap_or(0),
        ),
        None => (unsigned, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let leading = digits.len() - digits.trim_start_matches('0').len();
    let significant = digits.trim_start_matches('0').trim_end_matches('0');
    if significant.is_empty() {
        return (false, String::new(), 0);
    }
    // The position of the first significant digit relative to the decimal point.
    let point = whole.len() as i64 - leading as i64 + exponent;
    (negative, significant.to_string(), point)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(bytes: &str) -> Vec<(String, String)> {
        match parse(bytes.as_bytes()) {
            Ok((_, notices)) => notices
                .into_iter()
                .map(|d| (d.code, d.instance_pointer))
                .collect(),
            Err(errors) => errors
                .into_iter()
                .map(|d| (d.code, d.instance_pointer))
                .collect(),
        }
    }

    #[test]
    fn refuses_a_repeated_key_at_its_pointer() {
        assert_eq!(
            codes(r#"{"a": {"b~/": 1, "b~/": 2}}"#),
            vec![("duplicate_key".into(), "/a/b~0~1".into())]
        );
    }

    #[test]
    fn refuses_integers_beyond_64_bits_and_keeps_those_within() {
        assert!(codes(r#"{"seed": 18446744073709551615, "n": -9223372036854775808}"#).is_empty());
        assert_eq!(
            codes(r#"{"seed": [1, 18446744073709551616]}"#),
            vec![("integer_out_of_range".into(), "/seed/1".into())]
        );
    }

    #[test]
    fn a_decimal_a_double_holds_is_exact_and_one_it_does_not_is_noticed() {
        assert!(codes("[0.1, 1.5e1, 15.0, 1e-7, 0.000]").is_empty());
        assert_eq!(
            codes("[0.10000000000000000001]"),
            vec![("number_not_exact".into(), "/0".into())]
        );
        assert_eq!(
            codes("[1e400]"),
            vec![("number_out_of_range".into(), "/0".into())]
        );
    }

    #[test]
    fn syntax_errors_carry_serde_json_position() {
        let found = parse(b"{\"a\": }").unwrap_err();
        assert_eq!(found[0].code, "json_syntax");
        assert!(found[0].message.contains("line 1"));
    }
}
