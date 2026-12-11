//! RFC 6901 JSON Pointers: parse, escape and address a document.
//!
//! A pointer is `""` (the whole document) or a sequence of `/token`s, each token with `~` written
//! `~0` and `/` written `~1`. An array index is a decimal with no leading zero; `-` names the
//! position after the last element and is accepted only where an insertion asks for it.

use serde_json::Value;
use std::fmt;

/// A malformed pointer or a pointer that addresses nothing, named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointerError {
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for PointerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for PointerError {}

fn error(code: &'static str, message: String) -> PointerError {
    PointerError { code, message }
}

/// The tokens of `pointer`, unescaped.
pub fn parse(pointer: &str) -> Result<Vec<String>, PointerError> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    let Some(rest) = pointer.strip_prefix('/') else {
        return Err(error(
            "pointer_syntax",
            format!("{pointer:?} is not a JSON Pointer: it must be empty or start with '/'"),
        ));
    };
    rest.split('/')
        .map(|token| unescape(token, pointer))
        .collect()
}

fn unescape(token: &str, pointer: &str) -> Result<String, PointerError> {
    let mut out = String::with_capacity(token.len());
    let mut chars = token.chars();
    while let Some(c) = chars.next() {
        if c == '~' {
            match chars.next() {
                Some('0') => out.push('~'),
                Some('1') => out.push('/'),
                other => {
                    return Err(error(
                        "pointer_escape",
                        format!(
                        "{pointer:?} has '~' followed by {}; write '~0' for '~' and '~1' for '/'",
                        other.map_or("nothing".to_string(), |c| format!("{c:?}"))
                    ),
                    ))
                }
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

/// One token escaped for a pointer.
pub fn escape(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

/// The pointer of `tokens`.
pub fn join<S: AsRef<str>>(tokens: &[S]) -> String {
    tokens
        .iter()
        .map(|token| format!("/{}", escape(token.as_ref())))
        .collect()
}

/// `pointer` extended by one token.
pub fn child(pointer: &str, token: &str) -> String {
    format!("{pointer}/{}", escape(token))
}

/// The parent pointer and last token, or `None` for the whole document.
pub fn split_last(pointer: &str) -> Result<Option<(String, String)>, PointerError> {
    let tokens = parse(pointer)?;
    Ok(tokens
        .split_last()
        .map(|(last, parent)| (join(parent), last.clone())))
}

/// An array index token: a decimal with no leading zero, below `len` (or equal to `len`, or `-`,
/// where `allow_end`).
pub fn array_index(token: &str, len: usize, allow_end: bool) -> Result<usize, PointerError> {
    if token == "-" {
        return if allow_end {
            Ok(len)
        } else {
            Err(error(
                "pointer_index",
                "'-' names the position after the last element, which holds no value".into(),
            ))
        };
    }
    let digits = !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit());
    if !digits || (token.len() > 1 && token.starts_with('0')) {
        return Err(error(
            "pointer_index",
            format!("{token:?} is not an array index (a decimal with no leading zero)"),
        ));
    }
    let index: usize = token.parse().map_err(|_| {
        error(
            "pointer_index",
            format!("{token:?} is too large to be an index"),
        )
    })?;
    let limit = if allow_end {
        len
    } else {
        len.saturating_sub(1)
    };
    if index > limit || (!allow_end && len == 0) {
        return Err(error(
            "pointer_index",
            format!("index {index} is outside an array of {len} element(s)"),
        ));
    }
    Ok(index)
}

/// The value `tokens` address in `value`, if any.
pub fn get<'a>(value: &'a Value, tokens: &[String]) -> Option<&'a Value> {
    let mut current = value;
    for token in tokens {
        current = match current {
            Value::Object(map) => map.get(token)?,
            Value::Array(items) => items.get(array_index(token, items.len(), false).ok()?)?,
            _ => return None,
        };
    }
    Some(current)
}

/// The value `tokens` address in `value`, mutably.
pub fn get_mut<'a>(value: &'a mut Value, tokens: &[String]) -> Option<&'a mut Value> {
    let mut current = value;
    for token in tokens {
        current = match current {
            Value::Object(map) => map.get_mut(token)?,
            Value::Array(items) => {
                let index = array_index(token, items.len(), false).ok()?;
                items.get_mut(index)?
            }
            _ => return None,
        };
    }
    Some(current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn escapes_round_trip_and_order_matters() {
        let tokens = parse("/a~1b/m~0n/~01").unwrap();
        assert_eq!(tokens, vec!["a/b", "m~n", "~1"]);
        assert_eq!(join(&tokens), "/a~1b/m~0n/~01");
        assert_eq!(escape("~/"), "~0~1");
        assert!(parse("/a~2").is_err());
        assert!(parse("/a~").is_err());
        assert!(parse("a").is_err());
        assert_eq!(parse("").unwrap(), Vec::<String>::new());
        assert_eq!(parse("/").unwrap(), vec![""]);
    }

    #[test]
    fn indices_refuse_leading_zeros_and_dash_unless_inserting() {
        assert_eq!(array_index("0", 2, false).unwrap(), 0);
        assert!(array_index("01", 2, false).is_err());
        assert!(array_index("2", 2, false).is_err());
        assert_eq!(array_index("2", 2, true).unwrap(), 2);
        assert_eq!(array_index("-", 2, true).unwrap(), 2);
        assert!(array_index("-", 2, false).is_err());
        assert!(array_index("0", 0, false).is_err());
        assert!(array_index("+1", 2, false).is_err());
    }

    #[test]
    fn addresses_escaped_keys() {
        let value = json!({"a/b": {"m~n": [10, 20]}});
        assert_eq!(
            get(&value, &parse("/a~1b/m~0n/1").unwrap()),
            Some(&json!(20))
        );
        assert_eq!(get(&value, &parse("/a~1b/m~0n/01").unwrap()), None);
    }
}
