//! Checkpoints of an interrupted run (issues #50, #304): a value written whole under a name, by
//! [`write_file_atomically`], in a directory keyed by the request's hash, so a run of the same
//! request resumes from what an earlier one finished and never reads a half-written record.
//!
//! A value comes back with the bits it was stored with: `serde_json`'s parser returns some floats
//! one unit in the last place off unless its `float_roundtrip` feature is on, which only the builds
//! that link `jsonschema` get by feature unification. So every float of the stored value is written
//! as its bit pattern (`{"$f64": bits}`) and restored from it, whatever the build. A
//! non-finite float has no JSON number, as in any MANTRA output, and is stored as `null`. A
//! caller holding its own floats can store them as [`bits`] too.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Number, Value};

use crate::atomic::write_file_atomically;

/// The key a stored float's bit pattern is written under.
const FLOAT_BITS: &str = "$f64";

/// Every float of `value` as `{"$f64": bits}`.
fn encode(value: Value) -> Value {
    match value {
        Value::Number(number) if number.is_f64() => {
            let bits = number.as_f64().map_or(0, f64::to_bits);
            let mut tagged = Map::new();
            tagged.insert(FLOAT_BITS.into(), Value::from(bits));
            Value::Object(tagged)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(encode).collect()),
        Value::Object(fields) => {
            Value::Object(fields.into_iter().map(|(k, v)| (k, encode(v))).collect())
        }
        other => other,
    }
}

/// [`encode`] undone.
fn decode(value: Value) -> io::Result<Value> {
    match value {
        Value::Object(fields) if fields.len() == 1 && fields.contains_key(FLOAT_BITS) => {
            let bits = fields[FLOAT_BITS].as_u64().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "a float's bits are not a u64")
            })?;
            Ok(Number::from_f64(f64::from_bits(bits)).map_or(Value::Null, Value::Number))
        }
        Value::Array(items) => items
            .into_iter()
            .map(decode)
            .collect::<io::Result<_>>()
            .map(Value::Array),
        Value::Object(fields) => fields
            .into_iter()
            .map(|(k, v)| decode(v).map(|v| (k, v)))
            .collect::<io::Result<Map<_, _>>>()
            .map(Value::Object),
        other => Ok(other),
    }
}

#[derive(Debug, Clone)]
pub struct Checkpoint {
    dir: PathBuf,
}

impl Checkpoint {
    /// Checkpoints under `dir/<request_hash>/`.
    pub fn new(dir: impl Into<PathBuf>, request_hash: &str) -> io::Result<Self> {
        let dir = dir.into().join(request_hash);
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Where the checkpoint `name` lives; a `/` in a name is a subdirectory.
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{}.json", name.replace(':', "_")))
    }

    /// The checkpoint `name`, where one was written. A record that does not read as a `T` is an
    /// `InvalidData` error naming its file.
    pub fn load<T: DeserializeOwned>(&self, name: &str) -> io::Result<Option<T>> {
        let path = self.path(name);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        let invalid = |error: String| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}: {error}", path.display()),
            )
        };
        let stored: Value =
            serde_json::from_slice(&bytes).map_err(|error| invalid(error.to_string()))?;
        let value = decode(stored).map_err(|error| invalid(error.to_string()))?;
        serde_json::from_value(value)
            .map(Some)
            .map_err(|error| invalid(error.to_string()))
    }

    /// Writes `value` as the checkpoint `name`, whole or not at all, every float as its bits.
    pub fn store<T: Serialize>(&self, name: &str, value: &T) -> io::Result<()> {
        let value = serde_json::to_value(value).map_err(io::Error::other)?;
        let bytes = serde_json::to_vec(&encode(value)).map_err(io::Error::other)?;
        write_file_atomically(&self.path(name), &bytes)
    }
}

/// Each float's bit pattern, for a checkpoint that must restore it exactly.
pub fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The floats [`bits`] stored.
pub fn floats(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|b| f64::from_bits(*b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A float `serde_json`'s parser returns one unit in the last place off without
    /// `float_roundtrip` (on in this test only where the build links `jsonschema`).
    const UNPARSED: u64 = 0x305f_050c_368d_cc74;

    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Record {
        count: u64,
        value: f64,
        nested: Vec<Option<(f64, String)>>,
        missing: Option<f64>,
    }

    #[test]
    fn a_checkpoint_returns_every_float_with_the_bits_it_was_stored_with() {
        let root = std::env::temp_dir().join(format!("mantra-checkpoint-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let checkpoint = Checkpoint::new(&root, "abc").unwrap();
        assert_eq!(checkpoint.dir(), root.join("abc"));
        assert_eq!(checkpoint.load::<Record>("missing").unwrap(), None);
        let unparsed = f64::from_bits(UNPARSED);
        let record = Record {
            count: u64::MAX,
            value: unparsed,
            nested: vec![Some((-0.0, "x".into())), None, Some((2.0, "y".into()))],
            missing: None,
        };
        checkpoint.store("run/a:b", &record).unwrap();
        assert!(root.join("abc/run/a_b.json").exists());
        let back: Record = checkpoint.load("run/a:b").unwrap().unwrap();
        assert_eq!(back, record);
        assert_eq!(back.value.to_bits(), UNPARSED);
        assert_eq!(
            back.nested[0].as_ref().unwrap().0.to_bits(),
            (-0.0f64).to_bits()
        );
        // A caller's own bit patterns, non-finite floats included.
        let values = [unparsed, -0.0, f64::INFINITY, f64::NAN];
        checkpoint.store("bits", &bits(&values)).unwrap();
        let back = floats(&checkpoint.load::<Vec<u64>>("bits").unwrap().unwrap());
        assert_eq!(bits(&back), bits(&values));
        fs::write(checkpoint.path("broken"), b"{").unwrap();
        let error = checkpoint.load::<Record>("broken").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("broken.json"), "{error}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_record_that_is_not_a_checkpoint_is_refused_by_its_file() {
        let root =
            std::env::temp_dir().join(format!("mantra-checkpoint-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let checkpoint = Checkpoint::new(&root, "abc").unwrap();
        // A float's bits that are not a u64.
        fs::write(checkpoint.path("bits"), br#"{"value": {"$f64": "x"}}"#).unwrap();
        let error = checkpoint.load::<serde_json::Value>("bits").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("not a u64"), "{error}");
        // JSON that reads, but not as the type asked for.
        checkpoint.store("count", &vec![1u64, 2]).unwrap();
        let error = checkpoint.load::<String>("count").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("count.json"), "{error}");
        // A name that is a directory is an I/O error, not an absent checkpoint.
        fs::create_dir_all(checkpoint.path("directory")).unwrap();
        assert!(checkpoint.load::<u64>("directory").is_err());
        let _ = fs::remove_dir_all(&root);
    }
}
