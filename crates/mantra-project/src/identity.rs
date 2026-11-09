//! The identity dimensions, kept separate: bytes, scientific fingerprints (which live in
//! `mantra-model` and `mantra-data` and are not redefined here), content-addressed manifest ids,
//! occurrence ids (jobs and attempts, `mantra-jobs`) and names (`refs.json` only).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::fmt;
use std::io::{Read, Write};

/// The buffer a streamed hash or copy moves at a time.
pub const COPY_BUFFER_BYTES: usize = 1 << 20;

/// Byte identity: the algorithm-qualified digest and length of exact stored content. The hex is
/// what `mantra_interop::bundle::compute_sha256` gives for the same bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Digest {
    /// Always `sha256` in this version.
    pub algorithm: String,
    pub hex: String,
    pub size_bytes: u64,
}

impl Digest {
    pub fn of_bytes(bytes: &[u8]) -> Self {
        Self {
            algorithm: "sha256".into(),
            hex: format!("{:x}", Sha256::digest(bytes)),
            size_bytes: bytes.len() as u64,
        }
    }

    /// The digest of everything `reader` yields, read a buffer at a time: a payload of any size
    /// is hashed in constant memory.
    pub fn of_reader(reader: impl Read) -> std::io::Result<Self> {
        Self::copy_hashing(reader, std::io::sink())
    }

    /// Copies `reader` to `writer` a buffer at a time and returns the digest of what was copied:
    /// one read of the source both moves and identifies it.
    pub fn copy_hashing(mut reader: impl Read, mut writer: impl Write) -> std::io::Result<Self> {
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
        let mut size_bytes = 0u64;
        loop {
            let read = match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            };
            hasher.update(&buffer[..read]);
            writer.write_all(&buffer[..read])?;
            size_bytes += read as u64;
        }
        Ok(Self {
            algorithm: "sha256".into(),
            hex: format!("{:x}", hasher.finalize()),
            size_bytes,
        })
    }

    /// From a bundle manifest's `sha256` and `size_bytes`.
    pub fn sha256(hex: impl Into<String>, size_bytes: u64) -> Self {
        Self {
            algorithm: "sha256".into(),
            hex: hex.into(),
            size_bytes,
        }
    }

    /// The store path of this payload under `objects/`: `sha256/ab/<hex>`.
    pub fn object_path(&self) -> String {
        format!(
            "{}/{}/{}",
            self.algorithm,
            &self.hex[..2.min(self.hex.len())],
            self.hex
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.algorithm != "sha256" {
            return Err(format!(
                "digest algorithm `{}` is not sha256",
                self.algorithm
            ));
        }
        if self.hex.len() != 64
            || !self
                .hex
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            return Err(format!(
                "digest `{}` is not 64 lowercase hex characters",
                self.hex
            ));
        }
        Ok(())
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.algorithm, self.hex)
    }
}

/// The kinds of content-addressed manifest, each with the prefix its ids carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IdKind {
    Revision,
    Data,
    View,
    Analysis,
    Comparison,
    Decision,
    Correction,
    Theme,
    Plotset,
    Figure,
    TuningInventory,
    TuningReport,
}

impl IdKind {
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Revision => "rev",
            Self::Data => "data",
            Self::View => "view",
            Self::Analysis => "an",
            Self::Comparison => "cmp",
            Self::Decision => "dec",
            Self::Correction => "cor",
            Self::Theme => "thm",
            Self::Plotset => "pls",
            Self::Figure => "fig",
            Self::TuningInventory => "tinv",
            Self::TuningReport => "tun",
        }
    }

    /// The manifest field that holds the id, left out of the hash.
    pub fn id_field(self) -> &'static str {
        match self {
            Self::Revision => "revision_id",
            Self::Data => "data_id",
            Self::View => "view_id",
            Self::Analysis => "analysis_id",
            Self::Comparison => "comparison_id",
            Self::Decision => "decision_id",
            Self::Correction => "correction_id",
            Self::Theme => "theme_id",
            Self::Plotset => "plotset_id",
            Self::Figure => "figure_id",
            Self::TuningInventory => "inventory_id",
            Self::TuningReport => "report_id",
        }
    }

    /// Checks that `id` has this kind's form.
    pub fn validate(self, id: &str) -> Result<(), String> {
        let prefix = self.prefix();
        match id
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_prefix(':'))
        {
            Some(hex)
                if hex.len() == 64
                    && hex
                        .chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) =>
            {
                Ok(())
            }
            _ => Err(format!("`{id}` is not a `{prefix}:<64 hex>` id")),
        }
    }
}

/// The content id of a manifest: `<prefix>:<sha256 of its RFC 8785 canonical JSON with the id
/// field removed>`. Two manifests with the same content have the same id; a manifest whose
/// recorded derivation, time or agent differs has another, however equal its payload digests.
pub fn content_id<T: Serialize>(kind: IdKind, manifest: &T) -> Result<String, String> {
    let mut value = serde_json::to_value(manifest).map_err(|e| e.to_string())?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| "a manifest is a JSON object".to_string())?;
    object.remove(kind.id_field());
    let canonical = serde_json_canonicalizer::to_vec(&value).map_err(|e| e.to_string())?;
    Ok(format!(
        "{}:{:x}",
        kind.prefix(),
        Sha256::digest(&canonical)
    ))
}

/// `sha256` over RFC 8785 canonical JSON, as a hex string.
pub fn canonical_sha256<T: Serialize>(value: &T) -> Result<String, String> {
    let canonical = serde_json_canonicalizer::to_vec(value).map_err(|e| e.to_string())?;
    Ok(format!("{:x}", Sha256::digest(&canonical)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_digest_is_what_the_bundle_writer_computes_and_knows_its_object_path() {
        let digest = Digest::of_bytes(b"hello");
        assert_eq!(digest.hex, mantra_interop::bundle::compute_sha256(b"hello"));
        assert_eq!(digest.size_bytes, 5);
        assert!(digest.object_path().starts_with("sha256/2c/2cf24"));
        assert!(digest.validate().is_ok());
        assert!(Digest::sha256("ABC", 1).validate().is_err());
    }

    #[test]
    fn a_content_id_ignores_its_own_id_field_and_nothing_else() {
        let a = serde_json::json!({"revision_id": "rev:x", "note": "one", "n": 1});
        let b = serde_json::json!({"revision_id": "rev:y", "n": 1, "note": "one"});
        let c = serde_json::json!({"revision_id": "rev:x", "note": "two", "n": 1});
        let ia = content_id(IdKind::Revision, &a).unwrap();
        assert_eq!(ia, content_id(IdKind::Revision, &b).unwrap());
        assert_ne!(ia, content_id(IdKind::Revision, &c).unwrap());
        assert!(IdKind::Revision.validate(&ia).is_ok());
        assert!(IdKind::Data.validate(&ia).is_err());
    }
}
