//! The canonical JSON rule every MANTRA hash uses is RFC 8785 (issue #12). The vector is shared
//! with the PharmPy adapter, whose tests read the same file, so the two cannot drift apart.

use sha2::{Digest, Sha256};

#[test]
fn canonical_json_is_the_shared_rfc_8785_vector() {
    let vector: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/canonical-json.golden.json"
    ))
    .unwrap();
    let bytes = serde_json_canonicalizer::to_vec(&vector["input"]).unwrap();
    assert_eq!(
        std::str::from_utf8(&bytes).unwrap(),
        vector["canonical"].as_str().unwrap()
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        vector["sha256"].as_str().unwrap()
    );
}
