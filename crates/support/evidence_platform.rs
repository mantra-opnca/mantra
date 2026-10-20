//! The platform the committed evidence is recorded on (issue #294): the Rust half of
//! `validation/scripts/evidence_platform.py`, reading `validation/evidence_platform.json`.
//!
//! The engine's transcendental functions come from the platform's C runtime, so another platform
//! computes the same model differently in the last bits. A test that compares bits against a
//! recording includes this by path (`#[path = "../../support/evidence_platform.rs"] mod
//! evidence_platform;`) and asks [`off_evidence_platform`] before comparing.

use std::path::Path;

/// `os-arch` of the evidence platform, as `std::env::consts` spells it.
pub fn recorded() -> String {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../validation/evidence_platform.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let declared: serde_json::Value =
        serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    let field = |name: &str| {
        declared[name]
            .as_str()
            .unwrap_or_else(|| panic!("{} names no {name}", path.display()))
            .to_string()
    };
    format!("{}-{}", field("os"), field("arch"))
}

/// `os-arch` of this build.
pub fn current() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

/// Whether this build is off the evidence platform; when it is, says on stderr that `what` is not
/// compared here and why.
pub fn off_evidence_platform(what: &str) -> bool {
    let (recorded, current) = (recorded(), current());
    if recorded == current {
        return false;
    }
    eprintln!(
        "{what} is recorded on {recorded} and is not compared bit for bit on {current}: the platform's \
         math library moves the last bits (validation/evidence_platform.json)"
    );
    true
}
