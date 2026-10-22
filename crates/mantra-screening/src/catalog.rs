//! The bounded v1 mechanism catalog (issue #50), shipped as data: which mechanisms a screening may
//! propose on each axis, the grammar each maps to, the typed authoring operations a proposal of it
//! may use, and the compatibilities the grammar imposes between axes. The catalog is embedded in
//! the binary (`catalog/v1.json`), so a request pins it by id and version and the report records
//! its SHA-256; nothing about it is read from a runtime policy.

use std::collections::BTreeSet;

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::request::Axis;

pub const SCREENING_CATALOG_SCHEMA: &str = "mantra.screening-catalog/v1alpha1";
/// The id of the shipped v1 catalog.
pub const CATALOG_V1_ID: &str = "mantra.screening-catalog/v1";
/// The mechanism id that leaves an axis as the base package declares it.
pub const BASE_MECHANISM: &str = "base";

/// The id of the shipped v2 catalog: v1's mechanisms unchanged, with a covariate axis, a
/// recirculation loop and the supported inter-occasion subsets.
pub const CATALOG_V2_ID: &str = "mantra.screening-catalog/v2";

const CATALOG_V1: &str = include_str!("../catalog/v1.json");
const CATALOG_V2: &str = include_str!("../catalog/v2.json");

/// Every catalog this build ships, by id and version, with its embedded bytes. A shipped catalog
/// is never edited: a change is a new version beside it.
const SHIPPED: [(&str, u32, &str); 2] = [
    (CATALOG_V1_ID, 1, CATALOG_V1),
    (CATALOG_V2_ID, 2, CATALOG_V2),
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub schema_version: String,
    pub id: String,
    pub version: u32,
    pub note: String,
    pub axes: Vec<CatalogAxis>,
    pub rules: Vec<CompatibilityRule>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogAxis {
    pub axis: Axis,
    pub mechanisms: Vec<Mechanism>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Mechanism {
    pub id: String,
    pub description: String,
    /// The grammar constructs (component kinds, route sets, likelihood kinds, random-effect
    /// declarations) the mechanism maps to. Documentation of the mapping, read by nothing.
    pub grammar: Vec<String>,
    /// The words of the typed operations a proposal of this mechanism may use
    /// (`TransformOperation::word`). `base` allows none: it is the base package unchanged.
    pub operations_allowed: Vec<String>,
    /// Mechanisms on the same axis whose parametrization contains this one (a one-compartment
    /// disposition is a two-compartment one with its peripheral removed). Declared only where it
    /// holds by construction; a mechanism not named here is not nested. Read by
    /// `population_screening_policy/2` through the candidate nesting (`nesting.rs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nests_in: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RuleKind {
    Requires,
    Excludes,
}

/// A compatibility the grammar imposes: a proposal of `mechanism` on `axis` requires, or
/// excludes, a mechanism of `any_of` on `target_axis`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompatibilityRule {
    pub mechanism: String,
    pub axis: Axis,
    pub kind: RuleKind,
    pub target_axis: Axis,
    pub any_of: Vec<String>,
    pub rationale: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

impl Catalog {
    /// The shipped catalog `id` at `version`, parsed and validated, if this build ships it.
    pub fn shipped(id: &str, version: u32) -> Option<Catalog> {
        let text = Self::text_of(id, version)?;
        let catalog: Catalog = serde_json::from_str(text).expect("a shipped catalog parses");
        catalog.validate().expect("a shipped catalog is consistent");
        Some(catalog)
    }

    fn text_of(id: &str, version: u32) -> Option<&'static str> {
        SHIPPED
            .iter()
            .find(|(i, v, _)| *i == id && *v == version)
            .map(|(_, _, text)| *text)
    }

    /// The catalog a request pins, or a refusal naming every catalog this build ships.
    pub fn for_reference(reference: &crate::request::CatalogReference) -> Result<Catalog> {
        Self::shipped(&reference.id, reference.version).ok_or_else(|| {
            MantraError::Validation(format!(
                "screening request pins catalog {} version {}; this build ships {}",
                reference.id,
                reference.version,
                SHIPPED
                    .iter()
                    .map(|(id, version, _)| format!("{id} version {version}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })
    }

    /// The shipped v1 catalog.
    pub fn v1() -> Catalog {
        Self::shipped(CATALOG_V1_ID, 1).expect("v1 is shipped")
    }

    /// The shipped v2 catalog.
    pub fn v2() -> Catalog {
        Self::shipped(CATALOG_V2_ID, 2).expect("v2 is shipped")
    }

    /// The bytes of this catalog's embedded file.
    pub fn bytes(&self) -> &'static [u8] {
        Self::text_of(&self.id, self.version)
            .map(str::as_bytes)
            .unwrap_or_default()
    }

    /// SHA-256 of this catalog's embedded file, hex.
    pub fn sha256(&self) -> String {
        sha256_hex(self.bytes())
    }

    /// The bytes of the shipped v1 catalog, as embedded.
    pub fn v1_bytes() -> &'static [u8] {
        CATALOG_V1.as_bytes()
    }

    /// SHA-256 of the embedded v1 catalog file, hex.
    pub fn v1_sha256() -> String {
        sha256_hex(CATALOG_V1.as_bytes())
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != SCREENING_CATALOG_SCHEMA {
            return Err(MantraError::Validation(format!(
                "screening catalog schema_version must be {SCREENING_CATALOG_SCHEMA}, got {}",
                self.schema_version
            )));
        }
        let mut seen_axes = BTreeSet::new();
        for axis in &self.axes {
            if !seen_axes.insert(axis.axis) {
                return Err(MantraError::Validation(format!(
                    "screening catalog lists axis {} twice",
                    axis.axis.word()
                )));
            }
            let mut ids = BTreeSet::new();
            for mechanism in &axis.mechanisms {
                if !ids.insert(mechanism.id.as_str()) {
                    return Err(MantraError::Validation(format!(
                        "screening catalog axis {} lists mechanism {} twice",
                        axis.axis.word(),
                        mechanism.id
                    )));
                }
                if mechanism.id == BASE_MECHANISM && !mechanism.operations_allowed.is_empty() {
                    return Err(MantraError::Validation(format!(
                        "screening catalog axis {}: the base mechanism allows no operation",
                        axis.axis.word()
                    )));
                }
            }
            if !ids.contains(BASE_MECHANISM) {
                return Err(MantraError::Validation(format!(
                    "screening catalog axis {} lists no base mechanism",
                    axis.axis.word()
                )));
            }
            for mechanism in &axis.mechanisms {
                for target in &mechanism.nests_in {
                    if !ids.contains(target.as_str()) {
                        return Err(MantraError::Validation(format!(
                            "screening catalog axis {}: mechanism {} nests in {}, which the axis \
                             does not list",
                            axis.axis.word(),
                            mechanism.id,
                            target
                        )));
                    }
                }
                if self.nests_in(axis.axis, &mechanism.id, &mechanism.id) {
                    return Err(MantraError::Validation(format!(
                        "screening catalog axis {}: mechanism {} nests in itself through the \
                         declared chain",
                        axis.axis.word(),
                        mechanism.id
                    )));
                }
            }
        }
        for axis in Axis::ALL
            .into_iter()
            .filter(|a| a.first_catalog_version() <= self.version)
        {
            if !seen_axes.contains(&axis) {
                return Err(MantraError::Validation(format!(
                    "screening catalog lists no axis {}",
                    axis.word()
                )));
            }
        }
        for rule in &self.rules {
            if self.mechanism(rule.axis, &rule.mechanism).is_none() {
                return Err(MantraError::Validation(format!(
                    "screening catalog rule names mechanism {} on axis {}, which the catalog does \
                     not list",
                    rule.mechanism,
                    rule.axis.word()
                )));
            }
            if rule.any_of.is_empty() {
                return Err(MantraError::Validation(format!(
                    "screening catalog rule for {} on {} names no target mechanism",
                    rule.mechanism,
                    rule.axis.word()
                )));
            }
            for target in &rule.any_of {
                if self.mechanism(rule.target_axis, target).is_none() {
                    return Err(MantraError::Validation(format!(
                        "screening catalog rule for {} on {} names mechanism {} on axis {}, which \
                         the catalog does not list",
                        rule.mechanism,
                        rule.axis.word(),
                        target,
                        rule.target_axis.word()
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn mechanism(&self, axis: Axis, id: &str) -> Option<&Mechanism> {
        self.axes
            .iter()
            .find(|a| a.axis == axis)
            .and_then(|a| a.mechanisms.iter().find(|m| m.id == id))
    }

    /// Whether mechanism `inner` on `axis` is nested in `outer` through the declared `nests_in`
    /// chain (transitively; a mechanism is not nested in itself unless the declaration cycles,
    /// which `validate` refuses).
    pub fn nests_in(&self, axis: Axis, inner: &str, outer: &str) -> bool {
        let mut frontier = vec![inner.to_string()];
        let mut seen = BTreeSet::new();
        while let Some(current) = frontier.pop() {
            let Some(mechanism) = self.mechanism(axis, &current) else {
                continue;
            };
            for target in &mechanism.nests_in {
                if target == outer {
                    return true;
                }
                if seen.insert(target.clone()) {
                    frontier.push(target.clone());
                }
            }
        }
        false
    }

    /// The rules a proposal of `mechanism` on `axis` carries.
    pub fn rules_for(&self, axis: Axis, mechanism: &str) -> Vec<&CompatibilityRule> {
        self.rules
            .iter()
            .filter(|r| r.axis == axis && r.mechanism == mechanism)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_catalog_parses_and_is_consistent() {
        let catalog = Catalog::v1();
        assert_eq!(catalog.id, CATALOG_V1_ID);
        assert_eq!(catalog.version, 1);
        assert_eq!(Catalog::v1_sha256().len(), 64);
        assert!(catalog
            .mechanism(Axis::Disposition, "two_compartment")
            .is_some());
        assert!(catalog.mechanism(Axis::Recirculation, "base").is_some());
        assert_eq!(
            catalog
                .axes
                .iter()
                .find(|a| a.axis == Axis::Recirculation)
                .map(|a| a.mechanisms.len()),
            Some(1),
            "v1 lists no recirculation mechanism"
        );
    }

    #[test]
    fn v2_is_shipped_beside_v1_which_is_unchanged() {
        let (v1, v2) = (Catalog::v1(), Catalog::v2());
        assert_eq!((v2.id.as_str(), v2.version), (CATALOG_V2_ID, 2));
        assert_eq!(v1.sha256(), Catalog::v1_sha256());
        assert_ne!(v1.sha256(), v2.sha256());
        assert!(v1.axes.iter().all(|a| a.axis != Axis::Covariate));
        assert!(v2.mechanism(Axis::Covariate, "power_effect").is_some());
        assert!(v2.nests_in(Axis::Covariate, "none", "power_effect"));
        assert!(v2.nests_in(Axis::Recirculation, "none", "linear_loop"));
        assert!(v2.nests_in(Axis::Iov, "none", "iov_lumped_kappa"));
        assert!(v2.nests_in(Axis::Iov, "none", "occasion_kappa"));
        // Every v1 axis and mechanism is in v2 as v1 declares it.
        for axis in &v1.axes {
            let other = v2.axes.iter().find(|a| a.axis == axis.axis).unwrap();
            for m in &axis.mechanisms {
                if axis.axis == Axis::Recirculation || axis.axis == Axis::Iov {
                    assert!(other.mechanisms.iter().any(|n| n.id == m.id));
                } else {
                    assert!(
                        other.mechanisms.contains(m),
                        "{} {}",
                        axis.axis.word(),
                        m.id
                    );
                }
            }
        }
        for rule in &v1.rules {
            assert!(v2.rules.contains(rule));
        }
        let error = Catalog::for_reference(&crate::request::CatalogReference {
            id: CATALOG_V2_ID.into(),
            version: 3,
            sha256: None,
        })
        .unwrap_err()
        .to_string();
        assert!(error.contains("this build ships"), "{error}");
        // A v1 catalog need not list an axis introduced after it; a v2 one must.
        let mut broken = Catalog::v2();
        broken.axes.retain(|a| a.axis != Axis::Covariate);
        assert!(broken
            .validate()
            .unwrap_err()
            .to_string()
            .contains("lists no axis covariate"));
    }

    #[test]
    fn the_declared_nestings_are_a_strict_transitive_order() {
        let catalog = Catalog::v1();
        assert!(catalog.nests_in(Axis::Disposition, "one_compartment", "two_compartment"));
        assert!(catalog.nests_in(Axis::Disposition, "one_compartment", "three_compartment"));
        assert!(!catalog.nests_in(Axis::Disposition, "two_compartment", "one_compartment"));
        assert!(!catalog.nests_in(Axis::Disposition, "one_compartment", "one_compartment"));
        assert!(!catalog.nests_in(Axis::Disposition, "base", "two_compartment"));
        assert!(catalog.nests_in(Axis::Residual, "proportional_normal", "combined_normal"));
        assert!(!catalog.nests_in(Axis::Residual, "additive_normal", "power_normal"));
        assert!(catalog.nests_in(Axis::Iiv, "remove_effect", "add_effect"));
        assert!(!catalog.nests_in(Axis::Elimination, "linear", "michaelis_menten"));
    }

    #[test]
    fn a_nesting_naming_an_unlisted_mechanism_or_a_cycle_is_refused() {
        let mut catalog = Catalog::v1();
        let axis = catalog
            .axes
            .iter_mut()
            .find(|a| a.axis == Axis::Disposition)
            .unwrap();
        let three = axis
            .mechanisms
            .iter_mut()
            .find(|m| m.id == "three_compartment")
            .unwrap();
        three.nests_in.push("four_compartment".into());
        let error = catalog.validate().unwrap_err().to_string();
        assert!(error.contains("four_compartment"), "{error}");

        let mut catalog = Catalog::v1();
        let axis = catalog
            .axes
            .iter_mut()
            .find(|a| a.axis == Axis::Disposition)
            .unwrap();
        let three = axis
            .mechanisms
            .iter_mut()
            .find(|m| m.id == "three_compartment")
            .unwrap();
        three.nests_in.push("one_compartment".into());
        let error = catalog.validate().unwrap_err().to_string();
        assert!(error.contains("nests in itself"), "{error}");
    }

    #[test]
    fn a_rule_naming_an_unlisted_mechanism_is_refused() {
        let mut catalog = Catalog::v1();
        catalog.rules.push(CompatibilityRule {
            mechanism: "enterohepatic".into(),
            axis: Axis::Recirculation,
            kind: RuleKind::Requires,
            target_axis: Axis::Disposition,
            any_of: vec!["two_compartment".into()],
            rationale: String::new(),
        });
        let error = catalog.validate().unwrap_err().to_string();
        assert!(error.contains("enterohepatic"), "{error}");
    }
}
