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

const CATALOG_V1: &str = include_str!("../catalog/v1.json");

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

impl Catalog {
    /// The shipped v1 catalog, parsed and validated.
    pub fn v1() -> Catalog {
        let catalog: Catalog =
            serde_json::from_str(CATALOG_V1).expect("the shipped catalog parses");
        catalog
            .validate()
            .expect("the shipped catalog is consistent");
        catalog
    }

    /// The bytes of the shipped v1 catalog, as embedded.
    pub fn v1_bytes() -> &'static [u8] {
        CATALOG_V1.as_bytes()
    }

    /// SHA-256 of the embedded catalog file, hex.
    pub fn v1_sha256() -> String {
        let mut hasher = Sha256::new();
        hasher.update(CATALOG_V1.as_bytes());
        format!("{:x}", hasher.finalize())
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
        }
        for axis in Axis::ALL {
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
