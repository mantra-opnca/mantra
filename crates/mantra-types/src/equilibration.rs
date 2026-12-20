//! The declared equilibration of a subject's state start (issue #329, slice 3): the state the
//! dynamics settle to, with no intervention, from the declared initial state, found as a root of
//! `f(x, p) = 0` and differentiated implicitly. It is part of the event document, where it says
//! how a subject's state begins (`{"kind": "state_start", "equilibrate": {...}}`); the model
//! package and the runtime policy are unchanged. Every number is declared; none is defaulted.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How the root is found. Its derivatives are the implicit ones either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RootMethod {
    /// Damped Newton on `f(x, p) = 0` from the declared initial state, each conserved total held
    /// by its row.
    Newton,
    /// Newton, and where it fails, pseudo-transient continuation (backward-Euler steps of the
    /// dynamics with a growing step, which keep every conserved total) from the declared initial
    /// state, polished by Newton. Both attempts are reported.
    Auto,
}

/// A state start at the dynamics' equilibrium.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartEquilibration {
    pub method: RootMethod,
    /// The root test: `max_i |f_i(x)| / (|x_i| + absolute_floor)` must not exceed it, in the
    /// inverse of the event time unit.
    pub residual_tolerance: f64,
    /// The amount below which a state reads as zero in the root test, in each state's own unit.
    pub absolute_floor: f64,
    /// The most Newton steps (and, under `auto`, continuation steps) taken.
    pub max_iterations: usize,
    /// A pre-condition (PEtab's pre-equilibration): covariate values the equilibrium is found
    /// under in place of the subject's own, by covariate id. The subject's own values apply from
    /// the state start on.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub covariates: BTreeMap<String, f64>,
    /// A declared state assignment of the model applied to the declared initial state before the
    /// root is found, evaluated under the same conditions (PEtab's pre-equilibration setting a
    /// species): the equilibrium is the one reached from that state, which decides the conserved
    /// totals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignment: Option<String>,
}

impl StartEquilibration {
    /// Every number finite and of its sign; refusals name the field.
    pub fn validate(&self) -> crate::Result<()> {
        let positive = |name: &str, value: f64| {
            if value.is_finite() && value > 0.0 {
                Ok(())
            } else {
                Err(crate::MantraError::Validation(format!(
                    "a state start's equilibration {name} must be finite and positive; got {value}"
                )))
            }
        };
        positive("residual_tolerance", self.residual_tolerance)?;
        positive("absolute_floor", self.absolute_floor)?;
        if self.max_iterations == 0 {
            return Err(crate::MantraError::Validation(
                "a state start's equilibration max_iterations must be at least one".into(),
            ));
        }
        if self
            .assignment
            .as_deref()
            .is_some_and(|a| a.trim().is_empty())
        {
            return Err(crate::MantraError::Validation(
                "a state start's equilibration names a blank state assignment".into(),
            ));
        }
        if let Some((id, value)) = self.covariates.iter().find(|(_, v)| !v.is_finite()) {
            return Err(crate::MantraError::Validation(format!(
                "a state start's equilibration sets covariate {id} to {value}, which is not finite"
            )));
        }
        Ok(())
    }
}
