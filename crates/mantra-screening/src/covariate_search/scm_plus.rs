//! SCM+ over a [`super::fitter::StructureFitter`]: the stepwise search with PsN `scmplus`'s
//! adaptive scope reduction (Svensson and Jonsson, CPT Pharmacometrics Syst Pharmacol
//! 2022;11:1210–1222; PsN's `scmplus` user guide) and stage-wise filtering. It is a method of its
//! own beside stepwise selection (SCM), whose steps it takes with a narrower scope:
//!
//! - **Adaptive scope reduction.** After each forward step named by `reduce_after` (PsN's
//!   `scope_reduction_steps`; the first by default), every group none of whose forms reached
//!   `p_cutoff` (the forward `alpha` by default) at that step is stashed: later forward steps do
//!   not test it. A group with a failed fit is kept (PsN's `keep_local_min`).
//! - **Retest.** When the reduced forward search ends, the stashed groups are tested again
//!   (`retest`, set by default); the forward search then runs on over the whole scope with no
//!   further reduction, as the plain stepwise search does.
//! - **Stages.** Declared `stages` of group ids are searched in order: a later stage's groups
//!   enter the forward search only when no group of the earlier stages is added any more. A
//!   group in no stage belongs to a last one.
//!
//! The backward phase is the stepwise search's. PsN's other changes (NONMEM's termination
//! criterion and evaluation cap, dropped covariance and table steps) concern its estimator and
//! have no counterpart here.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The forward steps after which the scope is reduced.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReduceAfter {
    /// After the first forward step only (PsN's default).
    #[default]
    First,
    /// After every forward step.
    All,
    /// After these forward steps, counted from one.
    Steps(Vec<usize>),
}

impl ReduceAfter {
    pub fn at(&self, step: usize) -> bool {
        match self {
            ReduceAfter::First => step == 1,
            ReduceAfter::All => true,
            ReduceAfter::Steps(steps) => steps.contains(&step),
        }
    }
}

/// SCM+'s settings on a stepwise request (`stepwise.scm_plus`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScmPlus {
    #[serde(default)]
    pub reduce_after: ReduceAfter,
    /// A group whose smallest p-value at a reduction step is above this is stashed (default: the
    /// forward `alpha`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_cutoff: Option<f64>,
    /// Whether the stashed groups are tested again when the reduced forward search ends.
    #[serde(default = "default_retest")]
    pub retest: bool,
    /// Group ids (`PARAMETER~COVARIATE`) per stage, searched in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<Vec<String>>,
}

fn default_retest() -> bool {
    true
}
