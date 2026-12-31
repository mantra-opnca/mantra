//! The report of a model whose subjects belong to unobserved classes (issue #512): the posterior
//! class probabilities, and one block per class whose every number is conditional on that class. No
//! subject is assigned to its most probable class to give it a residual.

use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{
    EpsilonShrinkage, EtaShrinkage, FremDiagnostics, GeometricDistanceDiagnostics,
    HiddenChainDiagnostics, ResidualRecord, SubjectDiagnostic, UnavailableResidual,
};
use crate::mixture_classification::MixtureClassificationReport;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureDiagnostics {
    /// Each subject's posterior class probabilities: what `mantra classify` reports.
    pub classification: MixtureClassificationReport,
    /// One block per class, in model order. Empty where every subject's class is recorded, so that
    /// the report's own sections are each subject's in its class.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<MixtureClassDiagnostics>,
}

/// The report of one class: every subject that can belong to it, as a member of it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MixtureClassDiagnostics {
    pub class: SemanticId,
    pub conditioning: String,
    /// The spread of the class's estimates, each subject weighted by its posterior probability of
    /// the class.
    pub eta_shrinkage: Vec<EtaShrinkage>,
    pub epsilon_shrinkage: EpsilonShrinkage,
    pub subjects: Vec<SubjectDiagnostic>,
    pub residuals: Vec<ResidualRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable_residuals: Vec<UnavailableResidual>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_chains: Option<HiddenChainDiagnostics>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometric_distance: Vec<GeometricDistanceDiagnostics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<FremDiagnostics>,
}

pub(super) const CLASS_CONDITIONING: &str = "every number is conditional on the subject belonging \
to this class, at its conditional mode in the class; mixture.classification gives how probable that \
is. The shrinkages weight each subject by that probability (the reliability-weighted variance, which \
is the sample variance at equal weights), and are null where the weights amount to fewer than two \
subjects";
