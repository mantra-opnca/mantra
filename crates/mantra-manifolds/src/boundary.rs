//! Boundary diagnostics for Riemannian parameter manifolds.
//!
//! Evaluates the distance and normalized proximity margin of parameter points to
//! their manifold boundaries (e.g. non-negativity bounds, interval limits,
//! sampling-time coalescence, and SPD eigenvalue degeneracy), diagnosing parameter
//! divergence, boundary entrapment, and non-identifiability.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Threat level for proximity to a manifold boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryThreatLevel {
    /// Well inside the manifold interior (normalized margin >= 0.05).
    Interior,
    /// Approaching boundary (0.001 <= normalized margin < 0.05).
    Warning,
    /// Dangerously close to boundary (normalized margin < 0.001).
    Critical,
}

/// Boundary status report for a single manifold factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FactorBoundaryStatus {
    /// Human-readable label or factor index.
    pub label: String,
    /// Factor kind (e.g. "log_positive", "bounded", "ordered_simplex", "spd_cholesky").
    pub factor_kind: String,
    /// Smallest natural-scale distance to an active boundary.
    pub min_distance: f64,
    /// Scale-invariant normalized margin in `[0, 1]`.
    /// 1.0 represents the central/uniform interior; 0.0 represents boundary collision.
    pub normalized_margin: f64,
    /// Boundary threat level based on normalized margin.
    pub threat_level: BoundaryThreatLevel,
    /// Diagnostic description.
    pub message: String,
}

impl FactorBoundaryStatus {
    /// Evaluates boundary status from a calculated minimum distance and normalized margin.
    pub fn new(
        label: impl Into<String>,
        factor_kind: impl Into<String>,
        min_distance: f64,
        normalized_margin: f64,
        details: Option<&str>,
    ) -> Self {
        let margin = normalized_margin.clamp(0.0, 1.0);
        let threat_level = if margin < 0.001 {
            BoundaryThreatLevel::Critical
        } else if margin < 0.05 {
            BoundaryThreatLevel::Warning
        } else {
            BoundaryThreatLevel::Interior
        };

        let label_str = label.into();
        let kind_str = factor_kind.into();
        let message = match threat_level {
            BoundaryThreatLevel::Interior => {
                format!("{label_str} ({kind_str}): well within interior (margin={margin:.4})")
            }
            BoundaryThreatLevel::Warning => format!(
                "WARNING: {label_str} ({kind_str}) is approaching boundary (margin={margin:.4}, dist={min_distance:.2e}){}",
                details.map(|d| format!(" - {d}")).unwrap_or_default()
            ),
            BoundaryThreatLevel::Critical => format!(
                "CRITICAL: {label_str} ({kind_str}) is dangerously close to boundary (margin={margin:.4e}, dist={min_distance:.2e}){}",
                details.map(|d| format!(" - {d}")).unwrap_or_default()
            ),
        };

        Self {
            label: label_str,
            factor_kind: kind_str,
            min_distance,
            normalized_margin: margin,
            threat_level,
            message,
        }
    }
}

/// Aggregate boundary diagnostics across all factors of a product manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoundaryDiagnostics {
    /// Status per factor.
    pub factors: Vec<FactorBoundaryStatus>,
    /// Overall minimum normalized margin across all factors.
    pub min_normalized_margin: f64,
    /// Has any factor triggered a warning?
    pub has_warning: bool,
    /// Has any factor triggered a critical threat?
    pub has_critical: bool,
}

impl BoundaryDiagnostics {
    /// Assembles an aggregate diagnostic report from individual factor statuses.
    pub fn new(factors: Vec<FactorBoundaryStatus>) -> Self {
        let min_normalized_margin = factors
            .iter()
            .map(|f| f.normalized_margin)
            .fold(1.0, f64::min);
        let has_warning = factors.iter().any(|f| {
            f.threat_level == BoundaryThreatLevel::Warning
                || f.threat_level == BoundaryThreatLevel::Critical
        });
        let has_critical = factors
            .iter()
            .any(|f| f.threat_level == BoundaryThreatLevel::Critical);

        Self {
            factors,
            min_normalized_margin,
            has_warning,
            has_critical,
        }
    }
}
