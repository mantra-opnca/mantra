//! A prevalence-weighted virtual population as the population layer of a decision search (issue
//! #452; `docs/decision-analysis.md`, `docs/qsp-vpop.md`).
//!
//! A virtual patient (VP) is a point over the package's population parameters, applied to the
//! plan as its fixed coordinates (`ExecutableModelPlan::with_fixed_coordinates`), with no latent
//! effect: the route `qsp simulate --vpop` takes. A decision evaluates every candidate over the
//! same VPs, keyed by their cohort candidate index and never by the decision candidate, and
//! reduces every criterion by the VPs' prevalence weights, `E_w[loss(metric_i)]`. The VPop is
//! population variability: never a set of epistemic worlds and never a posterior predictive.

use crate::request::{DecisionRequest, ParameterTreatment, Strategy};
use mantra_engine::derived_metrics::{PopulationSpec, TrajectorySpec};
use mantra_model::ExecutableModelPlan;
use mantra_qsp::vpop::{VpopReport, VpopStatus};
use mantra_qsp::vpop_simulation::{
    vpop_digest, weighted_patients, VPOP_ESTIMAND, VPOP_QUANTILE_DEFINITION,
};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// How the VPop's weights enter a decision's sums: each relative to the largest, so a VPop whose
/// weights are all equal sums exactly as the unweighted reduction does.
pub const VPOP_WEIGHT_SCALE: &str = "relative_to_largest";

/// The request's reference to a virtual population, by the digests of its two artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualPopulationSource {
    /// The SHA-256 of the cohort ledger's bytes (`mantra qsp cohort`).
    pub ledger_sha256: String,
    /// The SHA-256 of the VPop report's canonical JSON (`mantra qsp vpop`).
    pub vpop_digest: String,
}

/// What a decision report says of the virtual population it was evaluated over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualPopulationReport {
    /// Always `prevalence_weighted_virtual_population`.
    pub estimand: String,
    pub ledger_sha256: String,
    pub vpop_digest: String,
    /// The VPop's own effective sample size `1 / sum w^2` and the floor its request declared.
    pub effective_sample_size: f64,
    pub ess_floor: f64,
    /// The parameters a VP's point is over, in its order.
    pub axes: Vec<String>,
    /// Always [`VPOP_WEIGHT_SCALE`].
    pub weight_scale: String,
    /// The quantile every median and count quantile reads: `weighted_inverse_cdf`, the inverse of
    /// the weighted empirical distribution function (type 1 at equal weights).
    pub quantile_definition: String,
    /// Every VP, in the VPop's order, the same for every candidate.
    pub virtual_patients: Vec<VirtualPatientEntry>,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VirtualPatientEntry {
    /// The VP's cohort candidate index: its identity in every candidate and every protocol.
    pub candidate: usize,
    /// Its prevalence weight, as the VPop report states it.
    pub weight: f64,
    /// Its point over `axes`, in natural units.
    pub point: Vec<f64>,
    /// Why no plan could be built at its point; it then fails in every candidate and keeps its
    /// weight in every denominator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// One VP as a decision runs it.
pub(crate) struct Patient {
    pub candidate: usize,
    pub plan: std::result::Result<ExecutableModelPlan, String>,
}

/// The prepared population layer: each VP's plan and its weights.
pub(crate) struct VirtualPopulationLayer {
    pub report: VirtualPopulationReport,
    pub patients: Vec<Patient>,
    weight: BTreeMap<usize, f64>,
    relative: BTreeMap<usize, f64>,
}

impl VirtualPopulationLayer {
    /// The VP's prevalence weight.
    pub fn weight(&self, candidate: usize) -> f64 {
        self.weight[&candidate]
    }

    /// The VP's weight over the largest. Fixed: a decision gradient never differentiates it.
    pub fn relative_weight(&self, candidate: usize) -> f64 {
        self.relative[&candidate]
    }
}

fn refuse(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// The VPop `vpop`, over the cohort `ledger`'s bytes, as the population layer of `request` on
/// `plan`. Everything is checked before any candidate runs, each refusal by name.
pub(crate) fn prepare(
    plan: &ExecutableModelPlan,
    request: &DecisionRequest,
    model_hash: &str,
    vpop: &VpopReport,
    ledger: &[u8],
) -> Result<VirtualPopulationLayer> {
    if !plan.model.random_effects.is_empty() {
        return Err(refuse(format!(
            "a virtual population is the population layer of a model with no random effect, and \
             this model declares {} random-effect block(s): a VP is a point over the population \
             parameters, never combined with random-effect draws",
            plan.model.random_effects.len()
        )));
    }
    let Some(source) = &request.virtual_population else {
        return Err(refuse(
            "a virtual population was supplied, and the request declares no \
             `virtual_population`: it would be ignored",
        ));
    };
    if source.ledger_sha256 != vpop.ledger_sha256 {
        return Err(refuse(format!(
            "the request names ledger {}, and the VPop was weighted over ledger {}",
            source.ledger_sha256, vpop.ledger_sha256
        )));
    }
    let digest = vpop_digest(vpop)?;
    if source.vpop_digest != digest {
        return Err(refuse(format!(
            "the VPop report's digest is {digest}, not the {} the request names",
            source.vpop_digest
        )));
    }
    match vpop.status {
        VpopStatus::Weighted => {}
        VpopStatus::Degenerate => {
            return Err(refuse(format!(
                "the VPop's weighting is `degenerate`: its effective sample size {} is below the \
                 floor {} its request declared, so a few VPs carry the population; a decision \
                 over it is refused",
                vpop.effective_sample_size, vpop.ess_floor
            )))
        }
        VpopStatus::NotConverged => {
            return Err(refuse(
                "the VPop's weighting did not converge (`not_converged`); its weights are not a \
                 virtual population",
            ))
        }
    }
    if vpop.effective_sample_size < vpop.ess_floor {
        return Err(refuse(format!(
            "the VPop's effective sample size {} is below its declared floor {} (`degenerate`)",
            vpop.effective_sample_size, vpop.ess_floor
        )));
    }
    if vpop.model_semantic_hash != model_hash {
        return Err(refuse(format!(
            "the VPop was weighted on model {}, and the decision's model is {model_hash}",
            vpop.model_semantic_hash
        )));
    }
    match request.parameter_treatment {
        ParameterTreatment::ConditionalPointEstimate => {}
        other => {
            let name = serde_json::to_value(other)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            return Err(refuse(format!(
                "parameter_treatment `{name}` over a virtual population is refused: the VPop is \
                 population variability and the treatment's worlds are epistemic, and the two \
                 axes have no defined composition; use `conditional_point_estimate`"
            )));
        }
    }
    if !matches!(request.population, PopulationSpec::Typical) {
        return Err(refuse(
            "a virtual population is the request's population layer, so `population` stays \
             `typical`: each VP is run with no latent effect",
        ));
    }
    match &request.strategy {
        Strategy::Enumerate {
            separable: true, ..
        } => {
            return Err(refuse(
                "`separable` enumeration assumes an unweighted per-subject additive loss and is \
                 refused over a virtual population; use `enumerate` without it",
            ))
        }
        Strategy::OrderedBandDp(_) => {
            return Err(refuse(
                "`ordered_band_dp` assumes an unweighted per-subject additive loss and is refused \
                 over a virtual population; use `enumerate`, `scan` or `optimize`",
            ))
        }
        _ => {}
    }
    for criterion in &request.criteria {
        for metric in criterion.statistic.metrics() {
            if matches!(metric.trajectory, TrajectorySpec::ObservedOutcome { .. }) {
                return Err(refuse(format!(
                    "criterion `{}`: an `observed_outcome` trajectory over a virtual population is \
                     refused: residual draws are keyed by subject and draw, not by VP, so every \
                     VP would read the same noise stream",
                    criterion.id
                )));
            }
        }
    }

    let read = weighted_patients(ledger, vpop)?;
    if read.ledger.header.model_semantic_hash != model_hash {
        return Err(refuse(format!(
            "the cohort ledger was drawn on model {}, and the decision's model is {model_hash}",
            read.ledger.header.model_semantic_hash
        )));
    }
    if read.patients.is_empty() {
        return Err(refuse("the VPop weights no virtual patient"));
    }
    let axes = read.ledger.header.axes.clone();
    let ids = &plan.fixed_parameter_ids;
    let mut slots = Vec::with_capacity(axes.len());
    for axis in &axes {
        let Some(index) = ids.iter().position(|id| id.0 == *axis) else {
            return Err(refuse(format!(
                "VP axis `{axis}` is not a fixed coordinate of the decision's plan (an unknown, \
                 residual or held parameter)"
            )));
        };
        let domain = plan
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == *axis)
            .map(|p| p.domain)
            .ok_or_else(|| refuse(format!("VP axis `{axis}` is not a model parameter")))?;
        slots.push((index, domain));
    }
    let base = plan.fixed_coordinates();
    let largest = read
        .patients
        .iter()
        .map(|(_, w, _)| *w)
        .fold(f64::NEG_INFINITY, f64::max);
    if !(largest.is_finite() && largest > 0.0)
        || read
            .patients
            .iter()
            .any(|(_, w, _)| !(w.is_finite() && *w >= 0.0))
    {
        return Err(refuse(
            "a VPop's weights are finite and non-negative, with a positive largest",
        ));
    }
    let mut patients = Vec::with_capacity(read.patients.len());
    let mut entries = Vec::with_capacity(read.patients.len());
    let mut weight = BTreeMap::new();
    let mut relative = BTreeMap::new();
    for (candidate, w, point) in &read.patients {
        let built = (|| -> Result<ExecutableModelPlan> {
            let mut coordinates = base.clone();
            for ((index, domain), value) in slots.iter().zip(point) {
                coordinates[*index] = domain.to_coordinate(*value)?;
            }
            plan.with_fixed_coordinates(&coordinates)
        })()
        .map_err(|error| format!("the plan at this VP's point: {error}"));
        entries.push(VirtualPatientEntry {
            candidate: *candidate,
            weight: *w,
            point: point.clone(),
            failure: built.as_ref().err().cloned(),
        });
        weight.insert(*candidate, *w);
        relative.insert(*candidate, w / largest);
        patients.push(Patient {
            candidate: *candidate,
            plan: built,
        });
    }
    Ok(VirtualPopulationLayer {
        report: VirtualPopulationReport {
            estimand: VPOP_ESTIMAND.into(),
            ledger_sha256: source.ledger_sha256.clone(),
            vpop_digest: source.vpop_digest.clone(),
            effective_sample_size: vpop.effective_sample_size,
            ess_floor: vpop.ess_floor,
            axes,
            weight_scale: VPOP_WEIGHT_SCALE.into(),
            quantile_definition: VPOP_QUANTILE_DEFINITION.into(),
            virtual_patients: entries,
            note: "Every criterion is a statistic of the prevalence-weighted virtual population: \
each realisation is one virtual patient under one subject of the scenario, weighted by its \
prevalence weight, and reduced as E_w[loss(metric_i)], never as the loss of a weighted mean. The \
VPs are the same in every candidate. A failed or not-ok VP keeps its weight in every denominator. \
This is population variability, never parameter uncertainty and never a posterior predictive."
                .into(),
        },
        patients,
        weight,
        relative,
    })
}
