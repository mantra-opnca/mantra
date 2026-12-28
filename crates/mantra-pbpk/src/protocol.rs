//! `mantra.pbpk-protocol/v1alpha1`: a virtual trial (issue #342). Arms with dosing regimens and
//! sampling schedules, exposure metrics over declared windows, and exposure ratios between arms as
//! named estimands: a drug-drug interaction study is an arm with a perpetrator regimen and a
//! ratio against the arm without it. The protocol compiles to an ordinary event document per arm
//! (and, for a population or a calibration, to a `mantra.qsp-protocol`), never to a model change.

use crate::compound::check_id;
use crate::model::PbpkModel;
use crate::refuse;
use mantra_data::CanonicalEventUnits;
use mantra_qsp::protocol::{
    Action, Condition, ContextOfUse, Experiment, InitialStatePolicy, Intervention, OutputRequest,
    QspProtocol, Split, PROTOCOL_SCHEMA as QSP_PROTOCOL_SCHEMA,
};
use mantra_types::{DoseAdministration, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const PROTOCOL_SCHEMA: &str = "mantra.pbpk-protocol/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PbpkProtocol {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub context_of_use: ContextOfUse,
    pub arms: Vec<Arm>,
    /// Exposure metrics of an observation over a window, computed per subject and arm.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposure_metrics: Vec<ExposureMetric>,
    /// Paired ratios of a metric between two arms, per subject: the trial's estimands.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposure_ratios: Vec<ExposureRatio>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Arm {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The model compound's regimens.
    pub regimens: Vec<Regimen>,
    /// What is sampled and when (each observation an endpoint of the compiled model).
    pub sampling: Vec<Sampling>,
    /// A perpetrator dosed alongside: its own compiled model is simulated under these regimens,
    /// and its unbound liver concentration is written as the interaction covariate's series.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perpetrator: Option<PerpetratorRegimen>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Regimen {
    pub administration: DoseAdministration,
    /// The dose amount in the model's amount unit.
    pub amount: f64,
    /// A finite-duration dose's length in the model's time unit (an infusion).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// The first dose's time.
    pub start: f64,
    /// How many doses; `interval` is required for more than one.
    pub doses: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub observation: String,
    pub times: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PerpetratorRegimen {
    /// The perpetrator compound's id.
    pub compound: String,
    pub regimens: Vec<Regimen>,
    /// The time step of the perpetrator's concentration series handed to the victim: the
    /// covariate is a step series held forward from each point, so the step is a declared
    /// resolution of the interaction (halve it to check a ratio's sensitivity); a trial reports it.
    pub series_step: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExposureMetric {
    pub id: String,
    pub observation: String,
    pub kind: ExposureKind,
    pub window: Window,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExposureKind {
    /// The integral of the residual-free trajectory over the window.
    Auc,
    /// Its maximum over the window.
    Cmax,
    /// The time of that maximum.
    Tmax,
    /// Its value at the window's end (a cumulative amount excreted, a trough).
    ValueAtEnd,
}

impl ExposureKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auc => "auc",
            Self::Cmax => "cmax",
            Self::Tmax => "tmax",
            Self::ValueAtEnd => "value_at_end",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExposureRatio {
    pub id: String,
    pub metric: String,
    /// The arm in the numerator.
    pub arm: String,
    /// The arm in the denominator.
    pub reference: String,
}

impl Regimen {
    /// Each dose's time.
    pub fn times(&self) -> Vec<f64> {
        (0..self.doses)
            .map(|k| self.start + k as f64 * self.interval.unwrap_or(0.0))
            .collect()
    }

    fn validate(&self, what: &str) -> Result<()> {
        // The event layer's rule, stated here first: a dose amount is positive and finite. An
        // arm that gives nothing (a placebo, a metamorphic check) has no regimens, not a zero one.
        if !(self.amount.is_finite() && self.amount > 0.0) {
            return Err(refuse(format!(
                "{what}: amount {} is not a positive dose; an arm that gives nothing has no regimens",
                self.amount
            )));
        }
        if !self.start.is_finite() {
            return Err(refuse(format!("{what}: start is not finite")));
        }
        if self.doses == 0 {
            return Err(refuse(format!("{what}: at least one dose")));
        }
        match (self.doses, self.interval) {
            (n, None) if n > 1 => {
                return Err(refuse(format!("{what}: {n} doses need an interval")))
            }
            (_, Some(i)) if !(i.is_finite() && i > 0.0) => {
                return Err(refuse(format!("{what}: interval {i} is not positive")))
            }
            _ => {}
        }
        if let Some(d) = self.duration {
            if !(d.is_finite() && d > 0.0) {
                return Err(refuse(format!("{what}: duration {d} is not positive")));
            }
            if self.interval.is_some_and(|i| d > i) {
                return Err(refuse(format!(
                    "{what}: duration {d} exceeds the dosing interval"
                )));
            }
        }
        Ok(())
    }
}

impl PbpkProtocol {
    /// Self-checks that need no model: schema, unique ids, references, finite times.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PROTOCOL_SCHEMA {
            return Err(refuse(format!(
                "protocol `{}`: schema_version `{}` is not `{PROTOCOL_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        check_id(&self.id, "protocol")?;
        if self.context_of_use.question.trim().is_empty() {
            return Err(refuse(format!(
                "protocol `{}`: context_of_use.question is blank",
                self.id
            )));
        }
        if self.arms.is_empty() {
            return Err(refuse(format!("protocol `{}`: at least one arm", self.id)));
        }
        let mut arm_ids = BTreeSet::new();
        for arm in &self.arms {
            check_id(&arm.id, &format!("protocol `{}` arm", self.id))?;
            if !arm_ids.insert(arm.id.clone()) {
                return Err(refuse(format!(
                    "protocol `{}`: arm `{}` is declared twice",
                    self.id, arm.id
                )));
            }
            let what = format!("protocol `{}` arm `{}`", self.id, arm.id);
            // An arm with no regimens is undosed: every prediction is zero. Allowed.
            for regimen in &arm.regimens {
                regimen.validate(&what)?;
            }
            if arm.sampling.is_empty() {
                return Err(refuse(format!("{what}: at least one sampling schedule")));
            }
            for sampling in &arm.sampling {
                if sampling.times.is_empty() {
                    return Err(refuse(format!(
                        "{what}: sampling of `{}` has no times",
                        sampling.observation
                    )));
                }
                if sampling.times.iter().any(|t| !t.is_finite()) {
                    return Err(refuse(format!(
                        "{what}: sampling of `{}` has a non-finite time",
                        sampling.observation
                    )));
                }
                if sampling.times.windows(2).any(|w| w[1] <= w[0]) {
                    return Err(refuse(format!(
                        "{what}: sampling times of `{}` are not strictly increasing",
                        sampling.observation
                    )));
                }
            }
            if let Some(perpetrator) = &arm.perpetrator {
                check_id(&perpetrator.compound, &format!("{what} perpetrator"))?;
                if perpetrator.regimens.is_empty() {
                    return Err(refuse(format!("{what}: the perpetrator has no regimen")));
                }
                for regimen in &perpetrator.regimens {
                    regimen.validate(&format!("{what} perpetrator"))?;
                }
                if !(perpetrator.series_step.is_finite() && perpetrator.series_step > 0.0) {
                    return Err(refuse(format!(
                        "{what}: perpetrator series_step {} is not positive",
                        perpetrator.series_step
                    )));
                }
            }
        }
        let mut metric_ids = BTreeSet::new();
        for metric in &self.exposure_metrics {
            check_id(
                &metric.id,
                &format!("protocol `{}` exposure metric", self.id),
            )?;
            if !metric_ids.insert(metric.id.clone()) {
                return Err(refuse(format!(
                    "protocol `{}`: exposure metric `{}` is declared twice",
                    self.id, metric.id
                )));
            }
            if !(metric.window.start.is_finite()
                && metric.window.end.is_finite()
                && metric.window.start < metric.window.end)
            {
                return Err(refuse(format!(
                    "protocol `{}`: exposure metric `{}` has a window that is not an increasing \
                     finite interval",
                    self.id, metric.id
                )));
            }
        }
        let mut ratio_ids = BTreeSet::new();
        for ratio in &self.exposure_ratios {
            check_id(&ratio.id, &format!("protocol `{}` exposure ratio", self.id))?;
            if !ratio_ids.insert(ratio.id.clone()) {
                return Err(refuse(format!(
                    "protocol `{}`: exposure ratio `{}` is declared twice",
                    self.id, ratio.id
                )));
            }
            if !metric_ids.contains(&ratio.metric) {
                return Err(refuse(format!(
                    "protocol `{}`: exposure ratio `{}` names metric `{}`, which is not declared",
                    self.id, ratio.id, ratio.metric
                )));
            }
            for (role, arm) in [("arm", &ratio.arm), ("reference", &ratio.reference)] {
                if !arm_ids.contains(arm) {
                    return Err(refuse(format!(
                        "protocol `{}`: exposure ratio `{}` names {role} `{arm}`, which is not an \
                         arm",
                        self.id, ratio.id
                    )));
                }
            }
            if ratio.arm == ratio.reference {
                return Err(refuse(format!(
                    "protocol `{}`: exposure ratio `{}` compares arm `{}` with itself",
                    self.id, ratio.id, ratio.arm
                )));
            }
        }
        Ok(())
    }

    /// Checks the protocol against the model: every sampled observation and every metric's
    /// observation is declared, and every arm's routes are ones the model accepts.
    pub fn validate_against(&self, model: &PbpkModel) -> Result<()> {
        self.validate()?;
        for arm in &self.arms {
            for sampling in &arm.sampling {
                if model.observation(&sampling.observation).is_none() {
                    return Err(refuse(format!(
                        "protocol `{}` arm `{}` samples observation `{}`, which model `{}` does \
                         not declare",
                        self.id, arm.id, sampling.observation, model.id
                    )));
                }
            }
            for regimen in &arm.regimens {
                let accepted = match regimen.administration {
                    DoseAdministration::Iv => model.dosing.intravenous,
                    DoseAdministration::Extravascular => model.dosing.extravascular,
                };
                if !accepted {
                    return Err(refuse(format!(
                        "protocol `{}` arm `{}` doses by `{}`, which model `{}` does not accept",
                        self.id,
                        arm.id,
                        match regimen.administration {
                            DoseAdministration::Iv => "iv",
                            DoseAdministration::Extravascular => "extravascular",
                        },
                        model.id
                    )));
                }
            }
            if let Some(perpetrator) = &arm.perpetrator {
                match &model.interaction {
                    Some(interaction) if interaction.perpetrator == perpetrator.compound => {}
                    Some(interaction) => {
                        return Err(refuse(format!(
                            "protocol `{}` arm `{}` doses perpetrator `{}`, and model `{}` \
                             declares an interaction with `{}`",
                            self.id,
                            arm.id,
                            perpetrator.compound,
                            model.id,
                            interaction.perpetrator
                        )))
                    }
                    None => {
                        return Err(refuse(format!(
                            "protocol `{}` arm `{}` doses a perpetrator, and model `{}` declares \
                             no interaction",
                            self.id, arm.id, model.id
                        )))
                    }
                }
            }
        }
        for metric in &self.exposure_metrics {
            if model.observation(&metric.observation).is_none() {
                return Err(refuse(format!(
                    "protocol `{}`: exposure metric `{}` is of observation `{}`, which model `{}` \
                     does not declare",
                    self.id, metric.id, metric.observation, model.id
                )));
            }
        }
        Ok(())
    }

    pub fn arm(&self, id: &str) -> Option<&Arm> {
        self.arms.iter().find(|a| a.id == id)
    }

    /// The last sampled time of an arm.
    pub fn horizon(&self, arm: &Arm) -> f64 {
        arm.sampling
            .iter()
            .flat_map(|s| s.times.iter().copied())
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The protocol as a `mantra.qsp-protocol`: one experiment per arm, one condition with no
    /// covariate, each regimen's doses as interventions and each sampling as an output request.
    /// An arm with a perpetrator is refused by name: its interaction covariate is a series the
    /// trial writes, which a condition cannot carry.
    pub fn to_qsp_protocol(&self, model: &PbpkModel) -> Result<QspProtocol> {
        self.validate_against(model)?;
        let mut experiments = Vec::new();
        for arm in &self.arms {
            if arm.perpetrator.is_some() {
                return Err(refuse(format!(
                    "protocol `{}` arm `{}` doses a perpetrator; a population or calibration runs \
                     on arms without one (the perpetrator's concentration is a series a trial \
                     writes per subject)",
                    self.id, arm.id
                )));
            }
            let mut interventions = Vec::new();
            for regimen in &arm.regimens {
                for time in regimen.times() {
                    interventions.push(Intervention {
                        time,
                        order: Some(0),
                        action: Action::Dose {
                            administration: regimen.administration,
                            amount: Some(regimen.amount),
                            rate: None,
                            duration: regimen.duration,
                            lag: None,
                            bioavailability: None,
                        },
                    });
                }
            }
            experiments.push(Experiment {
                id: arm.id.clone(),
                condition: "baseline".into(),
                split: Split::Calibration,
                initial_state: InitialStatePolicy::Declared,
                description: arm.description.clone(),
                interventions,
                outputs: arm
                    .sampling
                    .iter()
                    .map(|s| OutputRequest {
                        endpoint: s.observation.clone(),
                        times: s.times.clone(),
                    })
                    .collect(),
            });
        }
        Ok(QspProtocol {
            schema_version: QSP_PROTOCOL_SCHEMA.into(),
            id: self.id.clone(),
            context_of_use: self.context_of_use.clone(),
            units: CanonicalEventUnits {
                time: model.units.time.clone(),
                amount: model.units.amount.clone(),
                concentration: model.units.concentration(),
            },
            covariates: Vec::new(),
            conditions: vec![Condition {
                id: "baseline".into(),
                description: Some("the model's own values; no covariate".into()),
                values: BTreeMap::new(),
            }],
            experiments,
        })
    }
}
