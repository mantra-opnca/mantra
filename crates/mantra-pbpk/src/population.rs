//! `mantra.pbpk-population/v1alpha1`: a virtual population (issue #342, slice 2). Variation is
//! declared per compiled parameter (body weight, fraction unbound, intrinsic clearance, ...), with
//! joint constraints and plausibility rules on a protocol's sampled observations; the draw,
//! acceptance and ledger are `mantra_qsp::cohort` unchanged, keyed per candidate, so the counts
//! of requested, accepted, rejected and failed candidates are the cohort's and every candidate
//! stays in the ledger with its status.

use crate::compile::Compiled;
use crate::compound::check_id;
use crate::protocol::PbpkProtocol;
use crate::refuse;
use mantra_model::{Expression, RuntimePolicy};
pub use mantra_qsp::cohort::Ledger;
use mantra_qsp::cohort::{
    self, AxisMeasure, CohortAxis, CohortReport, CohortRequest, LedgerRow, ParameterConstraint,
    PlausibilityRule, RuleCount, RuleRead, SamplingChart, COHORT_REQUEST_SCHEMA,
};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const POPULATION_SCHEMA: &str = "mantra.pbpk-population/v1alpha1";
pub const POPULATION_REPORT_SCHEMA: &str = "mantra.pbpk-population-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PbpkPopulation {
    pub schema_version: String,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Where the variation came from.
    pub provenance: String,
    /// How many candidates are drawn.
    pub size: usize,
    pub seed: u64,
    pub variation: Vec<Variation>,
    /// Joint constraints on the varied parameters' values, each an expression of the model
    /// grammar over `fixed` leaves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<Constraint>,
    /// Plausibility rules on the protocol's sampled observations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plausibility: Vec<Plausibility>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Variation {
    /// A compiled population parameter (`BW`, `<compound>_FU`, `<compound>_CLINT`, ...).
    pub parameter: String,
    pub measure: Measure,
    /// Bounds in the parameter's own unit; a draw outside them is `impossible_bounds`.
    pub lower: f64,
    pub upper: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Measure {
    /// Log-normal about the compiled value with the declared coefficient of variation.
    LogNormalCv { cv: f64 },
    /// Log-normal with a declared median and standard deviation of the logarithm.
    LogNormal { median: f64, sd_log: f64 },
    /// Uniform on `[lower, upper]` in the natural or the log chart.
    Uniform { chart: SamplingChart },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    pub id: String,
    pub expression: Expression,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Plausibility {
    pub id: String,
    pub arm: String,
    pub observation: String,
    pub read: RuleRead,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
}

/// What `pbpk population` writes beside the ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationReport {
    pub schema_version: String,
    pub population: String,
    pub protocol: String,
    pub model_semantic_hash: String,
    pub requested: usize,
    pub accepted: usize,
    /// Never simulated (`impossible_bounds`) or simulated and outside a rule (`implausible`).
    pub rejected: BTreeMap<String, usize>,
    /// Could not be simulated or read (`solver_failed`, `output_failed`, ...).
    pub failed: BTreeMap<String, usize>,
    pub rules: Vec<RuleCount>,
    /// The parameters varied, in the order of each ledger row's point.
    pub axes: Vec<String>,
    pub ledger_rows: usize,
    pub ledger_sha256: String,
    pub cohort: CohortReport,
}

impl PbpkPopulation {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != POPULATION_SCHEMA {
            return Err(refuse(format!(
                "population `{}`: schema_version `{}` is not `{POPULATION_SCHEMA}`",
                self.id, self.schema_version
            )));
        }
        check_id(&self.id, "population")?;
        if self.provenance.trim().is_empty() {
            return Err(refuse(format!(
                "population `{}`: provenance is blank",
                self.id
            )));
        }
        if self.size == 0 {
            return Err(refuse(format!("population `{}`: size is zero", self.id)));
        }
        if self.variation.is_empty() {
            return Err(refuse(format!(
                "population `{}`: no parameter varies",
                self.id
            )));
        }
        let mut seen = BTreeSet::new();
        for v in &self.variation {
            if !seen.insert(&v.parameter) {
                return Err(refuse(format!(
                    "population `{}`: `{}` varies twice",
                    self.id, v.parameter
                )));
            }
            if !(v.lower.is_finite() && v.upper.is_finite() && v.lower < v.upper) {
                return Err(refuse(format!(
                    "population `{}`: bounds [{}, {}] of `{}` are not an increasing finite \
                     interval",
                    self.id, v.lower, v.upper, v.parameter
                )));
            }
            match &v.measure {
                Measure::LogNormalCv { cv } if !(cv.is_finite() && *cv > 0.0) => {
                    return Err(refuse(format!(
                        "population `{}`: cv {cv} of `{}` is not positive",
                        self.id, v.parameter
                    )))
                }
                Measure::LogNormal { median, sd_log }
                    if !(median.is_finite()
                        && *median > 0.0
                        && sd_log.is_finite()
                        && *sd_log > 0.0) =>
                {
                    return Err(refuse(format!(
                        "population `{}`: log-normal of `{}` needs a positive median and sd_log",
                        self.id, v.parameter
                    )))
                }
                Measure::Uniform {
                    chart: SamplingChart::Log,
                } if v.lower <= 0.0 => {
                    return Err(refuse(format!(
                        "population `{}`: a log-uniform `{}` needs positive bounds",
                        self.id, v.parameter
                    )))
                }
                _ => {}
            }
        }
        let mut ids = BTreeSet::new();
        for c in &self.constraints {
            check_id(&c.id, &format!("population `{}` constraint", self.id))?;
            if !ids.insert(c.id.clone()) {
                return Err(refuse(format!(
                    "population `{}`: constraint `{}` is declared twice",
                    self.id, c.id
                )));
            }
            if c.lower.is_none() && c.upper.is_none() {
                return Err(refuse(format!(
                    "population `{}`: constraint `{}` has no bound",
                    self.id, c.id
                )));
            }
        }
        for p in &self.plausibility {
            check_id(
                &p.id,
                &format!("population `{}` plausibility rule", self.id),
            )?;
            if !ids.insert(p.id.clone()) {
                return Err(refuse(format!(
                    "population `{}`: rule `{}` is declared twice",
                    self.id, p.id
                )));
            }
            if p.lower.is_none() && p.upper.is_none() {
                return Err(refuse(format!(
                    "population `{}`: rule `{}` has no bound",
                    self.id, p.id
                )));
            }
        }
        Ok(())
    }

    /// The population as a cohort request over the compiled parameters; a varied parameter the
    /// package does not declare, or a rule's arm or observation the protocol does not, is refused
    /// by name.
    pub fn to_cohort_request(
        &self,
        compiled: &Compiled,
        protocol: &PbpkProtocol,
    ) -> Result<CohortRequest> {
        self.validate()?;
        let mut axes = Vec::new();
        for v in &self.variation {
            let parameter = compiled
                .package
                .scientific_model
                .parameters
                .iter()
                .find(|p| p.id.0 == v.parameter)
                .ok_or_else(|| {
                    refuse(format!(
                        "population `{}`: `{}` is not a population parameter of the compiled \
                         package",
                        self.id, v.parameter
                    ))
                })?;
            let measure = match &v.measure {
                Measure::LogNormalCv { cv } => AxisMeasure::LogNormal {
                    median: parameter.value,
                    sd_log: mantra_types::math::ln(1.0 + cv * cv).sqrt(),
                },
                Measure::LogNormal { median, sd_log } => AxisMeasure::LogNormal {
                    median: *median,
                    sd_log: *sd_log,
                },
                Measure::Uniform { chart } => AxisMeasure::Uniform { chart: *chart },
            };
            axes.push(CohortAxis {
                parameter: v.parameter.clone(),
                unit: parameter.unit.symbol.clone(),
                lower: v.lower,
                upper: v.upper,
                measure,
            });
        }
        let mut rules = Vec::new();
        for p in &self.plausibility {
            let arm = protocol.arm(&p.arm).ok_or_else(|| {
                refuse(format!(
                    "population `{}`: rule `{}` reads arm `{}`, which protocol `{}` does not \
                     declare",
                    self.id, p.id, p.arm, protocol.id
                ))
            })?;
            if !arm.sampling.iter().any(|s| s.observation == p.observation) {
                return Err(refuse(format!(
                    "population `{}`: rule `{}` reads observation `{}`, which arm `{}` does not \
                     sample",
                    self.id, p.id, p.observation, p.arm
                )));
            }
            rules.push(PlausibilityRule {
                id: p.id.clone(),
                experiment: p.arm.clone(),
                endpoint: p.observation.clone(),
                read: p.read.clone(),
                lower: p.lower,
                upper: p.upper,
            });
        }
        Ok(CohortRequest {
            schema_version: COHORT_REQUEST_SCHEMA.into(),
            digests: None,
            axes,
            constraints: self
                .constraints
                .iter()
                .map(|c| ParameterConstraint {
                    id: c.id.clone(),
                    expression: c.expression.clone(),
                    lower: c.lower,
                    upper: c.upper,
                })
                .collect(),
            rules,
            candidates: self.size,
            seed: self.seed,
        })
    }
}

/// Draws and screens the population over the protocol's arms (none with a perpetrator); the
/// ledger's bytes are the cohort's.
pub fn run(
    population: &PbpkPopulation,
    compiled: &Compiled,
    protocol: &PbpkProtocol,
    model: &crate::model::PbpkModel,
    policy: &RuntimePolicy,
) -> Result<(PopulationReport, Vec<u8>)> {
    let request = population.to_cohort_request(compiled, protocol)?;
    let qsp_protocol = protocol.to_qsp_protocol(model)?;
    let run = cohort::run(&compiled.package, &qsp_protocol, &request, policy)?;
    let report = summarize(population, protocol, compiled, run.report, &request)?;
    Ok((report, run.ledger))
}

fn summarize(
    population: &PbpkPopulation,
    protocol: &PbpkProtocol,
    compiled: &Compiled,
    cohort: CohortReport,
    request: &CohortRequest,
) -> Result<PopulationReport> {
    let mut rejected = BTreeMap::new();
    let mut failed = BTreeMap::new();
    let mut accepted = 0;
    for (key, count) in &cohort.counts {
        match key.as_str() {
            "accepted" => accepted = *count,
            "impossible_bounds" | "implausible" | "surrogate_screened" => {
                rejected.insert(key.clone(), *count);
            }
            _ => {
                failed.insert(key.clone(), *count);
            }
        }
    }
    Ok(PopulationReport {
        schema_version: POPULATION_REPORT_SCHEMA.into(),
        population: population.id.clone(),
        protocol: protocol.id.clone(),
        model_semantic_hash: compiled.package.semantic_hash()?,
        requested: cohort.candidates,
        accepted,
        rejected,
        failed,
        rules: cohort.rules.clone(),
        axes: request.axes.iter().map(|a| a.parameter.clone()).collect(),
        ledger_rows: cohort.ledger_rows,
        ledger_sha256: cohort.ledger_sha256.clone(),
        cohort,
    })
}

/// Reads a population ledger's bytes (the cohort ledger's format).
pub fn read_ledger(bytes: &[u8]) -> Result<Ledger> {
    cohort::read_ledger(bytes, None)
}

/// The accepted candidates of a ledger as parameter points, by axis id.
pub fn accepted_points(ledger: &Ledger) -> Vec<(usize, BTreeMap<String, f64>)> {
    ledger
        .rows
        .iter()
        .filter(|row| matches!(row.status, cohort::CandidateStatus::Accepted))
        .map(|row: &LedgerRow| {
            (
                row.candidate,
                ledger
                    .header
                    .axes
                    .iter()
                    .cloned()
                    .zip(row.point.iter().copied())
                    .collect(),
            )
        })
        .collect()
}
