//! Audits of a compiled PBPK package (issue #342, slice 0): the system's flow and volume
//! balances, and a mass ledger read from the states themselves along a solution, independent of
//! the package's own mass-balance output.

use crate::compile::Compiled;
use crate::refuse;
use crate::system::{PbpkSystem, FLOW_BALANCE_TOLERANCE};
use mantra_data::{EventKind, SegmentedPopulation};
use mantra_engine::output_trace::{
    compute_output_traces, OutputTraceInputs, OutputTraceRequest, RowQuantity, RowSource, Side,
    TraceContext, TraceSchedule, ValueStatus, OUTPUT_TRACE_REQUEST_SCHEMA,
};
use mantra_model::RuntimePolicy;
use mantra_types::{Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const AUDIT_SCHEMA: &str = "mantra.pbpk-audit/v1alpha1";

/// What `pbpk audit` writes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuditReport {
    pub schema_version: String,
    pub system: String,
    pub model: String,
    pub model_semantic_hash: String,
    pub flows: FlowAudit,
    pub volumes: VolumeAudit,
    /// The plan's unit report: every quantity verified, or the ones that were not.
    pub units: UnitAudit,
    /// The reaction declaration the plan proved: `derivatives == N v`.
    pub reactions: ReactionAudit,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mass_ledgers: Vec<MassLedger>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlowAudit {
    pub unit: String,
    pub cardiac_output: f64,
    pub organ_flow_total: f64,
    pub relative_imbalance: f64,
    pub tolerance: f64,
    pub balanced: bool,
    pub organ_flows: Vec<(String, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VolumeAudit {
    pub body_weight_kg: f64,
    pub total_volume_l: f64,
    /// Total organ volume per kilogram of body weight: a system whose organs weigh more than the
    /// body is wrong, and one far under 0.5 L/kg leaves most of the body unaccounted for.
    pub litres_per_kilogram: f64,
    pub organ_volumes_l: Vec<(String, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitAudit {
    pub verified: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unverified: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReactionAudit {
    pub states: usize,
    pub reactions: usize,
    /// The plan carries a verified reaction declaration (the compiler proved `N v`).
    pub proved: bool,
}

/// The mass ledger of one compound along one subject's solution, in the model's amount unit and
/// the compound's own mass (metabolites in parent-equivalent mass).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MassLedger {
    pub compound: String,
    pub subject: String,
    pub amount_unit: String,
    pub rows: Vec<MassLedgerRow>,
    /// The largest `|residual| / max(dosed, atol)` over the rows.
    pub max_relative_residual: f64,
    /// Rows whose states could not be read.
    pub failed_rows: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MassLedgerRow {
    pub time: f64,
    /// The amount dosed by this time (an infusion's share delivered so far).
    pub dosed: f64,
    pub body: f64,
    pub sinks: f64,
    pub metabolites: f64,
    /// `dosed - body - sinks - metabolites`.
    pub residual: f64,
}

pub fn flow_audit(system: &PbpkSystem) -> Result<FlowAudit> {
    let flows = system.resolved_flows()?;
    Ok(FlowAudit {
        unit: flows.unit,
        cardiac_output: flows.cardiac_output,
        organ_flow_total: flows.organ_flow_total,
        relative_imbalance: flows.relative_imbalance,
        tolerance: FLOW_BALANCE_TOLERANCE,
        balanced: flows.relative_imbalance.abs() <= FLOW_BALANCE_TOLERANCE,
        organ_flows: flows.organ_flows,
    })
}

pub fn volume_audit(system: &PbpkSystem) -> Result<VolumeAudit> {
    let bw = system
        .body_weight
        .positive_in_unit("kg", "system body_weight")?;
    let mut organ_volumes_l = Vec::new();
    let mut total = 0.0;
    for organ in &system.organs {
        let v = organ
            .volume
            .positive_in_unit("L", &format!("organ `{}` volume", organ.id))?;
        total += v;
        organ_volumes_l.push((organ.id.clone(), v));
    }
    Ok(VolumeAudit {
        body_weight_kg: bw,
        total_volume_l: total,
        litres_per_kilogram: total / bw,
        organ_volumes_l,
    })
}

pub fn unit_audit(compiled: &Compiled) -> UnitAudit {
    UnitAudit {
        verified: compiled.plan.unit_report.unverified.is_empty(),
        unverified: compiled.plan.unit_report.unverified.clone(),
    }
}

pub fn reaction_audit(compiled: &Compiled) -> ReactionAudit {
    match &compiled.plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => ReactionAudit {
            states: ode.compartments.len(),
            reactions: ode.reactions.as_ref().map_or(0, |r| r.ids.len()),
            proved: ode.reactions.is_some(),
        },
        _ => ReactionAudit {
            states: 0,
            reactions: 0,
            proved: false,
        },
    }
}

/// The dose a subject's records have delivered by `time`, in the document's amount unit: a bolus
/// at once, an infusion in proportion to the time elapsed of its duration.
pub fn dosed_by(subject: &mantra_data::SubjectEvents, time: f64) -> f64 {
    let mut total = 0.0;
    for record in &subject.events {
        if let EventKind::Dose {
            amount,
            rate,
            duration,
            ..
        } = &record.event
        {
            let amount = match (amount, rate, duration) {
                (Some(a), _, _) => *a,
                (None, Some(r), Some(d)) => r * d,
                _ => continue,
            };
            if time < record.time {
                continue;
            }
            match duration {
                Some(d) if *d > 0.0 => {
                    let fraction = ((time - record.time) / d).min(1.0);
                    total += amount * fraction;
                }
                _ => total += amount,
            }
        }
    }
    total
}

/// Reads every state of `compiled` for each subject of `population` on a grid and sums the mass
/// ledger of each compound.
pub fn mass_ledgers(
    compiled: &Compiled,
    population: &SegmentedPopulation,
    start: f64,
    end: f64,
    step: f64,
    policy: &RuntimePolicy,
) -> Result<Vec<MassLedger>> {
    if !(step > 0.0 && step.is_finite() && end > start) {
        return Err(refuse(format!(
            "mass ledger: the grid [{start}, {end}] by {step} is not an increasing finite grid"
        )));
    }
    let states: Vec<String> = match &compiled.plan.kernel {
        mantra_model::CompiledComponent::GenericOde(ode) => {
            ode.compartments.iter().map(|c| c.0.clone()).collect()
        }
        _ => {
            return Err(refuse(
                "mass ledger: the plan is not a generic_ode component",
            ))
        }
    };
    let request = OutputTraceRequest {
        schema_version: OUTPUT_TRACE_REQUEST_SCHEMA.into(),
        context: TraceContext::TypicalForSubject,
        schedule: TraceSchedule::Grid {
            start,
            end,
            step,
            event_side: Side::After,
        },
        row_quantities: states
            .iter()
            .map(|s| RowQuantity {
                id: SemanticId(s.clone()),
                source: RowSource::State {
                    compartment: SemanticId(s.clone()),
                },
                unit: None,
            })
            .collect(),
        subject_quantities: vec![],
        run_quantities: vec![],
    };
    let model_hash = compiled.package.semantic_hash()?;
    let report = compute_output_traces(
        &compiled.plan,
        population,
        &request,
        &OutputTraceInputs {
            model_hash,
            event_fingerprint: mantra_data::scenario_fingerprint(population)?,
            solver: policy.generic_ode_solver,
            threads: policy.num_threads.unwrap_or(1),
            evaluation: None,
        },
    )?;
    let amount_unit = compiled
        .package
        .scientific_model
        .components
        .iter()
        .find_map(|component| match component {
            mantra_model::StructuralComponent::GenericOde { state_units, .. } => {
                state_units.values().next().map(|u| u.symbol.clone())
            }
            _ => None,
        })
        .unwrap_or_default();
    let atol = policy.generic_ode_solver.tolerances.atol;
    let mut ledgers = Vec::new();
    for entry in &compiled.construct_map.mass_ledger {
        for subject in &population.subjects {
            let mut rows = Vec::new();
            let mut failed_rows = 0usize;
            let mut max_relative = 0.0f64;
            for row in report
                .rows
                .iter()
                .filter(|r| r.subject == subject.subject.0)
            {
                let read = |id: &str| -> Option<f64> {
                    row.values
                        .iter()
                        .find(|v| v.id.0 == id)
                        .and_then(|v| (v.status == ValueStatus::Ok).then_some(v.value).flatten())
                };
                let mut body = 0.0;
                let mut sinks = 0.0;
                let mut metabolites = 0.0;
                let mut failed = false;
                for s in &entry.body_states {
                    match read(s) {
                        Some(v) => body += v,
                        None => failed = true,
                    }
                }
                for (s, _) in &entry.sinks {
                    match read(s) {
                        Some(v) => sinks += v,
                        None => failed = true,
                    }
                }
                for (s, weight) in &entry.metabolite_states {
                    match read(s) {
                        Some(v) => metabolites += weight * v,
                        None => failed = true,
                    }
                }
                if failed {
                    failed_rows += 1;
                    continue;
                }
                let dosed = dosed_by(subject, row.time);
                let residual = dosed - body - sinks - metabolites;
                max_relative = max_relative.max(residual.abs() / dosed.abs().max(atol));
                rows.push(MassLedgerRow {
                    time: row.time,
                    dosed,
                    body,
                    sinks,
                    metabolites,
                    residual,
                });
            }
            ledgers.push(MassLedger {
                compound: entry.compound.clone(),
                subject: subject.subject.0.clone(),
                amount_unit: amount_unit.clone(),
                rows,
                max_relative_residual: max_relative,
                failed_rows,
            });
        }
    }
    Ok(ledgers)
}

/// The whole audit; `population` adds the mass ledgers.
pub fn audit(
    system: &PbpkSystem,
    compiled: &Compiled,
    population: Option<(&SegmentedPopulation, f64, f64, f64)>,
    policy: &RuntimePolicy,
) -> Result<AuditReport> {
    Ok(AuditReport {
        schema_version: AUDIT_SCHEMA.into(),
        system: system.id.clone(),
        model: compiled.plan.model.id.0.clone(),
        model_semantic_hash: compiled.package.semantic_hash()?,
        flows: flow_audit(system)?,
        volumes: volume_audit(system)?,
        units: unit_audit(compiled),
        reactions: reaction_audit(compiled),
        mass_ledgers: match population {
            Some((population, start, end, step)) => {
                mass_ledgers(compiled, population, start, end, step, policy)?
            }
            None => Vec::new(),
        },
    })
}
