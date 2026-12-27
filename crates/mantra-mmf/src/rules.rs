//! A criterion's rule applied to what the ledger read. A criterion is met only when its value was
//! read, satisfies the rule, and no finding stands that the plan did not accept in advance; every
//! other path says why.

use crate::assessment::{
    CriterionFinding, FindingCode, HumanAssertion, Observed, Outcome, Verdict,
};
use crate::evidence::{
    failed_subjects, flagged_blocks, rse_percent, simulation_of, stopped_searches, uncertainty,
    vpc_cells, Reading, Uncertainty,
};
use crate::plan::{Criterion, FitState, Measure, Rule};
use mantra_types::SemanticId;
use serde_json::Value;

/// What a rule gave.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub outcome: Outcome,
    pub rule: String,
    pub observed: Option<Observed>,
    pub reason: String,
    pub findings: Vec<CriterionFinding>,
    pub decided_by_assertion: Option<String>,
}

/// A number with every digit, in exponent form where the plain one is mostly zeros.
pub(crate) fn number(value: f64) -> String {
    let size = value.abs();
    if value != 0.0 && !(1e-4..1e15).contains(&size) {
        format!("{value:e}")
    } else {
        value.to_string()
    }
}

impl Measure {
    pub fn words(&self) -> String {
        match self {
            Self::ParameterEstimate { parameter } => format!("the estimate of {parameter}"),
            Self::ParameterRsePercent { parameter } => {
                format!("the relative standard error of {parameter} (%)")
            }
            Self::EtaShrinkagePercent { effect } => format!("the SD shrinkage of {effect} (%)"),
            Self::FailedSubjectFraction => "the fraction of subjects with no evaluation".into(),
            Self::FlaggedBlockFraction => {
                "the fraction of blocks the conditional-Hessian audit names".into()
            }
            Self::FailedSimulationFraction => "the fraction of simulation tasks that failed".into(),
            Self::VpcQuantilesOutsideInterval => {
                "the fraction of observed VPC quantiles outside their simulated interval".into()
            }
            Self::ReportedValue { pointer, .. } => format!("the reported value at `{pointer}`"),
        }
    }

    /// The finding this measure itself puts a number on, which therefore does not also stop it.
    fn measures(&self, code: FindingCode) -> bool {
        match self {
            Self::FailedSubjectFraction => code == FindingCode::FailedSubjects,
            Self::FlaggedBlockFraction => code == FindingCode::ConditionalHessianFlagged,
            Self::FailedSimulationFraction => code == FindingCode::FailedSimulationTasks,
            Self::ParameterEstimate { .. }
            | Self::ParameterRsePercent { .. }
            | Self::EtaShrinkagePercent { .. }
            | Self::VpcQuantilesOutsideInterval
            | Self::ReportedValue { .. } => false,
        }
    }

    /// Whether the value rests on the parameter uncertainty.
    fn reads_uncertainty(&self) -> bool {
        match self {
            Self::ParameterRsePercent { .. } | Self::ReportedValue { .. } => true,
            Self::ParameterEstimate { .. }
            | Self::EtaShrinkagePercent { .. }
            | Self::FailedSubjectFraction
            | Self::FlaggedBlockFraction
            | Self::FailedSimulationFraction
            | Self::VpcQuantilesOutsideInterval => false,
        }
    }

    fn read(&self, reading: &Reading) -> Result<Observed, String> {
        let observed = |value: f64, unit: Option<&str>, denominator: Option<usize>| {
            if value.is_finite() {
                Ok(Observed {
                    description: self.words(),
                    value,
                    unit: unit.map(str::to_string),
                    denominator: denominator.map(|n| n as u64),
                })
            } else {
                Err(format!("{} is not a finite number", self.words()))
            }
        };
        let fraction = |counts: Option<(usize, usize)>, what: &str| match counts {
            Some((count, of)) if of > 0 => observed(count as f64 / of as f64, None, Some(of)),
            Some(_) | None => Err(format!("the evidence holds no {what}")),
        };
        let fit = || {
            reading
                .fit
                .as_ref()
                .ok_or("the evidence holds no marginal fit")
        };
        match self {
            Self::ParameterEstimate { parameter } => {
                let model = fit()?.model();
                let found = model
                    .parameters
                    .iter()
                    .find(|p| p.id == SemanticId(parameter.clone()))
                    .ok_or_else(|| format!("the fitted model has no parameter `{parameter}`"))?;
                observed(found.value, Some(&found.unit.symbol), None)
            }
            Self::ParameterRsePercent { parameter } => {
                fit()?;
                rse_percent(&reading.json, parameter)
                    .ok_or_else(|| {
                        format!("the uncertainty report gives no relative standard error of `{parameter}`")
                    })
                    .and_then(|value| observed(value, Some("%"), None))
            }
            Self::EtaShrinkagePercent { effect } => {
                fit()?;
                reading
                    .json
                    .pointer("/diagnostics/eta_shrinkage")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .find(|s| s.get("name").and_then(Value::as_str) == Some(effect.as_str()))
                    .and_then(|s| s.get("sd_shrinkage_percent")?.as_f64())
                    .ok_or_else(|| format!("the fit reports no shrinkage of `{effect}`"))
                    .and_then(|value| observed(value, Some("%"), None))
            }
            Self::FailedSubjectFraction => {
                fit()?;
                fraction(failed_subjects(&reading.json), "count of failed subjects")
            }
            // No audit in the result is a fit whose every block is clear of the flag, or one the
            // audit does not cover: the result does not say which, so it is not read as zero.
            Self::FlaggedBlockFraction => fraction(
                flagged_blocks(fit()?),
                "conditional-Hessian audit (a fit writes one where it names a block)",
            ),
            Self::FailedSimulationFraction => fraction(
                simulation_of(&reading.json).and_then(|s| {
                    let tasks = reading
                        .entry
                        .counts
                        .iter()
                        .find(|c| c.name == "failed simulation tasks")?;
                    Some((s.failed, tasks.of as usize))
                }),
                "simulation",
            ),
            Self::VpcQuantilesOutsideInterval => fraction(
                vpc_cells(&reading.json).map(|(_, outside, cells)| (outside, cells)),
                "binned VPC summary",
            ),
            Self::ReportedValue {
                pointer,
                denominator,
            } => {
                let number = |pointer: &str| {
                    reading
                        .json
                        .pointer(pointer)
                        .and_then(Value::as_f64)
                        .ok_or_else(|| format!("the report has no number at `{pointer}`"))
                };
                let value = number(pointer)?;
                let of = match denominator {
                    Some(pointer) => Some(
                        reading
                            .json
                            .pointer(pointer)
                            .and_then(Value::as_u64)
                            .ok_or_else(|| format!("the report has no count at `{pointer}`"))?
                            as usize,
                    ),
                    None => None,
                };
                observed(value, None, of)
            }
        }
    }
}

fn state(state: FitState, reading: &Reading) -> Result<bool, String> {
    let fit = reading
        .fit
        .as_ref()
        .ok_or("the evidence holds no marginal fit")?;
    match state {
        FitState::Converged => Ok(fit.converged()),
        FitState::AllSubjectsEvaluated => failed_subjects(&reading.json)
            .map(|(failed, _)| failed == 0)
            .ok_or_else(|| "the fit does not count its failed subjects".into()),
        FitState::AllModeSearchesConverged => stopped_searches(&reading.json)
            .map(|(stopped, _)| stopped == 0)
            .ok_or_else(|| "the fit does not record its mode searches".into()),
        FitState::ConditionalHessianAuditClear => {
            Ok(flagged_blocks(fit).is_none_or(|(flagged, _)| flagged == 0))
        }
        FitState::UncertaintyQualified => match uncertainty(fit) {
            Uncertainty::Qualified => Ok(true),
            Uncertainty::Unqualified(_) => Ok(false),
            Uncertainty::Unavailable(why) => Err(why),
        },
    }
}

/// The finding a state is the denial of.
fn denied_by(state: FitState, code: FindingCode) -> bool {
    match state {
        FitState::Converged => code == FindingCode::FitNotConverged,
        FitState::AllSubjectsEvaluated => code == FindingCode::FailedSubjects,
        FitState::AllModeSearchesConverged => code == FindingCode::ModeSearchStoppedShort,
        FitState::ConditionalHessianAuditClear => code == FindingCode::ConditionalHessianFlagged,
        FitState::UncertaintyQualified => matches!(
            code,
            FindingCode::UncertaintyUnqualified | FindingCode::UncertaintyUnavailable
        ),
    }
}

impl Rule {
    pub fn words(&self) -> String {
        match self {
            Self::Range {
                measure,
                lower,
                upper,
                minimum_denominator,
            } => {
                let measure = measure.words();
                let number = |bound: &f64| number(*bound);
                let mut words = match (lower, upper) {
                    (Some(l), Some(u)) => {
                        format!("{measure} is between {} and {}", number(l), number(u))
                    }
                    (Some(l), None) => format!("{measure} is at least {}", number(l)),
                    (None, Some(u)) => format!("{measure} is at most {}", number(u)),
                    (None, None) => measure,
                };
                if let Some(n) = minimum_denominator {
                    words.push_str(&format!(", over at least {n} units"));
                }
                words
            }
            Self::State { state } => state.words().into(),
            Self::HumanJudgement { rule } => format!("a named person decides: {rule}"),
        }
    }

    /// Whether a finding of the evidence bears on this rule.
    fn concerns(&self, code: FindingCode) -> bool {
        let about_uncertainty = matches!(
            code,
            FindingCode::UncertaintyUnqualified | FindingCode::UncertaintyUnavailable
        );
        match self {
            Self::Range { measure, .. } => {
                !measure.measures(code) && (measure.reads_uncertainty() || !about_uncertainty)
            }
            Self::State { state } => !denied_by(*state, code) && !about_uncertainty,
            Self::HumanJudgement { .. } => true,
        }
    }
}

/// Decides one criterion from its evidence and the recorded assertions.
pub fn decide(criterion: &Criterion, reading: &Reading, assertions: &[HumanAssertion]) -> Decision {
    let mut findings: Vec<CriterionFinding> = reading
        .entry
        .findings
        .iter()
        .filter(|f| criterion.rule.concerns(f.code))
        .map(|f| CriterionFinding {
            code: f.code,
            message: f.message.clone(),
            accepted_because: criterion
                .accepts
                .iter()
                .find(|a| a.finding == f.code)
                .map(|a| a.rationale.clone()),
        })
        .collect();
    let mut decision = Decision {
        outcome: Outcome::Indeterminate,
        rule: criterion.rule.words(),
        observed: None,
        reason: String::new(),
        findings: Vec::new(),
        decided_by_assertion: None,
    };
    let codes = |findings: &[CriterionFinding], fatal: bool| {
        let mut names: Vec<&str> = findings
            .iter()
            .filter(|f| f.accepted_because.is_none() && f.code.acceptable() != fatal)
            .map(|f| f.code.name())
            .collect();
        names.dedup();
        names.join(", ")
    };
    if findings
        .iter()
        .any(|f| f.code == FindingCode::EvidenceNotSupplied)
    {
        decision.outcome = Outcome::NotRun;
        decision.reason = "the planned evidence was not supplied".into();
        decision.findings = findings;
        return decision;
    }
    let fatal = codes(&findings, true);
    if !fatal.is_empty() {
        decision.reason = format!("the evidence cannot decide this criterion: {fatal}");
        decision.findings = findings;
        return decision;
    }
    let mut lacking = |code: FindingCode, message: String| {
        findings.push(CriterionFinding {
            code,
            message: message.clone(),
            accepted_because: None,
        });
        message
    };
    let satisfied = match &criterion.rule {
        Rule::Range {
            measure,
            lower,
            upper,
            minimum_denominator,
        } => match measure.read(reading) {
            Err(why) => Err(lacking(FindingCode::MeasureUnavailable, why)),
            Ok(observed) => {
                let value = observed.value;
                let units = observed.denominator;
                decision.observed = Some(observed);
                match (minimum_denominator, units) {
                    (Some(needed), Some(units)) if units < *needed => Err(lacking(
                        FindingCode::TooFewUnits,
                        format!("the value is over {units} units, and the rule needs {needed}"),
                    )),
                    (Some(_), None) => Err(lacking(
                        FindingCode::TooFewUnits,
                        "the value states no denominator, and the rule needs one".into(),
                    )),
                    (Some(_) | None, _) => Ok(lower.is_none_or(|bound| value >= bound)
                        && upper.is_none_or(|bound| value <= bound)),
                }
            }
        },
        Rule::State { state: wanted } => match state(*wanted, reading) {
            Err(why) => Err(lacking(FindingCode::MeasureUnavailable, why)),
            Ok(holds) => {
                decision.observed = Some(Observed {
                    description: format!("{} (1 yes, 0 no)", wanted.words()),
                    value: f64::from(u8::from(holds)),
                    unit: None,
                    denominator: None,
                });
                Ok(holds)
            }
        },
        Rule::HumanJudgement { .. } => {
            let verdicts: Vec<(&HumanAssertion, Verdict)> = assertions
                .iter()
                .filter(|a| a.criterion.as_deref() == Some(criterion.id.as_str()))
                .filter_map(|a| Some((a, a.verdict?)))
                .collect();
            match verdicts.as_slice() {
                [(assertion, verdict)] => {
                    decision.decided_by_assertion = Some(assertion.id.clone());
                    match verdict {
                        Verdict::Met => Ok(true),
                        Verdict::NotMet => Ok(false),
                        Verdict::Indeterminate => {
                            Err(format!("{} judged it indeterminate", assertion.by.name))
                        }
                    }
                }
                [] => Err(lacking(
                    FindingCode::NoHumanAssertion,
                    "no named person has decided it".into(),
                )),
                several => Err(lacking(
                    FindingCode::NoHumanAssertion,
                    format!("{} assertions decide it, and one is needed", several.len()),
                )),
            }
        }
    };
    let open = codes(&findings, false);
    (decision.outcome, decision.reason) = match satisfied {
        Err(why) => (Outcome::Indeterminate, why),
        // A failure is not softened by what else is wrong with the evidence.
        Ok(false) => (Outcome::NotMet, "the rule is not satisfied".into()),
        Ok(true) if !open.is_empty() => (
            Outcome::Indeterminate,
            format!("the rule is satisfied, but the plan did not accept in advance: {open}"),
        ),
        Ok(true) => {
            let mut accepted: Vec<&str> = findings
                .iter()
                .filter(|f| f.accepted_because.is_some())
                .map(|f| f.code.name())
                .collect();
            accepted.dedup();
            let reason = if accepted.is_empty() {
                "the rule is satisfied".into()
            } else {
                format!(
                    "the rule is satisfied, with findings the plan accepted in advance: {}",
                    accepted.join(", ")
                )
            };
            (Outcome::Met, reason)
        }
    };
    if let Some(assertion) = &decision.decided_by_assertion {
        decision
            .reason
            .push_str(&format!(" (human assertion `{assertion}`)"));
    }
    decision.findings = findings;
    decision
}
