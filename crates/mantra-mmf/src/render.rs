//! The two Markdown renderings of a completed assessment. Each is a pure function of the
//! documents, so a verifier renders them again and compares bytes. A number appears as the ledger
//! holds it, and a missing statement appears as missing.

use crate::assessment::{
    AssessmentResult, Binding, DimensionResult, EvidenceSource, LedgerEntry, MmfAssessment,
    Observed,
};
use crate::export::{Disclosure, Disposition, MmfExportManifest, NOTICE};
use crate::plan::{EvidenceClass, MmfEvidencePlan, ResultsSeen};
use crate::request::{HolderOperation, MmfRequest, ModelRole, Party, UseScope};
use crate::rules::number;
use mantra_types::DoseAdministration;
use std::fmt::Write as _;

/// Text on one line, safe in a table cell.
fn cell(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

struct Page(String);

impl Page {
    fn heading(&mut self, level: usize, text: &str) {
        let _ = write!(self.0, "{} {}\n\n", "#".repeat(level), cell(text));
    }

    fn line(&mut self, text: &str) {
        let _ = writeln!(self.0, "{}", cell(text));
    }

    fn paragraph(&mut self, text: &str) {
        let _ = write!(self.0, "{}\n\n", cell(text));
    }

    fn table(&mut self, header: &[&str], rows: Vec<Vec<String>>) {
        if rows.is_empty() {
            self.paragraph("None.");
            return;
        }
        let _ = writeln!(self.0, "| {} |", header.join(" | "));
        let _ = writeln!(self.0, "|{}", "---|".repeat(header.len()));
        for row in rows {
            let row: Vec<String> = row.iter().map(|c| cell(c)).collect();
            let _ = writeln!(self.0, "| {} |", row.join(" | "));
        }
        self.0.push('\n');
    }

    fn list(&mut self, items: impl IntoIterator<Item = String>, none: &str) {
        let mut any = false;
        for item in items {
            any = true;
            self.line(&format!("- {item}"));
        }
        if !any {
            self.line(none);
        }
        self.0.push('\n');
    }
}

fn person(party: &Party) -> String {
    match &party.role {
        Some(role) => format!("{} ({role})", party.name),
        None => party.name.clone(),
    }
}

fn observed(value: Option<&Observed>) -> String {
    value.map_or_else(
        || "no value was read".into(),
        |o| {
            let unit = o.unit.as_ref().map(|u| format!(" {u}")).unwrap_or_default();
            let of = o
                .denominator
                .map(|n| format!(" (over {n})"))
                .unwrap_or_default();
            format!("{}{unit}{of}", number(o.value))
        },
    )
}

fn bound(binding: Option<&Binding>) -> String {
    binding.map_or_else(
        || "not recorded".into(),
        |b| {
            let id = b.pinned_as.as_deref().unwrap_or("not pinned");
            format!("{id} `{}`", b.recorded)
        },
    )
}

fn or_missing(value: Option<&String>) -> String {
    value.cloned().unwrap_or_else(|| "not recorded".into())
}

fn dimensions(rows: &[DimensionResult]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|d| vec![d.dimension.clone(), d.fit.name().into(), d.message.clone()])
        .collect()
}

fn scope(scope: &UseScope) -> Vec<Vec<String>> {
    let not = || "not declared".to_string();
    let list = |values: &[String]| {
        if values.is_empty() {
            not()
        } else {
            values.join(", ")
        }
    };
    let routes: Vec<String> = scope
        .routes
        .iter()
        .map(|r| match r {
            DoseAdministration::Iv => "iv".into(),
            DoseAdministration::Extravascular => "extravascular".into(),
        })
        .collect();
    let mut rows = vec![
        vec![
            "population".into(),
            scope.population.clone().unwrap_or_else(not),
        ],
        vec!["product".into(), scope.product.clone().unwrap_or_else(not)],
        vec!["formulation".into(), list(&scope.formulations)],
        vec!["route".into(), list(&routes)],
        vec![
            "dose amount".into(),
            scope
                .dose_amount
                .as_ref()
                .map_or_else(not, |d| format!("{} to {} {}", d.lower, d.upper, d.unit)),
        ],
        vec!["endpoint".into(), list(&scope.endpoints)],
    ];
    rows.extend(scope.covariates.iter().map(|c| {
        vec![
            format!("covariate {}", c.covariate),
            format!("{} to {} {}", c.range.lower, c.range.upper, c.range.unit),
        ]
    }));
    rows
}

fn result_of(document: &MmfAssessment) -> Result<&AssessmentResult, String> {
    document
        .result
        .as_ref()
        .ok_or_else(|| "the assessment has no result to render".into())
}

/// The draft model analysis report.
pub fn model_analysis_report(
    request: &MmfRequest,
    plan: &MmfEvidencePlan,
    document: &MmfAssessment,
) -> Result<String, String> {
    let result = result_of(document)?;
    let mut page = Page(String::new());
    page.line(&format!("# Draft model analysis report: {}", request.title));
    page.0.push('\n');
    page.paragraph(NOTICE);
    page.paragraph(&format!(
        "Request `{}`, plan `{}` version {}, assessment `{}` of {}. Claims digest `{}`.",
        request.request_id,
        plan.plan_id,
        plan.version,
        document.assessment_id,
        document.assessed_on,
        result.claims_sha256
    ));

    page.heading(2, "1. Outcomes and open points");
    let c = &result.counts;
    page.paragraph(&format!(
        "Of {} prespecified criteria: {} met, {} not met, {} indeterminate, {} not run. There is no overall verdict: whether these outcomes are enough for the decision is for the reviewers.",
        c.criteria, c.met, c.not_met, c.indeterminate, c.not_run
    ));
    page.table(
        &["Criterion", "Class", "Outcome", "Observed", "Reason"],
        result
            .criteria
            .iter()
            .map(|c| {
                vec![
                    c.criterion.clone(),
                    c.class.name().into(),
                    c.outcome.name().into(),
                    observed(c.observed.as_ref()),
                    c.reason.clone(),
                ]
            })
            .collect(),
    );
    page.paragraph("What the packet leaves open:");
    page.table(
        &["About", "Gap"],
        result
            .gaps
            .iter()
            .map(|g| vec![g.about.clone(), g.message.clone()])
            .collect(),
    );

    page.heading(2, "2. Question and context of use");
    page.table(
        &["Field", "As the holder states it"],
        vec![
            vec![
                "Holder".into(),
                request
                    .holder
                    .as_ref()
                    .map_or_else(|| "not supplied".into(), person),
            ],
            vec!["Type".into(), request.mmf_type.words().into()],
            vec!["Profile".into(), request.profile.name().into()],
            vec!["Question".into(), request.question.clone()],
            vec![
                "Intended decision".into(),
                request.intended_decision.clone(),
            ],
            vec![
                "Scientific rationale".into(),
                request.scientific_rationale.clone(),
            ],
            vec![
                format!("Context of use `{}`", request.context_of_use.id),
                request.context_of_use.statement.clone(),
            ],
            vec![
                "Model influence".into(),
                format!(
                    "{}: {}",
                    request.model_influence.level.word(),
                    request.model_influence.rationale
                ),
            ],
            vec![
                "Consequence of a wrong decision".into(),
                format!(
                    "{}: {}",
                    request.decision_consequence.level.word(),
                    request.decision_consequence.rationale
                ),
            ],
        ],
    );
    page.table(
        &["Dimension", "Declared"],
        scope(&request.context_of_use.scope),
    );
    for (title, items) in [
        ("Assumptions:", &request.context_of_use.assumptions),
        ("Limitations:", &request.limitations),
        ("Exclusions:", &request.exclusions),
    ] {
        page.paragraph(title);
        page.list(items.iter().cloned(), "None stated.");
    }

    page.heading(2, "3. Models and data");
    page.table(
        &["Model", "Role", "Scientific hash"],
        request
            .subject
            .models
            .iter()
            .map(|m| {
                let role = match m.role {
                    ModelRole::Assessed => "assessed",
                    ModelRole::SensitivityAlternative => "sensitivity alternative",
                    ModelRole::SimulationTruth => "simulation truth",
                };
                vec![m.id.clone(), role.into(), format!("`{}`", m.semantic_hash)]
            })
            .collect(),
    );
    page.paragraph(&format!(
        "Objective: {}. Engine version: {}.",
        request.subject.objective, request.subject.engine_version
    ));
    page.table(
        &[
            "Data",
            "Role",
            "Subjects",
            "Records by state",
            "Source",
            "SHA-256",
        ],
        result
            .data
            .iter()
            .map(|d| {
                let records: Vec<String> = d
                    .records
                    .iter()
                    .map(|(state, n)| format!("{state} {n}"))
                    .collect();
                let source = request
                    .subject
                    .data
                    .iter()
                    .find(|pin| pin.id == d.data)
                    .and_then(|pin| pin.source.clone());
                vec![
                    d.data.clone(),
                    d.role.word().into(),
                    d.subjects
                        .map_or_else(|| "not supplied".into(), |n| n.to_string()),
                    if d.read {
                        records.join(", ")
                    } else {
                        "not supplied".into()
                    },
                    source.unwrap_or_else(|| "not stated".into()),
                    format!("`{}`", d.sha256),
                ]
            })
            .collect(),
    );
    page.paragraph("The declared context against the development and external data:");
    page.table(
        &["Dimension", "Support", "Detail"],
        dimensions(&result.context_support),
    );

    page.heading(2, "4. Evidence plan");
    page.paragraph(&format!(
        "Declared on {}{}, pinned as `{}`.",
        plan.declared_on,
        plan.declared_by
            .as_ref()
            .map(|by| format!(" by {}", person(by)))
            .unwrap_or_default(),
        result.plan_sha256
    ));
    if let Some(revision) = &plan.revision {
        page.paragraph(&format!(
            "This version supersedes `{}`: {}",
            revision.supersedes_sha256, revision.reason
        ));
        page.paragraph(&match &revision.results_seen {
            ResultsSeen::None => {
                "Its author states that no result had been seen when it was written.".into()
            }
            ResultsSeen::Seen {
                evidence,
                statement,
            } => format!(
                "Results seen before it was written: {}. {statement}",
                evidence.join(", ")
            ),
        });
    }
    page.table(
        &["Criterion", "Statement", "Rationale", "Rule", "Evidence"],
        plan.criteria
            .iter()
            .map(|c| {
                vec![
                    c.id.clone(),
                    c.statement.clone(),
                    c.rationale.clone(),
                    c.rule.words(),
                    c.evidence.clone(),
                ]
            })
            .collect(),
    );

    page.heading(2, "5. Evidence by class");
    page.paragraph(
        "Verification of the software is about MANTRA. It is not evidence that a model is fit for a use.",
    );
    for class in EvidenceClass::ALL {
        page.heading(3, class.name());
        let criteria: Vec<_> = result
            .criteria
            .iter()
            .filter(|c| c.class == class)
            .collect();
        let entries: Vec<_> = result
            .ledger
            .iter()
            .filter(|e| e.planned_class == class)
            .collect();
        if criteria.is_empty() && entries.is_empty() {
            page.paragraph("The plan declares no criterion of this class.");
            continue;
        }
        for entry in entries {
            ledger_entry(&mut page, entry);
        }
        for c in criteria {
            page.paragraph(&format!(
                "**{}: {}.** Rule: {}. Observed: {}. Reason: {}.",
                c.criterion,
                c.outcome.name(),
                c.rule,
                observed(c.observed.as_ref()),
                c.reason
            ));
            if !c.findings.is_empty() {
                page.list(
                    c.findings.iter().map(|f| {
                        let accepted = f.accepted_because.as_ref().map_or_else(
                            || "not accepted by the plan".to_string(),
                            |why| format!("accepted in advance: {why}"),
                        );
                        format!("{}: {} ({accepted})", f.code.name(), f.message)
                    }),
                    "",
                );
            }
        }
    }

    page.heading(2, "6. Applicability to other uses");
    if document.candidate_uses.is_empty() {
        page.paragraph("No other use was put to this packet.");
    }
    for applicability in &result.applicability {
        let statement = document
            .candidate_uses
            .iter()
            .find(|u| u.id == applicability.candidate_use)
            .map(|u| u.statement.as_str())
            .unwrap_or_default();
        page.paragraph(&format!(
            "**{}: {}.** {statement} Finding: {}.",
            applicability.candidate_use,
            applicability.standing.words(),
            applicability.message
        ));
        page.table(
            &["Dimension", "Fit", "Detail"],
            dimensions(&applicability.dimensions),
        );
    }

    page.heading(2, "7. Changes since the previous assessment");
    match &result.against_previous {
        None => page.paragraph("No previous assessment was supplied."),
        Some(against) => {
            page.paragraph(&format!(
                "Against `{}`. These earlier claims no longer stand on the same inputs, and the outcomes above replace them:",
                against.assessment_sha256
            ));
            page.table(
                &["Criterion", "Earlier outcome", "What changed"],
                against
                    .invalidated
                    .iter()
                    .map(|c| {
                        let changed: Vec<&str> = c.changed.iter().map(|x| x.words()).collect();
                        vec![
                            c.criterion.clone(),
                            c.previous_outcome.name().into(),
                            changed.join(", "),
                        ]
                    })
                    .collect(),
            );
            page.paragraph("On unchanged inputs:");
            page.list(against.unchanged.iter().cloned(), "None.");
        }
    }

    page.heading(2, "8. Statements by people");
    page.paragraph(
        "Everything in this section is a person's statement, recorded as supplied. MANTRA checks none of it.",
    );
    page.table(
        &["Assertion", "By", "Date", "Criterion", "Text"],
        document
            .assertions
            .iter()
            .map(|a| {
                vec![
                    a.id.clone(),
                    person(&a.by),
                    a.date.clone(),
                    a.criterion.clone().unwrap_or_else(|| "none".into()),
                    a.text.clone(),
                ]
            })
            .collect(),
    );
    page.paragraph("Material the holder cites:");
    page.table(
        &["Id", "Citation", "Supplied by", "Date", "Text"],
        request
            .cited_material
            .iter()
            .map(|m| {
                vec![
                    m.id.clone(),
                    m.citation.clone(),
                    person(&m.supplied_by),
                    m.date.clone(),
                    m.text.clone().unwrap_or_else(|| "not supplied".into()),
                ]
            })
            .collect(),
    );
    page.paragraph("Sign-offs:");
    page.table(
        &["By", "Date", "Statement", "Signs these claims"],
        document
            .sign_offs
            .iter()
            .zip(&result.sign_offs)
            .map(|(s, status)| {
                vec![
                    person(&s.by),
                    s.date.clone(),
                    s.statement.clone(),
                    if status.current {
                        "yes".into()
                    } else {
                        "no: it signed other claims".into()
                    },
                ]
            })
            .collect(),
    );
    Ok(page.0)
}

fn ledger_entry(page: &mut Page, entry: &LedgerEntry) {
    let source = match &entry.source {
        None => "not supplied".into(),
        Some(EvidenceSource::RunBundle { .. }) => "supplied as a run bundle".into(),
        Some(EvidenceSource::ProjectAttempt { attempt_id }) => {
            format!("supplied as project attempt `{attempt_id}`")
        }
        Some(EvidenceSource::Document { .. }) => "supplied as a document".into(),
        Some(EvidenceSource::Reference {
            citation,
            supplied_by,
        }) => format!("cited by {}: {citation}", person(supplied_by)),
    };
    page.paragraph(&format!(
        "Evidence `{}`, {source}: {}.",
        entry.evidence, entry.artifact
    ));
    let mut rows = Vec::new();
    let mut row = |name: &str, value: String| rows.push(vec![name.to_string(), value]);
    if let Some(sha256) = &entry.sha256 {
        row("SHA-256", format!("`{sha256}`"));
        row("status", or_missing(entry.status.as_ref()));
        row("engine version", or_missing(entry.engine_version.as_ref()));
        row("made at", or_missing(entry.created_at.as_ref()));
        row("model", bound(entry.model.as_ref()));
        row("data", bound(entry.data.as_ref()));
    }
    for (name, value) in [
        ("objective", &entry.objective),
        ("optimizer", &entry.optimizer),
        ("numerical mode", &entry.numerical_mode),
        ("platform", &entry.platform),
    ] {
        if let Some(value) = value {
            row(name, value.clone());
        }
    }
    if !entry.made_from.is_empty() {
        row("made from", entry.made_from.join(", "));
    }
    for count in &entry.counts {
        row(&count.name, format!("{} of {}", count.count, count.of));
    }
    if !rows.is_empty() {
        page.table(&["Field", "Recorded"], rows);
    }
    if !entry.estimates.is_empty() {
        page.table(
            &[
                "Parameter",
                "Estimate",
                "Unit",
                "Relative standard error (%)",
            ],
            entry
                .estimates
                .iter()
                .map(|e| {
                    vec![
                        e.parameter.clone(),
                        number(e.value),
                        e.unit.clone(),
                        e.rse_percent.map_or_else(|| "none reported".into(), number),
                    ]
                })
                .collect(),
        );
    }
    if !entry.findings.is_empty() {
        page.paragraph("Findings in the evidence:");
        page.list(
            entry
                .findings
                .iter()
                .map(|f| format!("{}: {}", f.code.name(), f.message)),
            "",
        );
    }
}

/// The orientation file: what is in the packet, how it was made and what is not there. `manifest`
/// lists every file but this one.
pub fn orientation(
    request: &MmfRequest,
    plan: &MmfEvidencePlan,
    document: &MmfAssessment,
    manifest: &MmfExportManifest,
) -> Result<String, String> {
    let result = result_of(document)?;
    let mut page = Page(String::new());
    page.line(&format!("# Orientation: {}", request.title));
    page.0.push('\n');
    page.paragraph(NOTICE);
    page.paragraph(match manifest.disclosure {
        Disclosure::Full => "This is a full export: every file the assessment read is here.",
        Disclosure::Restricted => {
            "This is a restricted export. It does not hold everything its claims rest on: the files below marked withheld, and the items listed under \"What cannot be made again\", are not here."
        }
    });
    page.heading(2, "Where to start");
    page.list(
        [
            "`report/model-analysis-report.md`: the draft report, with every outcome and gap.".to_string(),
            "`assessment-result.json`: the same as data; `manifest.json` lists every file.".into(),
            "`mantra mmf verify DIR`: checks every byte and computes the assessment and both reports again, offline.".into(),
        ],
        "",
    );

    page.heading(2, "Software");
    let mut software: Vec<Vec<String>> = result
        .ledger
        .iter()
        .filter(|e| e.engine_version.is_some() || e.platform.is_some())
        .map(|e| {
            vec![
                e.evidence.clone(),
                or_missing(e.engine_version.as_ref()),
                or_missing(e.platform.as_ref()),
                or_missing(e.numerical_mode.as_ref()),
            ]
        })
        .collect();
    software.push(vec![
        "this packet".into(),
        manifest.built_with.clone(),
        "not recorded".into(),
        "not recorded".into(),
    ]);
    page.table(
        &["Evidence", "MANTRA version", "Platform", "Numerical mode"],
        software,
    );

    page.heading(2, "Execution order");
    page.paragraph(
        "The plan's order. A recorded command is what the run itself says it was started with, and its paths are those of the machine it ran on; a planned command is what the plan states.",
    );
    page.table(
        &["Step", "Evidence", "Method", "Reads", "Command"],
        plan.evidence
            .iter()
            .enumerate()
            .map(|(index, planned)| {
                let recorded = result
                    .ledger
                    .iter()
                    .find(|e| e.evidence == planned.id)
                    .filter(|e| !e.command.is_empty())
                    .map(|e| format!("recorded: `{}`", e.command.join(" ")));
                let command = recorded
                    .or_else(|| planned.command.as_ref().map(|c| format!("planned: `{c}`")))
                    .unwrap_or_else(|| "none".into());
                vec![
                    (index + 1).to_string(),
                    planned.id.clone(),
                    planned.method.clone(),
                    if planned.reads.is_empty() {
                        "the pinned inputs".into()
                    } else {
                        planned.reads.join(", ")
                    },
                    command,
                ]
            })
            .collect(),
    );

    page.heading(2, "Supporting files");
    page.table(
        &["Id", "Role", "Description"],
        document
            .supporting_files
            .iter()
            .map(|f| vec![f.id.clone(), f.role.words().into(), f.description.clone()])
            .collect(),
    );

    page.heading(2, "Files");
    page.paragraph("Every file but this one and `manifest.json`, which lists this one too.");
    page.table(
        &["Path", "Role", "Bytes", "SHA-256", "Status"],
        manifest
            .files
            .iter()
            .map(|f| {
                vec![
                    format!("`{}`", f.path),
                    f.role.words().into(),
                    f.size_bytes.to_string(),
                    format!("`{}`", f.sha256),
                    match &f.disposition {
                        Disposition::Included => "included".into(),
                        Disposition::Withheld { reason } => format!("withheld: {reason}"),
                    },
                ]
            })
            .collect(),
    );

    page.heading(2, "What cannot be made again");
    page.list(
        manifest
            .not_reproducible
            .iter()
            .map(|n| format!("{}: {}", n.item, n.reason)),
        "Nothing is listed: every supplied piece of evidence has its inputs and a command.",
    );
    if !manifest.derived_from_withheld_data.is_empty() {
        page.paragraph(
            "These included files were computed from a withheld dataset. They may still hold values of its subjects: withholding a dataset does not redact its results.",
        );
        page.list(
            manifest
                .derived_from_withheld_data
                .iter()
                .map(|path| format!("`{path}`")),
            "",
        );
    }

    page.heading(2, "Steps that stay with the holder");
    page.paragraph(
        "The packet does none of these. The regulatory team maps its files to a submission.",
    );
    page.table(
        &["Step", "As supplied"],
        HolderOperation::ALL
            .into_iter()
            .map(|operation| {
                let stated = request
                    .holder_statements
                    .iter()
                    .find(|s| s.operation == operation)
                    .map(|s| format!("{} ({}, {})", s.statement, person(&s.supplied_by), s.date));
                vec![
                    operation.words().into(),
                    stated.unwrap_or_else(|| "not supplied".into()),
                ]
            })
            .collect(),
    );
    Ok(page.0)
}
