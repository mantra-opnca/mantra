//! The assessment: every criterion decided from the evidence, the claims that no longer stand, the
//! uses the context covers, and every gap. A pure function of its inputs' bytes: it reads no clock
//! and no path.

use crate::applicability;
use crate::assessment::{
    AgainstPrevious, AssessmentResult, Basis, ChangedInput, CriterionResult, DataRecord, Fit, Gap,
    InvalidatedClaim, MmfAssessment, Outcome, OutcomeCounts, ProductBasis, SignOffStatus,
    WithheldItem, MMF_ASSESSMENT_SCHEMA,
};
use crate::evidence::{read_all, FileSet, Payload};
use crate::plan::{Criterion, EvidenceClass, MmfEvidencePlan, Rule};
use crate::request::{DataRole, HolderOperation, MmfRequest, MmfType, ModelRole};
use crate::rules::decide;
use mantra_interop::bundle::{compute_sha256, RunBundleManifest};
use mantra_model::ModelPackage;
use mantra_project::identity::canonical_sha256;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// The engine version this crate is built as, which every run bundle it writes records.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Everything an assessment reads, as bytes already in memory.
#[derive(Debug, Clone)]
pub struct Inputs {
    pub request: MmfRequest,
    pub request_bytes: Vec<u8>,
    pub request_sha256: String,
    pub plan: MmfEvidencePlan,
    pub plan_bytes: Vec<u8>,
    pub plan_sha256: String,
    pub assessment: MmfAssessment,
    pub assessment_bytes: Vec<u8>,
    /// By planned evidence id.
    pub payloads: BTreeMap<String, Payload>,
    /// Event documents supplied beside the runs, by data id.
    pub datasets: BTreeMap<String, Vec<u8>>,
    /// By supporting file id: the file's own name and bytes.
    pub supporting_files: BTreeMap<String, (String, Vec<u8>)>,
    pub superseded_plan: Option<Vec<u8>>,
    pub previous: Option<Vec<u8>>,
    /// What a verifier of a restricted export takes from the packet's own record, because the
    /// bytes behind it were withheld. Nothing else gives one.
    pub recorded: Option<Recorded>,
}

/// The parts of a recorded result whose bytes are not in the packet. A verifier names each.
#[derive(Debug, Clone)]
pub struct Recorded {
    pub result: AssessmentResult,
    pub evidence: BTreeSet<String>,
    pub data: BTreeSet<String>,
    /// The withheld artifacts' digests, with the evidence each is of.
    pub artifacts: BTreeMap<String, String>,
}

fn parse<T: serde::de::DeserializeOwned>(what: &str, bytes: &[u8]) -> Result<T, String> {
    serde_json::from_slice(bytes).map_err(|error| format!("the {what}: {error}"))
}

impl Inputs {
    /// The three documents, with no evidence yet. An absent assessment is an empty one dated by
    /// the plan: every criterion is then `not_run`.
    pub fn new(request: Vec<u8>, plan: Vec<u8>, assessment: Option<&[u8]>) -> Result<Self, String> {
        let parsed_plan: MmfEvidencePlan = parse("plan", &plan)?;
        let plan_sha256 = compute_sha256(&plan);
        let (assessment, assessment_bytes) = match assessment {
            Some(bytes) => (parse("assessment", bytes)?, bytes.to_vec()),
            None => {
                let empty = MmfAssessment {
                    schema_version: MMF_ASSESSMENT_SCHEMA.into(),
                    assessment_id: format!("{}-unassessed", parsed_plan.plan_id),
                    assessed_on: parsed_plan.declared_on.clone(),
                    plan_sha256: plan_sha256.clone(),
                    evidence: Vec::new(),
                    datasets: Vec::new(),
                    supporting_files: Vec::new(),
                    assertions: Vec::new(),
                    candidate_uses: Vec::new(),
                    withheld: Vec::new(),
                    sign_offs: Vec::new(),
                    superseded_plan: None,
                    previous: None,
                    result: None,
                };
                let bytes = document_bytes(&empty)?;
                (empty, bytes)
            }
        };
        Ok(Self {
            request: parse("request", &request)?,
            request_sha256: compute_sha256(&request),
            request_bytes: request,
            plan: parsed_plan,
            plan_sha256,
            plan_bytes: plan,
            assessment,
            assessment_bytes,
            payloads: BTreeMap::new(),
            datasets: BTreeMap::new(),
            supporting_files: BTreeMap::new(),
            superseded_plan: None,
            previous: None,
            recorded: None,
        })
    }
}

/// A document as every command writes it.
pub fn document_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>, String> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// The assessment with its result written into it. A result it already carried is replaced.
pub fn completed(inputs: &Inputs) -> Result<MmfAssessment, String> {
    Ok(MmfAssessment {
        result: Some(assess(inputs)?),
        ..inputs.assessment.clone()
    })
}

pub(crate) fn bundle_manifests(
    payloads: &BTreeMap<String, Payload>,
) -> impl Iterator<Item = (&FileSet, RunBundleManifest)> {
    payloads.values().filter_map(|payload| match payload {
        Payload::Files(files) => Some((
            files,
            serde_json::from_slice(files.get("manifest.json")?).ok()?,
        )),
        Payload::Unavailable(_) | Payload::None => None,
    })
}

/// The assessed model's package from whichever run holds it.
pub(crate) fn assessed_package(inputs: &Inputs) -> Option<ModelPackage> {
    let assessed = inputs
        .request
        .subject
        .models
        .iter()
        .find(|m| m.role == ModelRole::Assessed)?;
    bundle_manifests(&inputs.payloads)
        .find(|(_, manifest)| manifest.model.semantic_hash == assessed.semantic_hash)
        .and_then(|(files, manifest)| serde_json::from_slice(files.get(&manifest.model.path)?).ok())
}

fn describe_data(inputs: &Inputs, only_endpoint: Option<&str>) -> Result<Vec<DataRecord>, String> {
    let mut documents: BTreeMap<String, &[u8]> = BTreeMap::new();
    for (files, manifest) in bundle_manifests(&inputs.payloads) {
        if let Some(bytes) = files.get(&manifest.events.path) {
            documents.insert(manifest.events.sha256, bytes);
        }
    }
    for (id, bytes) in &inputs.datasets {
        let found = compute_sha256(bytes);
        if !inputs
            .request
            .subject
            .data
            .iter()
            .any(|pin| pin.id == *id && pin.sha256 == found)
        {
            return Err(format!(
                "the file supplied as data `{id}` has sha256 {found}, which is not the pinned one"
            ));
        }
        documents.insert(found, bytes);
    }
    inputs
        .request
        .subject
        .data
        .iter()
        .map(|pin| {
            let recorded = inputs
                .recorded
                .as_ref()
                .filter(|r| r.data.contains(&pin.id))
                .and_then(|r| r.result.data.iter().find(|d| d.data == pin.id));
            let Some(bytes) = documents.get(&pin.sha256).filter(|_| recorded.is_none()) else {
                return Ok(recorded.cloned().unwrap_or(DataRecord {
                    data: pin.id.clone(),
                    role: pin.role,
                    sha256: pin.sha256.clone(),
                    read: false,
                    scenario_fingerprint: None,
                    subjects: None,
                    records: BTreeMap::new(),
                    support: None,
                }));
            };
            let events = mantra_data::load_event_document(bytes)
                .map_err(|e| format!("data `{}`: {e}", pin.id))?
                .document;
            let (subjects, records, support) = applicability::describe(&events, only_endpoint);
            Ok(DataRecord {
                data: pin.id.clone(),
                role: pin.role,
                sha256: pin.sha256.clone(),
                read: true,
                scenario_fingerprint: mantra_data::compile_event_document(&events)
                    .and_then(|population| mantra_data::scenario_fingerprint(&population))
                    .ok(),
                subjects: Some(subjects),
                records,
                support: Some(support),
            })
        })
        .collect()
}

/// The digest of the pins a claim of `class` rests on, by hash and role and never by their ids:
/// a renamed pin is the same thing.
fn product_basis(request: &MmfRequest, class: EvidenceClass) -> Result<ProductBasis, String> {
    let every_model = match class {
        EvidenceClass::ParameterRecovery | EvidenceClass::SensitivityUncertainty => true,
        EvidenceClass::SoftwareVerification
        | EvidenceClass::ModelEstimation
        | EvidenceClass::PredictiveValidation
        | EvidenceClass::ExternalValidation
        | EvidenceClass::Applicability => false,
    };
    let data_role = match class {
        EvidenceClass::ModelEstimation
        | EvidenceClass::PredictiveValidation
        | EvidenceClass::SensitivityUncertainty => Some(DataRole::Development),
        EvidenceClass::ExternalValidation => Some(DataRole::ExternalValidation),
        EvidenceClass::ParameterRecovery => Some(DataRole::Simulated),
        EvidenceClass::SoftwareVerification | EvidenceClass::Applicability => None,
    };
    let mut models: Vec<String> = request
        .subject
        .models
        .iter()
        .filter(|m| every_model || m.role == ModelRole::Assessed)
        .map(|m| format!("{:?} {}", m.role, m.semantic_hash))
        .collect();
    models.sort();
    let mut data: Vec<String> = request
        .subject
        .data
        .iter()
        .filter(|d| data_role.is_none_or(|role| role == d.role))
        .map(|d| format!("{:?} {}", d.role, d.sha256))
        .collect();
    data.sort();
    Ok(ProductBasis {
        models: canonical_sha256(&models)?,
        data: canonical_sha256(&data)?,
        objective: request.subject.objective.clone(),
        context_of_use: canonical_sha256(&request.context_of_use)?,
    })
}

fn basis(
    request: &MmfRequest,
    criterion: &Criterion,
    evidence: Option<&String>,
) -> Result<Basis, String> {
    Ok(Basis {
        criterion: canonical_sha256(criterion)?,
        engine_version: request.subject.engine_version.clone(),
        evidence: evidence.cloned(),
        product: criterion
            .class
            .about_a_model()
            .then(|| product_basis(request, criterion.class))
            .transpose()?,
    })
}

fn changed(before: &Basis, now: &Basis) -> Vec<ChangedInput> {
    let mut changes = Vec::new();
    let mut note = |moved: bool, change| {
        if moved {
            changes.push(change);
        }
    };
    note(before.criterion != now.criterion, ChangedInput::Criterion);
    let product = |basis: &Basis, read: fn(&ProductBasis) -> &String| {
        basis.product.as_ref().map(|p| read(p).clone())
    };
    for (read, change) in [
        (
            (|p: &ProductBasis| &p.models) as fn(&ProductBasis) -> &String,
            ChangedInput::ModelRevision,
        ),
        (|p: &ProductBasis| &p.data, ChangedInput::DataCut),
        (|p: &ProductBasis| &p.objective, ChangedInput::Objective),
    ] {
        note(product(before, read) != product(now, read), change);
    }
    note(
        before.engine_version != now.engine_version,
        ChangedInput::EngineVersion,
    );
    note(
        product(before, |p| &p.context_of_use) != product(now, |p| &p.context_of_use),
        ChangedInput::ContextOfUse,
    );
    note(before.evidence != now.evidence, ChangedInput::Evidence);
    changes
}

fn against_previous(bytes: &[u8], now: &[CriterionResult]) -> Result<AgainstPrevious, String> {
    let previous: MmfAssessment =
        serde_json::from_slice(bytes).map_err(|e| format!("the previous assessment: {e}"))?;
    let result = previous
        .result
        .ok_or("the previous assessment has no result to compare with")?;
    let mut invalidated = Vec::new();
    let mut unchanged = Vec::new();
    for before in &result.criteria {
        let changes = match now.iter().find(|c| c.criterion == before.criterion) {
            None => vec![ChangedInput::CriterionRemoved],
            Some(now) => changed(&before.basis, &now.basis),
        };
        if changes.is_empty() {
            unchanged.push(before.criterion.clone());
        } else {
            invalidated.push(InvalidatedClaim {
                criterion: before.criterion.clone(),
                previous_outcome: before.outcome,
                changed: changes,
            });
        }
    }
    Ok(AgainstPrevious {
        assessment_sha256: compute_sha256(bytes),
        invalidated,
        unchanged,
    })
}

/// Reads the evidence, applies the plan and names the gaps.
pub fn assess(inputs: &Inputs) -> Result<AssessmentResult, String> {
    let (request, plan, assessment) = (&inputs.request, &inputs.plan, &inputs.assessment);
    request
        .validate()
        .map_err(|e| format!("the request: {e}"))?;
    plan.validate().map_err(|e| format!("the plan: {e}"))?;
    plan.validate_against(request, &inputs.request_sha256)?;
    assessment
        .validate()
        .map_err(|e| format!("the assessment: {e}"))?;
    if assessment.plan_sha256 != inputs.plan_sha256 {
        return Err(format!(
            "the assessment pins the plan {}, and this plan is {}: criteria are pinned before they are assessed, so a changed plan needs a new version and a new assessment",
            assessment.plan_sha256, inputs.plan_sha256
        ));
    }
    check_references(request, plan, assessment)?;
    if let Some(pinned) = &assessment.superseded_plan {
        let revision = plan
            .revision
            .as_ref()
            .ok_or("a superseded plan is supplied, and the plan revises none")?;
        let bytes = inputs
            .superseded_plan
            .as_ref()
            .ok_or("the superseded plan was not read")?;
        let found = compute_sha256(bytes);
        if found != pinned.sha256 || found != revision.supersedes_sha256 {
            return Err(format!(
                "`{}` is {found}, not the plan {} the revision supersedes",
                pinned.path, revision.supersedes_sha256
            ));
        }
    }

    let package = assessed_package(inputs);
    if package
        .as_ref()
        .is_some_and(|p| p.scientific_model.random_effects.is_empty())
    {
        return Err(
            "the assessed model declares no random effect: profile `population_pk_nlme` is a population model's"
                .into(),
        );
    }
    let only_endpoint =
        package
            .as_ref()
            .and_then(|p| match p.scientific_model.endpoints.as_slice() {
                [one] => Some(one.id.0.clone()),
                _ => None,
            });
    let data = describe_data(inputs, only_endpoint.as_deref())?;
    let recorded = inputs.recorded.as_ref();
    let readings = read_all(
        request,
        plan,
        &assessment.evidence,
        &inputs.payloads,
        &data,
        recorded,
    )?;

    let mut criteria = Vec::with_capacity(plan.criteria.len());
    let mut counts = OutcomeCounts::default();
    for criterion in &plan.criteria {
        let reading = readings
            .iter()
            .find(|r| r.entry.evidence == criterion.evidence)
            .ok_or_else(|| format!("evidence `{}` was not read", criterion.evidence))?;
        let kept = recorded
            .filter(|r| r.evidence.contains(&criterion.evidence))
            .and_then(|r| {
                r.result
                    .criteria
                    .iter()
                    .find(|c| c.criterion == criterion.id)
            });
        if let Some(kept) = kept {
            counts.add(kept.outcome);
            criteria.push(kept.clone());
            continue;
        }
        let decision = decide(criterion, reading, &assessment.assertions);
        counts.add(decision.outcome);
        criteria.push(CriterionResult {
            criterion: criterion.id.clone(),
            class: criterion.class,
            evidence: criterion.evidence.clone(),
            outcome: decision.outcome,
            rule: decision.rule,
            observed: decision.observed,
            reason: decision.reason,
            findings: decision.findings,
            decided_by_assertion: decision.decided_by_assertion,
            basis: basis(request, criterion, reading.entry.sha256.as_ref())?,
        });
    }
    let supports: Vec<_> = data
        .iter()
        .filter(|d| match d.role {
            DataRole::Development | DataRole::ExternalValidation => true,
            // Simulated data hold what was drawn, not what was observed.
            DataRole::Simulated => false,
        })
        .filter_map(|d| d.support.clone())
        .collect();
    let against_previous = match (&assessment.previous, &inputs.previous) {
        (None, _) => None,
        (Some(_), None) => return Err("the previous assessment was not read".into()),
        (Some(pinned), Some(bytes)) => {
            let found = compute_sha256(bytes);
            if found != pinned.sha256 {
                return Err(format!(
                    "`{}` has sha256 {found}, not the {} declared",
                    pinned.path, pinned.sha256
                ));
            }
            Some(against_previous(bytes, &criteria)?)
        }
    };
    let mut result = AssessmentResult {
        assessed_with: ENGINE_VERSION.into(),
        request_sha256: inputs.request_sha256.clone(),
        plan_sha256: inputs.plan_sha256.clone(),
        claims_sha256: String::new(),
        counts,
        criteria,
        ledger: readings.into_iter().map(|r| r.entry).collect(),
        data,
        context_support: applicability::context_support(&request.context_of_use, &supports),
        applicability: assessment
            .candidate_uses
            .iter()
            .map(|c| applicability::candidate(c, &request.context_of_use, request.mmf_type))
            .collect(),
        against_previous,
        sign_offs: Vec::new(),
        gaps: Vec::new(),
    };
    result = settled(result)?;
    result.claims_sha256 = canonical_sha256(&serde_json::json!({
        "request": result.request_sha256,
        "plan": result.plan_sha256,
        "assessed_with": result.assessed_with,
        "assertions": assessment.assertions,
        "candidate_uses": assessment.candidate_uses,
        "criteria": result.criteria,
        "ledger": result.ledger,
        "data": result.data,
        "context_support": result.context_support,
        "applicability": result.applicability,
        "against_previous": result.against_previous,
    }))?;
    result.sign_offs = assessment
        .sign_offs
        .iter()
        .map(|s| SignOffStatus {
            by: s.by.name.clone(),
            current: s.claims_sha256 == result.claims_sha256,
        })
        .collect();
    result.gaps = gaps(inputs, &result);
    Ok(result)
}

/// The result with every number one that a JSON reader gives back unchanged. The workspace's reader
/// may miss the last bit of a long decimal, and a verifier of a restricted export has to splice
/// recorded parts into a fresh reading and compare bytes.
fn settled(result: AssessmentResult) -> Result<AssessmentResult, String> {
    let mut result = result;
    for _ in 0..32 {
        let text = serde_json::to_string(&result).map_err(|e| e.to_string())?;
        let read: AssessmentResult = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        if read == result {
            return Ok(result);
        }
        result = read;
    }
    Err("a number of the result does not survive being written and read".into())
}

/// Every id the assessment names is one the plan or the request declares.
fn check_references(
    request: &MmfRequest,
    plan: &MmfEvidencePlan,
    assessment: &MmfAssessment,
) -> Result<(), String> {
    for supplied in &assessment.evidence {
        if plan.planned(&supplied.evidence).is_none() {
            return Err(format!(
                "evidence `{}` is not in the plan: unplanned evidence decides nothing, so plan it in a new version",
                supplied.evidence
            ));
        }
    }
    let data = |id: &str| request.subject.data.iter().any(|d| d.id == id);
    for dataset in &assessment.datasets {
        if !data(&dataset.data) {
            return Err(format!("the request pins no data `{}`", dataset.data));
        }
    }
    for assertion in &assessment.assertions {
        let Some(id) = &assertion.criterion else {
            continue;
        };
        let criterion = plan
            .criteria
            .iter()
            .find(|c| c.id == *id)
            .ok_or_else(|| format!("assertion `{}` names no criterion `{id}`", assertion.id))?;
        if assertion.verdict.is_some() && !matches!(criterion.rule, Rule::HumanJudgement { .. }) {
            return Err(format!(
                "assertion `{}` gives a verdict on `{id}`, which its evidence decides and no person can",
                assertion.id
            ));
        }
    }
    for withholding in &assessment.withheld {
        let known = match &withholding.item {
            WithheldItem::Evidence { id } => assessment.evidence.iter().any(|e| e.evidence == *id),
            WithheldItem::Data { id } => data(id),
            WithheldItem::SupportingFile { id } => {
                assessment.supporting_files.iter().any(|f| f.id == *id)
            }
        };
        if !known {
            return Err(format!(
                "{:?} is withheld, and the packet has no such item",
                withholding.item
            ));
        }
    }
    Ok(())
}

fn gaps(inputs: &Inputs, result: &AssessmentResult) -> Vec<Gap> {
    let (request, plan, assessment) = (&inputs.request, &inputs.plan, &inputs.assessment);
    let mut gaps = Vec::new();
    let mut gap = |about: String, message: String| gaps.push(Gap { about, message });
    if request.holder.is_none() {
        gap("holder".into(), "no holder is named".into());
    }
    for criterion in &result.criteria {
        if criterion.outcome != Outcome::Met {
            gap(
                format!("criterion {}", criterion.criterion),
                format!("{}: {}", criterion.outcome.name(), criterion.reason),
            );
        }
    }
    let planned: BTreeSet<EvidenceClass> = plan.criteria.iter().map(|c| c.class).collect();
    for class in EvidenceClass::ALL {
        if !planned.contains(&class) {
            gap(
                format!("class {}", class.name()),
                "the plan declares no criterion of this class".into(),
            );
        }
    }
    for data in result.data.iter().filter(|d| !d.read) {
        gap(
            format!("data {}", data.data),
            "no supplied file holds the pinned event document".into(),
        );
    }
    for dimension in &result.context_support {
        if dimension.fit != Fit::Within {
            gap(
                format!("context support, {}", dimension.dimension),
                format!("{}: {}", dimension.fit.name(), dimension.message),
            );
        }
    }
    match request.mmf_type {
        MmfType::ProductModel => {}
        MmfType::Framework | MmfType::Method => gap(
            "product models".into(),
            format!(
                "the packet describes a {}; no product model built with it is assessed here",
                request.mmf_type.words()
            ),
        ),
    }
    if plan.revision.is_some() && assessment.superseded_plan.is_none() {
        gap(
            "plan revision".into(),
            "the superseded plan is named by digest and not supplied".into(),
        );
    }
    for withholding in &assessment.withheld {
        gap(
            match &withholding.item {
                WithheldItem::Evidence { id } => format!("withheld evidence {id}"),
                WithheldItem::Data { id } => format!("withheld data {id}"),
                WithheldItem::SupportingFile { id } => format!("withheld file {id}"),
            },
            withholding.reason.clone(),
        );
    }
    for operation in HolderOperation::ALL {
        if !request
            .holder_statements
            .iter()
            .any(|s| s.operation == operation)
        {
            gap(
                operation.words().into(),
                "not supplied; an operation of the holder and the regulatory team".into(),
            );
        }
    }
    if !result.sign_offs.iter().any(|s| s.current) {
        gap(
            "sign-off".into(),
            "no person has signed these claims".into(),
        );
    }
    gaps
}
