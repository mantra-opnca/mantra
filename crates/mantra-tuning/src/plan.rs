//! The candidate inventory: every tuple of declared values in canonical order, resolved in
//! memory to an exact model and an exact analysis fingerprint, deduplicated by that fingerprint,
//! with every infeasible tuple kept and named (`plan`); and the freeze that records it, before
//! any trial runs (`freeze`). Generation reads the store and writes nothing; only `freeze`
//! writes, and only manifests and the objects they name.

use crate::request::{LoadedRequest, FOLD_STREAM};
use crate::targets::{apply_fit_value, Target, TypedValue};
use mantra_authoring::{apply_operations, Gate, ModelDiff, TransformOperation};
use mantra_fit::pipeline::{StageFitRequest, FIT_STAGE_REQUEST_SCHEMA};
use mantra_project::tuning::{
    AxisClass, CostEstimate, FoldAnalysis, FoldViews, HeldOutFolds, InfeasibleReason,
    InventoryCounts, TuningAxis, TuningBase, TuningCandidate, TuningInventory, TuningTuple,
    TupleDisposition, TUNING_INVENTORY_SCHEMA,
};
use mantra_project::{
    resolve_analysis, AnalysisResolution, Capture, DataView, Derivation, Digest, ModelEntry,
    ModelRevision, Recorder, Selection, SelectionOperation, Store,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const TUNING_PLAN_SCHEMA: &str = "mantra.tuning-plan/v1alpha1";

/// What only the command layer knows: how a command resolves its runtime policy from its flags,
/// and which flags set a fit's configuration. `mantra-cli` implements it with the command's own
/// parser, so the policy a trial records is the one frozen here.
pub trait AnalysisResolver {
    /// The runtime policy document `command` resolves from `arguments` (request documents passed
    /// under `roles`), as the bytes the command records.
    fn runtime_policy(
        &self,
        command: &str,
        arguments: &[String],
        roles: &[String],
    ) -> Result<Vec<u8>, String>;

    /// The optimizer, configuration and structured settings a `fit` analysis's flags set, as the
    /// stage request that sets the same (`stage_id` `fit`).
    fn fit_stage_request(&self, arguments: &[String]) -> Result<StageFitRequest, String>;

    /// `arguments` without the flags a stage request replaces.
    fn without_fit_flags(&self, arguments: &[String]) -> Result<Vec<String>, String>;
}

/// What a sweep's base is, read from the project.
#[derive(Debug, Clone)]
pub struct BaseContext {
    pub revision: ModelRevision,
    pub model_bytes: Vec<u8>,
    pub view: DataView,
    /// The canonical events document the base view selects from.
    pub source_bytes: Vec<u8>,
    /// The base view's effective events.
    pub events_bytes: Vec<u8>,
    pub events_schema_version: String,
    pub engine_version: String,
}

impl BaseContext {
    /// Reads the base revision and view a request names from the store.
    pub fn read(
        store: &Store,
        loaded: &LoadedRequest,
        engine_version: &str,
    ) -> Result<Self, String> {
        let base = &loaded.request.base;
        let revision = store.revision(&base.revision).map_err(|e| e.to_string())?;
        let model_bytes = store
            .read_object(&revision.model.digest)
            .map_err(|e| e.to_string())?;
        let view = store.view(&base.view).map_err(|e| e.to_string())?;
        let data = store.data(&view.source).map_err(|e| e.to_string())?;
        let source_bytes = store
            .read_object(&data.payload)
            .map_err(|e| e.to_string())?;
        let events_bytes = match &view.selection {
            Selection::Whole => source_bytes.clone(),
            selection => {
                mantra_project::views::resolve(&source_bytes, selection)
                    .map_err(|e| e.to_string())?
                    .bytes
            }
        };
        Ok(Self {
            revision,
            model_bytes,
            view,
            source_bytes,
            events_bytes,
            events_schema_version: data
                .events
                .as_ref()
                .map(|e| e.schema_version.clone())
                .unwrap_or_default(),
            engine_version: engine_version.to_string(),
        })
    }
}

/// A candidate as the dry run shows it: identified by its model and its fingerprint, since no
/// revision or analysis is recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlannedCandidate {
    /// The full-data analysis's fingerprint.
    pub key: String,
    pub label: String,
    pub tuples: Vec<u64>,
    pub model_digest: Digest,
    pub model_semantic_hash: String,
    /// Whether the model is the base revision's, unchanged.
    pub base_model: bool,
    /// Each fold's training analysis's fingerprint.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fold_fingerprints: Vec<String>,
    /// The value of every numerical-accuracy axis, by axis id: candidates that differ here are
    /// an accuracy/cost study, never ranked by their objectives.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub accuracy_values: BTreeMap<String, String>,
    /// The objective the full-data fit is declared under.
    pub objective_declaration: String,
    #[serde(skip)]
    pub inputs: CandidateInputs,
}

/// What freezing a candidate records.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateInputs {
    /// The transformed package and how it was made; `None` for the base model.
    pub transformed: Option<(Vec<u8>, Vec<TransformOperation>, ModelDiff)>,
    pub arguments: Vec<String>,
    pub requests: BTreeMap<String, Vec<u8>>,
    pub runtime_policy: Vec<u8>,
    pub fold_arguments: Vec<String>,
    pub fold_policy: Vec<u8>,
}

/// The dry run's document: the inventory a request would freeze, with nothing recorded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra tuning plan")]
pub struct TuningPlan {
    /// Always `mantra.tuning-plan/v1alpha1`.
    pub schema_version: String,
    /// Always `false`: a plan records nothing and runs nothing.
    pub recorded: bool,
    pub request_hash: String,
    pub base: TuningBase,
    pub engine_version: String,
    pub axes: Vec<TuningAxis>,
    pub tuples: Vec<TuningTuple>,
    pub candidates: Vec<PlannedCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<HeldOutFolds>,
    pub counts: InventoryCounts,
    pub estimate: CostEstimate,
    /// What the selection will and will not be able to rank, said before anything runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Each fold's training and held-out views.
type FoldViewPairs = Vec<(DataView, DataView)>;

/// The fold views: the base view's subjects dealt into folds by the keyed draw.
fn fold_views(
    loaded: &LoadedRequest,
    context: &BaseContext,
) -> Result<Option<(HeldOutFolds, FoldViewPairs)>, String> {
    let Some(held) = &loaded.request.evaluation.held_out else {
        return Ok(None);
    };
    let document: mantra_data::CanonicalEventDocument =
        serde_json::from_slice(&context.events_bytes).map_err(|e| format!("base events: {e}"))?;
    let fingerprint = mantra_data::semantic_fingerprint(&document).map_err(|e| e.to_string())?;
    let subjects =
        mantra_project::views::subjects(&context.events_bytes).map_err(|e| e.to_string())?;
    if subjects.len() < held.folds as usize {
        return Err(format!(
            "{} folds of {} subjects: every fold holds at least one subject",
            held.folds,
            subjects.len()
        ));
    }
    let assignment = mantra_engine::rng::leave_subjects_out_folds(
        &subjects,
        held.folds as usize,
        loaded.request.seed,
        &fingerprint,
        FOLD_STREAM,
    );
    let earlier = match &context.view.selection {
        Selection::Whole => Vec::new(),
        Selection::Select { operations } => operations.clone(),
    };
    let make = |operation: SelectionOperation| -> Result<DataView, String> {
        let mut operations = earlier.clone();
        operations.push(operation);
        let selection = Selection::Select { operations };
        let resolved = mantra_project::views::resolve(&context.source_bytes, &selection)
            .map_err(|e| e.to_string())?;
        DataView {
            schema_version: mantra_project::DATA_VIEW_SCHEMA.into(),
            view_id: String::new(),
            source: context.view.source.clone(),
            selection,
            effective: resolved.effective,
        }
        .with_id()
    };
    let mut views = Vec::new();
    let mut records = Vec::new();
    for fold in 0..held.folds {
        let members: Vec<String> = subjects
            .iter()
            .filter(|s| assignment.get(*s) == Some(&(fold as usize)))
            .cloned()
            .collect();
        let training = make(SelectionOperation::DropSubjects {
            subjects: members.clone(),
            reason: format!("held out in fold {fold} of a tuning sweep"),
        })?;
        let held_out = make(SelectionOperation::KeepSubjects {
            subjects: members.clone(),
        })?;
        records.push(FoldViews {
            fold,
            training_view: training.view_id.clone(),
            held_out_view: held_out.view_id.clone(),
            held_out_subjects: members.len() as u64,
        });
        views.push((training, held_out));
    }
    Ok(Some((
        HeldOutFolds {
            folds: held.folds,
            seed: loaded.request.seed,
            stream: FOLD_STREAM.into(),
            event_fingerprint: fingerprint,
            views: records,
        },
        views,
    )))
}

fn model_entry(bytes: &[u8]) -> Result<ModelEntry, String> {
    let package = mantra_model::load_model_package(bytes)
        .map_err(|e| e.to_string())?
        .package;
    Ok(ModelEntry {
        digest: Digest::of_bytes(bytes),
        model_id: package.scientific_model.id.0.clone(),
        semantic_hash: package.semantic_hash().map_err(|e| e.to_string())?,
        package_hash: package.package_hash().map_err(|e| e.to_string())?,
        schema_version: package.schema_version.clone(),
    })
}

/// A tuple's model: the base, a compiled transformation, or why there is none.
enum TupleModel {
    Base,
    Transformed(Vec<u8>, Vec<TransformOperation>, ModelDiff),
    Infeasible(InfeasibleReason, String),
}

fn tuple_model(context: &BaseContext, operations: Vec<TransformOperation>) -> TupleModel {
    if operations.is_empty() {
        return TupleModel::Base;
    }
    match apply_operations(&context.model_bytes, &operations, Gate::Load) {
        Ok(t) if t.compiles => TupleModel::Transformed(t.bytes, operations, t.diff),
        Ok(t) => TupleModel::Infeasible(
            InfeasibleReason::DoesNotCompile,
            t.compile_error.unwrap_or_else(|| "does not compile".into()),
        ),
        // A list that changes nothing leaves the base model: the tuple is the base's.
        Err(e) if e.is_no_op() => TupleModel::Base,
        Err(e) => TupleModel::Infeasible(InfeasibleReason::TransformRefused, e.to_string()),
    }
}

/// `arguments` with `flag value` set (and any earlier value of `flag` removed).
fn with_flag(arguments: &mut Vec<String>, flag: &str, value: &str) {
    let mut kept = Vec::new();
    let mut skip = false;
    for argument in arguments.drain(..) {
        if skip {
            skip = false;
            continue;
        }
        if argument == flag {
            skip = true;
            continue;
        }
        if argument.starts_with(&format!("{flag}=")) {
            continue;
        }
        kept.push(argument);
    }
    kept.push(flag.to_string());
    kept.push(value.to_string());
    *arguments = kept;
}

/// The plan: every tuple resolved in memory, nothing recorded.
pub fn plan(
    loaded: &LoadedRequest,
    context: &BaseContext,
    resolver: &dyn AnalysisResolver,
) -> Result<TuningPlan, String> {
    let request = &loaded.request;
    let axes: Vec<TuningAxis> = request
        .axes
        .iter()
        .zip(&loaded.axes)
        .map(|(axis, (target, _))| TuningAxis {
            id: axis.id.clone(),
            target: target.name(),
            class: target.class(),
            values: axis.values.iter().map(|v| v.id.clone()).collect(),
        })
        .collect();
    let folds = fold_views(loaded, context)?;
    let has_fit_axis = loaded.has_fit_axis();
    // The base fit configuration a fit axis varies: the base's own stage request, or the one
    // its flags set; the flags it replaces leave the arguments.
    let (base_stage, base_arguments) = if has_fit_axis {
        let stage = match loaded.base_requests.get("stage_request") {
            Some(bytes) => serde_json::from_slice::<StageFitRequest>(bytes)
                .map_err(|e| format!("the base stage request: {e}"))?,
            None => resolver.fit_stage_request(&request.base.analysis.arguments)?,
        };
        (
            Some(stage),
            resolver.without_fit_flags(&request.base.analysis.arguments)?,
        )
    } else {
        (None, request.base.analysis.arguments.clone())
    };

    let sizes: Vec<usize> = request.axes.iter().map(|a| a.values.len()).collect();
    let total: usize = sizes.iter().product();
    let mut tuples = Vec::with_capacity(total);
    let mut candidates: Vec<PlannedCandidate> = Vec::new();
    let mut by_key: BTreeMap<String, usize> = BTreeMap::new();
    let mut digits = vec![0usize; sizes.len()];
    for index in 0..total {
        // The odometer: the last axis varies fastest.
        let mut rest = index;
        for (position, size) in sizes.iter().enumerate().rev() {
            digits[position] = rest % size;
            rest /= size;
        }
        let values: Vec<String> = request
            .axes
            .iter()
            .zip(&digits)
            .map(|(axis, digit)| axis.values[*digit].id.clone())
            .collect();
        let infeasible = |reason, detail: String| TupleDisposition::Infeasible { reason, detail };
        let excluded = request.constraints.iter().find(|exclusion| {
            exclusion.when.iter().all(|(axis_id, value_id)| {
                request
                    .axes
                    .iter()
                    .position(|a| &a.id == axis_id)
                    .is_some_and(|position| &values[position] == value_id)
            })
        });
        let disposition = if let Some(exclusion) = excluded {
            infeasible(
                InfeasibleReason::ConstraintExcluded,
                exclusion.reason.clone(),
            )
        } else {
            match resolve_tuple(
                loaded,
                context,
                resolver,
                &digits,
                base_stage.as_ref(),
                &base_arguments,
                folds.as_ref().map(|(_, views)| views.as_slice()),
            )? {
                Err((reason, detail)) => infeasible(reason, detail),
                Ok(mut candidate) => match by_key.get(&candidate.key) {
                    Some(&existing) => {
                        candidates[existing].tuples.push(index as u64);
                        TupleDisposition::Duplicate {
                            candidate: candidate.key,
                        }
                    }
                    None => {
                        candidate.label = format!("c{}", candidates.len() + 1);
                        candidate.tuples = vec![index as u64];
                        by_key.insert(candidate.key.clone(), candidates.len());
                        let key = candidate.key.clone();
                        candidates.push(candidate);
                        TupleDisposition::Candidate { candidate: key }
                    }
                },
            }
        };
        tuples.push(TuningTuple {
            index: index as u64,
            values,
            disposition,
        });
    }
    let counts = InventoryCounts {
        tuples: tuples.len() as u64,
        candidates: candidates.len() as u64,
        duplicates: tuples
            .iter()
            .filter(|t| matches!(t.disposition, TupleDisposition::Duplicate { .. }))
            .count() as u64,
        infeasible: tuples
            .iter()
            .filter(|t| matches!(t.disposition, TupleDisposition::Infeasible { .. }))
            .count() as u64,
    };
    let k = folds.as_ref().map_or(0, |(h, _)| u64::from(h.folds));
    let estimate = CostEstimate {
        candidates: counts.candidates,
        attempts_per_candidate: 1 + 2 * k,
        attempts: counts.candidates * (1 + 2 * k),
        transferred_revisions: counts.candidates * k,
    };
    let notes = notes(&axes, &candidates);
    Ok(TuningPlan {
        schema_version: TUNING_PLAN_SCHEMA.into(),
        recorded: false,
        request_hash: loaded.hash.clone(),
        base: TuningBase {
            revision_id: context.revision.revision_id.clone(),
            view_id: context.view.view_id.clone(),
            command: request.base.analysis.command.clone(),
        },
        engine_version: context.engine_version.clone(),
        axes,
        tuples,
        candidates,
        held_out: folds.map(|(h, _)| h),
        counts,
        estimate,
        notes,
    })
}

/// What the dry run can already say about ranking.
fn notes(axes: &[TuningAxis], candidates: &[PlannedCandidate]) -> Vec<String> {
    let mut notes = Vec::new();
    for axis in axes {
        if axis.class == AxisClass::NumericalAccuracy && axis.values.len() > 1 {
            notes.push(format!(
                "axis {} ({}) sets how accurately the objective is computed or minimized: \
                 candidates differing on it are an accuracy/cost study, and their objectives are \
                 never ranked against each other",
                axis.id, axis.target
            ));
        }
    }
    let mut declarations: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for candidate in candidates {
        declarations
            .entry(candidate.objective_declaration.as_str())
            .or_default()
            .push(candidate.label.as_str());
    }
    if declarations.len() > 1 {
        notes.push(format!(
            "the candidates are fitted under {} objective declarations ({}): an objective, AIC \
             or BIC order over more than one is incompatible unless a gate declares one class",
            declarations.len(),
            declarations
                .iter()
                .map(|(d, labels)| format!("{d}: {}", labels.join(" ")))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    notes
}

type TupleResolution = Result<PlannedCandidate, (InfeasibleReason, String)>;

#[allow(clippy::too_many_arguments)]
fn resolve_tuple(
    loaded: &LoadedRequest,
    context: &BaseContext,
    resolver: &dyn AnalysisResolver,
    digits: &[usize],
    base_stage: Option<&StageFitRequest>,
    base_arguments: &[String],
    folds: Option<&[(DataView, DataView)]>,
) -> Result<TupleResolution, String> {
    let request = &loaded.request;
    let mut operations = Vec::new();
    let mut arguments = base_arguments.to_vec();
    let mut stage = base_stage.cloned();
    let mut accuracy_values = BTreeMap::new();
    for ((axis, (target, values)), digit) in request.axes.iter().zip(&loaded.axes).zip(digits) {
        let value = &values[*digit];
        if target.class() == AxisClass::NumericalAccuracy {
            accuracy_values.insert(axis.id.clone(), axis.values[*digit].id.clone());
        }
        match (target, value) {
            (Target::Model, TypedValue::Operations(ops)) => operations.extend(ops.iter().cloned()),
            (Target::Fit(field), value) => {
                let stage = stage.as_mut().expect("a fit axis has a base stage request");
                apply_fit_value(*field, value, &mut stage.optimizer, &mut stage.config);
            }
            (Target::Runtime(flag), TypedValue::Flag(text)) => {
                with_flag(&mut arguments, flag.flag(), text)
            }
            (target, value) => unreachable!("{target:?} takes no {value:?}"),
        }
    }
    let (model_bytes, transformed) = match tuple_model(context, operations) {
        TupleModel::Base => (context.model_bytes.clone(), None),
        TupleModel::Transformed(bytes, ops, diff) => (bytes.clone(), Some((bytes, ops, diff))),
        TupleModel::Infeasible(reason, detail) => return Ok(Err((reason, detail))),
    };
    let model = match &transformed {
        None => context.revision.model.clone(),
        Some(_) => model_entry(&model_bytes)?,
    };
    let mut requests = loaded.base_requests.clone();
    let package = mantra_model::load_model_package(&model_bytes)
        .map_err(|e| e.to_string())?
        .package;
    let plan = package.compile().map_err(|e| e.to_string())?;
    let objective_declaration: String;
    if let Some(stage) = &stage {
        if let Err(e) = mantra_fit::validate_fit_request(stage.optimizer, &stage.config) {
            return Ok(Err((InfeasibleReason::RefusedByFitter, e.to_string())));
        }
        let policy_bytes = resolver.runtime_policy(
            "fit",
            &arguments,
            &requests.keys().cloned().collect::<Vec<_>>(),
        )?;
        let policy: mantra_model::RuntimePolicy =
            serde_json::from_slice(&policy_bytes).map_err(|e| e.to_string())?;
        if let Err(e) = mantra_fit::AnyFitConfig::resolve(
            stage.optimizer,
            &plan,
            &policy,
            &stage.config,
            &stage.latent_structure,
        ) {
            return Ok(Err((InfeasibleReason::RefusedByFitter, e.to_string())));
        }
        if !stage.config.marginal_approximation.is_default() {
            if let Err(e) =
                mantra_engine::agq::reject_adaptive_quadrature_scope(&plan, &policy, "mantra fit")
            {
                return Ok(Err((InfeasibleReason::RefusedByFitter, e.to_string())));
            }
        }
        objective_declaration = stage
            .config
            .marginal_approximation
            .objective_name()
            .to_string();
        let mut document = StageFitRequest {
            schema_version: FIT_STAGE_REQUEST_SCHEMA.into(),
            stage_id: "fit".into(),
            ..stage.clone()
        };
        document.config.latent_start = None;
        let mut bytes = serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        requests.insert("stage_request".into(), bytes);
    } else {
        objective_declaration = "as the base analysis declares".to_string();
    }
    let roles: Vec<String> = requests.keys().cloned().collect();
    let runtime_policy = resolver.runtime_policy("fit", &arguments, &roles)?;
    let resolution = resolve_analysis(&AnalysisResolution {
        command: "fit",
        model: &model,
        view: &context.view,
        requests: &requests,
        runtime_policy: &runtime_policy,
        arguments: &arguments,
        engine_version: &context.engine_version,
        events_schema_version: &context.events_schema_version,
    })
    .map_err(|e| e.to_string())?;
    let mut fold_arguments = arguments.clone();
    if !fold_arguments.iter().any(|a| a == "--no-uncertainty") {
        fold_arguments.push("--no-uncertainty".into());
    }
    let fold_policy = resolver.runtime_policy("fit", &fold_arguments, &roles)?;
    let mut fold_fingerprints = Vec::new();
    for (training, _) in folds.unwrap_or_default() {
        let fold = resolve_analysis(&AnalysisResolution {
            command: "fit",
            model: &model,
            view: training,
            requests: &requests,
            runtime_policy: &fold_policy,
            arguments: &fold_arguments,
            engine_version: &context.engine_version,
            events_schema_version: &context.events_schema_version,
        })
        .map_err(|e| e.to_string())?;
        fold_fingerprints.push(fold.fingerprint);
    }
    Ok(Ok(PlannedCandidate {
        key: resolution.fingerprint,
        label: String::new(),
        tuples: Vec::new(),
        model_digest: model.digest.clone(),
        model_semantic_hash: model.semantic_hash.clone(),
        base_model: transformed.is_none(),
        fold_fingerprints,
        accuracy_values,
        objective_declaration,
        inputs: CandidateInputs {
            transformed,
            arguments,
            requests,
            runtime_policy,
            fold_arguments,
            fold_policy,
        },
    }))
}

/// Records the plan as the sweep's inventory: the request as an object, each fold's views, each
/// candidate's revision (the base's, or one `transformed_from` it by the candidate's operations)
/// and its full-data and training analyses, then the inventory. Nothing runs. Every recorded
/// fingerprint is held to the one the plan computed, so what the dry run showed is what is
/// frozen.
pub fn freeze(
    store: &Store,
    loaded: &LoadedRequest,
    context: &BaseContext,
    plan: &TuningPlan,
    recorder: &Recorder,
) -> Result<TuningInventory, String> {
    if plan.candidates.len() < 2 {
        return Err(format!(
            "the request resolves to {} effective candidate(s): a sweep selects among at least \
             two (see the dry run's tuples for why the others are duplicates or infeasible)",
            plan.candidates.len()
        ));
    }
    let request = store
        .publish_object(&loaded.bytes)
        .map_err(|e| e.to_string())?;
    let fold_views = match &loaded.request.evaluation.held_out {
        Some(_) => fold_views(loaded, context)?.map(|(_, v)| v),
        None => None,
    };
    if let Some(views) = &fold_views {
        for (training, held_out) in views {
            for view in [training, held_out] {
                store.record_view(view).map_err(|e| e.to_string())?;
            }
        }
    }
    let mut candidates = Vec::new();
    for planned in &plan.candidates {
        let revision = match &planned.inputs.transformed {
            None => context.revision.clone(),
            Some((bytes, operations, diff)) => mantra_project::register_model(
                store,
                bytes,
                Derivation::TransformedFrom {
                    source: context.revision.revision_id.clone(),
                    operations: operations.clone(),
                    diff: Some(diff.clone()),
                },
                Capture::Recorded,
                Some(format!(
                    "tuning candidate {} (tuple {})",
                    planned.label, planned.tuples[0]
                )),
                recorder,
            )
            .map_err(|e| e.to_string())?,
        };
        let record = |view: &DataView, arguments: &[String], policy: &[u8]| {
            mantra_project::record_analysis(
                store,
                &mantra_project::AnalysisInputs {
                    command: "fit".into(),
                    revision: &revision,
                    view,
                    requests: planned.inputs.requests.clone(),
                    runtime_policy: policy.to_vec(),
                    arguments: arguments.to_vec(),
                    engine_version: context.engine_version.clone(),
                    events_schema_version: context.events_schema_version.clone(),
                },
            )
            .map_err(|e| e.to_string())
        };
        let analysis = record(
            &context.view,
            &planned.inputs.arguments,
            &planned.inputs.runtime_policy,
        )?;
        if analysis.fingerprint != planned.key {
            return Err(format!(
                "candidate {} recorded fingerprint {}, not the planned {}",
                planned.label, analysis.fingerprint, planned.key
            ));
        }
        let mut folds = Vec::new();
        for (k, (training, _)) in fold_views.iter().flatten().enumerate() {
            let fold = record(
                training,
                &planned.inputs.fold_arguments,
                &planned.inputs.fold_policy,
            )?;
            if fold.fingerprint != planned.fold_fingerprints[k] {
                return Err(format!(
                    "candidate {} fold {k} recorded fingerprint {}, not the planned {}",
                    planned.label, fold.fingerprint, planned.fold_fingerprints[k]
                ));
            }
            folds.push(FoldAnalysis {
                fold: k as u32,
                analysis_id: fold.analysis_id,
                fingerprint: fold.fingerprint,
            });
        }
        candidates.push(TuningCandidate {
            key: planned.key.clone(),
            label: planned.label.clone(),
            tuples: planned.tuples.clone(),
            revision_id: revision.revision_id.clone(),
            model_semantic_hash: planned.model_semantic_hash.clone(),
            analysis_id: analysis.analysis_id,
            folds,
        });
    }
    let inventory = TuningInventory {
        schema_version: TUNING_INVENTORY_SCHEMA.into(),
        inventory_id: String::new(),
        request,
        request_hash: plan.request_hash.clone(),
        base: plan.base.clone(),
        engine_version: plan.engine_version.clone(),
        axes: plan.axes.clone(),
        tuples: plan.tuples.clone(),
        candidates,
        held_out: plan.held_out.clone(),
        counts: plan.counts.clone(),
        estimate: plan.estimate.clone(),
        recorded_at: recorder.recorded_at.clone(),
        agent: recorder.agent.clone(),
    }
    .with_id()?;
    store
        .record_tuning_inventory(&inventory)
        .map_err(|e| e.to_string())?;
    Ok(inventory)
}

#[cfg(test)]
mod with_flag_tests {
    use super::with_flag;

    fn arguments(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn a_flag_is_set_once_whatever_form_held_it_before() {
        let mut spaced = arguments(&["--max-iterations", "9", "--optimizer", "rtr", "--x"]);
        with_flag(&mut spaced, "--optimizer", "bfgs");
        assert_eq!(
            spaced,
            arguments(&["--max-iterations", "9", "--x", "--optimizer", "bfgs"])
        );
        let mut joined = arguments(&["--optimizer=rtr", "--max-iterations", "9"]);
        with_flag(&mut joined, "--optimizer", "lbfgs");
        assert_eq!(
            joined,
            arguments(&["--max-iterations", "9", "--optimizer", "lbfgs"])
        );
        let mut absent = arguments(&["--max-iterations", "9"]);
        with_flag(&mut absent, "--optimizer", "rtr");
        assert_eq!(
            absent,
            arguments(&["--max-iterations", "9", "--optimizer", "rtr"])
        );
    }
}
