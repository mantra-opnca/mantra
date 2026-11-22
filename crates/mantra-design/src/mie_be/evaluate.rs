//! The simulation-estimation loop of an MIE design evaluation (issue #237): per truth, candidate
//! and replicate, one simulated study, one fit of the frozen analysis model and, per arm, its
//! uncertainty and the MIE analysis `mantra-evidence` gives an observed study. Every failure is
//! an outcome in its place; nothing is redrawn.
//!
//! # Parallel invariance
//!
//! A study's data are keyed by `(seed, "mie-be-design-v1", replicate, subject, purpose)`. So is
//! every random number its analysis draws: each uncertainty provider's seed (the geometric draws,
//! SIR's candidates) and the MIE kernel's (its virtual subjects) is replaced, per replicate, by one
//! derived from the design seed, the replicate and the seed the request declared
//! ([`replicate_seed`]). A study's Monte Carlo error is then its own: with the declared seed reused,
//! every study drew the same normals, and SIR's error from its few effective candidates became the
//! same shift of every study's interval. Like the data, a replicate's streams omit the candidate,
//! the truth and the arm (common random numbers across them). A fit,
//! an uncertainty provider and the MIE kernel are each bitwise invariant to the thread count; the
//! outer loop is `mantra_exec::map_outer` over studies in index order. A resumed evaluation
//! reads the outcomes a checkpoint holds instead of recomputing them, and the report is built
//! from the outcomes alone, so it is the same whether a run was resumed or not.

use std::collections::BTreeMap;
use std::sync::Mutex;

use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_evidence::mie_be::{analyse, MieBeInputs, Verdict};
use mantra_exec::Axis;
use mantra_fit::{
    AnyFitResult, AnyUncertaintyRequest, FitConfig, LatentStructureSettings, UncertaintyEnsemble,
    UncertaintySource,
};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mie_be::request::{ArmProvider, MieBeDesignRequest, ProviderArm};
use crate::mie_be::study::{simulate_study, STUDY_RUN};

/// Where a study's analysis ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum StudyStatus {
    /// The MIE analysis ran; its overall verdict and each metric's.
    Analysed {
        verdict: Verdict,
        metrics: Vec<MetricOutcome>,
        /// The fit gate's reasons, where it was not met (the verdict is then indeterminate).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        gate: Vec<String>,
    },
    SimulationFailed {
        reason: String,
    },
    FitFailed {
        reason: String,
    },
    FitNotConverged,
    UncertaintyFailed {
        reason: String,
    },
    /// The provider's draws are not qualified and the MIE request does not accept that: the
    /// provider's own qualification record, verbatim, says which of its rules failed.
    UncertaintyUnqualified {
        qualification: serde_json::Value,
    },
    AnalysisFailed {
        reason: String,
    },
}

impl StudyStatus {
    pub fn key(&self) -> &'static str {
        match self {
            Self::Analysed { .. } => "analysed",
            Self::SimulationFailed { .. } => "simulation_failed",
            Self::FitFailed { .. } => "fit_failed",
            Self::FitNotConverged => "fit_not_converged",
            Self::UncertaintyFailed { .. } => "uncertainty_failed",
            Self::UncertaintyUnqualified { .. } => "uncertainty_unqualified",
            Self::AnalysisFailed { .. } => "analysis_failed",
        }
    }

    pub fn passed(&self) -> bool {
        matches!(
            self,
            Self::Analysed {
                verdict: Verdict::Pass,
                ..
            }
        )
    }
}

/// One metric of one analysed study.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricOutcome {
    pub metric: String,
    pub verdict: Verdict,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    pub draws_failed: usize,
}

/// One study of one arm. (Not `deny_unknown_fields`: serde cannot combine it with the flattened
/// status; the status itself denies unknown fields.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StudyOutcome {
    pub arm: String,
    pub candidate: String,
    pub truth: String,
    pub replicate: usize,
    #[serde(flatten)]
    pub status: StudyStatus,
    /// The fitted treatment effects (natural values), where the fit ran.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub estimates: BTreeMap<String, f64>,
}

impl StudyOutcome {
    pub fn key(&self) -> (String, String, String, usize) {
        (
            self.arm.clone(),
            self.candidate.clone(),
            self.truth.clone(),
            self.replicate,
        )
    }
}

/// Where outcomes already computed are read from and new ones written to (a checkpoint).
pub trait OutcomeStore: Sync {
    fn completed(
        &self,
        arm: &str,
        candidate: &str,
        truth: &str,
        replicate: usize,
    ) -> Option<StudyOutcome>;
    fn record(&self, outcome: &StudyOutcome) -> Result<()>;
}

/// No checkpoint.
pub struct NoStore;

impl OutcomeStore for NoStore {
    fn completed(&self, _: &str, _: &str, _: &str, _: usize) -> Option<StudyOutcome> {
        None
    }
    fn record(&self, _: &StudyOutcome) -> Result<()> {
        Ok(())
    }
}

/// An append-only NDJSON checkpoint: each line one outcome; a resumed run reads every line first.
pub struct CheckpointFile {
    path: std::path::PathBuf,
    done: BTreeMap<(String, String, String, usize), StudyOutcome>,
    writer: Mutex<std::fs::File>,
}

impl CheckpointFile {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let io = |error: std::io::Error| {
            mantra_types::MantraError::Validation(format!("checkpoint {}: {error}", path.display()))
        };
        let mut done = BTreeMap::new();
        if path.exists() {
            let text = std::fs::read_to_string(path).map_err(io)?;
            for line in text.lines().filter(|line| !line.trim().is_empty()) {
                let outcome: StudyOutcome = serde_json::from_str(line).map_err(|error| {
                    mantra_types::MantraError::Validation(format!(
                        "checkpoint {}: a line is not an outcome ({error})",
                        path.display()
                    ))
                })?;
                done.insert(outcome.key(), outcome);
            }
        }
        let writer = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(io)?;
        Ok(Self {
            path: path.to_path_buf(),
            done,
            writer: Mutex::new(writer),
        })
    }
}

impl OutcomeStore for CheckpointFile {
    fn completed(
        &self,
        arm: &str,
        candidate: &str,
        truth: &str,
        replicate: usize,
    ) -> Option<StudyOutcome> {
        self.done
            .get(&(arm.into(), candidate.into(), truth.into(), replicate))
            .cloned()
    }

    fn record(&self, outcome: &StudyOutcome) -> Result<()> {
        use std::io::Write;
        let mut line = serde_json::to_vec(outcome)
            .map_err(|error| mantra_types::MantraError::Serialization(error.to_string()))?;
        line.push(b'\n');
        let mut writer = self
            .writer
            .lock()
            .expect("the checkpoint writer is not poisoned");
        writer
            .write_all(&line)
            .and_then(|()| writer.flush())
            .map_err(|error| {
                mantra_types::MantraError::Validation(format!(
                    "checkpoint {}: {error}",
                    self.path.display()
                ))
            })
    }
}

/// Where each simulated study's event document is written, as it is simulated (an external
/// comparator reads the very datasets the evaluator analysed). A study read back from a
/// checkpoint is not simulated again and is not written.
pub trait StudySink: Sync {
    fn simulated(
        &self,
        candidate: &str,
        truth: &str,
        replicate: usize,
        study: &CanonicalEventDocument,
    ) -> Result<()>;
}

/// A directory of `<candidate>.<truth>.<replicate:04>.events.json` files.
pub struct StudyDirectory {
    path: std::path::PathBuf,
}

impl StudyDirectory {
    /// The directory must exist; the request's ids are refused as file names where they could
    /// leave it or collide (a separator, a dot or nothing).
    pub fn open(path: &std::path::Path, request: &MieBeDesignRequest) -> Result<Self> {
        if !path.is_dir() {
            return Err(mantra_types::MantraError::Validation(format!(
                "studies: {} is not a directory",
                path.display()
            )));
        }
        let ids = request
            .candidates
            .iter()
            .map(|candidate| &candidate.id)
            .chain(request.truths.iter().map(|truth| &truth.id));
        for id in ids {
            if id.is_empty() || id.contains(['/', '\\', '.']) {
                return Err(mantra_types::MantraError::Validation(format!(
                    "studies: the id `{id}` cannot name a study file (no `/`, `\\` or `.`)"
                )));
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
        })
    }
}

impl StudySink for StudyDirectory {
    fn simulated(
        &self,
        candidate: &str,
        truth: &str,
        replicate: usize,
        study: &CanonicalEventDocument,
    ) -> Result<()> {
        let path = self
            .path
            .join(format!("{candidate}.{truth}.{replicate:04}.events.json"));
        let mut bytes = serde_json::to_vec_pretty(study)
            .map_err(|error| mantra_types::MantraError::Serialization(error.to_string()))?;
        bytes.push(b'\n');
        std::fs::write(&path, bytes).map_err(|error| {
            mantra_types::MantraError::Validation(format!("studies: {}: {error}", path.display()))
        })
    }
}

/// What every study of a candidate and truth shares.
pub struct StudySetting<'a> {
    pub candidate: &'a str,
    pub truth: &'a str,
    pub truth_plan: &'a ExecutableModelPlan,
    pub truth_hash: &'a str,
    /// The candidate's materialized study and its compiled population.
    pub document: &'a CanonicalEventDocument,
    pub population: &'a SegmentedPopulation,
}

/// What the loop reads.
pub struct LoopInputs<'a> {
    pub analysis: &'a ModelPackage,
    pub scenario: &'a CanonicalEventDocument,
    pub request: &'a MieBeDesignRequest,
    pub policy: &'a RuntimePolicy,
    pub studies: Option<&'a dyn StudySink>,
}

fn effect_estimates(fit: &AnyFitResult, request: &MieBeDesignRequest) -> BTreeMap<String, f64> {
    let effects = &request.analysis.mie.effects;
    effects
        .treatment
        .iter()
        .filter_map(|id| {
            fit.model()
                .parameters
                .iter()
                .find(|parameter| &parameter.id.0 == id)
                .map(|parameter| (id.clone(), parameter.value))
        })
        .collect()
}

/// One study of every arm: simulated once, fitted once, analysed under each arm.
fn study(
    inputs: &LoopInputs<'_>,
    setting: &StudySetting<'_>,
    replicate: usize,
) -> Result<Vec<StudyOutcome>> {
    let request = inputs.request;
    let outcome =
        |arm: &ProviderArm, status: StudyStatus, estimates: BTreeMap<String, f64>| StudyOutcome {
            arm: arm.id.clone(),
            candidate: setting.candidate.into(),
            truth: setting.truth.into(),
            replicate,
            status,
            estimates,
        };
    let every = |status: StudyStatus| -> Vec<StudyOutcome> {
        request
            .arms
            .iter()
            .map(|arm| outcome(arm, status.clone(), BTreeMap::new()))
            .collect()
    };
    let data = match simulate_study(
        setting.truth_plan,
        setting.truth_hash,
        setting.population,
        request.seed,
        replicate,
        request.replicates,
        inputs.policy,
    ) {
        Ok(data) => data,
        Err(error) => {
            return Ok(every(StudyStatus::SimulationFailed {
                reason: error.to_string(),
            }))
        }
    };
    if let Some(sink) = inputs.studies {
        sink.simulated(
            setting.candidate,
            setting.truth,
            replicate,
            &setting.document.with_population_records(&data),
        )?;
    }
    let fit = mantra_fit::compile_with_held(inputs.analysis, request.analysis.held.as_ref(), &data)
        .and_then(|plan| {
            mantra_fit::fit_any(
                request.analysis.optimizer,
                &plan,
                &data,
                inputs.policy,
                &FitConfig {
                    max_iterations: request.analysis.max_iterations,
                    ..FitConfig::default()
                },
                &LatentStructureSettings::default(),
            )
        });
    let fit = match fit {
        Ok(fit) => fit,
        Err(error) => {
            return Ok(every(StudyStatus::FitFailed {
                reason: error.to_string(),
            }))
        }
    };
    let estimates = effect_estimates(&fit, request);
    if !fit.converged() {
        return Ok(request
            .arms
            .iter()
            .map(|arm| outcome(arm, StudyStatus::FitNotConverged, estimates.clone()))
            .collect());
    }
    Ok(request
        .arms
        .iter()
        .map(|arm| {
            let status = arm_status(inputs, arm, &fit, &data, replicate);
            outcome(arm, status, estimates.clone())
        })
        .collect())
}

/// The seed a study's `purpose` stream uses in place of the `declared` one: the first eight bytes
/// of the keyed stream seed of `(design seed, "mie-be-design-v1", replicate, "__analysis__",
/// purpose:declared)`. Changing the declared seed still changes every study's stream.
pub fn replicate_seed(design_seed: u64, replicate: usize, purpose: &str, declared: u64) -> u64 {
    let key = mantra_engine::derive_stream_seed(
        design_seed,
        Some(STUDY_RUN),
        replicate,
        "__analysis__",
        &format!("{purpose}:{declared}"),
    );
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&key[..8]);
    u64::from_le_bytes(bytes)
}

/// One arm's uncertainty and analysis of one fitted study.
fn arm_status(
    inputs: &LoopInputs<'_>,
    arm: &ProviderArm,
    fit: &AnyFitResult,
    data: &SegmentedPopulation,
    replicate: usize,
) -> StudyStatus {
    let design_seed = inputs.request.seed;
    let mut mie = inputs.request.analysis.mie.clone();
    mie.seed = replicate_seed(design_seed, replicate, "mie_be", mie.seed);
    let mut fit = fit.clone();
    let sir;
    let source = match &arm.provider {
        ArmProvider::Geometric { draws, request } => {
            let parsed = AnyUncertaintyRequest::parse(
                fit.latent_structure(),
                request.clone(),
                Some(*draws),
                false,
            )
            .map(|mut parsed| {
                parsed.reseed_draws(|declared| {
                    replicate_seed(design_seed, replicate, "geometric_draws", declared)
                });
                parsed
            });
            let reason = match parsed {
                Ok(parsed) => mantra_fit::record_uncertainty_for(
                    inputs.analysis,
                    &mut fit,
                    data,
                    inputs.policy,
                    &parsed,
                ),
                Err(error) => Some(error.to_string()),
            };
            if let Some(reason) = reason {
                return StudyStatus::UncertaintyFailed { reason };
            }
            UncertaintySource::Recorded
        }
        ArmProvider::Sir { request } => {
            let mut request = request.as_ref().clone();
            request.seed = replicate_seed(design_seed, replicate, "sir", request.seed);
            match mantra_fit::estimate_sir_uncertainty_for(
                inputs.analysis,
                &fit,
                data,
                inputs.policy,
                &request,
            ) {
                Ok(report) => {
                    sir = report;
                    UncertaintySource::Sir(&sir)
                }
                Err(error) => {
                    return StudyStatus::UncertaintyFailed {
                        reason: error.to_string(),
                    }
                }
            }
        }
    };
    // The ensemble is built accepting an unqualified report, so that its own `qualified` flag,
    // not an error's wording, decides; an unqualified one the MIE request does not accept is
    // that status, with the provider's record of why.
    let ensemble = match UncertaintyEnsemble::from_fit(inputs.analysis, &fit, data, source, true) {
        Ok(ensemble) if !ensemble.provenance.qualified && !mie.allow_unqualified_uncertainty => {
            return StudyStatus::UncertaintyUnqualified {
                qualification: ensemble.provenance.qualification,
            }
        }
        Ok(ensemble) => ensemble,
        Err(error) => {
            return StudyStatus::UncertaintyFailed {
                reason: error.to_string(),
            }
        }
    };
    match analyse(&MieBeInputs {
        package: inputs.analysis,
        study: data,
        fit: &fit,
        ensemble: &ensemble,
        scenario: inputs.scenario,
        request: &mie,
        policy: inputs.policy,
    }) {
        Ok(report) => StudyStatus::Analysed {
            verdict: report.decision.verdict,
            gate: report.fit_gate.reasons.clone(),
            metrics: report
                .metrics
                .iter()
                .map(|metric| MetricOutcome {
                    metric: metric.metric.clone(),
                    verdict: metric.verdict,
                    lower: metric.lower,
                    upper: metric.upper,
                    median: metric.median,
                    draws_failed: metric.draws_failed,
                })
                .collect(),
        },
        Err(error) => StudyStatus::AnalysisFailed {
            reason: error.to_string(),
        },
    }
}

/// Every study of one candidate and truth, each arm's outcomes in replicate order; computed
/// outcomes are recorded in `store` as they finish, stored ones read back.
pub fn evaluate_setting(
    inputs: &LoopInputs<'_>,
    setting: &StudySetting<'_>,
    store: &dyn OutcomeStore,
) -> Result<Vec<StudyOutcome>> {
    let request = inputs.request;
    let per_replicate = mantra_exec::map_outer(
        Axis::Replicate,
        inputs.policy.num_threads,
        request.replicates,
        |replicate| -> Result<Vec<StudyOutcome>> {
            let stored: Vec<StudyOutcome> = request
                .arms
                .iter()
                .filter_map(|arm| {
                    store.completed(&arm.id, setting.candidate, setting.truth, replicate)
                })
                .collect();
            if stored.len() == request.arms.len() {
                return Ok(stored);
            }
            let outcomes = study(inputs, setting, replicate)?;
            for outcome in &outcomes {
                store.record(outcome)?;
            }
            Ok(outcomes)
        },
    )?;
    let mut outcomes = Vec::new();
    for replicate in per_replicate {
        outcomes.extend(replicate?);
    }
    Ok(outcomes)
}
