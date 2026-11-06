//! The arm runner (issue #86): one fresh production fit per requested thread count and repeat,
//! timed at the attempted-outer-iteration boundary.

use crate::refusal::{refusals, Refusal};
use crate::report::*;
use crate::request::{FitBenchmarkRequest, Warmup};
use crate::summary::{summarize, usable};
use crate::timer::{AttemptRecord, AttemptTimer, Observed};
use mantra_data::SegmentedPopulation;
use mantra_engine::eval_counts::EvalCounts;
use mantra_engine::LatentStructure;
use mantra_fit::{AnyFitConfig, AnyFitResult, FitIteration};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::NumericalMode;
use std::sync::Arc;
use std::time::Instant;

/// Everything the arms run on, prepared and timed apart from them.
pub struct Prepared<'a> {
    /// The plan of the model the fit starts from.
    pub plan: &'a ExecutableModelPlan,
    /// The one population every arm and repeat is fitted to.
    pub population: &'a SegmentedPopulation,
    /// The runtime policy held across arms; only `num_threads` is set per arm.
    pub policy: &'a RuntimePolicy,
    pub digests: Digests,
    pub data: DataRecord,
    pub preflight: Option<crate::preflight::PreflightRecord>,
    /// Seconds spent preparing before the first arm.
    pub preparation_seconds: f64,
    /// The logical parallelism thread counts are validated against.
    pub available_parallelism: usize,
    /// Set when the cohort cannot be fitted (failed simulation tasks): every slot is then a
    /// failed one with this reason, and no fit runs.
    pub unusable_reason: Option<String>,
}

fn structure_name(structure: LatentStructure) -> &'static str {
    match structure {
        LatentStructure::SingleLevel => "single_level",
        LatentStructure::Occasion => "occasion",
        LatentStructure::Group => "group",
        LatentStructure::GroupChain => "group_chain",
        LatentStructure::GroupOccasion => "group_occasion",
    }
}

fn mode_name(mode: NumericalMode) -> &'static str {
    match mode {
        NumericalMode::Strict => "strict",
        NumericalMode::Relaxed => "relaxed",
    }
}

/// The attempts of a trace: every entry but the trailing zero-work one that says the fit was
/// already converged.
fn attempts_of(trace: &[FitIteration], gradient_tolerance: f64) -> Vec<&FitIteration> {
    trace
        .iter()
        .filter(|entry| {
            let trailing = entry.rejection_reason
                == Some(mantra_fit::IterationRejectionReason::AlreadyConverged)
                || (entry.rejection_reason.is_none()
                    && entry.step == 0.0
                    && entry.gradient_norm < gradient_tolerance);
            !trailing
        })
        .collect()
}

fn add(total: &mut EvalCounts, part: &EvalCounts) {
    total.objective += part.objective;
    total.trial += part.trial;
    total.gradient += part.gradient;
    total.metric += part.metric;
    total.passes_offered_to_lanes += part.passes_offered_to_lanes;
    total.passes_in_lanes += part.passes_in_lanes;
}

fn stop_reason(result: &AnyFitResult, attempts: &[AttemptRecord], budget: usize) -> String {
    if result.converged() {
        "converged".into()
    } else if result.stopped_at_noise_floor() {
        "noise_floor".into()
    } else if attempts.len() >= budget {
        "budget".into()
    } else {
        attempts
            .last()
            .map_or("stopped_before_any_attempt".into(), |last| {
                format!("stopped_after_{}", last.status)
            })
    }
}

/// Why a slot has no measurements: its status, the reason, and the time it took.
struct Unmeasured {
    status: ArmStatus,
    reason: String,
    preparation_seconds: f64,
    fit_seconds: f64,
}

impl Unmeasured {
    fn new(status: ArmStatus, reason: impl Into<String>) -> Self {
        Self {
            status,
            reason: reason.into(),
            preparation_seconds: 0.0,
            fit_seconds: 0.0,
        }
    }

    fn after(mut self, preparation_seconds: f64, fit_seconds: f64) -> Self {
        self.preparation_seconds = preparation_seconds;
        self.fit_seconds = fit_seconds;
        self
    }
}

fn slot_without_fit(
    slot: &ScheduledArm,
    prepared: &Prepared<'_>,
    unmeasured: Unmeasured,
    observed: Option<&Observed>,
) -> ArmRecord {
    ArmRecord {
        repeat: slot.repeat,
        threads: slot.threads,
        status: unmeasured.status,
        reason: Some(unmeasured.reason),
        preparation_seconds: unmeasured.preparation_seconds,
        setup_seconds: observed.and_then(|o| o.setup_seconds),
        finish_seconds: None,
        fit_seconds: unmeasured.fit_seconds,
        attempts: None,
        attempt_count: None,
        attempts_before_failure: observed.map(|o| o.attempts.len()),
        stop_reason: None,
        converged: None,
        objective: None,
        objective_bits: None,
        estimates_digest: None,
        subjects_total: prepared.population.subjects.len(),
        subjects_failed: None,
        work: None,
        conditional_hessian_audit: None,
        diagnostics: Vec::new(),
    }
}

fn run_arm(
    request: &FitBenchmarkRequest,
    prepared: &Prepared<'_>,
    config: &mantra_fit::FitConfig,
    slot: &ScheduledArm,
) -> ArmRecord {
    let (repeat, threads) = (slot.repeat, slot.threads);
    let prepare_start = Instant::now();
    // Only the thread count differs between arms.
    let mut policy = prepared.policy.clone();
    policy.num_threads = Some(threads);
    let resolved = match AnyFitConfig::resolve(
        request.fit.optimizer,
        prepared.plan,
        &policy,
        config,
        &request.fit.latent_structure,
    ) {
        Ok(resolved) => resolved,
        Err(error) => {
            return slot_without_fit(
                slot,
                prepared,
                Unmeasured::new(
                    ArmStatus::Refused,
                    format!("unsupported_for_structure: {error}"),
                )
                .after(prepare_start.elapsed().as_secs_f64(), 0.0),
                None,
            );
        }
    };
    if request.warmup == Warmup::PrewarmPool {
        // Builds the arm's worker pool outside the fit; no fit work is done.
        if let Err(error) = mantra_exec::scope(Some(threads), || ()) {
            return slot_without_fit(
                slot,
                prepared,
                Unmeasured::new(
                    ArmStatus::Failed,
                    format!("worker_pool_unavailable: {error}"),
                )
                .after(prepare_start.elapsed().as_secs_f64(), 0.0),
                None,
            );
        }
    }
    let preparation_seconds = prepare_start.elapsed().as_secs_f64();

    let timer = Arc::new(AttemptTimer::start(config.gradient_tolerance));
    let outcome = mantra_exec::progress::observe(timer.clone(), || {
        mantra_fit::fit_resolved(prepared.plan, prepared.population, &policy, &resolved)
    });
    let mut observed = timer.finish();
    let fit_seconds = observed.total_seconds.unwrap_or(0.0);
    let result = match outcome {
        Ok(result) => result,
        Err(error) => {
            return slot_without_fit(
                slot,
                prepared,
                Unmeasured::new(ArmStatus::Failed, format!("fit_failed: {error}"))
                    .after(preparation_seconds, fit_seconds),
                Some(&observed),
            );
        }
    };
    let trace = attempts_of(result.iterations(), config.gradient_tolerance);
    if trace.len() != observed.attempts.len() || observed.untimed_reports != 0 {
        return slot_without_fit(
            slot,
            prepared,
            Unmeasured::new(
                ArmStatus::Failed,
                format!(
                    "timing_boundary_mismatch: the production trace holds {} attempts and the \
                     timer measured {} ({} untimed reports)",
                    trace.len(),
                    observed.attempts.len(),
                    observed.untimed_reports
                ),
            )
            .after(preparation_seconds, fit_seconds),
            Some(&observed),
        );
    }
    if request.warmup == Warmup::DiscardFirstAttempt {
        if let Some(first) = observed.attempts.first_mut() {
            first.excluded_from_summary = true;
        }
    }
    let mut work = EvalCounts::default();
    for entry in &trace {
        add(&mut work, &entry.evaluations);
    }
    let subjects_failed = match &result {
        AnyFitResult::SingleLevel(single) => Some(single.population_evaluation.failed_subjects),
        _ => None,
    };
    let estimates_digest = mantra_data::canonical_hash(result.model()).ok();
    let stop = stop_reason(
        &result,
        &observed.attempts,
        request.budget.attempted_iterations,
    );
    ArmRecord {
        repeat,
        threads,
        status: ArmStatus::Completed,
        reason: None,
        preparation_seconds,
        setup_seconds: observed.setup_seconds,
        finish_seconds: observed.finish_seconds,
        fit_seconds,
        attempt_count: Some(observed.attempts.len()),
        attempts: Some(observed.attempts),
        attempts_before_failure: None,
        stop_reason: Some(stop),
        converged: Some(result.converged()),
        objective: Some(result.objective()),
        objective_bits: Some(format!("{:016x}", result.objective().to_bits())),
        estimates_digest,
        subjects_total: prepared.population.subjects.len(),
        subjects_failed,
        work: Some(work),
        conditional_hessian_audit: result
            .conditional_hessian_audit()
            .and_then(|audit| serde_json::to_value(audit).ok()),
        diagnostics: result.boundary_diagnostics().to_vec(),
    }
}

/// The order the slots run in.
pub fn schedule(request: &FitBenchmarkRequest, threads: &[usize]) -> Vec<ScheduledArm> {
    let mut order = Vec::new();
    for repeat in 0..request.repeats {
        let mut counts = threads.to_vec();
        if request.arm_order == crate::request::ArmOrder::RotatedByRepeat && !counts.is_empty() {
            let shift = repeat % counts.len();
            counts.rotate_left(shift);
        }
        order.extend(
            counts
                .into_iter()
                .map(|threads| ScheduledArm { repeat, threads }),
        );
    }
    order
}

/// A report of a request refused by name before any timing: nothing was run, and the refusals,
/// the data and the check that led to them are all kept.
pub fn refused_report(
    digests: Digests,
    available_parallelism: usize,
    refused: Vec<Refusal>,
    data: Option<DataRecord>,
    preflight: Option<crate::preflight::PreflightRecord>,
    preparation_seconds: f64,
) -> FitBenchmarkReport {
    FitBenchmarkReport {
        schema_version: FIT_BENCHMARK_REPORT_SCHEMA.into(),
        status: ReportStatus::Refused,
        digests,
        hardware: Hardware {
            logical_parallelism: available_parallelism,
            ..Hardware::detect()
        },
        data,
        fit: None,
        schedule: None,
        timing_boundary: TIMING_BOUNDARY.into(),
        refusals: refused,
        arms: Vec::new(),
        summary: None,
        preflight,
        preparation_seconds,
    }
}

fn refused_in(prepared: &Prepared<'_>, refused: Vec<Refusal>) -> FitBenchmarkReport {
    refused_report(
        prepared.digests.clone(),
        prepared.available_parallelism,
        refused,
        Some(prepared.data.clone()),
        prepared.preflight.clone(),
        prepared.preparation_seconds,
    )
}

/// Runs every requested slot, in order, and reports. Nothing is timed when the request is
/// refused; a slot that cannot run keeps its place with its reason.
pub fn run(request: &FitBenchmarkRequest, prepared: &Prepared<'_>) -> FitBenchmarkReport {
    let structure = match mantra_engine::latent_structure(prepared.plan, "mantra benchmark-fit") {
        Ok(structure) => structure,
        Err(error) => {
            return refused_in(
                prepared,
                vec![Refusal::new(
                    "latent_structure_unresolved",
                    error.to_string(),
                )],
            );
        }
    };
    let mut refused = refusals(request, structure);
    let mut config = request.fit.config.clone();
    let configured_max_iterations = config.max_iterations;
    config.max_iterations = request.budget.attempted_iterations;
    if refused.is_empty() {
        if let Err(error) = AnyFitConfig::resolve(
            request.fit.optimizer,
            prepared.plan,
            prepared.policy,
            &config,
            &request.fit.latent_structure,
        ) {
            refused.push(Refusal::new(
                "unsupported_for_structure",
                format!(
                    "{} cannot fit a {} plan: {error}",
                    request.fit.optimizer.name(),
                    structure_name(structure)
                ),
            ));
        }
    }
    if !refused.is_empty() {
        return refused_in(prepared, refused);
    }

    let thread_counts = request.thread_counts(prepared.available_parallelism);
    let order = schedule(request, &thread_counts);
    let mut arms = Vec::with_capacity(order.len());
    for slot in &order {
        if slot.threads > prepared.available_parallelism {
            arms.push(slot_without_fit(
                slot,
                prepared,
                Unmeasured::new(
                    ArmStatus::Refused,
                    format!(
                        "thread_count_exceeds_available_parallelism: {} threads requested, {} \
                         logical parallelism available to this process",
                        slot.threads, prepared.available_parallelism
                    ),
                ),
                None,
            ));
            continue;
        }
        if let Some(reason) = &prepared.unusable_reason {
            arms.push(slot_without_fit(
                slot,
                prepared,
                Unmeasured::new(ArmStatus::Failed, reason.clone()),
                None,
            ));
            continue;
        }
        arms.push(run_arm(request, prepared, &config, slot));
    }
    // Arms are reported by slot (repeat, then the thread order requested), whatever order ran.
    arms.sort_by_key(|arm| {
        (
            arm.repeat,
            thread_counts
                .iter()
                .position(|count| *count == arm.threads)
                .unwrap_or(usize::MAX),
        )
    });
    let mode = prepared.policy.execution.numerical_mode;
    let summary = summarize(&arms, &thread_counts, request.repeats, mode);
    let comparison_exists = if thread_counts.len() == 1 {
        arms.iter().any(usable)
    } else {
        summary.per_threads.iter().any(|row| {
            Some(row.threads) != summary.baseline_threads
                && row.comparability == Comparability::Comparable
        })
    };
    let objective = objective_name(&config);
    FitBenchmarkReport {
        schema_version: FIT_BENCHMARK_REPORT_SCHEMA.into(),
        status: if comparison_exists {
            ReportStatus::Completed
        } else {
            ReportStatus::NoUsableComparison
        },
        digests: prepared.digests.clone(),
        hardware: Hardware {
            logical_parallelism: prepared.available_parallelism,
            ..Hardware::detect()
        },
        data: Some(prepared.data.clone()),
        fit: Some(FitRecord {
            optimizer: request.fit.optimizer.name().to_string(),
            objective,
            marginal_approximation: config.marginal_approximation,
            latent_structure: structure_name(structure).to_string(),
            configured_max_iterations,
            attempted_iteration_budget: request.budget.attempted_iterations,
            config,
            numerical_mode: mode_name(mode).to_string(),
            lanes: prepared.policy.lanes,
            runtime_policy: prepared.policy.clone(),
        }),
        schedule: Some(ScheduleRecord {
            arm_order: request.arm_order,
            warmup: request.warmup,
            repeats: request.repeats,
            requested_threads: thread_counts,
            order,
        }),
        timing_boundary: TIMING_BOUNDARY.into(),
        refusals: Vec::new(),
        arms,
        summary: Some(summary),
        preflight: prepared.preflight.clone(),
        preparation_seconds: prepared.preparation_seconds,
    }
}

/// The objective's own name: the approximation's, under `map(..)` when a prior is declared.
pub fn objective_name(config: &mantra_fit::FitConfig) -> String {
    let base = config.population_objective.name(config).to_string();
    if config.population_prior.is_some() {
        format!("map({base})")
    } else {
        base
    }
}
