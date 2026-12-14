//! The fit of a plan with an inferred occasion process (issue #293, `docs/segmented-iov.md`).
//!
//! Under the request's `mixture` analysis the fit minimizes `SegmentedIovMixtureLaplace`, the
//! exact sum over every subject's admissible segmentations (`mantra-information`'s
//! `segmented_mixture_closure`). It is a Riemannian trust region whose model Hessian is that
//! objective's exact Hessian, dispersion term included, and whose every step is accepted against
//! the objective itself. Its coordinates are the occasion closures' theta (`[fixed_log; free
//! residual_log; omega_log_cholesky; pi_log_cholesky]`), followed, where the count law is fitted,
//! by its additive-log-ratio coordinates with `K = max_breakpoints` the reference. The metric is the
//! identity: no expected information is derived for this objective.
//!
//! Under `profile_map` it fits the comparator `SegmentedIovProfileMap` by a bounded alternation:
//! - select each subject's best segmentation at the current point;
//! - fit with each subject held to its selection under that segmentation's own prior weight;
//! - reselect at the fit.
//!
//! It stops when a selection repeats the last, at a cycle, or at the declared round budget. Its
//! result is tagged `selected_at_estimate`, and no reader takes an uncertainty from it.
//!
//! A fitted count law whose minimum puts zero mass on a count lies on a face of its simplex, where
//! the additive-log-ratio chart has no point. At every accepted point the fit solves the count
//! law's own subproblem at that `theta` exactly (`crate::segmented_count_face`); where its minimum
//! drops a count, the episode ends (`support_changed`) and the next continues in the chart of the
//! face, the dropped count's probability held at zero. At a converged point on a face each dropped
//! count's segmentations are evaluated once and its KKT derivative is recorded: a negative one puts
//! the count back. The result names the face (`count_law_face`), and its uncertainty is conditional
//! on it.
//!
//! A segmentation's modes start from that segmentation's modes at the last accepted point
//! (`SegmentationModeCache`), never evicted: the fit depends on its history of accepted points, as
//! any warm-started search does, and never on threads.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::SegmentedPopulation;
use mantra_engine::segmentation::{SegmentationAnalysis, SegmentationRequest};
use mantra_information::segmentation_report::{
    segmentation_report_seeded, SegmentationReport, SEGMENTED_IOV_PROFILE_MAP_NAME,
};
use mantra_information::segmented_mixture_closure::{
    inferred_process, population_segmented_closure, population_selected_closure,
    SegmentationModeCache, SegmentedDerivatives, SegmentedPopulationClosure,
    SEGMENTED_IOV_MIXTURE_LAPLACE_NAME,
};
use mantra_information::{occasion_model_at_theta, occasion_theta_coordinates};
use mantra_manifolds::{MatrixFreeOperator, ProbabilitySimplexPoint};
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::segmented_count_face::{
    count_law_minimum, count_terms, kkt_derivatives, kkt_tolerance, CountLawMinimum,
};
use crate::trust_region::{
    identity_metric, model_hessian, run_trust_region_for, TrustRegionProblem,
};
use crate::{FitConfig, FitIteration};

/// A segmented fit's configuration: the fit's rules and the segmentation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentedFitConfig {
    pub fit: FitConfig,
    pub request: SegmentationRequest,
}

/// How the segmentations enter the fitted objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SegmentationTreatment {
    /// Summed exactly over every admissible segmentation (`SegmentedIovMixtureLaplace`).
    MarginalizedByExactEnumeration,
    /// Each subject held to the segmentation selected at the estimate (`SegmentedIovProfileMap`,
    /// a comparator).
    SelectedAtEstimate,
}

/// A segmented fit's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentedFitResult {
    pub optimizer: String,
    /// `SegmentedIovMixtureLaplace` or `SegmentedIovProfileMap`.
    pub objective_name: String,
    pub segmentation_treatment: SegmentationTreatment,
    pub metric: String,
    pub model: ScientificModel,
    /// The fitted objective at the estimate.
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped_at_noise_floor: bool,
    pub request: SegmentationRequest,
    /// The segmentation report at the estimate: the posterior over segmentations under the
    /// mixture, and the selection with its gap to the mixture under the profile.
    pub report: SegmentationReport,
    /// The profile's alternation, under `profile_map`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<ProfileAlternation>,
    /// The parameter uncertainty at the estimate: the observed Hessian of the mixture objective,
    /// which carries the uncertainty of the segmentations (never under the profile).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<SegmentedUncertaintyReport>,
    /// Why there is no uncertainty report where one was requested (issue #323).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_unavailable: Option<String>,
    /// Why the fit has no uncertainty report because there is none to make: the fit estimated
    /// no coordinate (every parameter held), so it is one evaluation (issue #382). Not a failure:
    /// never counted as one, and the default uncertainty step is not run. Absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_not_applicable: Option<String>,
    /// The shared result fields the segmented fit does not fill: it decomposes no objective along
    /// its path, takes no population prior and runs no population search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition: Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_audit: Option<crate::ConditionalHessianAudit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population_prior: Option<Box<crate::population_prior::PopulationPriorRecord>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_search: Option<Box<crate::global_search::GlobalSearchReport>>,
    /// The fitted count law on a face of its simplex: the counts held at zero with their KKT
    /// derivatives, and the episodes over each support. Absent where the law kept every count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count_law_face: Option<CountLawFace>,
}

/// A fitted count law on a face of its simplex (issue #293): the estimate, its report and its
/// uncertainty are conditional on the face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CountLawFace {
    /// The counts of positive probability at the estimate.
    pub support: Vec<usize>,
    /// The counts held at zero.
    pub held_at_zero: Vec<FaceCount>,
    /// `satisfied`, or why the KKT condition was not checked.
    pub kkt: String,
    /// Each episode's support, iterations, objective and stop, in order.
    pub episodes: Vec<SupportEpisode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceCount {
    pub count: usize,
    /// The derivative of the objective in this count's probability at the estimate: moving mass
    /// to the count raises the objective where it is positive. `None` where it was not checked.
    pub kkt_derivative: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupportEpisode {
    pub support: Vec<usize>,
    pub iterations: usize,
    pub objective: f64,
    /// The episode's stop (`support_changed`, `gradient`, `budget`, ...).
    pub stop: String,
}

/// The schema identifier of a segmented fit's uncertainty report.
pub const SEGMENTED_UNCERTAINTY_REPORT_SCHEMA: &str =
    "mantra.segmented-uncertainty-report/v1alpha1";

/// The uncertainty of a segmented fit (issue #293): the inverse of the observed Hessian of
/// `SegmentedIovMixtureLaplace` at the estimate, in the fit's chart, which includes the
/// uncertainty of every subject's segmentation. Qualified only where that Hessian is positive
/// definite with full numerical rank.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentedUncertaintyReport {
    pub schema_version: String,
    /// What the covariance is: its expectation, chart and treatment of the latent effects and of
    /// the segmentations.
    pub information: String,
    pub coordinates: Vec<String>,
    pub estimates: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub standard_errors: Vec<f64>,
    pub metric_spectrum: crate::metric_spectrum::MetricSpectrum,
    pub diagnostics: Vec<String>,
    pub counts: SegmentedUncertaintyCounts,
    pub qualification: SegmentedUncertaintyQualification,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SegmentedUncertaintyCounts {
    /// Evaluations that failed while the report was made (none are dropped).
    pub failed: usize,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SegmentedUncertaintyQualification {
    pub qualified: bool,
    pub reasons: Vec<String>,
}

/// The rounds of a profile fit's alternation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileAlternation {
    pub rounds: Vec<ProfileRound>,
    /// `selection_repeated`, `cycle` or `round_budget`.
    pub stop: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileRound {
    pub round: usize,
    /// The profile objective the round's fit reached.
    pub objective: f64,
    pub converged: bool,
    /// Subjects whose selection the reselection after this round changed.
    pub changed_subjects: Vec<String>,
}

/// Fits `initial` under `config` (see the module documentation).
pub fn fit_segmented(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SegmentedFitConfig,
) -> Result<SegmentedFitResult> {
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(initial, population, policy, config)
    })?
}

fn fit_in_region(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SegmentedFitConfig,
) -> Result<SegmentedFitResult> {
    const ENTRY: &str = "the segmented occasion fit (issue #293)";
    inferred_process(initial, ENTRY)?;
    config.request.validate()?;
    initial.reject_structured_omega(ENTRY)?;
    if initial.held_parameter_request().is_some() {
        return Err(MantraError::Unsupported(format!(
            "{ENTRY} does not hold parameters yet"
        )));
    }
    let fit = &config.fit;
    match config.request.analysis {
        SegmentationAnalysis::Mixture => fit_mixture(initial, population, policy, config),
        SegmentationAnalysis::ProfileMap { max_rounds } => {
            let mut plan = initial.clone();
            let mut selection = select(&plan, population, policy, &config.request)?;
            let mut seen: BTreeSet<Vec<(String, String)>> = BTreeSet::new();
            seen.insert(selection.clone().into_iter().collect());
            let mut rounds = Vec::new();
            let mut stop = "round_budget";
            let mut last = None;
            for round in 0..max_rounds as usize {
                let mut problem = SegmentedProblem::start(
                    &plan,
                    population,
                    policy,
                    config,
                    Some(selection.clone()),
                )?;
                let (outcome, closing) = crate::structured_two_start::run_with_two_starts(
                    &mut problem,
                    fit.max_iterations,
                    true,
                    |problem, budget| run_trust_region_for(problem, fit, budget),
                )?;
                plan = problem.model.clone();
                let next = select(&plan, population, policy, &config.request)?;
                let changed: Vec<String> = next
                    .iter()
                    .filter(|(subject, fingerprint)| selection.get(*subject) != Some(fingerprint))
                    .map(|(subject, _)| subject.clone())
                    .collect();
                rounds.push(ProfileRound {
                    round,
                    objective: problem.objective,
                    converged: outcome.converged,
                    changed_subjects: changed.clone(),
                });
                let converged = outcome.converged;
                let noise = outcome.stopped_at_noise_floor;
                last = Some((problem, converged, noise, closing));
                if changed.is_empty() {
                    stop = "selection_repeated";
                    break;
                }
                if !seen.insert(next.clone().into_iter().collect()) {
                    stop = "cycle";
                    break;
                }
                selection = next;
            }
            let (problem, converged, noise, closing) = last.ok_or_else(|| {
                MantraError::Validation("a profile fit needs at least one round".into())
            })?;
            finish(
                problem,
                population,
                policy,
                config,
                converged && stop == "selection_repeated",
                noise,
                Some(ProfileAlternation {
                    rounds,
                    stop: stop.into(),
                }),
                closing,
            )
        }
    }
}

/// The most episodes over the count law's support per count: a backstop, since a support only
/// comes back after the objective has fallen.
const MAX_SUPPORT_EPISODES_PER_COUNT: usize = 4;

/// The mixture fit, in episodes over the count law's support (see the module documentation).
fn fit_mixture(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SegmentedFitConfig,
) -> Result<SegmentedFitResult> {
    let fit = &config.fit;
    let mut plan = initial.clone();
    let mut trace: Vec<FitIteration> = Vec::new();
    let mut episodes = Vec::new();
    // Each episode starts from the count law's own minimum at the point the last one reached, so
    // the objective only falls from one to the next: a support that comes back is legitimate (a
    // count dropped at a poor early point, put back by its KKT derivative at the face's optimum),
    // and a cycle is a support that comes back with no decrease since it was last left.
    let mut left_at: BTreeMap<Vec<usize>, f64> = BTreeMap::new();
    let mut kkt = "satisfied".to_string();
    let mut held_at_zero = Vec::new();
    loop {
        let mut problem = SegmentedProblem::start(&plan, population, policy, config, None)?;
        let budget = fit.max_iterations.saturating_sub(trace.len());
        let (outcome, closing) = crate::structured_two_start::run_with_two_starts(
            &mut problem,
            budget,
            true,
            |problem, budget| run_trust_region_for(problem, fit, budget),
        )?;
        let offset = trace.len();
        let iterations = problem.trace.len();
        trace.extend(problem.trace.drain(..).map(|mut entry| {
            entry.iteration += offset;
            entry
        }));
        episodes.push(SupportEpisode {
            support: problem.support.clone(),
            iterations,
            objective: problem.objective,
            stop: outcome.stop.name().into(),
        });
        let mut next: Option<CountLawMinimum> = problem.support_change.take();
        let mut converged = outcome.converged;
        if next.is_none() && converged && problem.count_fitted {
            // On a face: every dropped count's segmentations evaluated once, its KKT derivative
            // read, and a count that would lower the objective put back.
            let dropped: Vec<usize> = (0..problem.counts)
                .filter(|k| !problem.support.contains(k))
                .collect();
            held_at_zero.clear();
            if !dropped.is_empty() {
                match problem.face_check(&dropped) {
                    Ok((derivatives, readded)) => {
                        held_at_zero = dropped
                            .iter()
                            .map(|&count| FaceCount {
                                count,
                                kkt_derivative: derivatives[count],
                            })
                            .collect();
                        if let Some(minimum) = readded {
                            next = Some(minimum);
                        }
                    }
                    Err(error) => {
                        held_at_zero = dropped
                            .iter()
                            .map(|&count| FaceCount {
                                count,
                                kkt_derivative: None,
                            })
                            .collect();
                        kkt = format!("not checked: {error}");
                    }
                }
            }
        }
        let budget_left = trace.len() < fit.max_iterations;
        left_at.insert(problem.support.clone(), problem.objective);
        if let Some(minimum) = next.filter(|_| budget_left) {
            let resolution = 1e-9 * problem.objective.abs().max(1.0);
            let cycles = left_at
                .get(&minimum.support)
                .is_some_and(|&before| problem.objective >= before - resolution);
            if cycles || episodes.len() >= MAX_SUPPORT_EPISODES_PER_COUNT * problem.counts {
                kkt = format!(
                    "not settled: the count law's support {:?} came back with no decrease in the \
                     objective, or the episodes ran out",
                    minimum.support
                );
                converged = false;
            } else {
                plan = problem
                    .model
                    .with_segment_count_probabilities(&minimum.probabilities)?;
                continue;
            }
        } else if problem.support_change.is_some() || !budget_left && !converged {
            converged = false;
        }
        problem.trace = trace;
        if problem.count_fitted && held_at_zero.is_empty() {
            // A fit that ended off a stationary point on a face: its held counts are named, their
            // KKT condition not checked.
            held_at_zero = (0..problem.counts)
                .filter(|k| !problem.support.contains(k))
                .map(|count| FaceCount {
                    count,
                    kkt_derivative: None,
                })
                .collect();
            if !held_at_zero.is_empty() && kkt == "satisfied" {
                kkt = "not checked: the fit did not converge".into();
            }
        }
        let face = (episodes.len() > 1 || !held_at_zero.is_empty()).then(|| CountLawFace {
            support: problem.support.clone(),
            held_at_zero: held_at_zero.clone(),
            kkt: kkt.clone(),
            episodes: episodes.clone(),
        });
        let mut result = finish(
            problem,
            population,
            policy,
            config,
            converged,
            outcome.stopped_at_noise_floor,
            None,
            closing,
        )?;
        if let Some(face) = &face {
            if !face.held_at_zero.is_empty() {
                result.boundary_diagnostics.push(format!(
                    "the fitted count law is on a face of its simplex: {} held at zero ({}); the \
                     estimate, its report and its uncertainty are conditional on that face",
                    face.held_at_zero
                        .iter()
                        .map(|c| format!("p(K = {})", c.count))
                        .collect::<Vec<_>>()
                        .join(", "),
                    match face.kkt.as_str() {
                        "satisfied" => format!(
                            "KKT derivatives {} non-negative to rounding: mass moved to a held \
                             count would not lower the objective",
                            face.held_at_zero
                                .iter()
                                .map(|c| format!("{:.3e}", c.kkt_derivative.unwrap_or(f64::NAN)))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        other => format!("KKT {other}"),
                    }
                ));
            }
        }
        result.count_law_face = face;
        return Ok(result);
    }
}

/// Each subject's segmentation of largest `ln p(S) - nll_S` at `plan` (canonical order breaking
/// exact ties), by fingerprint.
fn select(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    request: &SegmentationRequest,
) -> Result<BTreeMap<String, String>> {
    let closure = population_segmented_closure(
        plan,
        population,
        &request.support,
        policy,
        SegmentedDerivatives::Value,
        None,
    )?;
    Ok(closure
        .subjects
        .iter()
        .map(|subject| {
            let best = subject
                .configurations
                .iter()
                .filter_map(|c| c.laplace_nll.map(|nll| (c, c.log_prior - nll)))
                .fold(None::<(&_, f64)>, |best, (c, term)| match best {
                    Some((_, value)) if value >= term => best,
                    _ => Some((c, term)),
                })
                .map(|(c, _)| c.fingerprint.clone())
                .unwrap_or_default();
            (subject.subject.0.clone(), best)
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn finish(
    problem: SegmentedProblem<'_>,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SegmentedFitConfig,
    converged: bool,
    stopped_at_noise_floor: bool,
    profile: Option<ProfileAlternation>,
    closing: crate::structured_two_start::StructuredClosing,
) -> Result<SegmentedFitResult> {
    // At the modes the fit's objective kept (issue #400), not afresh.
    let report = segmentation_report_seeded(
        &problem.model,
        population,
        &config.request,
        policy,
        5,
        Some(&problem.cache),
    )?;
    let mut boundary_diagnostics = Vec::new();
    // Every contributing Laplace block audited at the estimate (issue #271): each evaluated
    // segmentation of each subject, its conditional Hessian recomputed at its own mode.
    let objective_name = match profile {
        None => SEGMENTED_IOV_MIXTURE_LAPLACE_NAME,
        Some(_) => SEGMENTED_IOV_PROFILE_MAP_NAME,
    };
    let at_estimate = population_segmented_closure(
        &problem.model,
        population,
        &config.request.support,
        policy,
        SegmentedDerivatives::Gradient,
        Some(&problem.cache),
    )?;
    boundary_diagnostics.extend(uninformed_covariance_blocks(
        &problem.model,
        &at_estimate,
        objective_name,
    ));
    let curvatures =
        segmentation_block_curvatures(&problem.model, population, &at_estimate, policy);
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &curvatures,
            &crate::conditional_hessian_audit::AuditContext::segmented(objective_name, 0)
                .with_start_dependent_modes(closing.modes.clone()),
            config.fit.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    boundary_diagnostics.extend(closing.boundary_lines());
    let unconverged: usize = report.subjects.iter().map(|s| s.unconverged.len()).sum();
    if unconverged > 0 {
        boundary_diagnostics.push(format!(
            "{unconverged} segmentation mode search(es) had not converged at the estimate"
        ));
    }
    let k_max = report.max_breakpoints as usize;
    let at_cap: Vec<&str> = report
        .subjects
        .iter()
        .filter(|s| {
            s.admissible_by_count.get(k_max).is_some_and(|&n| n > 0)
                && s.posterior_by_count[k_max] > 0.5
        })
        .map(|s| s.subject.as_str())
        .collect();
    if !at_cap.is_empty() {
        boundary_diagnostics.push(format!(
            "most of the posterior lies at K = max_breakpoints ({k_max}) for {} subject(s) ({}): \
             the bound may be binding, and a larger one is the question, not this fit's answer",
            at_cap.len(),
            at_cap.join(", ")
        ));
    }
    let treatment = match profile {
        None => SegmentationTreatment::MarginalizedByExactEnumeration,
        Some(_) => SegmentationTreatment::SelectedAtEstimate,
    };
    Ok(SegmentedFitResult {
        optimizer: crate::OptimizerKind::Rtr
            .label_for(mantra_engine::LatentStructure::SegmentedOccasion),
        objective_name: objective_name.into(),
        segmentation_treatment: treatment,
        metric: format!(
            "riemannian trust region (identity metric) on log-fixed x log-residual x \
             log-Cholesky-Omega x log-Cholesky-Pi{}; objective: {objective_name}; model Hessian: \
             the objective's exact Hessian (occasion Laplace per segmentation, exact \
             log-determinant, log-sum-exp with its dispersion term)",
            if problem.count_fitted {
                " x additive-log-ratio count law"
            } else {
                ""
            }
        ),
        model: problem.model.model.clone(),
        objective: problem.objective,
        converged,
        iterations: problem.trace,
        boundary_diagnostics,
        stopped_at_noise_floor,
        request: config.request.clone(),
        report,
        profile,
        uncertainty: None,
        uncertainty_unavailable: None,
        uncertainty_not_applicable: None,
        objective_decomposition: None,
        conditional_hessian_audit,
        population_prior: None,
        global_search: None,
        count_law_face: None,
    })
}

/// Where a variance or a residual scale has collapsed at the estimate (issue #278's rule, issue
/// #293): this objective has no expected information, so its empirical information, the outer
/// product of the subjects' own scores of the objective at the point the fit reports, is read
/// block by block in chart units ([`crate::metric_blocks::uninformed_coordinates`]). A score in a
/// log-variance coordinate is `2 v` times the score in the variance, so a collapsing variance's
/// entry falls as its square, as the expected information's does; the observed Hessian's falls
/// only as `v`, and stays above the rule's floor where a fit stopped on its gradient. Never a
/// threshold on the fitted number.
fn uninformed_covariance_blocks(
    model: &ExecutableModelPlan,
    closure: &SegmentedPopulationClosure,
    objective_name: &str,
) -> Vec<String> {
    use crate::chart_units::{chart_units_in, ChartBlock};
    let unassessed = |why: String| {
        vec![format!(
            "whether a variance or a residual scale has collapsed could not be assessed at the \
             fitted point: {why}"
        )]
    };
    let d = closure.theta_dimension;
    if closure.subjects.iter().any(|s| s.gradient.len() < d) {
        return unassessed("a subject's score of the objective was not formed".into());
    }
    let mut start = 0;
    let mut diagnostics = Vec::new();
    for (label, block) in [
        ("fixed-effect", ChartBlock::Fixed),
        ("residual-error", ChartBlock::Residual),
        ("Omega", ChartBlock::Omega),
        ("Pi", ChartBlock::Pi),
    ] {
        let units = match chart_units_in(model, &[block]) {
            Ok(units) => units,
            Err(error) => return unassessed(error.to_string()),
        };
        let range = start..start + units.len();
        start = range.end;
        if range.end > d {
            return unassessed(format!(
                "the {label} block lies outside the objective's {d} coordinates"
            ));
        }
        if matches!(block, ChartBlock::Fixed) || range.is_empty() {
            continue;
        }
        let values: Vec<Vec<f64>> = range
            .clone()
            .map(|a| {
                range
                    .clone()
                    .map(|b| {
                        closure
                            .subjects
                            .iter()
                            .map(|s| s.gradient[a] * s.gradient[b])
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let uninformed = crate::metric_blocks::uninformed_coordinates(&values, &units);
        if !uninformed.is_empty() {
            let names = mantra_information::theta_parameter_names(model);
            diagnostics.push(format!(
                "at the fitted point {} of the {} coordinates of the {label} block ({}) have \
                 negligible information in chart units by the empirical information of \
                 {objective_name} (the outer product of the subjects' scores; the objective has \
                 no expected information): the data, as this objective reads them, do not inform \
                 them, and a variance or a scale going to zero is the usual cause (issue #278)",
                uninformed.len(),
                values.len(),
                uninformed
                    .iter()
                    .map(|&i| names.get(range.start + i).cloned().unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    diagnostics
}

/// Each evaluated segmentation's Laplace block, its `[eta; kappa_0; ...]` Hessian recomputed at its
/// reported mode under its schedule, named by subject and segmentation with its posterior.
fn segmentation_block_curvatures(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    evaluation: &SegmentedPopulationClosure,
    policy: &RuntimePolicy,
) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
    use mantra_engine::prior_whitened_curvature::{
        occasion_latent_labels, occasion_mode_curvature, BlockClass, BlockCurvature,
    };
    let mut blocks = Vec::new();
    for (subject, events) in evaluation.subjects.iter().zip(&population.subjects) {
        for configuration in &subject.configurations {
            let Some(mode) = &configuration.mode else {
                continue;
            };
            let recomputed = mantra_engine::occasions::SubjectOccasionSchedule::from_cuts(
                events,
                &configuration.cuts,
            )
            .and_then(|schedule| {
                let labels = occasion_latent_labels(model, schedule.group_count(), 0, None);
                occasion_mode_curvature(
                    model,
                    events,
                    &schedule,
                    None,
                    mode,
                    policy.generic_ode_solver,
                )
                .map(|curvature| (labels, curvature))
            });
            let (coordinate_labels, outcome) = match recomputed {
                Ok((labels, curvature)) => (labels, Ok(curvature)),
                Err(error) => (Vec::new(), Err(error.to_string())),
            };
            blocks.push(BlockCurvature {
                block: subject.subject.0.clone(),
                class: Some(BlockClass {
                    class: configuration.fingerprint.clone(),
                    posterior_probability: Some(configuration.posterior),
                }),
                reported_log_determinant: None,
                coordinate_labels,
                outcome,
            });
        }
    }
    blocks
}

/// The segmented objective as a trust-region problem.
pub(crate) struct SegmentedProblem<'a> {
    base: ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a SegmentedFitConfig,
    selection: Option<BTreeMap<String, String>>,
    count_fitted: bool,
    counts: usize,
    /// The counts of positive probability: the count law's chart is the additive log ratios of
    /// these, the last the reference; every other count is held at zero.
    support: Vec<usize>,
    /// The face the count law's subproblem moved to at the last accepted point.
    support_change: Option<CountLawMinimum>,
    theta_dimension: usize,
    model: ExecutableModelPlan,
    point: Vec<f64>,
    objective: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    zero: Vec<Vec<f64>>,
    metric: Vec<Vec<f64>>,
    cache: SegmentationModeCache,
    trace: Vec<FitIteration>,
    /// What the next trace entry's iteration is numbered after: a run resumed from lower modes
    /// continues the episode's trace (issue #400).
    iteration_offset: usize,
}

pub(crate) struct SegmentedCandidate {
    model: ExecutableModelPlan,
    point: Vec<f64>,
    objective: f64,
    closure: SegmentedPopulationClosure,
}

#[cfg(test)]
impl crate::trust_region::CommitProbe for SegmentedProblem<'_> {
    fn hidden_state(&self) -> String {
        format!("{:?}", (&self.model.model, &self.cache, &self.support))
    }
    fn trial(candidate: &SegmentedCandidate) -> String {
        format!("{:?}", (&candidate.closure, candidate.objective))
    }
    fn trace(&self) -> &[FitIteration] {
        &self.trace
    }
}

impl<'a> SegmentedProblem<'a> {
    pub(crate) fn start(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a SegmentedFitConfig,
        selection: Option<BTreeMap<String, String>>,
    ) -> Result<Self> {
        let process = inferred_process(initial, "the segmented occasion fit")?;
        let count_fitted = process.count_law.is_fitted();
        let probabilities = process.count_law.probabilities();
        let counts = probabilities.len();
        let support: Vec<usize> = (0..counts).filter(|&k| probabilities[k] > 0.0).collect();
        let mut point = occasion_theta_coordinates(initial)?;
        let theta_dimension = point.len();
        if count_fitted && support.len() > 1 {
            point.extend(
                ProbabilitySimplexPoint::new(support.iter().map(|&k| probabilities[k]).collect())?
                    .coordinates()?,
            );
        }
        let dimension = point.len();
        let mut problem = Self {
            base: initial.clone(),
            population,
            policy,
            config,
            selection,
            count_fitted,
            counts,
            support,
            support_change: None,
            theta_dimension,
            model: initial.clone(),
            point,
            objective: 0.0,
            gradient: Vec::new(),
            hessian: Vec::new(),
            zero: vec![vec![0.0; dimension]; dimension],
            metric: identity_metric(dimension),
            cache: SegmentationModeCache::default(),
            trace: Vec::new(),
            iteration_offset: 0,
        };
        let closure = problem.closure(initial, SegmentedDerivatives::Value)?;
        problem.cache.record_from(&closure);
        problem.objective = closure.objective;
        problem.refresh()?;
        Ok(problem)
    }

    /// The plan at chart point `point`.
    fn plan_at(&self, point: &[f64]) -> Result<ExecutableModelPlan> {
        let plan = occasion_model_at_theta(&self.base, &point[..self.theta_dimension])?;
        if !self.count_fitted {
            return Ok(plan);
        }
        plan.with_segment_count_probabilities(&self.probabilities_at(point)?)
    }

    /// Every count's probability at chart point `point`: the support's from its chart, zero
    /// elsewhere.
    fn probabilities_at(&self, point: &[f64]) -> Result<Vec<f64>> {
        let mut probabilities = vec![0.0; self.counts];
        if self.support.len() == 1 {
            probabilities[self.support[0]] = 1.0;
            return Ok(probabilities);
        }
        let simplex = ProbabilitySimplexPoint::from_coordinates(
            self.support.len(),
            &point[self.theta_dimension..],
        )?;
        for (&k, &value) in self.support.iter().zip(&simplex.probabilities) {
            probabilities[k] = value;
        }
        Ok(probabilities)
    }

    /// At a converged point on a face: every count's KKT derivative, from an evaluation of every
    /// segmentation (the Laplace terms do not depend on the law, so the plan is evaluated under a
    /// law of full support), and the count law's minimum over every count where a held count's
    /// derivative is negative.
    #[allow(clippy::type_complexity)]
    fn face_check(&self, dropped: &[usize]) -> Result<(Vec<Option<f64>>, Option<CountLawMinimum>)> {
        let full = vec![1.0 / self.counts as f64; self.counts];
        let everywhere = self.model.with_segment_count_probabilities(&full)?;
        let closure = self.closure(&everywhere, SegmentedDerivatives::Value)?;
        let terms = count_terms(&closure);
        let probabilities = self.probabilities_at(&self.point)?;
        let derivatives = kkt_derivatives(&terms, &probabilities).ok_or_else(|| {
            MantraError::Validation("the count law's KKT derivatives could not be formed".into())
        })?;
        let tolerance = kkt_tolerance(terms.len());
        let violated = dropped
            .iter()
            .any(|&k| derivatives[k].is_some_and(|d| d < -tolerance));
        if !violated {
            return Ok((derivatives, None));
        }
        // A held count whose derivative is negative at the fit's point, which is the law's minimum
        // on the face only to the fit's own tolerance: the law's exact minimum over every count
        // decides. Where it gives a held count mass, the count comes back; where it does not, the
        // face is the minimum and its derivatives are the ones at the exact minimum.
        let candidates: Vec<usize> = (0..self.counts)
            .filter(|&k| derivatives[k].is_some())
            .collect();
        match count_law_minimum(&terms, &candidates, self.counts) {
            Some(minimum) if minimum.support.iter().any(|k| dropped.contains(k)) => {
                Ok((derivatives, Some(minimum)))
            }
            Some(minimum) => {
                let exact = kkt_derivatives(&terms, &minimum.probabilities).ok_or_else(|| {
                    MantraError::Validation(
                        "the count law's KKT derivatives could not be formed".into(),
                    )
                })?;
                Ok((exact, None))
            }
            None => Ok((derivatives, None)),
        }
    }

    fn closure(
        &self,
        plan: &ExecutableModelPlan,
        derivatives: SegmentedDerivatives,
    ) -> Result<SegmentedPopulationClosure> {
        self.closure_seeded(plan, derivatives, Some(&self.cache))
    }

    /// [`Self::closure`] with every search started at `seeds`, or at the prior mean with `None`.
    fn closure_seeded(
        &self,
        plan: &ExecutableModelPlan,
        derivatives: SegmentedDerivatives,
        seeds: Option<&SegmentationModeCache>,
    ) -> Result<SegmentedPopulationClosure> {
        let support = &self.config.request.support;
        match &self.selection {
            None => population_segmented_closure(
                plan,
                self.population,
                support,
                self.policy,
                derivatives,
                seeds,
            ),
            Some(selection) => population_selected_closure(
                plan,
                self.population,
                support,
                self.policy,
                derivatives,
                seeds,
                selection,
            ),
        }
    }

    /// The gradient and Hessian at the current point, the count block chained to its chart.
    fn refresh(&mut self) -> Result<()> {
        let closure = self.closure(&self.model, SegmentedDerivatives::Hessian)?;
        let (gradient, hessian) = self.chained(&closure)?;
        #[cfg(test)]
        crate::trust_region::refresh_fault::check(
            crate::trust_region::refresh_fault::Stage::Derivatives,
        )?;
        self.gradient = gradient;
        self.hessian = hessian;
        Ok(())
    }

    /// The closure's natural derivatives over `[theta; p]`, with `p` chained through the simplex
    /// chart to its additive-log-ratio coordinates.
    #[allow(clippy::needless_range_loop)]
    fn chained(&self, closure: &SegmentedPopulationClosure) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let d = self.theta_dimension;
        if !self.count_fitted {
            return Ok((closure.gradient.clone(), closure.hessian.clone()));
        }
        // The closure's count derivatives are over every count; the chart's coordinates are the
        // support's, the held counts' probabilities fixed at zero.
        let k = self.support.len();
        let at = |i: usize| d + self.support[i];
        let g = &closure.gradient;
        let h = &closure.hessian;
        if k == 1 {
            let gradient = g[..d].to_vec();
            let hessian = h[..d].iter().map(|row| row[..d].to_vec()).collect();
            return Ok((gradient, hessian));
        }
        let simplex = ProbabilitySimplexPoint::from_coordinates(k, &self.point[d..])?;
        let jacobian = simplex.coordinate_jacobian()?;
        let second = simplex.second_coordinate_derivatives()?;
        let m = k - 1;
        let n = d + m;
        let mut gradient = g[..d].to_vec();
        for j in 0..m {
            gradient.push((0..k).map(|i| g[at(i)] * jacobian[i][j]).sum());
        }
        let mut hessian = vec![vec![0.0; n]; n];
        for a in 0..d {
            hessian[a][..d].copy_from_slice(&h[a][..d]);
            for j in 0..m {
                let cross: f64 = (0..k).map(|i| h[a][at(i)] * jacobian[i][j]).sum();
                hessian[a][d + j] = cross;
                hessian[d + j][a] = cross;
            }
        }
        for j in 0..m {
            for l in 0..m {
                let mut value = 0.0;
                for i in 0..k {
                    for r in 0..k {
                        value += jacobian[i][j] * h[at(i)][at(r)] * jacobian[r][l];
                    }
                    value += g[at(i)] * second[i][j][l];
                }
                hessian[d + j][d + l] = value;
            }
        }
        Ok((gradient, hessian))
    }
}

impl TrustRegionProblem for SegmentedProblem<'_> {
    type Candidate = SegmentedCandidate;

    fn point(&self) -> &[f64] {
        &self.point
    }
    fn objective(&self) -> f64 {
        self.objective
    }
    fn gradient(&self) -> &[f64] {
        &self.gradient
    }
    fn metric(&self) -> &[Vec<f64>] {
        &self.metric
    }
    fn metric_factor(&self) -> &[Vec<f64>] {
        &self.metric
    }
    fn hessian(&self) -> Box<dyn MatrixFreeOperator + '_> {
        Box::new(model_hessian(&self.hessian, &self.zero))
    }

    fn evaluate(&mut self, point: Vec<f64>) -> Result<SegmentedCandidate> {
        let model = self.plan_at(&point)?;
        crate::chart::require_covariance_pivots_above_floor(
            &model,
            self.config.fit.covariance_pivot_floor()?,
        )?;
        let closure = self.closure(&model, SegmentedDerivatives::Value)?;
        Ok(SegmentedCandidate {
            model,
            point,
            objective: closure.objective,
            closure,
        })
    }
    fn actual_reduction(&self, candidate: &SegmentedCandidate) -> Option<f64> {
        Some(self.objective - candidate.objective)
    }
    fn commit(&mut self, candidate: SegmentedCandidate, _iteration: usize) -> Result<()> {
        let previous = (
            std::mem::replace(&mut self.model, candidate.model),
            std::mem::replace(&mut self.point, candidate.point),
            std::mem::replace(&mut self.objective, candidate.objective),
            self.cache.clone(),
        );
        self.cache.record_from(&candidate.closure);
        let refreshed = self.refresh();
        if refreshed.is_err() {
            (self.model, self.point, self.objective, self.cache) = previous;
            return refreshed;
        }
        // The count law's own minimum at this theta, over its current support: where it drops a
        // count, the fit continues on that face.
        if self.count_fitted && self.support.len() > 1 && self.selection.is_none() {
            let terms = count_terms(&candidate.closure);
            if let Some(minimum) = count_law_minimum(&terms, &self.support, self.counts) {
                if minimum.support.len() < self.support.len() {
                    self.support_change = Some(minimum);
                }
            }
        }
        refreshed
    }
    fn reevaluate_cold(&mut self) -> Result<Option<f64>> {
        use crate::structured_two_start::{compare, kept_from_warm_start};
        // The problem keeps the point's modes, not its closure: the warm searches are run again
        // from them, where they stop at once.
        let warm = self.closure(&self.model, SegmentedDerivatives::Value)?;
        let cold = self.closure_seeded(&self.model, SegmentedDerivatives::Value, None)?;
        let fresh = cold.objective;
        let kept = kept_from_warm_start(&compare(
            &segmentation_searches(&warm),
            &segmentation_searches(&cold),
        ));
        let closure = if kept.is_empty() {
            cold
        } else {
            let seeds = modes_with(&cold, &warm, &kept);
            self.closure_seeded(&self.model, SegmentedDerivatives::Value, Some(&seeds))?
        };
        // The point is unchanged, so the count law's support is too.
        let previous = (self.objective, self.cache.clone());
        self.objective = closure.objective;
        self.cache.record_from(&closure);
        if let Err(error) = self.refresh() {
            (self.objective, self.cache) = previous;
            return Err(error);
        }
        Ok(Some(fresh))
    }
    fn reevaluated_block(&self) -> &'static str {
        crate::structured_two_start::StructuredTwoStart::block_kind(self).noun(1)
    }
    fn support_changed(&self) -> bool {
        self.support_change.is_some()
    }
    fn record(&mut self, entry: FitIteration) {
        let entry = FitIteration {
            iteration: entry.iteration + self.iteration_offset,
            ..entry
        };
        self.trace.push(crate::run_context::stamped(entry));
    }
    fn block_curvatures(&self) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        Vec::new()
    }
}

/// Each evaluated segmentation's search of each subject (issue #400), the segmentation as the
/// block's class.
fn segmentation_searches(
    closure: &SegmentedPopulationClosure,
) -> Vec<crate::structured_two_start::UnitSearch> {
    let mut searches = Vec::new();
    for subject in &closure.subjects {
        for configuration in &subject.configurations {
            let (Some(term), Some(joint)) =
                (configuration.laplace_nll, configuration.conditional_nll)
            else {
                continue;
            };
            searches.push(crate::structured_two_start::UnitSearch {
                label: subject.subject.0.clone(),
                class: Some(configuration.fingerprint.clone()),
                joint_objective: joint,
                term,
                converged: configuration.converged,
            });
        }
    }
    searches
}

/// `base`'s modes, with `other`'s for the blocks in `kept`.
fn modes_with(
    base: &SegmentedPopulationClosure,
    other: &SegmentedPopulationClosure,
    kept: &BTreeSet<(String, Option<String>)>,
) -> SegmentationModeCache {
    let mut seeds = SegmentationModeCache::default();
    seeds.record_from(base);
    for subject in &other.subjects {
        for configuration in &subject.configurations {
            let block = (
                subject.subject.0.clone(),
                Some(configuration.fingerprint.clone()),
            );
            if let (true, Some(mode)) = (kept.contains(&block), &configuration.mode) {
                seeds.record(
                    subject.subject.clone(),
                    configuration.fingerprint.clone(),
                    mode.clone(),
                );
            }
        }
    }
    seeds
}

impl crate::structured_two_start::StructuredTwoStart for SegmentedProblem<'_> {
    fn block_kind(&self) -> crate::BlockKind {
        crate::BlockKind::SubjectSegmentation
    }
    fn closing_comparison(
        &mut self,
    ) -> Result<crate::structured_two_start::ClosingComparison<SegmentedCandidate>> {
        use crate::structured_two_start::{compare, kept_from_prior_mean, ClosingComparison};
        // The problem keeps the point's modes, not its closure: the warm searches are run again
        // from them, where they stop at once.
        let warm = self.closure(&self.model, SegmentedDerivatives::Value)?;
        let Ok(cold) = self.closure_seeded(&self.model, SegmentedDerivatives::Value, None) else {
            return Ok(ClosingComparison::unchanged(Vec::new()));
        };
        let modes = compare(&segmentation_searches(&warm), &segmentation_searches(&cold));
        let kept = kept_from_prior_mean(&modes);
        if kept.is_empty() {
            return Ok(ClosingComparison::unchanged(modes));
        }
        let seeds = modes_with(&warm, &cold, &kept);
        let Ok(closure) =
            self.closure_seeded(&self.model, SegmentedDerivatives::Value, Some(&seeds))
        else {
            return Ok(ClosingComparison::unchanged(modes));
        };
        let objective = closure.objective;
        Ok(ClosingComparison {
            modes,
            kept: Some((
                SegmentedCandidate {
                    model: self.model.clone(),
                    point: self.point.clone(),
                    objective,
                    closure,
                },
                objective,
            )),
        })
    }
    fn iterations_recorded(&self) -> usize {
        self.trace.len()
    }
    fn set_iteration_offset(&mut self, offset: usize) {
        self.iteration_offset = offset;
    }
    fn next_is_lower_modes(&mut self) {}
    #[cfg(test)]
    fn model_id_for_test(&self) -> String {
        self.model.model.id.0.clone()
    }
    #[cfg(test)]
    fn rewarm_for_test(&mut self, value: f64) -> Result<()> {
        let current = self.closure(&self.model, SegmentedDerivatives::Value)?;
        let mut seeds = SegmentationModeCache::default();
        for subject in &current.subjects {
            for configuration in &subject.configurations {
                if let Some(mode) = &configuration.mode {
                    seeds.record(
                        subject.subject.clone(),
                        configuration.fingerprint.clone(),
                        vec![value; mode.len()],
                    );
                }
            }
        }
        let closure =
            self.closure_seeded(&self.model, SegmentedDerivatives::Value, Some(&seeds))?;
        self.cache = SegmentationModeCache::default();
        self.cache.record_from(&closure);
        self.objective = closure.objective;
        Ok(())
    }
}

/// The uncertainty request of a segmented fit: nothing to declare. Its report is the observed
/// Hessian's inverse; it takes no draws and no dOFV check, which a request asking for them is
/// refused by name for.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentedUncertaintyRequest {}

/// The names of a segmented fit's chart coordinates: the occasion closures' theta, then the
/// count law's additive log ratios against `K = max_breakpoints`.
fn coordinate_names(
    plan: &ExecutableModelPlan,
    count_fitted: bool,
    support: &[usize],
) -> Vec<String> {
    let mut names = mantra_information::theta_parameter_names(plan);
    if count_fitted && support.len() > 1 {
        let reference = support[support.len() - 1];
        names.extend(
            support[..support.len() - 1]
                .iter()
                .map(|k| format!("segment_count_log_ratio_{k}_vs_{reference}")),
        );
    }
    names
}

/// The uncertainty of a segmented fit at its estimate (issue #293): the inverse of the observed
/// Hessian of `SegmentedIovMixtureLaplace` in the fit's chart, after the unridged spectrum. It
/// includes the uncertainty of every subject's segmentation, the mixture's own dispersion term
/// included. Qualified only where that Hessian is positive definite with full numerical rank,
/// with no ridge; any other outcome is reported, unqualified, with no covariance. A profile fit's
/// selected segmentations are not known, so its uncertainty is refused by name.
pub fn estimate_segmented_uncertainty(
    package: &mantra_model::ModelPackage,
    fit: &SegmentedFitResult,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<SegmentedUncertaintyReport> {
    if fit.segmentation_treatment == SegmentationTreatment::SelectedAtEstimate {
        return Err(MantraError::Unsupported(format!(
            "{} selects each subject's segmentation at the estimate: a covariance conditional on \
             that selection is not a marginal uncertainty and is not reported (issue #293)",
            SEGMENTED_IOV_PROFILE_MAP_NAME
        )));
    }
    // The fitted package compiled as every structured report compiles it: its time-varying
    // covariates bound to the population's series.
    let (_, _, plan) =
        crate::uncertainty_pipeline::compile_unheld_fit(package, &fit.model, None, population)?;
    let config = SegmentedFitConfig {
        fit: FitConfig::default(),
        request: fit.request.clone(),
    };
    let problem =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            SegmentedProblem::start(&plan, population, policy, &config, None)
        })??;
    let names = coordinate_names(&plan, problem.count_fitted, &problem.support);
    let held: Vec<usize> = (0..problem.counts)
        .filter(|k| problem.count_fitted && !problem.support.contains(k))
        .collect();
    let mut units = crate::chart_units::chart_units_in(
        &plan,
        &[
            crate::chart_units::ChartBlock::Fixed,
            crate::chart_units::ChartBlock::Residual,
            crate::chart_units::ChartBlock::Omega,
            crate::chart_units::ChartBlock::Pi,
        ],
    )?;
    units.resize(
        problem.point.len(),
        crate::chart_units::ChartUnit::Scale { squared: 1.0 },
    );
    let operator = format!(
        "observed Hessian of {SEGMENTED_IOV_MIXTURE_LAPLACE_NAME} (exact: occasion Laplace per \
         segmentation with the exact log-determinant, segmentations marginalized by exact \
         enumeration, log-sum-exp dispersion term included)"
    );
    let spectrum = crate::metric_spectrum::spectrum_without_ridge(
        &operator,
        names.clone(),
        &problem.hessian,
        &units,
    )?;
    let qualified = spectrum.outcome == crate::metric_spectrum::MetricOutcome::PositiveDefinite;
    let mut diagnostics = Vec::new();
    let mut reasons = Vec::new();
    let (covariance, standard_errors) = if qualified {
        let lower = mantra_model::cholesky(&problem.hessian)?;
        let n = problem.hessian.len();
        let mut covariance = vec![vec![0.0; n]; n];
        for a in 0..n {
            let mut unit = vec![0.0; n];
            unit[a] = 1.0;
            for (row, value) in mantra_engine::solve_cholesky(&lower, &unit)?
                .into_iter()
                .enumerate()
            {
                covariance[row][a] = value;
            }
        }
        let errors = (0..n).map(|a| covariance[a][a].sqrt()).collect();
        (covariance, errors)
    } else {
        let reason = format!(
            "the observed Hessian is not positive definite with full numerical rank ({:?}): no \
             covariance is reported",
            spectrum.outcome
        );
        diagnostics.push(reason.clone());
        reasons.push(reason);
        (Vec::new(), Vec::new())
    };
    let gradient_norm = problem.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    if !fit.converged {
        let reason = "the fit did not converge: the Hessian is read away from a stationary point"
            .to_string();
        diagnostics.push(reason.clone());
        reasons.push(reason);
    }
    diagnostics.push(format!(
        "gradient norm at the point the Hessian was read: {gradient_norm:.3e}"
    ));
    Ok(SegmentedUncertaintyReport {
        schema_version: SEGMENTED_UNCERTAINTY_REPORT_SCHEMA.into(),
        information: format!(
            "{operator}, inverted in the fit's chart (log fixed effects and residual scales, \
             log-Cholesky Omega and Pi{}); random effects integrated by the Laplace approximation \
             at each segmentation's conditional mode",
            if problem.count_fitted {
                if held.is_empty() {
                    ", additive-log-ratio count law".to_string()
                } else {
                    format!(
                        ", additive-log-ratio count law on the face of its simplex that holds {} \
                         at zero: conditional on that face",
                        held.iter()
                            .map(|k| format!("p(K = {k})"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }
            } else {
                String::new()
            }
        ),
        coordinates: names,
        estimates: problem.point.clone(),
        covariance,
        standard_errors,
        metric_spectrum: spectrum,
        diagnostics,
        counts: SegmentedUncertaintyCounts { failed: 0 },
        qualification: SegmentedUncertaintyQualification {
            qualified: qualified && fit.converged,
            reasons,
        },
    })
}
