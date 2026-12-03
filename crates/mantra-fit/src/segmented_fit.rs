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
//! A segmentation's modes start from that segmentation's modes at the last accepted point
//! (`SegmentationModeCache`), never evicted: the fit depends on its history of accepted points, as
//! any warm-started search does, and never on threads.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::SegmentedPopulation;
use mantra_engine::segmentation::{SegmentationAnalysis, SegmentationRequest};
use mantra_information::segmentation_report::{
    segmentation_report, SegmentationReport, SEGMENTED_IOV_PROFILE_MAP_NAME,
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

use crate::trust_region::{identity_metric, model_hessian, run_trust_region, TrustRegionProblem};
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
        SegmentationAnalysis::Mixture => {
            let mut problem = SegmentedProblem::start(initial, population, policy, config, None)?;
            let outcome = run_trust_region(&mut problem, fit)?;
            finish(
                problem,
                population,
                policy,
                config,
                outcome.converged,
                outcome.stopped_at_noise_floor,
                None,
            )
        }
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
                let outcome = run_trust_region(&mut problem, fit)?;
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
                last = Some((problem, converged, noise));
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
            let (problem, converged, noise) = last.ok_or_else(|| {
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
            )
        }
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
) -> Result<SegmentedFitResult> {
    let report = segmentation_report(&problem.model, population, &config.request, policy, 5)?;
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
        SegmentedDerivatives::Value,
        Some(&problem.cache),
    )?;
    let curvatures =
        segmentation_block_curvatures(&problem.model, population, &at_estimate, policy);
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &curvatures,
            &crate::conditional_hessian_audit::AuditContext::segmented(objective_name, 0),
            config.fit.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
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
        objective_decomposition: None,
        conditional_hessian_audit,
        population_prior: None,
        global_search: None,
    })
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
}

pub(crate) struct SegmentedCandidate {
    model: ExecutableModelPlan,
    point: Vec<f64>,
    objective: f64,
    closure: SegmentedPopulationClosure,
}

impl<'a> SegmentedProblem<'a> {
    fn start(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a SegmentedFitConfig,
        selection: Option<BTreeMap<String, String>>,
    ) -> Result<Self> {
        let process = inferred_process(initial, "the segmented occasion fit")?;
        let count_fitted = process.count_law.is_fitted();
        let counts = process.count_law.probabilities().len();
        let mut point = occasion_theta_coordinates(initial)?;
        let theta_dimension = point.len();
        if count_fitted {
            point.extend(
                ProbabilitySimplexPoint::new(process.count_law.probabilities().to_vec())?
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
        let simplex =
            ProbabilitySimplexPoint::from_coordinates(self.counts, &point[self.theta_dimension..])?;
        plan.with_segment_count_probabilities(&simplex.probabilities)
    }

    fn closure(
        &self,
        plan: &ExecutableModelPlan,
        derivatives: SegmentedDerivatives,
    ) -> Result<SegmentedPopulationClosure> {
        let support = &self.config.request.support;
        match &self.selection {
            None => population_segmented_closure(
                plan,
                self.population,
                support,
                self.policy,
                derivatives,
                Some(&self.cache),
            ),
            Some(selection) => population_selected_closure(
                plan,
                self.population,
                support,
                self.policy,
                derivatives,
                Some(&self.cache),
                selection,
            ),
        }
    }

    /// The gradient and Hessian at the current point, the count block chained to its chart.
    fn refresh(&mut self) -> Result<()> {
        let closure = self.closure(&self.model, SegmentedDerivatives::Hessian)?;
        let (gradient, hessian) = self.chained(&closure)?;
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
        let k = self.counts;
        let simplex = ProbabilitySimplexPoint::from_coordinates(k, &self.point[d..])?;
        let jacobian = simplex.coordinate_jacobian()?;
        let second = simplex.second_coordinate_derivatives()?;
        let m = k - 1;
        let n = d + m;
        let g = &closure.gradient;
        let h = &closure.hessian;
        let mut gradient = g[..d].to_vec();
        for j in 0..m {
            gradient.push((0..k).map(|i| g[d + i] * jacobian[i][j]).sum());
        }
        let mut hessian = vec![vec![0.0; n]; n];
        for a in 0..d {
            hessian[a][..d].copy_from_slice(&h[a][..d]);
            for j in 0..m {
                let cross: f64 = (0..k).map(|i| h[a][d + i] * jacobian[i][j]).sum();
                hessian[a][d + j] = cross;
                hessian[d + j][a] = cross;
            }
        }
        for j in 0..m {
            for l in 0..m {
                let mut value = 0.0;
                for i in 0..k {
                    for r in 0..k {
                        value += jacobian[i][j] * h[d + i][d + r] * jacobian[r][l];
                    }
                    value += g[d + i] * second[i][j][l];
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
        }
        refreshed
    }
    fn record(&mut self, entry: FitIteration) {
        self.trace.push(crate::run_context::stamped(entry));
    }
    fn block_curvatures(&self) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        Vec::new()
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
fn coordinate_names(plan: &ExecutableModelPlan, count_fitted: bool, counts: usize) -> Vec<String> {
    let mut names = mantra_information::theta_parameter_names(plan);
    if count_fitted {
        names.extend(
            (0..counts - 1).map(|k| format!("segment_count_log_ratio_{k}_vs_{}", counts - 1)),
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
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let plan = fitted.compile()?;
    let config = SegmentedFitConfig {
        fit: FitConfig::default(),
        request: fit.request.clone(),
    };
    let problem =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            SegmentedProblem::start(&plan, population, policy, &config, None)
        })??;
    let names = coordinate_names(&plan, problem.count_fitted, problem.counts);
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
                ", additive-log-ratio count law"
            } else {
                ""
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
