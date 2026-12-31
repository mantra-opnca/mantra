//! The draw bank (`mantra.postre-draw-bank/v1alpha1`, `docs/postre.md` section 5b) and the
//! importance-reweighted objective read on it.
//!
//! The marginal bank holds each subject's Laplace term at points of the population locations,
//! Omega held, so a covariate's effect on Omega cannot show. This bank holds what every
//! population parameter acts through, as sampling importance resampling holds a fit's objective at
//! draws instead of refitting (SIR), and as Monte Carlo mapped power reuses each subject's term
//! instead of re-estimating (MCMP). Per subject `i` it keeps `K` draws `phi_ik` of its individual
//! parameters from a proposal `q_i` (MANTRA's `ProposalSampler`: a Student's t or normal at the
//! base fit's conditional mode with its conditional covariance), each with the exact observation
//! term `l_ik = ln p(y_i | phi_ik)` (`observation_nll_at_eta`, no mode search) and `ln q_i`.
//!
//! At any coefficients `beta`, locations `theta` and Omega (its free log-Cholesky coordinates) a
//! subject's marginal likelihood is the importance estimate on the same draws,
//!
//! `p_hat_i = (1/K) sum_k exp(l_ik - ln q_ik) N(phi_ik; mu_i(theta, beta), Omega)`,
//!
//! and the objective is `-sum_i ln p_hat_i`, `ImportanceRecycledMarginalContinuous`: an estimate
//! of the exact marginal likelihood, never `LaplaceContinuous`. Every candidate reads the same
//! draws (common random numbers), so Monte Carlo error largely cancels in a difference between
//! candidates. The value, gradient and Hessian in `x = [beta; theta; Omega]` are closed form: the
//! normalized weights' moments of the Gaussian log density's derivatives. Where a candidate moves
//! a subject's prior away from what its proposal covers, the subject's Pareto `k` or effective
//! sample size says so, and the subject leaves support: the remedy is drawing again from the
//! selected model. Fixed effects without a random effect and residual parameters are held at the
//! base fit.
//!
//! A draw whose evaluation failed has an unknown weight: its subject has no term (never a draw
//! dropped from its denominator). A draw whose observation term is infinite has weight zero and
//! stays in the denominator. Draws are keyed `(seed, run, subject)`, subjects summed by
//! `Accumulator` in bank order: every report is the same at every thread count.

use mantra_data::{canonical_hash, scenario_fingerprint, SubjectEvents};
use mantra_engine::importance_sampling::{
    pareto_k_hat, pareto_k_threshold, ImportanceKey, ImportanceProposal, ImportanceSettings,
    ProposalSampler,
};
use mantra_exec::reduce::Accumulator;
use mantra_model::{labels_of, ChartBlock, ChartCoordinate, ChartLaw, CoordinateTarget};
use mantra_types::{math, MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::{
    fitted_plan, locate_axis, AxisKind, BankAxis, BankCost, BankInputs, BankPins, SurfaceBank,
};
use crate::candidates::{Column, Dictionary};
use crate::objective::{RecycledEvaluation, SupportExit};
use crate::request::{BankDesign, PostreRequest};
use crate::MATURITY;

pub const POSTRE_DRAW_BANK_SCHEMA: &str = "mantra.postre-draw-bank/v1alpha1";

/// What the bank's draws estimate.
pub const DRAW_BANK_ESTIMAND: &str = "the exact marginal likelihood, by importance sampling";

/// The stream name of the bank's draws.
const DRAW_RUN: &str = "postre/draw-bank";

/// One subject's draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectDraws {
    pub subject: String,
    /// The base fit's population location on each effect axis, `mu_i` (chart).
    pub location: Vec<f64>,
    /// The base fit's conditional mode, `mu_i + eta_hat_i`: the proposal's centre.
    pub mode: Vec<f64>,
    /// The conditional covariance at the mode (the inverse of the production Hessian): the
    /// proposal's covariance before its scale.
    pub covariance: Vec<Vec<f64>>,
    /// Each draw's individual parameters (chart), in stream order.
    pub draws: Vec<Vec<f64>>,
    /// `ln p(y_i | phi_ik)`; `null` where it is minus infinity (a zero integrand) or failed.
    pub log_likelihood: Vec<Option<f64>>,
    /// `ln q_i(phi_ik)`.
    pub log_proposal: Vec<f64>,
    /// Draws whose evaluation failed, by index, with the first reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_failure: Option<String>,
    /// The production Laplace term at the base fit.
    pub laplace_nll: f64,
    /// Proposals appended after the first (redraws, IMP-like): each centred at the subject's
    /// posterior where a fit left its Pareto `k` above the threshold. Every draw's
    /// `log_proposal` is then the mixture's, `ln sum_j (n_j / N) q_j(phi)` over the first
    /// proposal and these (the balance heuristic), so the estimate stays unbiased.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redraws: Vec<Redraw>,
}

/// One proposal appended to a subject's draws.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Redraw {
    /// The round that appended it (its stream's `iteration`; the first proposal is round 0).
    pub round: usize,
    pub centre: Vec<f64>,
    /// The proposal's covariance before its scale.
    pub covariance: Vec<Vec<f64>>,
    pub draws: usize,
}

/// The redraw rounds a method on a draw bank may run (`importance_draws.redraw_rounds`).
pub fn default_redraw_rounds() -> usize {
    1
}

pub(crate) fn is_default_redraw_rounds(rounds: &usize) -> bool {
    *rounds == default_redraw_rounds()
}

/// The rounds a fit that leaves support may be followed for (`importance_draws.follow_rounds`).
pub fn default_follow_rounds() -> usize {
    8
}

pub(crate) fn is_default_follow_rounds(rounds: &usize) -> bool {
    *rounds == default_follow_rounds()
}

pub use mantra_screening::covariate_search::fitter::{ParetoCheck, RedrawRound, TailSubject};

/// Omega's free log-Cholesky chart over the effects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OmegaLayout {
    /// `omega_log_cholesky_a_b`, in chart order.
    pub labels: Vec<String>,
    /// The factor entry `(a, b)` each coordinate writes: `exp` of it on the diagonal, itself off.
    pub entries: Vec<(usize, usize)>,
    /// The base fit's coordinates.
    pub base: Vec<f64>,
    /// What each coordinate is, by the random effects' ids; empty in a bank written before issue
    /// #507.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<CoordinateTarget>,
    /// How each stands to a natural value: a log standard deviation where the effect's row holds
    /// its diagonal alone, an entry of a factor elsewhere.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub laws: Vec<ChartLaw>,
}

impl OmegaLayout {
    /// The coordinates as shared axes of the methods on the bank.
    pub fn axes(&self) -> impl Iterator<Item = BankAxis> + '_ {
        self.labels.iter().enumerate().map(|(k, label)| {
            let (a, b) = self.entries[k];
            let coordinate = ChartCoordinate {
                target: self
                    .targets
                    .get(k)
                    .cloned()
                    .unwrap_or_else(|| CoordinateTarget::Label(label.clone())),
                law: self.laws.get(k).copied().unwrap_or(if a == b {
                    ChartLaw::LogFactorDiagonal
                } else {
                    ChartLaw::FactorEntry
                }),
                label: label.clone(),
            };
            let mut axis = BankAxis::shared(&coordinate, self.base[k]);
            if self.targets.len() != self.labels.len() {
                (axis.target, axis.law) = (None, None);
            }
            axis
        })
    }

    /// The factor `L` at `coordinates`.
    pub fn lower(&self, q: usize, coordinates: &[f64]) -> Vec<Vec<f64>> {
        let mut lower = vec![vec![0.0; q]; q];
        for (&(a, b), &c) in self.entries.iter().zip(coordinates) {
            lower[a][b] = if a == b { math::exp(c) } else { c };
        }
        lower
    }
}

/// The base fit read on the bank: the importance estimate against the Laplace objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawChecks {
    /// `-sum_i ln p_hat_i` at the base fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_estimate: Option<f64>,
    /// The base fit's Laplace objective, `sum_i laplace_nll_i`.
    pub base_laplace: f64,
    /// The smallest effective sample size and the largest Pareto `k` over the subjects there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smallest_effective_sample_size: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub largest_pareto_k: Option<f64>,
    pub pareto_k_threshold: f64,
    /// Subjects with a failed draw.
    pub subjects_with_failed_draws: usize,
    /// Draws whose integrand is zero (a record's density is zero there), kept in the
    /// denominator.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub zero_integrand_draws: usize,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IndividualBank {
    pub schema_version: String,
    pub maturity: String,
    pub estimand: String,
    pub pins: BankPins,
    /// One location axis per random effect, in the plan's effect order (`base`: the population
    /// location).
    pub axes: Vec<BankAxis>,
    pub effects: Vec<String>,
    pub omega: OmegaLayout,
    pub proposal: ImportanceSettings,
    pub seed: u64,
    pub subjects: Vec<SubjectDraws>,
    pub checks: DrawChecks,
    pub limitations: Vec<String>,
    /// The canonical SHA-256 of this document with `digest` and `cost` removed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    #[serde(default)]
    pub cost: BankCost,
}

/// The canonical digest of a draw bank: the document with `digest` and `cost` removed.
pub fn individual_bank_digest(bank: &IndividualBank) -> Result<String> {
    let mut stripped = bank.clone();
    stripped.digest = None;
    stripped.cost = BankCost::default();
    canonical_hash(&stripped)
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn refuse<T>(message: impl Into<String>) -> Result<T> {
    Err(MantraError::Validation(message.into()))
}

impl IndividualBank {
    pub fn effect_count(&self) -> usize {
        self.effects.len()
    }

    /// The view the candidate dictionary reads: the axes and subjects, no points.
    pub fn dictionary_view(&self) -> SurfaceBank {
        SurfaceBank {
            schema_version: crate::bank::POSTRE_BANK_SCHEMA.into(),
            maturity: MATURITY.into(),
            pins: self.pins.clone(),
            axes: self.axes.clone(),
            mixture: None,
            held_fixed_coordinates: Vec::new(),
            limitations: self.limitations.clone(),
            subjects: self.subjects.iter().map(|s| s.subject.clone()).collect(),
            record_states: Default::default(),
            design: BankDesign::SobolBox {
                points_per_scramble: 1,
                scrambles: 1,
                diagnostic_scrambles: 0,
                lower: vec![-1.0; self.axes.len()],
                upper: vec![1.0; self.axes.len()],
                sequence: Default::default(),
            },
            seed: self.seed,
            scaling: Vec::new(),
            design_box: None,
            parent: None,
            points: Vec::new(),
            totals: Default::default(),
            checks: crate::bank::BankChecks {
                fit_objective: self.checks.base_laplace,
                anchor_objective: None,
                anchor_difference: None,
                anchor_tolerance: 0.0,
                reconciliation_max_relative: None,
                reconciliation_tolerance: 0.0,
                cold_start: None,
                passed: self.checks.passed,
                problems: Vec::new(),
            },
            digest: None,
            cost: BankCost::default(),
        }
    }
}

/// Builds a draw bank under `request` (an `importance_draws` design).
pub fn build_individual_bank(
    inputs: &BankInputs<'_>,
    request: &PostreRequest,
) -> Result<IndividualBank> {
    build(inputs, request, true)
}

/// A draw bank's structure with no draw: its axes, Omega layout and subjects read from the fit
/// and the request alone, for the readers that need only the candidate dictionary (an export,
/// a decision read from a direct fit's draws, the methods on exact fits). The base fit need not
/// be one a bank accepts, since no subject term is banked; what a bank would have refused it for
/// is named in the limitations. It fails its own check by name, is never written by a command,
/// and no recycled objective can be read from it.
pub fn structure_only_bank(
    inputs: &BankInputs<'_>,
    request: &PostreRequest,
) -> Result<IndividualBank> {
    build(inputs, request, false)
}

/// What a structure-only bank's check says.
pub const STRUCTURE_ONLY: &str = "structure only: no draw was taken, so no bank was read";

impl IndividualBank {
    /// No subject holds a draw (`structure_only_bank`).
    pub fn is_structure_only(&self) -> bool {
        self.subjects.iter().all(|subject| subject.draws.is_empty())
    }
}

fn build(inputs: &BankInputs<'_>, request: &PostreRequest, drawn: bool) -> Result<IndividualBank> {
    request.validate()?;
    let BankDesign::ImportanceDraws {
        draws,
        proposal,
        proposal_scale,
        ..
    } = request.bank.design
    else {
        return refuse("a draw bank needs an `importance_draws` design");
    };
    if inputs.parent.is_some() || request.bank.augmentation.is_some() {
        return refuse("a draw bank is drawn whole; it takes no parent or augmentation");
    }
    if request.bank.shared.is_some() {
        return refuse(
            "a draw bank holds fixed effects without a random effect and residual parameters at \
             the base fit; it has no shared axes",
        );
    }
    let settings = ImportanceSettings {
        draws,
        proposal,
        proposal_scale,
    };
    settings.validate()?;
    let started = std::time::Instant::now();
    let fit = inputs.fit.single_level("a draw bank")?;
    let (plan, fitted_hash) = if drawn {
        fitted_plan(inputs)?
    } else {
        crate::bank::fitted_plan_of(inputs)?
    };
    crate::bank::refuse_mixture(&plan, "a draw bank")?;
    if !plan.free_omega_held_cells().is_empty() {
        return refuse("a draw bank reads Omega on its free log-Cholesky chart with no held cell");
    }
    let effects: Vec<String> = plan.eta_ids.iter().map(|id| id.0.clone()).collect();
    let q = effects.len();
    if plan.omega_free_dimension() != q {
        return refuse(format!(
            "a draw bank estimates every effect's variance: {} of the {q} effects are free in \
             Omega (a held, replicated or related effect is refused)",
            plan.omega_free_dimension()
        ));
    }
    // One location axis per effect, in the plan's effect order.
    let free_chart = plan.chart_coordinates(&[ChartBlock::Fixed]);
    let free_ids: Vec<String> = plan
        .free_fixed_parameter_ids()
        .into_iter()
        .map(|id| id.0)
        .collect();
    let free_values = plan.free_fixed_coordinates();
    let mut by_effect: Vec<Option<BankAxis>> = vec![None; q];
    for axis in &request.bank.axes {
        let (individual_parameter, effect, chart) = locate_axis(&plan, axis)?;
        let Some(effect) = effect else {
            return refuse(format!(
                "a draw bank's axes are the locations of random effects; `{axis}` carries none"
            ));
        };
        let k = effects
            .iter()
            .position(|e| *e == effect)
            .expect("plan effect");
        let Some(position) = free_ids.iter().position(|id| id == axis) else {
            return refuse(format!("axis_held: `{axis}` is not a free fixed effect"));
        };
        if by_effect[k].is_some() {
            return refuse(format!("effect `{effect}` has two location axes"));
        }
        by_effect[k] = Some(BankAxis {
            kind: AxisKind::Location,
            population: axis.clone(),
            individual_parameter,
            effect: Some(effect),
            moves_with: Vec::new(),
            target: Some(free_chart[position].target.clone()),
            law: Some(free_chart[position].law),
            coordinate: free_chart[position].label.clone(),
            chart,
            base: free_values[position],
        });
    }
    let mut axes = Vec::new();
    for (k, axis) in by_effect.into_iter().enumerate() {
        let Some(axis) = axis else {
            return refuse(format!(
                "a draw bank needs every random effect's location as an axis; `{}` has none \
                 among {:?}",
                effects[k], request.bank.axes
            ));
        };
        axes.push(axis);
    }
    // Omega's chart.
    let omega_chart = plan.chart_coordinates(&[ChartBlock::Omega]);
    let chart = mantra_fit::geometric_uncertainty::chart_coordinates_of(&plan);
    let values = mantra_fit::geometric_uncertainty::coordinates_of(&plan)?;
    let base = omega_chart
        .iter()
        .map(|coordinate| {
            let k = chart.iter().position(|c| c.target == coordinate.target);
            k.and_then(|k| values.get(k).copied()).ok_or_else(|| {
                MantraError::Validation(format!("no chart value for {}", coordinate.target))
            })
        })
        .collect::<Result<Vec<f64>>>()?;
    let omega = OmegaLayout {
        labels: labels_of(&omega_chart),
        entries: plan.omega_free_coordinate_entries(),
        base,
        targets: omega_chart.iter().map(|c| c.target.clone()).collect(),
        laws: omega_chart.iter().map(|c| c.law).collect(),
    };

    let mut subjects: Vec<SubjectId> = inputs
        .population
        .subjects
        .iter()
        .map(|s| s.subject.clone())
        .collect();
    subjects.sort();
    let events: Vec<&SubjectEvents> = subjects
        .iter()
        .map(|id| {
            inputs
                .population
                .subjects
                .iter()
                .find(|s| &s.subject == id)
                .expect("subject")
        })
        .collect();
    let solver = inputs.policy.generic_ode_solver;
    let location: Vec<f64> = axes.iter().map(|axis| axis.base).collect();
    let key = ImportanceKey {
        seed: request.bank.seed,
        run: DRAW_RUN,
        iteration: 0,
    };
    if drawn {
        mantra_engine::ode_batch::check_terms(&plan, &solver)?;
    }
    let banked = mantra_exec::map_outer(
        mantra_exec::Axis::Subject,
        inputs.policy.num_threads,
        subjects.len(),
        |i| -> Result<(SubjectDraws, Option<ProposalSampler>)> {
            let evaluation = fit
                .population_evaluation
                .subjects
                .iter()
                .find(|s| s.subject == subjects[i])
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {} has no evaluation in the base fit",
                        subjects[i].0
                    ))
                })?;
            let eta = &evaluation.eta;
            if !drawn {
                let undrawn = SubjectDraws {
                    subject: subjects[i].0.clone(),
                    location: location.clone(),
                    mode: (0..q).map(|a| location[a] + eta[a]).collect(),
                    covariance: Vec::new(),
                    draws: Vec::new(),
                    log_likelihood: Vec::new(),
                    log_proposal: Vec::new(),
                    failed: Vec::new(),
                    first_failure: None,
                    laplace_nll: evaluation.laplace_nll,
                    redraws: Vec::new(),
                };
                return Ok((undrawn, None));
            }
            let (_, _, hessian) =
                mantra_engine::conditional_nll_gradient_hessian(&plan, events[i], eta, solver)?;
            let lower = mantra_model::cholesky(&hessian).map_err(|e| {
                MantraError::Numerical(format!(
                    "subject {}'s conditional Hessian at the base fit is not positive definite: \
                     {e}",
                    subjects[i].0
                ))
            })?;
            let covariance = mantra_engine::prior_whitening::inverse_from_cholesky(&lower)?;
            let mode: Vec<f64> = (0..q).map(|a| location[a] + eta[a]).collect();
            let sampler =
                ProposalSampler::new(q, &mode, &covariance, key, &settings, &subjects[i].0)?;
            let mut out = SubjectDraws {
                subject: subjects[i].0.clone(),
                location: location.clone(),
                mode,
                covariance,
                draws: Vec::with_capacity(draws),
                log_likelihood: Vec::with_capacity(draws),
                log_proposal: Vec::with_capacity(draws),
                failed: Vec::new(),
                first_failure: None,
                laplace_nll: evaluation.laplace_nll,
                redraws: Vec::new(),
            };
            let left = draw_into(&mut out, sampler, draws, &plan, events[i], solver);
            Ok((out, left))
        },
    )?
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let banked = drawn_together(inputs, &plan, banked, &events, draws)?;
    let mut design_request = request.bank.clone();
    design_request.augmentation = None;
    let pins = BankPins {
        fitted_package_semantic_hash: fitted_hash,
        population_fingerprint: scenario_fingerprint(inputs.population)?,
        fit_digest: canonical_hash(fit)?,
        runtime_policy_digest: {
            let mut stripped = inputs.policy.clone();
            stripped.num_threads = None;
            stripped.lanes = None;
            canonical_hash(&stripped)?
        },
        design_digest: canonical_hash(&design_request)?,
        approximation: crate::DRAW_RECYCLED_OBJECTIVE.into(),
    };
    let mut limitations = vec![
        format!(
            "Each subject term is {DRAW_BANK_ESTIMAND} on the bank's draws (docs/postre.md \
             section 5b), not LaplaceContinuous; every location, Omega and the covariate effects \
             are estimated through it."
        ),
        "Every fixed effect without a random effect and every residual parameter is held at the \
         base fit."
            .into(),
    ];
    if !drawn {
        limitations.insert(
            0,
            match crate::bank::qualify(inputs.fit) {
                Ok(()) => format!("{STRUCTURE_ONLY}."),
                Err(why) => format!("{STRUCTURE_ONLY}. {why}."),
            },
        );
    }
    let mut bank = IndividualBank {
        schema_version: POSTRE_DRAW_BANK_SCHEMA.into(),
        maturity: MATURITY.into(),
        estimand: DRAW_BANK_ESTIMAND.into(),
        pins,
        axes,
        effects,
        omega,
        proposal: settings,
        seed: request.bank.seed,
        subjects: banked,
        checks: DrawChecks {
            base_estimate: None,
            base_laplace: 0.0,
            smallest_effective_sample_size: None,
            largest_pareto_k: None,
            pareto_k_threshold: pareto_k_threshold(draws),
            subjects_with_failed_draws: 0,
            zero_integrand_draws: 0,
            passed: false,
            problems: Vec::new(),
        },
        limitations,
        digest: None,
        cost: BankCost::default(),
    };
    if drawn {
        bank.checks = draw_checks(&bank, inputs.policy.execution.reduction());
    } else {
        bank.checks.problems = vec![STRUCTURE_ONLY.to_string()];
    }
    bank.digest = Some(individual_bank_digest(&bank)?);
    bank.cost.wall_seconds = started.elapsed().as_secs_f64();
    Ok(bank)
}

/// The base fit read on the bank.
/// Takes `count` draws from `sampler` and appends each with its observation term at
/// `eta = phi - location`. A draw where a record's residual variance is zero and its observation
/// lies outside that point mass has density zero (the posterior samplers' rule,
/// `mantra_engine::zero_variance::is_zero_density`): a zero integrand that stays in the
/// denominator, never a failure. Any other failed evaluation is a failed draw, named. With a back
/// end installed it takes none and gives the sampler back, for [`drawn_together`].
fn draw_into(
    out: &mut SubjectDraws,
    mut sampler: ProposalSampler,
    count: usize,
    plan: &mantra_model::ExecutableModelPlan,
    events: &SubjectEvents,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Option<ProposalSampler> {
    if mantra_engine::ode_batch::is_installed() {
        return Some(sampler);
    }
    for _ in 0..count {
        let (phi, log_q) = sampler.next_point();
        let term = observation_term(&out.location, &phi, plan, events, solver);
        record(out, phi, log_q, term);
    }
    None
}

/// A draw's observation term: its log likelihood, `None` where that is zero, or its failure.
type DrawnTerm = std::result::Result<Option<f64>, String>;

fn observation_term(
    location: &[f64],
    phi: &[f64],
    plan: &mantra_model::ExecutableModelPlan,
    events: &SubjectEvents,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> DrawnTerm {
    let eta: Vec<f64> = phi.iter().zip(location).map(|(p, l)| p - l).collect();
    match mantra_engine::zero_variance::observation_nll_at_eta_or_zero_density(
        plan, events, &eta, solver,
    ) {
        Ok(nll) if nll.is_nan() => Err("the observation term is not a number".to_string()),
        Ok(nll) if nll == f64::INFINITY => Ok(None),
        Ok(nll) if nll.is_finite() => Ok(Some(-nll)),
        Ok(nll) => Err(format!("the observation term is {nll}")),
        Err(error) => Err(error.to_string()),
    }
}

fn record(out: &mut SubjectDraws, phi: Vec<f64>, log_q: f64, term: DrawnTerm) {
    match term {
        Ok(value) => out.log_likelihood.push(value),
        Err(why) => {
            out.failed.push(out.draws.len());
            out.first_failure.get_or_insert(why);
            out.log_likelihood.push(None);
        }
    }
    out.draws.push(phi);
    out.log_proposal.push(log_q);
}

/// The subjects, those that come with a sampler given their `count` draws in batches at the
/// installed back end (issue #480): [`draw_into`]'s, bit for bit.
fn drawn_together(
    inputs: &BankInputs<'_>,
    plan: &mantra_model::ExecutableModelPlan,
    drawn: Vec<(SubjectDraws, Option<ProposalSampler>)>,
    events: &[&SubjectEvents],
    count: usize,
) -> Result<Vec<SubjectDraws>> {
    let (mut subjects, samplers): (Vec<_>, Vec<_>) = drawn.into_iter().unzip();
    let Some(mut samplers) = samplers.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(subjects);
    };
    let solver = inputs.policy.generic_ode_solver;
    mantra_exec::scope(inputs.policy.num_threads, || {
        // Covariates that cannot be bound fail each draw in the evaluation's own words.
        let bound = mantra_exec::map(mantra_exec::Axis::Subject, events, |subject| {
            mantra_engine::covariates::bind_subject_covariates(plan, subject)
                .ok()
                .flatten()
        });
        let lanes: Vec<_> = bound
            .iter()
            .zip(events)
            .map(|(bound, subject)| (bound.as_ref().unwrap_or(plan), *subject))
            .collect();
        let locations: Vec<Vec<f64>> = subjects.iter().map(|s| s.location.clone()).collect();
        mantra_engine::importance_sampling::draws_together(
            &lanes,
            &(0..lanes.len()).collect::<Vec<_>>(),
            &mut samplers.iter_mut().collect::<Vec<_>>(),
            solver,
            count,
            |i, phi| observation_term(&locations[i], phi, lanes[i].0, lanes[i].1, solver),
            |i, phi, log_q, term| record(&mut subjects[i], phi, log_q, term),
        )
    })??;
    Ok(subjects)
}

/// Refuses by name, before a method starts, a base fit whose redraws the installed back end has
/// no form of. Nothing is refused where none is installed.
pub fn check_redraws(inputs: &BankInputs<'_>) -> Result<()> {
    if !mantra_engine::ode_batch::is_installed() {
        return Ok(());
    }
    let (plan, _) = fitted_plan(inputs)?;
    mantra_engine::ode_batch::check_terms(&plan, &inputs.policy.generic_ode_solver)
}

/// Every draw's `ln q` as the mixture of the subject's proposals, each weighted by its share of
/// the draws (the balance heuristic).
fn mixture_log_proposal(
    subject: &SubjectDraws,
    settings: &ImportanceSettings,
    first_draws: usize,
) -> Result<Vec<f64>> {
    let q = subject.location.len();
    let key = ImportanceKey {
        seed: 0,
        run: DRAW_RUN,
        iteration: 0,
    };
    let mut components = vec![(
        ProposalSampler::new(
            q,
            &subject.mode,
            &subject.covariance,
            key,
            settings,
            &subject.subject,
        )?,
        first_draws,
    )];
    for redraw in &subject.redraws {
        components.push((
            ProposalSampler::new(
                q,
                &redraw.centre,
                &redraw.covariance,
                key,
                settings,
                &subject.subject,
            )?,
            redraw.draws,
        ));
    }
    let total = subject.draws.len() as f64;
    subject
        .draws
        .iter()
        .map(|phi| {
            let terms = components
                .iter()
                .map(|(sampler, n)| Ok(math::ln(*n as f64 / total) + sampler.log_density(phi)?))
                .collect::<Result<Vec<f64>>>()?;
            Ok(math::log_sum_exp(&terms))
        })
        .collect()
}

/// The bank with each subject in `tails` given `bank.proposal.draws` more draws from a proposal
/// centred at its posterior moments there (round `round`'s stream), and that subject's draws
/// reweighted against the mixture of its proposals. A subject named twice takes the entry with
/// the larger Pareto `k`. The checks and the digest are recomputed; every other subject is
/// unchanged. Each subject's draws depend only on its key and moments, so the bank is the same at
/// every thread count.
pub fn redraw_subjects(
    inputs: &BankInputs<'_>,
    bank: &IndividualBank,
    tails: &[TailSubject],
    round: usize,
) -> Result<IndividualBank> {
    if round == 0 {
        return refuse("round 0 is the bank's first proposal; a redraw is round 1 or later");
    }
    let (plan, fitted_hash) = fitted_plan(inputs)?;
    if fitted_hash != bank.pins.fitted_package_semantic_hash {
        return refuse("the fit given is not the fit the draw bank was drawn from");
    }
    let mut chosen: std::collections::BTreeMap<usize, &TailSubject> = Default::default();
    for tail in tails {
        if tail.index >= bank.subjects.len() || bank.subjects[tail.index].subject != tail.subject {
            return refuse(format!(
                "subject `{}` is not at index {} of the draw bank",
                tail.subject, tail.index
            ));
        }
        let entry = chosen.entry(tail.index).or_insert(tail);
        if tail.pareto_k > entry.pareto_k {
            *entry = tail;
        }
    }
    let chosen: Vec<&TailSubject> = chosen.into_values().collect();
    let settings = bank.proposal;
    let solver = inputs.policy.generic_ode_solver;
    let key = ImportanceKey {
        seed: bank.seed,
        run: DRAW_RUN,
        iteration: round,
    };
    let events_of = |subject: &str| {
        inputs
            .population
            .subjects
            .iter()
            .find(|s| s.subject.0 == subject)
            .ok_or_else(|| {
                MantraError::Validation(format!("subject `{subject}` is not in the population"))
            })
    };
    let redrawn = mantra_exec::map_outer(
        mantra_exec::Axis::Subject,
        inputs.policy.num_threads,
        chosen.len(),
        |c| -> Result<(SubjectDraws, Option<ProposalSampler>)> {
            let tail = chosen[c];
            let mut subject = bank.subjects[tail.index].clone();
            if subject.redraws.iter().any(|r| r.round == round) {
                return refuse(format!(
                    "subject `{}` already has a redraw in round {round}",
                    subject.subject
                ));
            }
            let events = events_of(&subject.subject)?;
            let q = subject.location.len();
            let sampler = ProposalSampler::new(
                q,
                &tail.mean,
                &tail.covariance,
                key,
                &settings,
                &subject.subject,
            )?;
            let left = draw_into(&mut subject, sampler, settings.draws, &plan, events, solver);
            subject.redraws.push(Redraw {
                round,
                centre: tail.mean.clone(),
                covariance: tail.covariance.clone(),
                draws: settings.draws,
            });
            // Every draw is weighed against the mixture once all are taken.
            if left.is_none() {
                subject.log_proposal = mixture_log_proposal(&subject, &settings, settings.draws)?;
            }
            Ok((subject, left))
        },
    )?
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    let together = mantra_engine::ode_batch::is_installed();
    let events = chosen
        .iter()
        .map(|tail| events_of(&tail.subject))
        .collect::<Result<Vec<_>>>()?;
    let mut redrawn = drawn_together(inputs, &plan, redrawn, &events, settings.draws)?;
    if together {
        let mixed = mantra_exec::map_outer(
            mantra_exec::Axis::Subject,
            inputs.policy.num_threads,
            redrawn.len(),
            |c| mixture_log_proposal(&redrawn[c], &settings, settings.draws),
        )?;
        for (subject, mixed) in redrawn.iter_mut().zip(mixed) {
            subject.log_proposal = mixed?;
        }
    }
    let mut out = bank.clone();
    for (tail, subject) in chosen.iter().zip(redrawn) {
        out.subjects[tail.index] = subject;
    }
    out.checks = draw_checks(&out, inputs.policy.execution.reduction());
    out.digest = None;
    out.digest = Some(individual_bank_digest(&out)?);
    Ok(out)
}

fn draw_checks(bank: &IndividualBank, order: mantra_types::ReductionOrder) -> DrawChecks {
    let mut laplace = Accumulator::scalar(order);
    for subject in &bank.subjects {
        laplace.add(&subject.laplace_nll);
    }
    let threshold = pareto_k_threshold(bank.proposal.draws);
    let failed = bank
        .subjects
        .iter()
        .filter(|s| !s.failed.is_empty())
        .count();
    let mut problems = Vec::new();
    if failed > 0 {
        problems.push(format!(
            "{failed} subject(s) have a draw whose evaluation failed; their weights are unknown"
        ));
    }
    let q = bank.effect_count();
    let theta: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let lower = bank.omega.lower(q, &bank.omega.base);
    let mut estimate = Accumulator::scalar(order);
    let mut smallest_ess = f64::INFINITY;
    let mut largest_k = f64::NEG_INFINITY;
    let mut complete = true;
    for subject in &bank.subjects {
        if !subject.failed.is_empty() {
            complete = false;
            continue;
        }
        let mu: Vec<f64> = (0..q)
            .map(|a| subject.location[a] + theta[a] - bank.axes[a].base)
            .collect();
        let log_weights = log_weights(subject, &mu, &lower);
        let (value, weights) = normalized(&log_weights);
        estimate.add(&value);
        smallest_ess = smallest_ess.min(1.0 / weights.iter().map(|w| w * w).sum::<f64>());
        if let Some(k) = pareto_k_hat(&log_weights) {
            largest_k = largest_k.max(k);
        }
    }
    if largest_k > threshold {
        problems.push(format!(
            "at the base fit a subject's Pareto k is {largest_k:.3}, above {threshold:.3}: its \
             proposal does not cover its integrand"
        ));
    }
    DrawChecks {
        base_estimate: complete.then(|| estimate.finish()),
        base_laplace: laplace.finish(),
        smallest_effective_sample_size: smallest_ess.is_finite().then_some(smallest_ess),
        largest_pareto_k: largest_k.is_finite().then_some(largest_k),
        pareto_k_threshold: threshold,
        subjects_with_failed_draws: failed,
        zero_integrand_draws: bank
            .subjects
            .iter()
            .map(|s| {
                s.log_likelihood
                    .iter()
                    .enumerate()
                    .filter(|(k, l)| l.is_none() && !s.failed.contains(k))
                    .count()
            })
            .sum(),
        passed: problems.is_empty(),
        problems,
    }
}

const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_7;

/// `ln w_k = l_k - ln q_k + ln N(phi_k; mu, L L')`, minus infinity for a zero integrand.
pub(crate) fn log_weights(subject: &SubjectDraws, mu: &[f64], lower: &[Vec<f64>]) -> Vec<f64> {
    let q = mu.len();
    let log_det: f64 = (0..q).map(|a| math::ln(lower[a][a])).sum();
    subject
        .draws
        .iter()
        .zip(&subject.log_likelihood)
        .zip(&subject.log_proposal)
        .map(|((phi, l), lq)| match l {
            None => f64::NEG_INFINITY,
            Some(l) => {
                let e: Vec<f64> = (0..q).map(|a| phi[a] - mu[a]).collect();
                let r = solve_lower(lower, &e);
                let quadratic: f64 = r.iter().map(|v| v * v).sum();
                l - lq - 0.5 * quadratic - log_det - q as f64 * HALF_LN_TWO_PI
            }
        })
        .collect()
}

/// `-ln((1/K) sum_k exp(ln w_k))` and the normalized weights.
pub(crate) fn normalized(log_weights: &[f64]) -> (f64, Vec<f64>) {
    let k = log_weights.len() as f64;
    let largest = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let terms: Vec<f64> = log_weights.iter().map(|w| math::exp(w - largest)).collect();
    let total: f64 = terms.iter().sum();
    (
        -(largest + math::ln(total / k)),
        terms.iter().map(|t| t / total).collect(),
    )
}

/// `L^-1 v` by forward substitution.
fn solve_lower(lower: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let q = v.len();
    let mut out = vec![0.0; q];
    for a in 0..q {
        let sum: f64 = (0..a).map(|b| lower[a][b] * out[b]).sum();
        out[a] = (v[a] - sum) / lower[a][a];
    }
    out
}

/// `L^-T v` by back substitution.
fn solve_upper(lower: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let q = v.len();
    let mut out = vec![0.0; q];
    for a in (0..q).rev() {
        let sum: f64 = (a + 1..q).map(|b| lower[b][a] * out[b]).sum();
        out[a] = (v[a] - sum) / lower[a][a];
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The importance-reweighted objective
// ---------------------------------------------------------------------------------------------

/// What leaves a subject out of support at a point: its effective sample size below
/// `minimum_effective_sample_size`. Pareto `k` is not read on a trial point: estimated from the
/// largest weights, it moves in steps as the point moves, and a threshold on it there cut the
/// objective's domain into pieces a trust region could not cross (PMX-CovEval, 637 subjects:
/// subjects with effective sample sizes over 700 crossing `k = 0.697` back and forth within
/// `5e-4` of a step). It is read once at a fitted point ([`IndividualObjective::pareto_check`]),
/// and a subject above the threshold there is redrawn ([`redraw_subjects`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DrawSupportRule {
    #[serde(default = "default_minimum_ess")]
    pub minimum_effective_sample_size: f64,
}

fn default_minimum_ess() -> f64 {
    20.0
}

impl Default for DrawSupportRule {
    fn default() -> Self {
        Self {
            minimum_effective_sample_size: default_minimum_ess(),
        }
    }
}

/// The importance-reweighted objective of one structure on a draw bank:
/// `x = [beta; theta (each effect's location); Omega's log-Cholesky coordinates]`.
pub struct IndividualObjective<'a> {
    pub bank: &'a IndividualBank,
    pub dictionary: &'a Dictionary,
    pub columns: Vec<Column>,
    pub order: mantra_types::ReductionOrder,
    pub subjects: Option<Vec<usize>>,
    pub rule: DrawSupportRule,
}

/// One subject's term with its gradient and Hessian in `x`.
/// A subject's term in `y = (mu, c)`: `-ln p_hat`, the weighted mean `sum_k pi_k g_k` of the
/// draws' gradients of `ln N(phi_k; mu, L(c) L(c)')` (the term's gradient is its negative), and
/// the term's Hessian in `y`.
pub(crate) struct GaussianTerm {
    pub value: f64,
    pub mean: Vec<f64>,
    /// Empty unless asked for.
    pub hessian: Vec<Vec<f64>>,
}

/// The term of `subject`'s draws under the Gaussian at `mu` with factor `lower`, whose free
/// log-Cholesky coordinates are `entries`; no term where the draws do not cover it.
pub(crate) fn gaussian_term(
    subject: &SubjectDraws,
    mu: &[f64],
    lower: &[Vec<f64>],
    entries: &[(usize, usize)],
    rule: &DrawSupportRule,
    need_hessian: bool,
) -> std::result::Result<GaussianTerm, NoTerm> {
    let q = mu.len();
    let m = entries.len();
    let d = q + m;
    let log_weights = log_weights(subject, mu, lower);
    let (value, weights) = normalized(&log_weights);
    let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
    // A not-a-number effective sample size is no coverage either.
    if ess.is_nan() || ess < rule.minimum_effective_sample_size {
        return Err(NoTerm::Coverage);
    }
    // dL/dc_e has one entry, (a, b): `L_aa` on the diagonal, one off it. Then
    // `B_e = L^-1 dL/dc_e = u_e e_b'`, with `u_e = rate_e L^-1 e_a`.
    let columns_u: Vec<Vec<f64>> = (0..m)
        .map(|e| {
            let (a, b) = entries[e];
            let mut unit = vec![0.0; q];
            unit[a] = if a == b { lower[a][a] } else { 1.0 };
            solve_lower(lower, &unit)
        })
        .collect();
    let b_times = |e: usize, v: &[f64]| -> Vec<f64> {
        let (_, b) = entries[e];
        columns_u[e].iter().map(|c| c * v[b]).collect()
    };
    let mut mean = vec![0.0; d];
    let mut outer = vec![vec![0.0; d]; d];
    let mut curvature = vec![vec![0.0; d]; d];
    for (k, phi) in subject.draws.iter().enumerate() {
        let w = weights[k];
        if w == 0.0 {
            continue;
        }
        let e: Vec<f64> = (0..q).map(|a| phi[a] - mu[a]).collect();
        let r = solve_lower(lower, &e);
        // d ln N / d mu = L^-T r; d ln N / d c_e = r' B_e r - [e diagonal].
        let s = solve_upper(lower, &r);
        let br: Vec<Vec<f64>> = (0..m).map(|e| b_times(e, &r)).collect();
        let mut g = s;
        for e in 0..m {
            let (a, b) = entries[e];
            let diagonal = if a == b { 1.0 } else { 0.0 };
            g.push(r.iter().zip(&br[e]).map(|(x, y)| x * y).sum::<f64>() - diagonal);
        }
        for a in 0..d {
            mean[a] += w * g[a];
        }
        if !need_hessian {
            continue;
        }
        for a in 0..d {
            for b in 0..d {
                outer[a][b] += w * g[a] * g[b];
            }
        }
        // mu-c: d(L^-T r)/dc_l = -L^-T (B_l' + B_l) r.
        for l in 0..m {
            let (_, b) = entries[l];
            let mut sum = br[l].clone();
            sum[b] += columns_u[l].iter().zip(&r).map(|(x, y)| x * y).sum::<f64>();
            let column = solve_upper(lower, &sum);
            for t in 0..q {
                curvature[t][q + l] -= w * column[t];
                curvature[q + l][t] -= w * column[t];
            }
        }
        // c-c: -(B_l r).(B_j r) - r'(B_l B_j + B_j B_l) r + [j = l diagonal] r' B_j r.
        for j in 0..m {
            for l in 0..m {
                let first: f64 = br[l].iter().zip(&br[j]).map(|(x, y)| x * y).sum();
                let blbj = b_times(l, &br[j]);
                let bjbl = b_times(j, &br[l]);
                let second: f64 = r
                    .iter()
                    .zip(blbj.iter().zip(&bjbl))
                    .map(|(x, (y, z))| x * (y + z))
                    .sum();
                let mut value = -first - second;
                if j == l && entries[j].0 == entries[j].1 {
                    value += r.iter().zip(&br[j]).map(|(x, y)| x * y).sum::<f64>();
                }
                curvature[q + j][q + l] += w * value;
            }
        }
    }
    // mu-mu: -Omega^-1 at every draw, the weights summing to one.
    if need_hessian {
        for a in 0..q {
            let mut unit = vec![0.0; q];
            unit[a] = 1.0;
            let column = solve_upper(lower, &solve_lower(lower, &unit));
            for t in 0..q {
                curvature[t][a] -= column[t];
            }
        }
    }
    let hessian = if need_hessian {
        (0..d)
            .map(|a| {
                (0..d)
                    .map(|b| -curvature[a][b] - (outer[a][b] - mean[a] * mean[b]))
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(GaussianTerm {
        value,
        mean,
        hessian,
    })
}

struct Term {
    value: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
}

/// Why a subject has no term at `x`.
pub(crate) enum NoTerm {
    /// Its draws no longer cover its integrand.
    Coverage,
    /// A draw's evaluation failed.
    Failed,
}

impl<'a> IndividualObjective<'a> {
    pub fn new(
        bank: &'a IndividualBank,
        dictionary: &'a Dictionary,
        structure: &[usize],
        order: mantra_types::ReductionOrder,
    ) -> Self {
        Self {
            bank,
            dictionary,
            columns: dictionary.columns(structure),
            order,
            subjects: None,
            rule: DrawSupportRule::default(),
        }
    }

    pub fn over(mut self, subjects: Vec<usize>) -> Self {
        self.subjects = Some(subjects);
        self
    }

    fn subject_list(&self) -> Vec<usize> {
        match &self.subjects {
            Some(subjects) => subjects.clone(),
            None => (0..self.bank.subjects.len()).collect(),
        }
    }

    fn q(&self) -> usize {
        self.bank.effect_count()
    }

    fn m(&self) -> usize {
        self.bank.omega.entries.len()
    }

    pub fn dimension(&self) -> usize {
        self.columns.len() + self.q() + self.m()
    }

    pub fn coefficients(&self) -> usize {
        self.columns.len()
    }

    /// The base fit's point with every coefficient at zero.
    pub fn start(&self) -> Vec<f64> {
        let mut x = vec![0.0; self.columns.len()];
        x.extend(self.bank.axes.iter().map(|axis| axis.base));
        x.extend(&self.bank.omega.base);
        x
    }

    /// The labels of `x`'s coordinates after the coefficients, as the base fit's chart names them.
    pub fn nuisance_labels(&self) -> Vec<String> {
        self.bank
            .axes
            .iter()
            .map(|axis| axis.coordinate.clone())
            .chain(self.bank.omega.labels.iter().cloned())
            .collect()
    }

    /// Subject `i`'s location at `x` (one node, or its own values).
    fn location(&self, x: &[f64], i: usize, node: Option<usize>) -> Vec<f64> {
        let (p, q) = (self.columns.len(), self.q());
        let subject = &self.bank.subjects[i];
        let origin: Vec<f64> = (0..q)
            .map(|a| subject.location[a] + x[p + a] - self.bank.axes[a].base)
            .collect();
        self.dictionary
            .location_at(&origin, &self.columns, &x[..p], i, node)
    }

    /// Subject `i`'s term at one node: `-ln p_hat`. The term reads `x` only through the
    /// subject's location `mu` and Omega's coordinates `c`, `y = (mu, c) = M x` with `M` linear
    /// (the columns' values and the intercepts on `mu`, the identity on `c`), so its derivatives
    /// are formed in `y` and carried by `grad_x = M' grad_y`, `H_x = M' H_y M`:
    /// `grad_y = -sum_k pi_k g_k`, `H_y = -sum_k pi_k G_k - (sum_k pi_k g_k g_k' - g_bar g_bar')`,
    /// `g_k` and `G_k` the gradient and Hessian in `y` of `ln N(phi_k; mu, Omega(c))` and `pi_k`
    /// the normalized weights.
    fn node_term(
        &self,
        x: &[f64],
        i: usize,
        node: Option<usize>,
        need_hessian: bool,
    ) -> std::result::Result<Term, NoTerm> {
        let (p, q, m) = (self.columns.len(), self.q(), self.m());
        let n = self.dimension();
        let d = q + m;
        let subject = &self.bank.subjects[i];
        if !subject.failed.is_empty() {
            return Err(NoTerm::Failed);
        }
        let mu = self.location(x, i, node);
        let lower = self.bank.omega.lower(q, &x[p + q..p + q + m]);
        let term = gaussian_term(
            subject,
            &mu,
            &lower,
            &self.bank.omega.entries,
            &self.rule,
            need_hessian,
        )?;
        let (value, mean) = (term.value, term.mean);
        // M: y = (mu, c) from x; the columns move their axes, theta its own, c is c.
        let mut map = vec![vec![0.0; n]; d];
        for (j, column) in self.columns.iter().enumerate() {
            map[column.axis][j] = self.dictionary.value(column, i, node);
        }
        for a in 0..q {
            map[a][p + a] = 1.0;
        }
        for e in 0..m {
            map[q + e][p + q + e] = 1.0;
        }
        let gradient: Vec<f64> = (0..n)
            .map(|j| -(0..d).map(|a| map[a][j] * mean[a]).sum::<f64>())
            .collect();
        let hessian = if need_hessian {
            let hy = term.hessian;
            let hm: Vec<Vec<f64>> = (0..d)
                .map(|a| {
                    (0..n)
                        .map(|j| (0..d).map(|b| hy[a][b] * map[b][j]).sum())
                        .collect()
                })
                .collect();
            (0..n)
                .map(|i_| {
                    (0..n)
                        .map(|j| (0..d).map(|a| map[a][i_] * hm[a][j]).sum())
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Term {
            value,
            gradient,
            hessian,
        })
    }

    /// Subject `i`'s term: one node's, or its nodes' average where it is marginalized.
    fn subject_term(
        &self,
        x: &[f64],
        i: usize,
        need_hessian: bool,
    ) -> std::result::Result<Term, NoTerm> {
        let nodes = self.dictionary.nodes_for(&self.columns, i);
        if nodes.len() == 1 {
            return self.node_term(x, i, nodes[0].1, need_hessian);
        }
        let n = self.dimension();
        let mut weights = Vec::new();
        let mut values = Vec::new();
        let mut terms = Vec::new();
        for (weight, node) in nodes {
            let term = self.node_term(x, i, node, need_hessian)?;
            weights.push(weight);
            values.push(term.value);
            terms.push(term);
        }
        let (value, posterior) = crate::missing::marginal_value(&weights, &values);
        let mean: Vec<f64> = (0..n)
            .map(|a| {
                posterior
                    .iter()
                    .zip(&terms)
                    .map(|(w, t)| w * t.gradient[a])
                    .sum()
            })
            .collect();
        let hessian = if need_hessian {
            (0..n)
                .map(|a| {
                    (0..n)
                        .map(|b| {
                            let within: f64 = posterior
                                .iter()
                                .zip(&terms)
                                .map(|(w, t)| w * t.hessian[a][b])
                                .sum();
                            let spread: f64 = posterior
                                .iter()
                                .zip(&terms)
                                .map(|(w, t)| w * t.gradient[a] * t.gradient[b])
                                .sum::<f64>()
                                - mean[a] * mean[b];
                            within - spread
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Term {
            value,
            gradient: mean,
            hessian,
        })
    }

    fn sum(
        &self,
        x: &[f64],
        need_hessian: bool,
    ) -> std::result::Result<RecycledEvaluation, SupportExit> {
        let subjects = self.subject_list();
        let terms = mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |&i| {
            self.subject_term(x, i, need_hessian)
        });
        let n = self.dimension();
        let mut exit: Option<SupportExit> = None;
        let mut value = Accumulator::scalar(self.order);
        let mut gradient = vec![Accumulator::scalar(self.order); n];
        let mut hessian = vec![vec![Accumulator::scalar(self.order); n]; n];
        for (&i, term) in subjects.iter().zip(&terms) {
            match term {
                Ok(term) => {
                    value.add(&term.value);
                    for (a, slot) in gradient.iter_mut().enumerate() {
                        slot.add(&term.gradient[a]);
                    }
                    if need_hessian {
                        for (row, term_row) in hessian.iter_mut().zip(&term.hessian) {
                            for (slot, value) in row.iter_mut().zip(term_row) {
                                slot.add(value);
                            }
                        }
                    }
                }
                Err(no) => {
                    let entry = exit.get_or_insert(SupportExit {
                        augmentation_required: 0,
                        refit_required: 0,
                        first_subject: i,
                    });
                    match no {
                        NoTerm::Coverage => entry.augmentation_required += 1,
                        NoTerm::Failed => entry.refit_required += 1,
                    }
                }
            }
        }
        match exit {
            Some(exit) => Err(exit),
            None => Ok(RecycledEvaluation {
                value: value.finish(),
                gradient: gradient.into_iter().map(Accumulator::finish).collect(),
                hessian: if need_hessian {
                    hessian
                        .into_iter()
                        .map(|row| row.into_iter().map(Accumulator::finish).collect())
                        .collect()
                } else {
                    Vec::new()
                },
            }),
        }
    }

    /// The objective, its gradient and Hessian, or where a subject's draws stop covering it.
    pub fn evaluate(&self, x: &[f64]) -> std::result::Result<RecycledEvaluation, SupportExit> {
        self.sum(x, true)
    }

    /// The objective and gradient alone.
    pub fn evaluate_gradient(
        &self,
        x: &[f64],
    ) -> std::result::Result<(f64, Vec<f64>), SupportExit> {
        self.sum(x, false).map(|e| (e.value, e.gradient))
    }

    /// Subject `i`'s term at `x` (its held-out score); `None` where it has none.
    pub fn held_out(&self, x: &[f64], i: usize) -> Option<f64> {
        self.subject_term(x, i, false).ok().map(|term| term.value)
    }

    /// The subjects the objective sums over (bank order).
    pub fn subject_indices(&self) -> Vec<usize> {
        self.subject_list()
    }

    /// Each subject's effective sample size and Pareto `k` at `x`, at its own covariate values.
    pub fn diagnostics(&self, x: &[f64]) -> Vec<(f64, Option<f64>)> {
        let (p, q, m) = (self.columns.len(), self.q(), self.m());
        let lower = self.bank.omega.lower(q, &x[p + q..p + q + m]);
        self.subject_list()
            .into_iter()
            .map(|i| {
                let mu = self.location(x, i, None);
                let log_weights = log_weights(&self.bank.subjects[i], &mu, &lower);
                let (_, weights) = normalized(&log_weights);
                (
                    1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
                    pareto_k_hat(&log_weights),
                )
            })
            .collect()
    }

    /// Every subject's Pareto `k` at a fitted point `x`, and the subjects above the bank's
    /// threshold with their importance-weighted posterior moments there (at each covariate node
    /// of a marginalized subject, the node with the largest `k`). A weighted covariance with no
    /// Cholesky factor keeps the subject's first proposal covariance about the new mean.
    pub fn pareto_check(&self, x: &[f64]) -> ParetoCheck {
        let (p, q, m) = (self.columns.len(), self.q(), self.m());
        let lower = self.bank.omega.lower(q, &x[p + q..p + q + m]);
        let threshold = self.bank.checks.pareto_k_threshold;
        let subjects = self.subject_list();
        let per_subject = mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |&i| {
            let subject = &self.bank.subjects[i];
            let mut worst: Option<(f64, f64, Vec<f64>)> = None;
            for (_, node) in self.dictionary.nodes_for(&self.columns, i) {
                let mu = self.location(x, i, node);
                let log_weights = log_weights(subject, &mu, &lower);
                let (_, weights) = normalized(&log_weights);
                let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
                let k = pareto_k_hat(&log_weights).unwrap_or(f64::NEG_INFINITY);
                if worst.as_ref().is_none_or(|(wk, _, _)| k > *wk) {
                    worst = Some((k, ess, weights));
                }
            }
            let (k, ess, weights) = worst.expect("a subject has a node");
            let tail = (k > threshold).then(|| moments(i, subject, k, ess, &weights));
            (k, ess, tail)
        });
        let largest = per_subject
            .iter()
            .map(|(k, _, _)| *k)
            .fold(f64::NEG_INFINITY, f64::max);
        let smallest = per_subject
            .iter()
            .map(|(_, ess, _)| *ess)
            .fold(f64::INFINITY, f64::min);
        ParetoCheck {
            threshold,
            largest: largest.is_finite().then_some(largest),
            smallest_effective_sample_size: smallest.is_finite().then_some(smallest),
            over: per_subject.into_iter().filter_map(|(_, _, t)| t).collect(),
        }
    }
}

impl IndividualObjective<'_> {
    /// The named subjects' importance-weighted posterior moments of their individual parameters
    /// at `x` (at the node with the largest Pareto `k` for a subject averaged over nodes): where
    /// a redraw centres its proposal.
    pub fn posterior_of(&self, x: &[f64], subjects: &[usize]) -> Vec<TailSubject> {
        let (p, q, m) = (self.columns.len(), self.q(), self.m());
        let lower = self.bank.omega.lower(q, &x[p + q..p + q + m]);
        mantra_exec::map(mantra_exec::Axis::Subject, subjects, |&i| {
            let subject = &self.bank.subjects[i];
            let mut worst: Option<(f64, f64, Vec<f64>)> = None;
            for (_, node) in self.dictionary.nodes_for(&self.columns, i) {
                let mu = self.location(x, i, node);
                let log_weights = log_weights(subject, &mu, &lower);
                let (_, weights) = normalized(&log_weights);
                let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
                let k = pareto_k_hat(&log_weights).unwrap_or(f64::NEG_INFINITY);
                if worst.as_ref().is_none_or(|(wk, _, _)| k > *wk) {
                    worst = Some((k, ess, weights));
                }
            }
            let (k, ess, weights) = worst.expect("a subject has a node");
            moments(i, subject, k, ess, &weights)
        })
    }
}

/// The stream a subject's conditional samples are resampled on.
const SAMPLE_RUN: &str = "postre/conditional-samples";

impl IndividualObjective<'_> {
    /// `replicates` samples of each subject's individual parameters from its conditional
    /// distribution at `x`: the banked draws resampled at their importance weights there, by
    /// systematic resampling on the subject's own stream (keyed by seed, iteration and subject).
    /// A subject averaged over covariate nodes has no single weight set and is refused by name.
    pub fn conditional_samples(
        &self,
        x: &[f64],
        replicates: usize,
        key: mantra_screening::covariate_search::fitter::SampleKey,
    ) -> std::result::Result<mantra_screening::covariate_search::fitter::ConditionalSamples, String>
    {
        let (p, q, m) = (self.columns.len(), self.q(), self.m());
        let lower = self.bank.omega.lower(q, &x[p + q..p + q + m]);
        let subjects: Vec<usize> = (0..self.bank.subjects.len()).collect();
        if let Some(&i) = subjects
            .iter()
            .find(|&&i| self.dictionary.nodes_for(&self.columns, i).len() > 1)
        {
            return Err(format!(
                "subject `{}` is averaged over covariate nodes: conditional samples are drawn \
                 at observed covariate values only",
                self.bank.subjects[i].subject
            ));
        }
        let drawn = mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |&i| {
            let subject = &self.bank.subjects[i];
            let mu = self.location(x, i, None);
            let (_, weights) = normalized(&log_weights(subject, &mu, &lower));
            let mut rng = mantra_engine::KeyedRng::new(
                key.seed,
                Some(SAMPLE_RUN),
                key.iteration,
                &subject.subject,
                "resample",
            );
            let offset = rng.sample_uniform() / replicates as f64;
            let mut samples = Vec::with_capacity(replicates);
            let (mut k, mut cumulative) = (0, weights.first().copied().unwrap_or(0.0));
            for r in 0..replicates {
                let position = offset + r as f64 / replicates as f64;
                while cumulative < position && k + 1 < weights.len() {
                    k += 1;
                    cumulative += weights[k];
                }
                samples.push(subject.draws[k].clone());
            }
            (mu, samples)
        });
        let (location, samples) = drawn.into_iter().unzip();
        Ok(
            mantra_screening::covariate_search::fitter::ConditionalSamples {
                location,
                samples,
                ..Default::default()
            },
        )
    }
}

/// A subject's weighted mean and covariance of its draws (the first proposal's covariance where
/// the weighted one is not positive definite).
pub(crate) fn moments(
    i: usize,
    subject: &SubjectDraws,
    k: f64,
    ess: f64,
    weights: &[f64],
) -> TailSubject {
    let q = subject.location.len();
    let mean: Vec<f64> = (0..q)
        .map(|a| {
            weights
                .iter()
                .zip(&subject.draws)
                .map(|(w, phi)| w * phi[a])
                .sum()
        })
        .collect();
    let weighted: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..q)
                .map(|b| {
                    weights
                        .iter()
                        .zip(&subject.draws)
                        .map(|(w, phi)| w * (phi[a] - mean[a]) * (phi[b] - mean[b]))
                        .sum()
                })
                .collect()
        })
        .collect();
    let covariance = if mantra_model::cholesky(&weighted).is_ok() {
        weighted
    } else {
        subject.covariance.clone()
    };
    TailSubject {
        index: i,
        subject: subject.subject.clone(),
        pareto_k: k,
        effective_sample_size: ess,
        mean,
        covariance,
    }
}

/// The candidate's `LaplaceContinuous` at `x`: the structure's package with its coefficients,
/// every location and Omega written in, evaluated by the production population evaluator. It is
/// another estimand than the bank's (the exact marginal, by importance sampling); their
/// difference at the base fit is in the bank's `checks`.
#[allow(clippy::too_many_arguments)]
pub fn exact_at(
    base: &mantra_model::ModelPackage,
    fit: &mantra_fit::FitResult,
    population: &mantra_data::SegmentedPopulation,
    policy: &mantra_model::RuntimePolicy,
    objective: &IndividualObjective<'_>,
    structure: &[usize],
    x: &[f64],
) -> Result<(Option<f64>, Vec<Option<f64>>)> {
    let p = objective.coefficients();
    let coordinates = objective
        .bank
        .axes
        .iter()
        .cloned()
        .chain(objective.bank.omega.axes())
        .zip(x[p..].iter().copied())
        .map(|(axis, value)| {
            axis.target.map(|target| (target, value)).ok_or_else(|| {
                MantraError::Validation(
                    "the draw bank was written before its coordinates said what they move; \
                     build it again"
                        .into(),
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    crate::objective::frozen_nuisance_at(
        base,
        fit,
        population,
        policy,
        objective.dictionary,
        structure,
        &x[..p],
        &coordinates,
    )
}

/// The proposal family by default: a Student's t with four degrees of freedom.
pub fn default_proposal() -> ImportanceProposal {
    ImportanceProposal::StudentT {
        degrees_of_freedom: 4.0,
    }
}
