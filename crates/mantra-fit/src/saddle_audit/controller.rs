//! The saddle-audit controller (issue #286), over any problem that can say its objective, its
//! gradient and observed Hessian, a declared metric, and resume its optimizer. The population
//! fitters drive it through `population.rs`; the tests drive it with analytic functions.

use super::{
    CurvatureAllowance, CurvatureClassification, CurvatureEvidence, DirectionComponent,
    EscapeTrial, MetricProvenance, ObjectiveAllowance, ResolvedSaddleAudit, ResumedEpisode,
    SaddleAudit, SaddleAuditReport, SaddleAuditRequest, SaddleMetric, SaddleOutcome, SaddlePolicy,
    HESSIAN_DESCRIPTION, OBJECTIVE_NORMALIZATION, SADDLE_RADIUS_SHRINK,
};
use crate::episode::{EpisodeEnd, EpisodeStop};
use crate::metric_spectrum::NULL_EIGENVALUE_RELATIVE_TOLERANCE;
use mantra_engine::eval_counts::EvalCounts;
use mantra_engine::{
    solve_cholesky_forward_substitution, solve_cholesky_transpose_back_substitution,
};
use mantra_types::{MantraError, Result};
use std::cmp::Ordering;

/// The gradient and observed Hessian at an anchor, with what can make them unreliable.
pub(crate) struct AnchorCurvature {
    pub(crate) gradient: Vec<f64>,
    pub(crate) hessian: Vec<Vec<f64>>,
    /// The reference the observed Hessian is classified by, when the problem has one (issue
    /// #297): the same operator with its inner problem solved tighter, at the stationary point
    /// unresolvable Newton corrections reach (`metric_spectrum::stationary_reference`).
    pub(crate) reference_hessian: Option<Vec<Vec<f64>>>,
    pub(crate) reference: Option<crate::metric_spectrum::MetricAccuracy>,
    pub(crate) objective_allowance: ObjectiveAllowance,
    /// Named reasons the curvature at this anchor cannot be trusted; any makes the audit
    /// inconclusive.
    pub(crate) unreliable: Vec<String>,
}

/// The declared metric at an anchor, frozen for the audit and its escape attempt.
pub(crate) struct FrozenMetric {
    /// `L` with `G = L L^T`; `None` when the metric cannot be used (`provenance` says why).
    pub(crate) lower: Option<Vec<Vec<f64>>>,
    pub(crate) provenance: MetricProvenance,
    pub(crate) unusable: Option<String>,
}

/// What the controller needs of a fit.
pub(crate) trait SaddleProblem {
    /// An evaluated candidate, adopted by [`Self::accept`] or dropped.
    type Candidate;

    fn labels(&self) -> Vec<String>;
    fn objective(&self) -> f64;
    fn iterations_recorded(&self) -> usize;
    /// The gradient and observed Hessian at the current point.
    fn anchor(&mut self) -> Result<AnchorCurvature>;
    /// The declared metric at the current point.
    fn metric(&mut self, declared: &SaddleMetric) -> Result<FrozenMetric>;
    /// Evaluates `point + step`: the candidate, the objective decrease it achieves and its
    /// objective, or why it could not be compared.
    fn try_step(
        &mut self,
        step: &[f64],
    ) -> std::result::Result<(Self::Candidate, f64, f64), String>;
    /// Makes an evaluated candidate the current point. An error leaves the problem at the point
    /// it had.
    fn accept(&mut self, candidate: Self::Candidate) -> Result<()>;
    /// Resumes the optimizer from the current point, with fresh optimizer state, for at most
    /// `budget` iterations.
    fn resume(&mut self, budget: usize) -> Result<EpisodeEnd>;
    /// The evaluations spent since the last call.
    fn take_work(&mut self) -> EvalCounts;
}

/// Which exits the audit reads: the ones a fit reports as converged. A budget, a stop on a
/// nearly singular block, a fit ended at an accepted point and an unresolved radius collapse
/// are not convergence, and are reported as they are.
fn audited(end: &EpisodeEnd) -> bool {
    end.converged
        && matches!(
            end.stop,
            EpisodeStop::Gradient | EpisodeStop::Plateau | EpisodeStop::NoiseFloor
        )
}

/// Audits each converged exit; under `escape`, escapes reliable negative curvature at a
/// stationary point and resumes the optimizer, within `max_resets` and the one iteration budget.
pub(crate) fn run_controller<P: SaddleProblem>(
    problem: &mut P,
    request: &SaddleAuditRequest,
    config: &crate::FitConfig,
    first: EpisodeEnd,
) -> Result<(EpisodeEnd, SaddleAuditReport)> {
    let resolved = request.resolved(config);
    let metric = request.metric.clone().ok_or_else(|| {
        MantraError::Validation("saddle_audit needs a declared metric (issue #286)".into())
    })?;
    // The first episode's work is in its trace; what follows is the audit's.
    let _ = problem.take_work();
    let mut end = first;
    let mut audits: Vec<SaddleAudit> = Vec::new();
    let mut resets_attempted = 0usize;
    let mut resets_accepted = 0usize;
    let mut outcome = SaddleOutcome::NotAudited;

    while audited(&end) {
        let mut audit = audit_anchor(problem, &metric, &resolved, end.stop);
        outcome = match (audit.stationary, audit.classification) {
            (_, CurvatureClassification::Inconclusive) => SaddleOutcome::Inconclusive,
            (false, _) => SaddleOutcome::NotStationary,
            (true, CurvatureClassification::NegativeCurvatureDetected) => {
                SaddleOutcome::NegativeCurvatureRemains
            }
            (true, CurvatureClassification::NearFlat) => SaddleOutcome::NearFlat,
            (true, CurvatureClassification::NoNegativeCurvatureToTolerance) => {
                SaddleOutcome::NoNegativeCurvatureToTolerance
            }
        };
        let escape = request.policy == SaddlePolicy::Escape
            && outcome == SaddleOutcome::NegativeCurvatureRemains
            && resets_attempted < resolved.max_resets;
        if !escape {
            audit.work = problem.take_work();
            audits.push(audit);
            break;
        }
        resets_attempted += 1;
        audit.escape_attempted = true;
        let accepted = escape_step(problem, &mut audit, &resolved)?;
        audit.work = problem.take_work();
        if !accepted {
            // The objective was evaluated along the witness and never decreased by more than it
            // resolves: it refutes the quadratic model. Otherwise (nothing evaluated, or a
            // decrease the agreement ratio or the adoption refused) the curvature stands.
            let delta_f = audit
                .objective_allowance
                .as_ref()
                .map(|allowance| allowance.total)
                .unwrap_or(0.0);
            let evaluated: Vec<f64> = audit
                .trials
                .iter()
                .filter_map(|trial| trial.actual_decrease)
                .collect();
            if !evaluated.is_empty() && evaluated.iter().all(|decrease| *decrease <= 2.0 * delta_f)
            {
                outcome = SaddleOutcome::NegativeCurvatureUnconfirmed;
            }
            audits.push(audit);
            break;
        }
        resets_accepted += 1;
        audit.reset_accepted = true;
        let first_iteration = problem.iterations_recorded();
        let remaining = resolved.max_iterations.saturating_sub(first_iteration);
        end = if remaining == 0 {
            EpisodeEnd::new(false, None, EpisodeStop::Budget)
        } else {
            problem.resume(remaining)?
        };
        // The resumed episode's evaluations are in its trace.
        let _ = problem.take_work();
        audit.resumed = Some(ResumedEpisode {
            first_iteration,
            iterations: problem.iterations_recorded() - first_iteration,
            stop: end.stop,
            converged: end.converged,
        });
        audits.push(audit);
        outcome = SaddleOutcome::NotAudited;
    }

    let report = SaddleAuditReport {
        request: request.clone(),
        resolved,
        objective: OBJECTIVE_NORMALIZATION.into(),
        hessian: HESSIAN_DESCRIPTION.into(),
        first_stop: first.stop,
        final_stop: end.stop,
        resets_attempted,
        resets_accepted,
        audits,
        outcome,
    };
    Ok((end, report))
}

/// The witness an audit found: the unit eigenvector `u` of `A`, its chart direction `v = L^-T u`
/// signed for descent, and `v' K v`.
struct Witness {
    direction: Vec<f64>,
    curvature: f64,
    gradient_along: f64,
    tied_sign: bool,
}

/// Audits the current point. Never fails: whatever cannot be computed makes it inconclusive, by
/// name.
fn audit_anchor<P: SaddleProblem>(
    problem: &mut P,
    declared: &SaddleMetric,
    resolved: &ResolvedSaddleAudit,
    trigger: EpisodeStop,
) -> SaddleAudit {
    let mut audit = SaddleAudit {
        anchor_iteration: problem.iterations_recorded(),
        trigger,
        objective: problem.objective(),
        gradient_metric_norm: None,
        stationary: false,
        classification: CurvatureClassification::Inconclusive,
        detail: None,
        curvature: None,
        objective_allowance: None,
        metric: MetricProvenance {
            kind: declared.label().into(),
            description: String::new(),
            coordinates: Vec::new(),
            spectrum: None,
            assembly: Vec::new(),
            usable: false,
        },
        escape_attempted: false,
        trials: Vec::new(),
        reset_accepted: false,
        resumed: None,
        work: EvalCounts::default(),
    };
    let metric = match problem.metric(declared) {
        Ok(metric) => metric,
        Err(error) => {
            audit.detail = Some(format!(
                "the declared metric could not be assembled: {error}"
            ));
            return audit;
        }
    };
    audit.metric = metric.provenance;
    let Some(lower) = metric.lower else {
        audit.detail = metric.unusable;
        return audit;
    };
    let anchor = match problem.anchor() {
        Ok(anchor) => anchor,
        Err(error) => {
            audit.detail = Some(format!(
                "the gradient and observed Hessian could not be computed: {error}"
            ));
            return audit;
        }
    };
    audit.objective_allowance = Some(anchor.objective_allowance.clone());
    match classify(&lower, &anchor, resolved, &problem.labels()) {
        Ok(classified) => {
            audit.gradient_metric_norm = Some(classified.gradient_metric_norm);
            audit.stationary = classified.gradient_metric_norm <= resolved.gradient_tolerance;
            audit.classification = classified.classification;
            audit.curvature = Some(classified.evidence);
            if !anchor.unreliable.is_empty() {
                audit.classification = CurvatureClassification::Inconclusive;
                audit.detail = Some(anchor.unreliable.join("; "));
            } else if let Some(detail) = classified.detail {
                audit.detail = Some(detail);
            }
        }
        Err(error) => {
            audit.detail = Some(format!("the curvature could not be resolved: {error}"));
        }
    }
    audit
}

struct Classified {
    gradient_metric_norm: f64,
    classification: CurvatureClassification,
    detail: Option<String>,
    evidence: CurvatureEvidence,
}

/// `L^-1 M L^-T`, symmetrized.
pub(crate) fn whitened(lower: &[Vec<f64>], matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = lower.len();
    // Column j of X = L^-1 M.
    let mut x = vec![vec![0.0; n]; n];
    for j in 0..n {
        let column: Vec<f64> = (0..n).map(|i| matrix[i][j]).collect();
        let solved = solve_cholesky_forward_substitution(lower, &column)?;
        for i in 0..n {
            x[i][j] = solved[i];
        }
    }
    // A = X L^-T: row i of A is L^-1 (row i of X).
    let a = x
        .iter()
        .map(|row| solve_cholesky_forward_substitution(lower, row))
        .collect::<Result<Vec<_>>>()?;
    Ok((0..n)
        .map(|i| (0..n).map(|j| 0.5 * (a[i][j] + a[j][i])).collect())
        .collect())
}

fn matrix_vector(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// The classification of one whitened Hessian against `tolerance + allowance`.
fn classification_of(smallest: f64, threshold: f64) -> CurvatureClassification {
    if smallest < -threshold {
        CurvatureClassification::NegativeCurvatureDetected
    } else if smallest <= threshold {
        CurvatureClassification::NearFlat
    } else {
        CurvatureClassification::NoNegativeCurvatureToTolerance
    }
}

fn classify(
    lower: &[Vec<f64>],
    anchor: &AnchorCurvature,
    resolved: &ResolvedSaddleAudit,
    labels: &[String],
) -> Result<Classified> {
    let n = lower.len();
    if anchor.gradient.len() != n || anchor.hessian.len() != n {
        return Err(MantraError::Numerical(format!(
            "the metric has {n} coordinates, the gradient {} and the Hessian {}",
            anchor.gradient.len(),
            anchor.hessian.len()
        )));
    }
    // y = L^-1 g: ||y|| = sqrt(g' G^-1 g), and y' u = g' v.
    let whitened_gradient = solve_cholesky_forward_substitution(lower, &anchor.gradient)?;
    let gradient_metric_norm = norm(&whitened_gradient);
    let a = whitened(lower, &anchor.hessian)?;
    let system = mantra_manifolds::symmetric_eigen(&a)?;
    let eigenvalues = system.values.clone();
    let smallest = *eigenvalues.last().expect("a nonempty chart");
    let largest_magnitude = eigenvalues.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

    let a_reference = match &anchor.reference_hessian {
        Some(reference) => Some(whitened(lower, reference)?),
        None => None,
    };
    // Weyl's bound on how far any eigenvalue moved between the Hessian and its reference.
    let reference_shift = match &a_reference {
        Some(a_reference) => {
            let difference: Vec<Vec<f64>> = a
                .iter()
                .zip(a_reference)
                .map(|(row, reference_row)| {
                    row.iter().zip(reference_row).map(|(x, y)| x - y).collect()
                })
                .collect();
            mantra_manifolds::symmetric_eigen(&difference)?
                .values
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()))
        }
        None => 0.0,
    };

    // The smallest eigenvalue's eigenvector, or, within a cluster of eigenvalues the reference
    // cannot tell apart, the descent direction's projection on the cluster where it has one.
    let relative_null = NULL_EIGENVALUE_RELATIVE_TOLERANCE * largest_magnitude;
    let cluster_allowance = reference_shift + relative_null;
    let cluster: Vec<usize> = (0..n)
        .filter(|&k| eigenvalues[k] <= smallest + cluster_allowance)
        .collect();
    let mut u = system.vectors[n - 1].clone();
    if cluster.len() > 1 {
        let mut projection = vec![0.0; n];
        for &k in &cluster {
            let coefficient = -dot(&system.vectors[k], &whitened_gradient);
            for (p, e) in projection.iter_mut().zip(&system.vectors[k]) {
                *p += coefficient * e;
            }
        }
        let length = norm(&projection);
        if length > 1e-12 * gradient_metric_norm.max(f64::MIN_POSITIVE) && length > 0.0 {
            u = projection.iter().map(|p| p / length).collect();
        }
    }
    // A deterministic sign: the largest component positive, the lowest index on a tie.
    let mut largest = 0;
    for k in 1..n {
        if u[k].abs() > u[largest].abs() {
            largest = k;
        }
    }
    if u[largest] < 0.0 {
        u.iter_mut().for_each(|value| *value = -*value);
    }
    let au = matrix_vector(&a, &u);
    let witness_curvature = dot(&u, &au);
    let eigen_residual = norm(
        &au.iter()
            .zip(&u)
            .map(|(x, y)| x - witness_curvature * y)
            .collect::<Vec<_>>(),
    );
    let reference_curvature = a_reference
        .as_ref()
        .map(|a_reference| dot(&u, &matrix_vector(a_reference, &u)));
    let allowance = CurvatureAllowance {
        reference_shift,
        eigen_residual,
        relative_null,
        total: eigen_residual + relative_null,
    };
    let delta_f = anchor.objective_allowance.total;
    let (curvature_tolerance, basis) = match resolved.curvature_tolerance {
        Some(tolerance) => (tolerance, "declared".to_string()),
        None => (
            4.0 * delta_f / (resolved.initial_radius * resolved.initial_radius),
            format!(
                "4 delta_f / initial_radius^2 = 4 * {delta_f:e} / {}^2: the curvature whose step \
                 of the initial radius changes the objective by twice what it resolves",
                resolved.initial_radius
            ),
        ),
    };
    let threshold = curvature_tolerance + allowance.total;
    // Classified by the reference's value along the witness where there is one (issue #297); a
    // direction the reference resolves while the evaluated curvature is no closer to it than it
    // is to zero is not resolved by the Hessian the audit acts on.
    let (classification, detail) = match reference_curvature {
        None => (classification_of(witness_curvature, threshold), None),
        Some(resolved_value) => match classification_of(resolved_value, threshold) {
            CurvatureClassification::NearFlat => (CurvatureClassification::NearFlat, None),
            _ if (witness_curvature - resolved_value).abs() >= resolved_value.abs() => (
                CurvatureClassification::Inconclusive,
                Some(format!(
                    "indeterminate: the curvature along the witness is {witness_curvature:e} at the \
                     fitted point and {resolved_value:e} in its reference (modes solved tighter, at \
                     the stationary point); the Hessian does not resolve it"
                )),
            ),
            class => (class, None),
        },
    };

    // The chart direction, signed for descent: g' v <= 0.
    let mut v = solve_cholesky_transpose_back_substitution(lower, &u)?;
    let mut gradient_along = dot(&anchor.gradient, &v);
    if gradient_along > 0.0 {
        v.iter_mut().for_each(|value| *value = -*value);
        gradient_along = -gradient_along;
    }
    // The two signs' predicted decreases differ by `2 r |g' v|`: tied when the objective cannot
    // resolve that difference at the initial radius.
    let tied_sign = 2.0 * resolved.initial_radius * gradient_along.abs() <= 2.0 * delta_f;
    let witness = Witness {
        direction: v,
        curvature: witness_curvature,
        gradient_along,
        tied_sign,
    };
    let evidence = CurvatureEvidence {
        eigenvalues,
        reference_curvature,
        reference: anchor.reference.clone(),
        allowance,
        curvature_tolerance,
        curvature_tolerance_basis: basis,
        cluster_size: cluster.len(),
        witness_curvature: witness.curvature,
        direction: labels
            .iter()
            .zip(&witness.direction)
            .map(|(coordinate, value)| DirectionComponent {
                coordinate: coordinate.clone(),
                value: *value,
            })
            .collect(),
        gradient_along_direction: witness.gradient_along,
        tied_sign: witness.tied_sign,
    };
    Ok(Classified {
        gradient_metric_norm,
        classification,
        detail,
        evidence,
    })
}

/// Tries the bounded eigenstep at the audit's anchor, shrinking the radius on each refusal.
/// `true` when a trial was accepted and adopted.
fn escape_step<P: SaddleProblem>(
    problem: &mut P,
    audit: &mut SaddleAudit,
    resolved: &ResolvedSaddleAudit,
) -> Result<bool> {
    let evidence = audit
        .curvature
        .as_ref()
        .expect("an escape follows a classified audit");
    let direction: Vec<f64> = evidence.direction.iter().map(|c| c.value).collect();
    let curvature = evidence.witness_curvature;
    let gradient_along = evidence.gradient_along_direction;
    let signs: &[i8] = if evidence.tied_sign { &[1, -1] } else { &[1] };
    let delta_f = audit
        .objective_allowance
        .as_ref()
        .map(|allowance| allowance.total)
        .unwrap_or(0.0);

    let mut radius = resolved.initial_radius;
    for _ in 0..resolved.max_trials {
        if radius < resolved.min_radius {
            break;
        }
        let mut best: Option<(P::Candidate, f64, usize)> = None;
        for &sign in signs {
            let s = f64::from(sign);
            let step: Vec<f64> = direction.iter().map(|v| s * radius * v).collect();
            // The model's decrease, -(g' s + s' K s / 2), with s = sign r v and v' K v = lambda.
            let predicted = -(s * radius * gradient_along) - 0.5 * radius * radius * curvature;
            let mut trial = EscapeTrial {
                radius,
                sign,
                predicted_decrease: predicted,
                actual_decrease: None,
                candidate_objective: None,
                agreement_ratio: None,
                accepted: false,
                rejection: None,
            };
            match problem.try_step(&step) {
                Ok((candidate, decrease, objective)) => {
                    trial.actual_decrease = Some(decrease);
                    trial.candidate_objective = Some(objective);
                    let ratio = decrease / predicted;
                    trial.agreement_ratio = ratio.is_finite().then_some(ratio);
                    // Each test refuses a NaN as well as a value on the wrong side.
                    let above = |value: f64, bound: f64| {
                        value.partial_cmp(&bound) == Some(Ordering::Greater)
                    };
                    let refusal = if !above(predicted, delta_f) {
                        Some(format!(
                            "the predicted decrease {predicted:e} is not above what the objective \
                             resolves ({delta_f:e})"
                        ))
                    } else if !above(decrease, 2.0 * delta_f) {
                        Some(format!(
                            "the actual decrease {decrease:e} is not above twice what the \
                             objective resolves ({:e})",
                            2.0 * delta_f
                        ))
                    } else if matches!(
                        ratio.partial_cmp(&resolved.acceptance_ratio),
                        None | Some(Ordering::Less)
                    ) {
                        Some(format!(
                            "the agreement ratio {ratio:e} is below the acceptance ratio {:e}",
                            resolved.acceptance_ratio
                        ))
                    } else {
                        None
                    };
                    match refusal {
                        None => {
                            let index = audit.trials.len();
                            // The other sign only where its decrease is larger by more than the
                            // objective resolves: otherwise the first, so rounding never picks.
                            let better = best.as_ref().is_none_or(|(_, best_decrease, _)| {
                                decrease > *best_decrease + 2.0 * delta_f
                            });
                            if better {
                                best = Some((candidate, decrease, index));
                            }
                        }
                        Some(reason) => trial.rejection = Some(reason),
                    }
                }
                Err(reason) => trial.rejection = Some(reason),
            }
            audit.trials.push(trial);
        }
        if let Some((candidate, _, index)) = best {
            match problem.accept(candidate) {
                Ok(()) => {
                    audit.trials[index].accepted = true;
                    return Ok(true);
                }
                Err(error) => {
                    audit.trials[index].rejection = Some(format!(
                        "candidate_derivative_error: the derivatives the optimizer resumes from \
                         could not be computed there ({})",
                        crate::rejection_detail(&error)
                    ));
                }
            }
        }
        radius *= SADDLE_RADIUS_SHRINK;
    }
    Ok(false)
}
