//! The doubly robust estimators of a regular regime (issue #338): `LongitudinalAipw` and
//! `LongitudinalTmle`, each named apart from the parametric g-formula and never called its
//! estimate.
//!
//! The estimand is regular: a binned regime (the stochastic intervention that draws each
//! interval's exposure from its natural law restricted to `[e - h, e + h]`) or a modified
//! treatment policy (every interval's exposure shifted by `delta`). A constant level of a
//! continuous exposure is refused in the request: its density ratio is not defined.
//!
//! Nuisance parts, each a declared model fit by the crate's own nuisance fitter:
//! - the exposure density `g(a | h)`, a normal family on the history (never the exposure);
//! - the iterated outcome regressions `Q_k(h) = E[Q_{k+1} | H_k, A_k in regime]`, one
//!   quasi-binomial logit per interval from the horizon back, each regressing the next
//!   interval's fitted probability (one for a subject whose event came first).
//!
//! The clever weight at interval `k` is the product of the density ratios through `k` (binned:
//! `1{A_j in bin} / g(bin | h_j)`, the probability held at the declared floor; shift:
//! `g(a_j - delta | h_j) / g(a_j | h_j)`, held at `1 / floor`) and of the inverse marginal
//! uncensored proportions through `k`, which is how administrative censoring enters (declared
//! non-informative). AIPW adds the weighted residuals to the plug-in; TMLE fluctuates each
//! `Q_k` on the logit scale by one weighted intercept found by Newton's method before it is
//! regressed on. The influence curve gives a standard error beside the subject bootstrap's.
//! With `cross_fitting`, subjects are dealt into keyed folds (`leave_subjects_out_folds`) and
//! every nuisance prediction for a subject comes from models fit without its fold.

use crate::exposure::ExposureModel;
use crate::gcomp::FittedModel;
use crate::nuisance::fit::{fit, FitMetric, Model, NuisanceRow};
use crate::report::*;
use crate::request::{
    Arm, CausalErRequest, DoublyRobust, IntervalGrid, RegularRegime, FEATURE_EXPOSURE,
    FEATURE_EXPOSURE_LAG1,
};
use crate::run::{
    admissible, count, excluded_failures, intervention_result, missing_feature,
    person_interval_rows, table_for, table_summary, GridEstimate, NUISANCE_MAX_ITERATIONS,
};
use crate::table::{SubjectHistory, Table};
use mantra_data::SegmentedPopulation;
use mantra_engine::rng::leave_subjects_out_folds;
use mantra_model::frem_ordinal::normal_cdf;
use mantra_model::RuntimePolicy;
use mantra_types::math;
use mantra_types::{MantraError, ReductionOrder, Result};
use std::collections::BTreeMap;

/// The Wald level of the influence-curve interval.
const IC_LEVEL: f64 = 0.95;
/// `Phi^-1(0.975)`.
const Z_975: f64 = 1.959_963_984_540_054;

/// A logit clamped away from 0 and 1.
fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    math::ln(p / (1.0 - p))
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

/// One arm's regular regime at an interval row.
enum Target {
    Bin { lower: f64, upper: f64 },
    Shift(f64),
}

/// What one arm's sequential regression produced at one horizon.
struct Ice {
    psi: f64,
    influence: Vec<f64>,
    fluctuations: Vec<Fluctuation>,
    reports: Vec<NuisanceFitReport>,
    truncated: usize,
    formed: usize,
    uncensored: Vec<f64>,
}

/// The analysed subjects (every row's exposure computed) and the fold of each.
struct Data<'a> {
    subjects: Vec<&'a SubjectHistory>,
    folds: Vec<usize>,
    n_folds: usize,
}

/// The exposure density at a row: `(mu, sigma)`.
/// The exposure density's features at `subject`'s row `k`: the table's, with the lagged exposure
/// of the first interval read as zero (there is no exposure before the first interval, so a
/// density of the exposure that carries over from the one before is defined there too; the
/// transition models never read a first-interval row's lag).
fn density_features(table: &Table, subject: &SubjectHistory, k: usize) -> BTreeMap<String, f64> {
    let mut features = table.features(subject, k);
    if k == 0 {
        features.entry(FEATURE_EXPOSURE_LAG1.into()).or_insert(0.0);
    }
    features
}

fn density_moments(g: &FittedModel, row: &BTreeMap<String, f64>) -> Result<(f64, f64)> {
    let (mu, variance) = g.normal_moments(row)?;
    Ok((mu, variance.sqrt()))
}

/// The density ratio of `target` at a row with exposure `a`, and whether it was truncated.
fn ratio(target: &Target, a: f64, mu: f64, sigma: f64, floor: f64) -> (f64, bool) {
    match target {
        Target::Bin { lower, upper } => {
            if a < *lower || a > *upper {
                return (0.0, false);
            }
            let p = normal_cdf((upper - mu) / sigma) - normal_cdf((lower - mu) / sigma);
            if p < floor {
                (1.0 / floor, true)
            } else {
                (1.0 / p, false)
            }
        }
        Target::Shift(delta) => {
            let shifted = (a - delta - mu) / sigma;
            let natural = (a - mu) / sigma;
            let r = math::exp(-0.5 * (shifted * shifted - natural * natural));
            if r > 1.0 / floor {
                (1.0 / floor, true)
            } else {
                (r, false)
            }
        }
    }
}

/// Fits `model` to `rows` unless every response is the same probability, which the logit cannot
/// reach: that constant is the prediction and the fit is reported as such.
fn fit_or_constant(
    model: &Model,
    rows: &[NuisanceRow],
    order: ReductionOrder,
    metric: FitMetric,
) -> Result<(Option<FittedModel>, f64, Option<NuisanceFitReport>)> {
    if rows.is_empty() {
        return Err(MantraError::Validation(format!(
            "the {} has no eligible row to fit",
            model.role
        )));
    }
    let all_zero = rows.iter().all(|r| r.response <= 1e-12);
    let all_one = rows.iter().all(|r| r.response >= 1.0 - 1e-12);
    if all_zero || all_one {
        return Ok((None, if all_one { 1.0 } else { 0.0 }, None));
    }
    let fitted = fit(model, rows, order, metric, NUISANCE_MAX_ITERATIONS)?;
    if !fitted.report.converged {
        return Err(MantraError::Numerical(format!(
            "the {} fit did not converge ({} after {} iterations)",
            model.role, fitted.report.stop, fitted.report.iterations
        )));
    }
    let report = fitted.report.clone();
    Ok((
        Some(FittedModel::new(model.clone(), fitted.theta)),
        f64::NAN,
        Some(report),
    ))
}

/// The sequential regression of one arm to horizon `m` (1-based interval count).
#[allow(clippy::too_many_arguments)]
fn ice(
    table: &Table,
    data: &Data<'_>,
    dr: &DoublyRobust,
    target: &Target,
    arm: &Arm,
    densities: &[Vec<(f64, f64)>],
    outcome_model: &Model,
    m: usize,
    tmle: bool,
    order: ReductionOrder,
    metric: FitMetric,
) -> Result<Ice> {
    let n_subjects = data.subjects.len();
    let floor = dr.propensity_floor;
    // Cumulative clever weights through k, per subject, and the AIPW residual sums.
    let mut cumulative_ratio = vec![1.0; n_subjects];
    let mut truncated = 0;
    let mut formed = 0;
    let mut weights: Vec<Vec<f64>> = vec![vec![0.0; n_subjects]; m];
    let mut uncensored = vec![1.0; m];
    // Rows in the arm's regime per interval (binned: in bin; shift: every row).
    let mut in_regime: Vec<Vec<bool>> = vec![vec![false; n_subjects]; m];
    for k in 0..m {
        for (s, subject) in data.subjects.iter().enumerate() {
            if subject.rows.len() <= k || subject.event_interval.is_some_and(|e| e <= k) {
                continue;
            }
            let a = subject.rows[k]
                .exposure
                .as_ref()
                .copied()
                .expect("analysed");
            let (mu, sigma) = densities[s][k];
            let (r, was_truncated) = ratio(target, a, mu, sigma, floor);
            formed += 1;
            truncated += usize::from(was_truncated);
            cumulative_ratio[s] *= r;
            in_regime[k][s] = r > 0.0;
            weights[k][s] = cumulative_ratio[s];
        }
    }
    // The marginal uncensored proportions: among subjects at risk in k without an event in k,
    // those with the next interval's row (or the horizon reached).
    let mut cumulative_uncensored = 1.0;
    for k in 0..m {
        let mut at_risk = 0usize;
        let mut known = 0usize;
        for subject in &data.subjects {
            if subject.rows.len() <= k || subject.event_interval.is_some_and(|e| e <= k + 1) {
                continue;
            }
            at_risk += 1;
            if k + 1 == m || subject.rows.len() > k + 1 {
                known += 1;
            }
        }
        let c = if at_risk == 0 {
            1.0
        } else {
            known as f64 / at_risk as f64
        };
        if c <= 0.0 {
            return Err(MantraError::Validation(format!(
                "every subject at risk in interval {} of the horizon-{m} analysis was censored \
before the next; the regime's outcome has no observed value there",
                k + 1
            )));
        }
        uncensored[k] = c;
        cumulative_uncensored /= c;
        for w in weights[k].iter_mut() {
            *w *= cumulative_uncensored;
        }
    }
    // Q_{k+1} per subject: None where unknown (censored before it was observed).
    let mut q_next: Vec<Option<f64>> = data
        .subjects
        .iter()
        .map(|subject| {
            if subject.event_interval.is_some_and(|e| e <= m) {
                Some(1.0)
            } else if subject.rows.len() >= m {
                Some(0.0)
            } else {
                None
            }
        })
        .collect();
    let mut residual = vec![0.0; n_subjects];
    let mut fluctuations = Vec::new();
    let mut reports = Vec::new();
    for k in (0..m).rev() {
        // Subjects with row k and no event before k.
        let active: Vec<usize> = (0..n_subjects)
            .filter(|&s| {
                let subject = data.subjects[s];
                subject.rows.len() > k && subject.event_interval.is_none_or(|e| e > k)
            })
            .collect();
        let target_of = |s: usize| -> Option<f64> {
            let subject = data.subjects[s];
            if subject.event_interval == Some(k + 1) {
                Some(1.0)
            } else {
                q_next[s]
            }
        };
        // `q_k` is the regression at the regime's exposure (the next pseudo-outcome,
        // `m_k(A^d_k, H_k)`); `q_natural` at the observed one (`m_k(A_k, H_k)`), which the
        // fluctuation's score and the influence residual read: the efficient influence curve of a
        // modified treatment policy is `prod r (m_{k+1}(A^d_{k+1}, H_{k+1}) - m_k(A_k, H_k))`.
        // They coincide for a binned regime, whose regression reads no exposure.
        let mut q_k = vec![f64::NAN; n_subjects];
        let mut q_natural = vec![f64::NAN; n_subjects];
        for fold in 0..data.n_folds {
            let training: Vec<NuisanceRow> = active
                .iter()
                .filter(|&&s| data.n_folds == 1 || data.folds[s] != fold)
                .filter(|&&s| in_regime[k][s])
                .filter_map(|&s| {
                    let response = target_of(s)?;
                    let features = table.features(data.subjects[s], k);
                    if missing_feature(outcome_model, &features).is_some() {
                        return None;
                    }
                    Some(NuisanceRow {
                        subject: data.subjects[s].index,
                        features,
                        response,
                        weight: 1.0,
                    })
                })
                .collect();
            let (fitted, constant, report) =
                fit_or_constant(outcome_model, &training, order, metric)?;
            if let Some(mut report) = report {
                report.role = format!(
                    "outcome_regression[{}] interval {}{}",
                    arm.label(),
                    k + 1,
                    if data.n_folds > 1 {
                        format!(" fold {fold}")
                    } else {
                        String::new()
                    }
                );
                reports.push(report);
            }
            for &s in &active {
                if data.n_folds > 1 && data.folds[s] != fold {
                    continue;
                }
                let mut features = table.features(data.subjects[s], k);
                q_natural[s] = match &fitted {
                    Some(model) => model.probability(&features)?,
                    None => constant,
                };
                q_k[s] = match (&fitted, target) {
                    (Some(model), Target::Shift(delta)) => {
                        if let Some(a) = features.get_mut(FEATURE_EXPOSURE) {
                            *a += delta;
                        }
                        model.probability(&features)?
                    }
                    _ => q_natural[s],
                };
            }
        }
        if tmle {
            // One weighted intercept on the logit scale: sum_s W (target - expit(logit Q + eps)) = 0.
            let mut epsilon = 0.0;
            let mut converged = false;
            let scale: f64 = active
                .iter()
                .filter_map(|&s| target_of(s).map(|_| weights[k][s]))
                .sum::<f64>()
                .max(1.0);
            for _ in 0..100 {
                let mut score = 0.0;
                let mut curvature = 0.0;
                for &s in &active {
                    let Some(t) = target_of(s) else { continue };
                    let w = weights[k][s];
                    if w == 0.0 {
                        continue;
                    }
                    let p = expit(logit(q_natural[s]) + epsilon);
                    score += w * (t - p);
                    curvature += w * p * (1.0 - p);
                }
                if score.abs() <= 1e-10 * scale {
                    converged = true;
                    break;
                }
                if curvature <= 0.0 {
                    break;
                }
                let step = (score / curvature).clamp(-5.0, 5.0);
                epsilon += step;
                if step.abs() < 1e-14 {
                    converged = true;
                    break;
                }
            }
            fluctuations.push(Fluctuation {
                arm: arm.clone(),
                interval: k + 1,
                epsilon,
                converged,
            });
            for &s in &active {
                q_k[s] = expit(logit(q_k[s]) + epsilon);
                q_natural[s] = expit(logit(q_natural[s]) + epsilon);
            }
        }
        for &s in &active {
            if let Some(t) = target_of(s) {
                residual[s] += weights[k][s] * (t - q_natural[s]);
            }
        }
        for s in 0..n_subjects {
            let subject = data.subjects[s];
            q_next[s] = if subject.event_interval.is_some_and(|e| e <= k) {
                Some(1.0)
            } else if active.contains(&s) {
                Some(q_k[s])
            } else {
                None
            };
        }
    }
    let q_1: Vec<f64> = q_next
        .iter()
        .map(|q| q.expect("every subject has a first interval"))
        .collect();
    let plug_in = q_1.iter().sum::<f64>() / n_subjects as f64;
    let correction = residual.iter().sum::<f64>() / n_subjects as f64;
    let psi = if tmle { plug_in } else { plug_in + correction };
    let influence: Vec<f64> = (0..n_subjects)
        .map(|s| q_1[s] + residual[s] - psi)
        .collect();
    Ok(Ice {
        psi,
        influence,
        fluctuations,
        reports,
        truncated,
        formed,
        uncensored,
    })
}

fn ic_summary(influence: &[f64], estimate: f64) -> InfluenceCurveSummary {
    let n = influence.len() as f64;
    let variance = influence.iter().map(|d| d * d).sum::<f64>() / (n - 1.0).max(1.0);
    let standard_error = (variance / n).sqrt();
    InfluenceCurveSummary {
        standard_error,
        lower: estimate - Z_975 * standard_error,
        upper: estimate + Z_975 * standard_error,
        level: IC_LEVEL,
    }
}

/// The doubly robust estimate on one grid.
pub(crate) fn estimate_grid(
    request: &CausalErRequest,
    dr: &DoublyRobust,
    grid: &IntervalGrid,
    population: &SegmentedPopulation,
    exposure: &ExposureModel<'_>,
    policy: &RuntimePolicy,
    events_fingerprint: &str,
) -> Result<GridEstimate> {
    let order = policy.execution.reduction();
    let metric = request.numerics.nuisance_metric;
    let tmle = request.estimator.name() == "LongitudinalTmle";
    let table = table_for(request, grid, population, exposure)?;
    let sets = admissible(request);
    let exposure_model = Model::new("exposure_density", &dr.exposure_model, &sets.history)?;
    let outcome_model = match &dr.regime {
        RegularRegime::Binned { .. } => {
            Model::new("outcome_regression", &dr.outcome_model, &sets.history).map_err(|e| {
                MantraError::Validation(format!(
                    "under a binned regime the outcome regression is fit among the rows in the bin \
and may not read the exposure: {e}"
                ))
            })?
        }
        RegularRegime::Shift { .. } => {
            let model = Model::new("outcome_regression", &dr.outcome_model, &sets.hazard)?;
            if !model
                .predictor
                .features
                .iter()
                .any(|f| f == FEATURE_EXPOSURE)
            {
                return Err(MantraError::Validation(
                    "under a shift regime the outcome regression must read `exposure`: its \
prediction at the shifted exposure is the regime's outcome"
                        .into(),
                ));
            }
            model
        }
    };
    // The analysed subjects: every row's exposure computed.
    let mut failures = excluded_failures(&table, &grid.id);
    let mut subjects = Vec::new();
    for subject in &table.subjects {
        match subject.rows.iter().find_map(|r| r.exposure.as_ref().err()) {
            None => subjects.push(subject),
            Some(reason) => failures.push(SubjectFailure {
                grid: grid.id.clone(),
                subject: subject.id.clone(),
                stage: "exposure".into(),
                reason: reason.clone(),
            }),
        }
    }
    if subjects.len() < 2 {
        return Err(MantraError::Validation(format!(
            "grid '{}' leaves {} analysable subjects; the doubly robust estimators need at least 2",
            grid.id,
            subjects.len()
        )));
    }
    let n_folds = dr.cross_fitting.as_ref().map_or(1, |c| c.folds);
    let folds: Vec<usize> = if n_folds > 1 {
        let ids: Vec<String> = subjects.iter().map(|s| s.id.clone()).collect();
        let assignment = leave_subjects_out_folds(
            &ids,
            n_folds,
            request.numerics.seed,
            events_fingerprint,
            &format!("causal_er/cross_fitting/{}", grid.id),
        );
        subjects.iter().map(|s| assignment[&s.id]).collect()
    } else {
        vec![0; subjects.len()]
    };
    let data = Data {
        subjects,
        folds,
        n_folds,
    };
    // The exposure density, per fold, and its moments at every row.
    let mut reports = Vec::new();
    let mut densities: Vec<Vec<(f64, f64)>> = data
        .subjects
        .iter()
        .map(|s| vec![(f64::NAN, f64::NAN); s.rows.len()])
        .collect();
    for fold in 0..n_folds {
        let rows: Vec<NuisanceRow> = data
            .subjects
            .iter()
            .enumerate()
            .filter(|(s, _)| n_folds == 1 || data.folds[*s] != fold)
            .flat_map(|(_, subject)| {
                (0..subject.rows.len()).filter_map(|k| {
                    let features = density_features(&table, subject, k);
                    if missing_feature(&exposure_model, &features).is_some() {
                        return None;
                    }
                    Some(NuisanceRow {
                        subject: subject.index,
                        features,
                        response: subject.rows[k]
                            .exposure
                            .as_ref()
                            .copied()
                            .expect("analysed"),
                        weight: 1.0,
                    })
                })
            })
            .collect();
        let fitted = fit(
            &exposure_model,
            &rows,
            order,
            metric,
            NUISANCE_MAX_ITERATIONS,
        )?;
        if !fitted.report.converged {
            return Err(MantraError::Numerical(format!(
                "the exposure density fit did not converge ({} after {} iterations)",
                fitted.report.stop, fitted.report.iterations
            )));
        }
        let mut report = fitted.report.clone();
        if n_folds > 1 {
            report.role = format!("exposure_density fold {fold}");
        }
        reports.push(report);
        let g = FittedModel::new(exposure_model.clone(), fitted.theta);
        for (s, subject) in data.subjects.iter().enumerate() {
            if n_folds > 1 && data.folds[s] != fold {
                continue;
            }
            for (k, slot) in densities[s].iter_mut().enumerate() {
                let features = density_features(&table, subject, k);
                *slot = density_moments(&g, &features).map_err(|e| {
                    MantraError::Numerical(format!(
                        "subject {} interval {}: the exposure density has no moments: {e}",
                        subject.id,
                        k + 1
                    ))
                })?;
            }
        }
    }
    let arms = request.arms();
    let targets: Vec<Target> = match &dr.regime {
        RegularRegime::Binned { half_width } => request
            .estimand
            .interventions
            .levels
            .iter()
            .map(|e| Target::Bin {
                lower: e - half_width,
                upper: e + half_width,
            })
            .collect(),
        RegularRegime::Shift { shifts } => shifts.iter().map(|s| Target::Shift(s.delta)).collect(),
    };
    let n = grid.intervals();
    let mut curve = Vec::new();
    let mut horizon_ic: Vec<Vec<f64>> = Vec::new();
    let mut fluctuations = Vec::new();
    let mut truncated = 0;
    let mut formed = 0;
    let mut uncensored = vec![1.0; n];
    for (arm, target) in arms.iter().zip(&targets) {
        let mut cumulative = Vec::with_capacity(n);
        let mut horizon = None;
        for m in 1..=n {
            let result = ice(
                &table,
                &data,
                dr,
                target,
                arm,
                &densities,
                &outcome_model,
                m,
                tmle,
                order,
                metric,
            )?;
            cumulative.push(result.psi);
            if m == n {
                horizon = Some(result);
            }
        }
        let result = horizon.expect("the horizon was analysed");
        let mut intervention = intervention_result(arm, &cumulative, None, None);
        intervention.influence_curve = Some(ic_summary(&result.influence, result.psi));
        curve.push(intervention);
        horizon_ic.push(result.influence);
        fluctuations.extend(result.fluctuations);
        reports.extend(result.reports);
        truncated += result.truncated;
        formed += result.formed;
        uncensored = result.uncensored;
    }
    let index = |arm: &Arm| arms.iter().position(|a| a == arm).expect("validated arm");
    let contrasts = request
        .estimand
        .contrasts
        .iter()
        .map(|c| {
            let (from, to) = (index(&c.from), index(&c.to));
            let difference = curve[to].acerc - curve[from].acerc;
            let influence: Vec<f64> = horizon_ic[to]
                .iter()
                .zip(&horizon_ic[from])
                .map(|(a, b)| a - b)
                .collect();
            ContrastResult {
                from: c.from.clone(),
                to: c.to.clone(),
                risk_difference: difference,
                mc_standard_error: None,
                interval: None,
                influence_curve: Some(ic_summary(&influence, difference)),
            }
        })
        .collect();
    let analysis = GridAnalysis {
        grid: grid.id.clone(),
        boundaries: grid.boundaries.clone(),
        table: table_summary(
            population,
            &table,
            data.subjects.len(),
            exposure.unconverged_modes(&table),
            BTreeMap::new(),
            None,
        ),
        nuisance_fits: reports,
        curve,
        contrasts,
        positivity: Vec::new(),
        regimes: Vec::new(),
        dropout_sensitivity: Vec::new(),
        doubly_robust: Some(DoublyRobustReport {
            estimator: request.estimator.name().to_string(),
            regime: match &dr.regime {
                RegularRegime::Binned { half_width } => format!(
                    "binned: each level e stands for the natural exposure restricted to \
[e - {half_width}, e + {half_width}]"
                ),
                RegularRegime::Shift { shifts } => format!(
                    "shift: every interval's exposure moved by delta, for delta in {:?}",
                    shifts.iter().map(|s| s.delta).collect::<Vec<_>>()
                ),
            },
            propensity_floor: dr.propensity_floor,
            truncations: count(formed, truncated),
            cross_fitting_folds: dr.cross_fitting.as_ref().map(|c| c.folds),
            fluctuations,
            uncensored_proportion: uncensored,
        }),
        rows: request
            .outputs
            .person_interval_rows
            .then(|| person_interval_rows(&table, false)),
    };
    Ok(GridEstimate {
        analysis,
        floors: Vec::new(),
        failures,
        trajectories: count(0, 0),
    })
}
