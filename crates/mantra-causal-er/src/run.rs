//! One causal exposure-response analysis: the point estimate on every declared grid, then the
//! declared statistical uncertainty.
//!
//! The popPK stage reuses the fit crate's own entry points: the fitted plan is
//! `mantra_fit::compile_fitted_plan`, and a bootstrap refit is `mantra_fit::fit_with_optimizer`
//! with the default trust region, started at the original estimates, the call the design crate's
//! simulation-estimation makes. Resamples are drawn and materialized by
//! `mantra_data::replication`, as a project's bootstrap view is.
//!
//! The request's `estimator` and `joint_model` choose the route (issue #338): the parametric
//! g-formula here (with its dynamic regimes, competing event and informative censoring), the
//! doubly robust estimators in `doubly_robust`, the joint-model route in `joint`. Each names
//! itself in the report, and a result of one is never an estimate of another.

use crate::censoring;
use crate::doubly_robust;
use crate::dynamic::DoseRuleExposure;
use crate::exposure::{modes_of, ExposureModel};
use crate::gcomp::{
    contrast, curves, simulate_subject, ArmSpec, Competing, FittedModel, Keys, SubjectPaths,
};
use crate::joint;
use crate::nuisance::fit::{fit, Model, NuisanceRow};
use crate::positivity;
use crate::report::*;
use crate::request::*;
use crate::table::{build, Excluded, Table};
use mantra_data::replication::{bootstrap_indices, resample_subjects};
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::rng::derive_stream_seed;
use mantra_fit::{compile_fitted_plan, fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::quantile::{quantile, QuantileType};
use mantra_types::{MantraError, ReductionOrder, Result, SemanticId};
use std::collections::{BTreeMap, BTreeSet};

/// The iteration budget of each nuisance fit.
pub const NUISANCE_MAX_ITERATIONS: usize = 200;

/// The joint-model route's estimator name.
pub const JOINT_MODEL_ESTIMATOR: &str = "JointModelGFormula";

/// What one analysis reads.
pub struct Inputs<'a> {
    pub package: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub document: &'a CanonicalEventDocument,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub events_fingerprint: String,
    /// The joint route's intervention package (issue #338): the model the fitted joint model's
    /// estimates are written into and simulated under each level. Required with `joint_model`.
    pub intervention_model: Option<&'a ModelPackage>,
}

/// The estimate on one grid, with what the bootstrap and the report read from it.
pub(crate) struct GridEstimate {
    pub analysis: GridAnalysis,
    pub floors: Vec<FloorUse>,
    pub failures: Vec<SubjectFailure>,
    pub trajectories: StageCount,
}

/// The features each role may read: a transition the previous interval's exposure and mediators
/// (a mediator is read before its interval's dose), a hazard the current interval's.
pub(crate) struct Admissible {
    pub transition: BTreeSet<String>,
    pub hazard: BTreeSet<String>,
    /// The hazard's set without the exposure: the exposure density's conditioning set.
    pub history: BTreeSet<String>,
}

pub(crate) fn admissible(request: &CausalErRequest) -> Admissible {
    let f = &request.factorization;
    let common: BTreeSet<String> = f
        .baseline
        .iter()
        .cloned()
        .chain(
            [
                FEATURE_INTERVAL,
                FEATURE_INTERVAL_START,
                FEATURE_INTERVAL_LENGTH,
            ]
            .map(String::from),
        )
        .collect();
    let mut transition = common.clone();
    transition.insert(FEATURE_EXPOSURE_LAG1.into());
    transition.extend(f.mediators.iter().map(|m| format!("{}{LAG1_SUFFIX}", m.id)));
    let mut history = common;
    history.insert(FEATURE_EXPOSURE_LAG1.into());
    history.extend(f.mediators.iter().map(|m| m.id.clone()));
    let mut hazard = history.clone();
    hazard.insert(FEATURE_EXPOSURE.into());
    Admissible {
        transition,
        hazard,
        history,
    }
}

/// The g-formula's declared models, their predictors checked against what each may read.
pub struct GFormulaModels {
    pub transitions: Vec<Model>,
    pub hazard: Model,
    pub competing_hazard: Option<Model>,
    pub censoring: Option<Model>,
}

/// The declared models of the parametric g-formula route.
pub fn models(request: &CausalErRequest) -> Result<GFormulaModels> {
    let sets = admissible(request);
    let transitions = request
        .factorization
        .mediators
        .iter()
        .map(|m| {
            Model::new(
                &format!("transition of mediator '{}'", m.id),
                m.transition.as_ref().ok_or_else(|| {
                    MantraError::Validation(format!("mediator '{}' declares no transition", m.id))
                })?,
                &sets.transition,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let hazard = Model::new(
        "hazard",
        request.factorization.hazard.as_ref().ok_or_else(|| {
            MantraError::Validation("the factorization declares no hazard".into())
        })?,
        &sets.hazard,
    )?;
    let competing_hazard = match &request.identification.competing_events {
        CompetingEventsDeclaration::NoneDefined => None,
        CompetingEventsDeclaration::CauseSpecific { hazard, .. } => {
            Some(Model::new("competing_hazard", hazard, &sets.hazard)?)
        }
    };
    let censoring = match &request.identification.censoring {
        CensoringDeclaration::InformativeModelled { model, .. } => {
            Some(Model::new("censoring", model, &sets.hazard)?)
        }
        _ => None,
    };
    Ok(GFormulaModels {
        transitions,
        hazard,
        competing_hazard,
        censoring,
    })
}

/// Rows left out of each model's fit, counted by reason.
pub(crate) type ExcludedRows = BTreeMap<String, BTreeMap<String, usize>>;

struct Rows {
    transitions: Vec<Vec<NuisanceRow>>,
    hazard: Vec<NuisanceRow>,
    competing: Vec<NuisanceRow>,
    excluded: ExcludedRows,
}

pub(crate) fn missing_feature(model: &Model, features: &BTreeMap<String, f64>) -> Option<String> {
    model
        .predictor
        .features
        .iter()
        .find(|f| !features.contains_key(*f))
        .map(|f| format!("missing_{f}"))
}

/// The rows each model is fit to, and the rows left out of each by reason. Under a competing
/// event the cause-specific hazards are conditional in the declared order: the hazard decided
/// second is fit to the rows the first did not end.
fn nuisance_rows(table: &Table, models: &GFormulaModels, order: WithinIntervalOrder) -> Rows {
    let mut excluded = ExcludedRows::new();
    let mut transitions = vec![Vec::new(); models.transitions.len()];
    let mut hazard = Vec::new();
    let mut competing = Vec::new();
    for subject in &table.subjects {
        for (k, row) in subject.rows.iter().enumerate() {
            let features = table.features(subject, k);
            let mut exclude = |role: &str, reason: String| {
                *excluded
                    .entry(role.to_string())
                    .or_default()
                    .entry(reason)
                    .or_default() += 1
            };
            let primary_at_risk = match order {
                WithinIntervalOrder::CompetingFirst => !row.event.is_competing(),
                WithinIntervalOrder::PrimaryFirst => true,
            };
            if primary_at_risk {
                match missing_feature(&models.hazard, &features) {
                    None => hazard.push(NuisanceRow {
                        subject: subject.index,
                        features: features.clone(),
                        response: f64::from(u8::from(row.event.is_primary())),
                        weight: row.weight,
                    }),
                    Some(reason) => exclude(&models.hazard.role, reason),
                }
            }
            if let Some(model) = &models.competing_hazard {
                let competing_at_risk = match order {
                    WithinIntervalOrder::CompetingFirst => true,
                    WithinIntervalOrder::PrimaryFirst => !row.event.is_primary(),
                };
                if competing_at_risk {
                    match missing_feature(model, &features) {
                        None => competing.push(NuisanceRow {
                            subject: subject.index,
                            features: features.clone(),
                            response: f64::from(u8::from(row.event.is_competing())),
                            weight: row.weight,
                        }),
                        Some(reason) => exclude(&model.role, reason),
                    }
                }
            }
            if k == 0 {
                continue;
            }
            for (j, model) in models.transitions.iter().enumerate() {
                let reason = match row.mediators[j] {
                    None => Some(format!("missing_{}", table.mediators[j])),
                    Some(_) => missing_feature(model, &features),
                };
                match (reason, row.mediators[j]) {
                    (None, Some(value)) => transitions[j].push(NuisanceRow {
                        subject: subject.index,
                        features: features.clone(),
                        response: value,
                        weight: row.weight,
                    }),
                    (reason, _) => {
                        exclude(
                            &model.role,
                            reason.unwrap_or_else(|| "missing_response".into()),
                        );
                    }
                }
            }
        }
    }
    Rows {
        transitions,
        hazard,
        competing,
        excluded,
    }
}

pub(crate) fn count(requested: usize, failed: usize) -> StageCount {
    StageCount {
        requested,
        succeeded: requested - failed,
        failed,
    }
}

fn fit_hazard(
    model: Model,
    rows: &[NuisanceRow],
    grid: &str,
    request: &CausalErRequest,
    order: ReductionOrder,
    reports: &mut Vec<NuisanceFitReport>,
) -> Result<FittedModel> {
    let events = rows.iter().filter(|r| r.response == 1.0).count();
    if events == 0 || events == rows.len() {
        return Err(MantraError::Validation(format!(
            "the {}'s {} rows on grid '{grid}' hold {events} events: with no {} its \
maximum-likelihood estimate does not exist",
            model.role,
            rows.len(),
            if events == 0 {
                "event"
            } else {
                "interval without one"
            }
        )));
    }
    let fitted = fit(
        &model,
        rows,
        order,
        request.numerics.nuisance_metric,
        NUISANCE_MAX_ITERATIONS,
    )?;
    reports.push(fitted.report.clone());
    Ok(FittedModel::new(model, fitted.theta))
}

/// The declared models fit to `table`'s rows (its weights as they stand).
struct FittedGFormula {
    transitions: Vec<FittedModel>,
    hazard: FittedModel,
    competing: Option<Competing>,
    reports: Vec<NuisanceFitReport>,
    excluded: ExcludedRows,
}

fn fit_gformula(
    request: &CausalErRequest,
    table: &Table,
    grid: &IntervalGrid,
    order: ReductionOrder,
) -> Result<FittedGFormula> {
    let models = models(request)?;
    let (within, estimand) = match &request.identification.competing_events {
        CompetingEventsDeclaration::NoneDefined => (WithinIntervalOrder::CompetingFirst, None),
        CompetingEventsDeclaration::CauseSpecific {
            order, estimand, ..
        } => (*order, Some(*estimand)),
    };
    let rows = nuisance_rows(table, &models, within);
    let mut transitions = Vec::new();
    let mut reports = Vec::new();
    for (model, rows) in models.transitions.into_iter().zip(&rows.transitions) {
        let fitted = fit(
            &model,
            rows,
            order,
            request.numerics.nuisance_metric,
            NUISANCE_MAX_ITERATIONS,
        )?;
        reports.push(fitted.report.clone());
        transitions.push(FittedModel::new(model, fitted.theta));
    }
    let hazard = fit_hazard(
        models.hazard,
        &rows.hazard,
        &grid.id,
        request,
        order,
        &mut reports,
    )?;
    let competing = match (models.competing_hazard, estimand) {
        (Some(model), Some(estimand)) => Some(Competing {
            hazard: fit_hazard(
                model,
                &rows.competing,
                &grid.id,
                request,
                order,
                &mut reports,
            )?,
            order: within,
            estimand,
        }),
        _ => None,
    };
    if let Some(report) = reports.iter().find(|r| !r.converged) {
        return Err(MantraError::Numerical(format!(
            "the {} fit did not converge ({} after {} iterations; gradient norm {:e}, estimates {:?})",
            report.role, report.stop, report.iterations, report.gradient_norm, report.estimates
        )));
    }
    Ok(FittedGFormula {
        transitions,
        hazard,
        competing,
        reports,
        excluded: rows.excluded,
    })
}

/// The arms simulated, in `request.arms()` order.
fn arm_specs<'a>(
    request: &'a CausalErRequest,
    table: &Table,
    dose_exposure: &'a Option<DoseRuleExposure<'a>>,
) -> Result<Vec<ArmSpec<'a>>> {
    request
        .arms()
        .iter()
        .map(|arm| match arm {
            Arm::Level(level) => Ok(ArmSpec::Constant(*level)),
            Arm::Regime(id) => {
                let regime = request
                    .estimand
                    .interventions
                    .regimes
                    .iter()
                    .find(|r| r.id() == id)
                    .ok_or_else(|| {
                        MantraError::Validation(format!("regime '{id}' is not declared"))
                    })?;
                let mediator_index = table
                    .mediators
                    .iter()
                    .position(|m| m == regime.mediator())
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "regime '{id}' reads '{}', which is not a declared mediator",
                            regime.mediator()
                        ))
                    })?;
                Ok(match regime {
                    Regime::ExposureRule { .. } => ArmSpec::ExposureRule {
                        regime,
                        mediator_index,
                    },
                    Regime::DoseRule { .. } => ArmSpec::DoseRule {
                        regime,
                        mediator_index,
                        exposure: dose_exposure.as_ref().ok_or_else(|| {
                            MantraError::Validation(
                                "a dose rule needs the fitted popPK plan to integrate exposure"
                                    .into(),
                            )
                        })?,
                    },
                })
            }
        })
        .collect()
}

/// The simulated curves and contrasts of one table under one set of fitted models.
struct Simulated {
    paths: Vec<SubjectPaths>,
    curve: Vec<InterventionResult>,
    contrasts: Vec<ContrastResult>,
    failures: Vec<SubjectFailure>,
    target: usize,
}

fn simulate(
    request: &CausalErRequest,
    table: &Table,
    grid: &IntervalGrid,
    fitted: &FittedGFormula,
    arms: &[ArmSpec<'_>],
    keys: &Keys,
    order: ReductionOrder,
) -> Result<Simulated> {
    let mut failures = Vec::new();
    let mut target = Vec::new();
    for subject in &table.subjects {
        if subject.rows[0].mediators.iter().all(Option::is_some) {
            target.push(subject);
        } else {
            failures.push(SubjectFailure {
                grid: grid.id.clone(),
                subject: subject.id.clone(),
                stage: "initial_mediator".into(),
                reason: "a mediator has no value in the first interval".into(),
            });
        }
    }
    let draws = request.numerics.draws_per_subject;
    let simulated = mantra_exec::map(mantra_exec::Axis::Subject, &target, |subject| {
        simulate_subject(
            table,
            subject,
            arms,
            &fitted.transitions,
            &fitted.hazard,
            fitted.competing.as_ref(),
            draws,
            keys,
        )
    });
    let mut paths: Vec<SubjectPaths> = Vec::new();
    for (subject, outcome) in target.iter().zip(simulated) {
        match outcome {
            Ok(p) => paths.push(p),
            Err(error) => failures.push(SubjectFailure {
                grid: grid.id.clone(),
                subject: subject.id.clone(),
                stage: "trajectory".into(),
                reason: error.to_string(),
            }),
        }
    }
    if paths.is_empty() {
        return Err(MantraError::Numerical(format!(
            "no subject of grid '{}' could be simulated",
            grid.id
        )));
    }
    let n = grid.intervals();
    let arm_ids = request.arms();
    let level_curves = curves(&paths, arms.len(), n, order);
    let curve = arm_ids
        .iter()
        .zip(&level_curves)
        .map(|(arm, c)| {
            intervention_result(
                arm,
                &c.cumulative_risk,
                c.competing_incidence.clone(),
                c.mc_standard_error,
            )
        })
        .collect();
    let index = |arm: &Arm| {
        arm_ids
            .iter()
            .position(|a| a == arm)
            .expect("validated arm")
    };
    let contrasts = request
        .estimand
        .contrasts
        .iter()
        .map(|c| {
            let (difference, se) = contrast(&paths, index(&c.from), index(&c.to), n, order);
            ContrastResult {
                from: c.from.clone(),
                to: c.to.clone(),
                risk_difference: difference,
                mc_standard_error: se,
                interval: None,
                influence_curve: None,
            }
        })
        .collect();
    Ok(Simulated {
        paths,
        curve,
        contrasts,
        failures,
        target: target.len(),
    })
}

/// An arm's result from its cumulative risk by interval. Event-free survival: under a competing
/// event, both incidences leave it.
pub(crate) fn intervention_result(
    arm: &Arm,
    cumulative_risk: &[f64],
    competing_incidence: Option<Vec<f64>>,
    mc_standard_error: Option<f64>,
) -> InterventionResult {
    let n = cumulative_risk.len();
    let survival: Vec<f64> = (0..n)
        .map(|k| 1.0 - cumulative_risk[k] - competing_incidence.as_ref().map_or(0.0, |ci| ci[k]))
        .collect();
    let hazard = (0..n)
        .map(|k| {
            let before = if k == 0 { 1.0 } else { survival[k - 1] };
            if before > 0.0 {
                (before - survival[k]) / before
            } else {
                f64::NAN
            }
        })
        .collect();
    InterventionResult {
        level: match arm {
            Arm::Level(l) => Some(*l),
            Arm::Regime(_) => None,
        },
        regime: match arm {
            Arm::Level(_) => None,
            Arm::Regime(id) => Some(id.clone()),
        },
        hazard,
        acerc: cumulative_risk[n - 1],
        cumulative_risk: cumulative_risk.to_vec(),
        survival,
        competing_cumulative_incidence: competing_incidence,
        mc_standard_error,
        interval: None,
        cumulative_risk_band: None,
        influence_curve: None,
    }
}

/// The person-interval rows of the report.
pub(crate) fn person_interval_rows(table: &Table, weighted: bool) -> Vec<PersonIntervalRow> {
    table
        .subjects
        .iter()
        .flat_map(|s| {
            s.rows.iter().map(move |row| PersonIntervalRow {
                subject: s.id.clone(),
                interval: row.interval,
                start: row.start,
                end: row.end,
                event: row.event.is_primary(),
                competing_event: row.event.is_competing(),
                censoring_weight: weighted.then_some(row.weight),
                exposure: row.exposure.as_ref().ok().copied(),
                exposure_failure: row.exposure.as_ref().err().cloned(),
                mediators: table
                    .mediators
                    .iter()
                    .cloned()
                    .zip(row.mediators.iter().copied())
                    .collect(),
                baseline: s.baseline.clone(),
            })
        })
        .collect()
}

pub(crate) fn table_summary(
    population: &SegmentedPopulation,
    table: &Table,
    analysed: usize,
    unconverged_modes: usize,
    excluded_rows: ExcludedRows,
    censoring_weights: Option<WeightSummary>,
) -> TableSummary {
    let exposure_rows = table.rows();
    let exposure_failed = table
        .subjects
        .iter()
        .flat_map(|s| &s.rows)
        .filter(|r| r.exposure.is_err())
        .count();
    TableSummary {
        subjects: count(population.subjects.len(), table.excluded.len()),
        analysed_subjects: analysed,
        rows: table.rows(),
        events: table
            .subjects
            .iter()
            .filter(|s| s.event_interval.is_some())
            .count(),
        competing_events: table
            .subjects
            .iter()
            .filter(|s| s.competing_interval.is_some())
            .count(),
        censored_subjects: table.subjects.iter().filter(|s| s.censored).count(),
        censoring_weights,
        exposure_imputation: count(exposure_rows, exposure_failed),
        unconverged_modes,
        excluded_rows,
    }
}

pub(crate) fn excluded_failures(table: &Table, grid: &str) -> Vec<SubjectFailure> {
    table
        .excluded
        .iter()
        .map(
            |Excluded {
                 subject,
                 stage,
                 reason,
             }| SubjectFailure {
                grid: grid.to_string(),
                subject: subject.clone(),
                stage: stage.clone(),
                reason: reason.clone(),
            },
        )
        .collect()
}

/// Builds the grid's table and refuses what the declarations do not cover.
pub(crate) fn table_for(
    request: &CausalErRequest,
    grid: &IntervalGrid,
    population: &SegmentedPopulation,
    exposure: &ExposureModel<'_>,
) -> Result<Table> {
    let mut table = build(population, request, grid);
    if matches!(
        request.identification.censoring,
        CensoringDeclaration::NoneExpected
    ) {
        if let Some(subject) = table.subjects.iter().find(|s| s.censored) {
            return Err(MantraError::Validation(format!(
                "subject {} is followed to {} of grid '{}' without an event, but the request declares \
no censoring (censoring: none_expected)",
                subject.id,
                subject.rows.last().map_or(0.0, |r| r.end),
                grid.id
            )));
        }
    }
    exposure.fill(population, &mut table);
    Ok(table)
}

/// The parametric g-formula's estimate on one grid from an exposure model.
fn estimate_grid(
    request: &CausalErRequest,
    grid: &IntervalGrid,
    population: &SegmentedPopulation,
    exposure: &ExposureModel<'_>,
    policy: &RuntimePolicy,
    run_id: Option<String>,
) -> Result<GridEstimate> {
    let order = policy.execution.reduction();
    let mut table = table_for(request, grid, population, exposure)?;
    let models = models(request)?;
    // Informative censoring: the dropout model, then every row's stabilized weight.
    let mut censoring_fit = None;
    let mut weights = None;
    let mut dropout_shifts: Vec<f64> = Vec::new();
    if let Some(model) = &models.censoring {
        let (rows, _) = censoring::rows(&table, model);
        let fitted = censoring::fit_model(model, &rows, order, request.numerics.nuisance_metric)?;
        if !fitted.report.converged {
            return Err(MantraError::Numerical(format!(
                "the censoring fit did not converge ({} after {} iterations)",
                fitted.report.stop, fitted.report.iterations
            )));
        }
        let fitted_model = FittedModel::new(model.clone(), fitted.theta);
        weights = Some(censoring::weigh(&mut table, &fitted_model, 0.0)?);
        if let CensoringDeclaration::InformativeModelled {
            dropout_sensitivity: Some(sensitivity),
            ..
        } = &request.identification.censoring
        {
            dropout_shifts = sensitivity.log_odds_shifts.clone();
        }
        censoring_fit = Some((fitted_model, fitted.report));
    }
    let mut fitted = fit_gformula(request, &table, grid, order)?;
    if let Some((_, report)) = &censoring_fit {
        fitted.reports.insert(0, report.clone());
    }
    let dose_exposure = request
        .estimand
        .interventions
        .regimes
        .iter()
        .any(|r| matches!(r, Regime::DoseRule { .. }))
        .then(|| DoseRuleExposure {
            plan: exposure.plan,
            policy,
            endpoint: exposure.endpoint.clone(),
            endpoint_index: exposure.endpoint_index(),
            modes: exposure.modes(),
            population,
            grid: grid.clone(),
            mediator_series: request
                .factorization
                .mediators
                .iter()
                .map(|m| m.series.clone())
                .collect(),
        });
    let arms = arm_specs(request, &table, &dose_exposure)?;
    let keys = Keys {
        seed: request.numerics.seed,
        run_id,
        purpose: format!("causal_er/mediator_history/{}", grid.id),
    };
    let simulated = simulate(request, &table, grid, &fitted, &arms, &keys, order)?;
    let n = grid.intervals();
    let draws = request.numerics.draws_per_subject;
    let arm_ids = request.arms();
    let positivity = positivity::diagnose(&table, &simulated.paths, &arm_ids, &request.positivity);
    let regimes = arm_ids
        .iter()
        .enumerate()
        .filter_map(|(l, arm)| match arm {
            Arm::Level(_) => None,
            Arm::Regime(id) => {
                let subject_draws = (simulated.paths.len() * draws) as f64;
                Some(RegimeSummary {
                    regime: id.clone(),
                    rule_fired: (0..n)
                        .map(|i| {
                            simulated.paths.iter().map(|p| p.fired[l][i]).sum::<usize>() as f64
                                / subject_draws
                        })
                        .collect(),
                    mean_assigned_exposure: (0..n)
                        .map(|i| {
                            simulated
                                .paths
                                .iter()
                                .flat_map(|p| p.assigned_exposure[l][i].iter())
                                .sum::<f64>()
                                / subject_draws
                        })
                        .collect(),
                    exposure_integrals: count(
                        simulated.paths.iter().map(|p| p.exposure_integrals).sum(),
                        0,
                    ),
                })
            }
        })
        .collect();
    let floors = fitted
        .transitions
        .iter()
        .enumerate()
        .filter_map(|(j, t)| {
            t.model.floor.map(|floor| FloorUse {
                grid: grid.id.clone(),
                mediator: table.mediators[j].clone(),
                floor,
                floored_draws: simulated.paths.iter().map(|p| p.floored[j]).sum(),
                total_draws: simulated.paths.len() * draws * arms.len() * n.saturating_sub(1),
            })
        })
        .collect();
    // The dropout tipping point: every declared shift re-weighs, refits and re-simulates.
    let mut dropout_sensitivity = Vec::new();
    if let Some((censoring_model, _)) = &censoring_fit {
        for delta in dropout_shifts {
            let mut shifted = table.clone();
            let weights = censoring::weigh(&mut shifted, censoring_model, delta)?;
            let refit = fit_gformula(request, &shifted, grid, order)?;
            let sim = simulate(request, &shifted, grid, &refit, &arms, &keys, order)?;
            dropout_sensitivity.push(DropoutSensitivityResult {
                log_odds_shift: delta,
                acerc: arm_ids
                    .iter()
                    .cloned()
                    .zip(sim.curve.iter().map(|c| c.acerc))
                    .collect(),
                contrasts: sim
                    .contrasts
                    .iter()
                    .zip(&simulated.contrasts)
                    .map(|(s, base)| ContrastShift {
                        from: s.from.clone(),
                        to: s.to.clone(),
                        shift: s.risk_difference - base.risk_difference,
                    })
                    .collect(),
                weights,
            });
        }
    }
    let mut failures = excluded_failures(&table, &grid.id);
    failures.extend(simulated.failures.iter().cloned());
    let trajectory_failures = simulated
        .failures
        .iter()
        .filter(|f| f.stage == "trajectory")
        .count();
    let analysis = GridAnalysis {
        grid: grid.id.clone(),
        boundaries: grid.boundaries.clone(),
        table: table_summary(
            population,
            &table,
            simulated.paths.len(),
            exposure.unconverged_modes(&table),
            fitted.excluded,
            weights,
        ),
        nuisance_fits: fitted.reports,
        curve: simulated.curve,
        contrasts: simulated.contrasts,
        positivity,
        regimes,
        dropout_sensitivity,
        doubly_robust: None,
        rows: request
            .outputs
            .person_interval_rows
            .then(|| person_interval_rows(&table, censoring_fit.is_some())),
    };
    Ok(GridEstimate {
        analysis,
        floors,
        failures,
        trajectories: count(simulated.target, trajectory_failures),
    })
}

/// The estimate on every grid, from a fitted popPK plan and its conditional modes, by the
/// declared route.
#[allow(clippy::too_many_arguments)]
fn estimate(
    inputs: &Inputs<'_>,
    request: &CausalErRequest,
    population: &SegmentedPopulation,
    plan: &ExecutableModelPlan,
    fitted_model: &mantra_model::ScientificModel,
    modes: BTreeMap<String, (Vec<f64>, bool)>,
    policy: &RuntimePolicy,
    run_id: Option<String>,
) -> Result<Vec<GridEstimate>> {
    let exposure = ExposureModel::new(plan, policy, &request.exposure.endpoint, modes)?;
    request
        .estimand
        .grids
        .iter()
        .map(|grid| match (&request.estimator, &request.joint_model) {
            (Estimator::ParametricGFormula, None) => {
                estimate_grid(request, grid, population, &exposure, policy, run_id.clone())
            }
            (Estimator::ParametricGFormula, Some(route)) => joint::estimate_grid(
                request,
                route,
                grid,
                population,
                &exposure,
                inputs.intervention_model.ok_or_else(|| {
                    MantraError::Validation(
                        "the request declares the joint-model route, but no intervention package \
was given"
                            .into(),
                    )
                })?,
                fitted_model,
                policy,
                run_id.clone(),
            ),
            (Estimator::LongitudinalAipw(dr) | Estimator::LongitudinalTmle(dr), None) => {
                doubly_robust::estimate_grid(
                    request,
                    dr,
                    grid,
                    population,
                    &exposure,
                    policy,
                    &inputs.events_fingerprint,
                )
            }
            (Estimator::LongitudinalAipw(_) | Estimator::LongitudinalTmle(_), Some(_)) => {
                Err(MantraError::Unsupported(format!(
                    "the {} estimator is not provided under the joint-model route",
                    request.estimator.name()
                )))
            }
        })
        .collect()
}

/// One bootstrap replicate's horizon values per grid: arms' `psi`, their cumulative risk by
/// interval, and the contrasts.
struct Replicate {
    grids: Vec<ReplicateGrid>,
}

struct ReplicateGrid {
    acerc: Vec<f64>,
    cumulative_risk: Vec<Vec<f64>>,
    contrasts: Vec<f64>,
}

fn stream_seed(request: &CausalErRequest, replicate: usize, purpose: &str) -> u64 {
    let bytes = derive_stream_seed(
        request.numerics.seed,
        request.numerics.run_id.as_deref(),
        replicate,
        "__population__",
        purpose,
    );
    u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"))
}

/// The resample of replicate `b`: within each stratum (the subjects sharing a value of the
/// declared baseline covariate, in id order), as many draws as the stratum holds.
fn resample(
    inputs: &Inputs<'_>,
    request: &CausalErRequest,
    boot: &SubjectBootstrap,
    b: usize,
) -> Result<(CanonicalEventDocument, BTreeMap<String, String>)> {
    let mut strata: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for subject in &inputs.population.subjects {
        let key = match &boot.strata {
            None => String::new(),
            Some(covariate) => resolve_subject_covariates(subject)
                .get(&SemanticId(covariate.clone()))
                .map(|v| format!("{v:?}"))
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "subject {} has no value of the bootstrap strata '{covariate}'",
                        subject.subject.0
                    ))
                })?,
        };
        strata
            .entry(key)
            .or_default()
            .push(subject.subject.0.clone());
    }
    let mut draws = Vec::new();
    let mut occurrence: BTreeMap<String, usize> = BTreeMap::new();
    let mut source_of = BTreeMap::new();
    for (key, subjects) in &strata {
        let seed = stream_seed(request, b, &format!("causal_er/bootstrap/{key}"));
        for index in bootstrap_indices(subjects.len(), seed, subjects.len()) {
            let source = &subjects[index];
            let k = occurrence.entry(source.clone()).or_default();
            *k += 1;
            let id = format!("{source}#{k}");
            source_of.insert(id.clone(), source.clone());
            draws.push((source.clone(), id));
        }
    }
    Ok((resample_subjects(inputs.document, &draws)?, source_of))
}

/// One replicate: resample, refit what the request declares, re-estimate.
fn replicate(
    inputs: &Inputs<'_>,
    request: &CausalErRequest,
    boot: &SubjectBootstrap,
    plan: &ExecutableModelPlan,
    b: usize,
) -> std::result::Result<Replicate, ReplicateFailure> {
    let fail = |stage: &str, error: MantraError| ReplicateFailure {
        replicate: b,
        stage: stage.into(),
        reason: error.to_string(),
    };
    let (document, source_of) =
        resample(inputs, request, boot, b).map_err(|e| fail("resample", e))?;
    let population = compile_event_document(&document).map_err(|e| fail("resample", e))?;
    let run_id = Some(format!(
        "{}/bootstrap/{b}",
        request.numerics.run_id.as_deref().unwrap_or("causal_er")
    ));
    let estimates = match boot.pop_pk {
        PopPkTreatment::Refit => {
            let (_, _, start) = compile_fitted_plan(inputs.package, inputs.fit, &population)
                .map_err(|e| fail("pop_pk_fit", e))?;
            let refit = fit_with_optimizer(
                OptimizerKind::Rtr,
                &start,
                &population,
                inputs.policy,
                &FitConfig::default(),
            )
            .map_err(|e| fail("pop_pk_fit", e))?;
            if !refit.converged {
                return Err(fail(
                    "pop_pk_fit",
                    MantraError::Numerical("the popPK refit did not converge".into()),
                ));
            }
            let (_, _, fitted) = compile_fitted_plan(inputs.package, &refit, &population)
                .map_err(|e| fail("pop_pk_fit", e))?;
            estimate(
                inputs,
                request,
                &population,
                &fitted,
                &refit.model,
                modes_of(&refit.population_evaluation),
                inputs.policy,
                run_id,
            )
        }
        PopPkTreatment::FixedImputation => {
            let original = modes_of(&inputs.fit.population_evaluation);
            let modes = source_of
                .iter()
                .filter_map(|(id, source)| original.get(source).map(|m| (id.clone(), m.clone())))
                .collect();
            estimate(
                inputs,
                request,
                &population,
                plan,
                &inputs.fit.model,
                modes,
                inputs.policy,
                run_id,
            )
        }
    }
    .map_err(|e| fail("estimate", e))?;
    Ok(Replicate {
        grids: estimates
            .iter()
            .map(|g| {
                let a = &g.analysis;
                ReplicateGrid {
                    acerc: a.curve.iter().map(|c| c.acerc).collect(),
                    cumulative_risk: a.curve.iter().map(|c| c.cumulative_risk.clone()).collect(),
                    contrasts: a.contrasts.iter().map(|c| c.risk_difference).collect(),
                }
            })
            .collect(),
    })
}

fn interval(values: &[f64], level: f64) -> UncertaintyInterval {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt();
    let tail = (1.0 - level) / 2.0;
    UncertaintyInterval {
        lower: quantile(values, tail, QuantileType::Type7)
            .0
            .unwrap_or(f64::NAN),
        upper: quantile(values, 1.0 - tail, QuantileType::Type7)
            .0
            .unwrap_or(f64::NAN),
        standard_error: sd,
        replicates: values.len(),
    }
}

/// The identifying functional's description by route.
fn identifying_functional(request: &CausalErRequest) -> Result<IdentifyingFunctional> {
    let dynamic = !matches!(
        request.estimand.interventions.kind,
        InterventionKind::ConstantStatic
    );
    let competing = matches!(
        request.identification.competing_events,
        CompetingEventsDeclaration::CauseSpecific { .. }
    );
    let (name, formula, factorization, scope): (&str, String, Vec<FactorDescription>, String) =
        match (&request.estimator, &request.joint_model) {
            (Estimator::ParametricGFormula, None) => {
                let models = models(request)?;
                let factorization = models
                    .censoring
                    .iter()
                    .chain(&models.transitions)
                    .chain(std::iter::once(&models.hazard))
                    .chain(models.competing_hazard.iter())
                    .map(describe)
                    .collect();
                let name = if competing {
                    COMPETING_FUNCTIONAL_NAME
                } else if dynamic {
                    DYNAMIC_FUNCTIONAL_NAME
                } else {
                    FUNCTIONAL_NAME
                };
                let mut formula = String::from(
                    "psi(g) = E_{L, B^g}[1 - prod_{i=1..n} (1 - q_i(a_i^g, B_i^g, L))], B^g drawn \
from the declared transitions with every interval's exposure a_i^g set by the arm g",
                );
                if dynamic {
                    formula.push_str(
                        "; under a dynamic regime a_i^g is the rule read on the interval's drawn \
mediators (a dose rule's exposure is the popPK model's over the assigned doses)",
                    );
                }
                if competing {
                    formula.push_str(
                        "; under a competing event the primary cumulative incidence is \
sum_i S_{i-1} P(primary in i | no competing first, in the declared order), with S the \
event-free survival of both causes (total_effect) or of the primary alone (controlled_direct_effect, \
the competing hazard set to zero)",
                    );
                }
                (
                    name,
                    formula,
                    factorization,
                    "discrete time on the declared grids; no continuous-time causal validity is \
claimed"
                        .into(),
                )
            }
            (Estimator::ParametricGFormula, Some(route)) => (
                JOINT_FUNCTIONAL_NAME,
                format!(
                    "psi(e) = E_L E_eta[1 - exp(-int_0^T h(t; e, eta, L) dt)], the fitted joint \
model's hazard on endpoint '{}' integrated along its solve with the exposure covariate '{}' \
held at e and the random effects eta drawn from the fitted covariance",
                    route.event_endpoint.0, route.exposure_covariate
                ),
                vec![FactorDescription {
                    role: "joint model".into(),
                    family: "fitted population model".into(),
                    reads: vec![route.exposure_covariate.clone()],
                }],
                "continuous time: the hazard is integrated along the solve; the grids only \
choose where the cumulative risk is read, under the declared continuous-time assumptions"
                    .into(),
            ),
            (Estimator::LongitudinalAipw(dr) | Estimator::LongitudinalTmle(dr), _) => (
                REGULAR_REGIME_FUNCTIONAL_NAME,
                match &dr.regime {
                    RegularRegime::Binned { half_width } => format!(
                        "psi(e) = E[Y^{{d_e}}] for the stochastic intervention d_e drawing each \
interval's exposure from its natural law restricted to [e - {half_width}, e + {half_width}]: \
the iterated conditional expectation of the event by the horizon"
                    ),
                    RegularRegime::Shift { .. } => String::from(
                        "psi(delta) = E[Y^{d_delta}] for the modified treatment policy \
d_delta(a, h) = a + delta at every interval: the iterated conditional expectation of the event \
by the horizon",
                    ),
                },
                vec![
                    FactorDescription {
                        role: "exposure_density".into(),
                        family: family_kind(&dr.exposure_model.family),
                        reads: Vec::new(),
                    },
                    FactorDescription {
                        role: "outcome_regression".into(),
                        family: family_kind(&dr.outcome_model.family),
                        reads: Vec::new(),
                    },
                ],
                "discrete time on the declared grids; a regular estimand (a binned or shifted \
exposure), never a constant level of a continuous exposure"
                    .into(),
            ),
        };
    Ok(IdentifyingFunctional {
        name: name.into(),
        formula,
        factorization,
        declarations: request.identification.clone(),
        status: "identified under the declared assumptions; none was verified from the data".into(),
        scope,
    })
}

fn family_kind(family: &NuisanceFamily) -> String {
    serde_json::to_value(family)
        .ok()
        .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(String::from))
        .unwrap_or_default()
}

fn describe(m: &Model) -> FactorDescription {
    FactorDescription {
        role: m.role.clone(),
        family: family_kind(&m.family.family),
        reads: m.predictor.features.iter().cloned().collect(),
    }
}

/// Runs the analysis `request` declares.
pub fn run(inputs: &Inputs<'_>, request: &CausalErRequest) -> Result<CausalErReport> {
    request.validate()?;
    let (source_model_hash, fitted_model_hash, plan) =
        compile_fitted_plan(inputs.package, inputs.fit, inputs.population)?;
    if plan.occasion_block.is_some() {
        return Err(MantraError::Unsupported(
            "causal-er reads exposure from single-level plans only; this plan declares an occasion \
level"
                .into(),
        ));
    }
    let intervention_model_hash =
        match (&request.joint_model, inputs.intervention_model) {
            (Some(_), Some(package)) => Some(package.semantic_hash()?),
            (Some(_), None) => return Err(MantraError::Validation(
                "the request declares the joint-model route, but no intervention package was given"
                    .into(),
            )),
            (None, _) => None,
        };
    let estimates = estimate(
        inputs,
        request,
        inputs.population,
        &plan,
        &inputs.fit.model,
        modes_of(&inputs.fit.population_evaluation),
        inputs.policy,
        request.numerics.run_id.clone(),
    )?;
    let mut grids: Vec<GridAnalysis> = estimates.iter().map(|g| g.analysis.clone()).collect();
    let statistical_uncertainty = match &request.uncertainty {
        UncertaintyRequest::None => StatisticalUncertainty::None,
        UncertaintyRequest::SubjectBootstrap(boot) => {
            let outcomes = mantra_exec::map_outer(
                mantra_exec::Axis::Replicate,
                inputs.policy.num_threads,
                boot.replicates,
                |b| replicate(inputs, request, boot, &plan, b),
            )?;
            let mut done = Vec::new();
            let mut failed = Vec::new();
            for outcome in outcomes {
                match outcome {
                    Ok(r) => done.push(r),
                    Err(f) => failed.push(f),
                }
            }
            if done.len() >= 2 {
                for (g, grid) in grids.iter_mut().enumerate() {
                    for (l, level) in grid.curve.iter_mut().enumerate() {
                        let values: Vec<f64> = done.iter().map(|r| r.grids[g].acerc[l]).collect();
                        level.interval = Some(interval(&values, boot.level));
                        let n = level.cumulative_risk.len();
                        level.cumulative_risk_band = Some(
                            (0..n)
                                .map(|k| {
                                    let v: Vec<f64> = done
                                        .iter()
                                        .map(|r| r.grids[g].cumulative_risk[l][k])
                                        .collect();
                                    interval(&v, boot.level)
                                })
                                .collect(),
                        );
                    }
                    for (c, contrast) in grid.contrasts.iter_mut().enumerate() {
                        let values: Vec<f64> =
                            done.iter().map(|r| r.grids[g].contrasts[c]).collect();
                        contrast.interval = Some(interval(&values, boot.level));
                    }
                }
            }
            let mut refit_stages = Vec::new();
            if boot.pop_pk == PopPkTreatment::Refit {
                refit_stages.extend(["pop_pk_fit".to_string(), "exposure_imputation".to_string()]);
            }
            match &request.estimator {
                Estimator::ParametricGFormula if request.joint_model.is_some() => {
                    refit_stages.push("latent_effect_simulation".into());
                }
                Estimator::ParametricGFormula => {
                    if matches!(
                        request.identification.censoring,
                        CensoringDeclaration::InformativeModelled { .. }
                    ) {
                        refit_stages.push("censoring_weights".into());
                    }
                    refit_stages.push("nuisance_fits".into());
                    refit_stages.push("g_computation".into());
                }
                Estimator::LongitudinalAipw(_) | Estimator::LongitudinalTmle(_) => {
                    refit_stages.push("exposure_density".into());
                    refit_stages.push("sequential_regressions".into());
                }
            }
            StatisticalUncertainty::SubjectBootstrap(BootstrapSummary {
                resampling_unit: "subject".into(),
                strata: boot.strata.clone(),
                refit_stages,
                propagates_pop_pk: boot.pop_pk == PopPkTreatment::Refit,
                level: boot.level,
                interval: "percentile (type 7) over the successful replicates".into(),
                replicates: count(boot.replicates, failed.len()),
                failed,
            })
        }
    };
    let primary = &grids[0];
    let grid_sensitivity = grids[1..]
        .iter()
        .map(|g| GridSensitivity {
            grid: g.grid.clone(),
            horizon: *g.boundaries.last().expect("a grid has boundaries"),
            acerc_shift: g
                .curve
                .iter()
                .zip(&primary.curve)
                .filter_map(|(a, p)| a.level.map(|level| (level, a.acerc - p.acerc)))
                .collect(),
            regime_acerc_shift: g
                .curve
                .iter()
                .zip(&primary.curve)
                .filter_map(|(a, p)| a.regime.clone().map(|id| (id, a.acerc - p.acerc)))
                .collect(),
            contrast_shift: g
                .contrasts
                .iter()
                .zip(&primary.contrasts)
                .map(|(a, p)| ContrastShift {
                    from: a.from.clone(),
                    to: a.to.clone(),
                    shift: a.risk_difference - p.risk_difference,
                })
                .collect(),
        })
        .collect();
    let identifying_functional = identifying_functional(request)?;
    let joint = request.joint_model.is_some();
    let doubly_robust = request.estimator.doubly_robust().is_some();
    let keys = Keys {
        seed: request.numerics.seed,
        run_id: request.numerics.run_id.clone(),
        purpose: if joint {
            "causal_er/joint_latent/<grid>".into()
        } else {
            "causal_er/mediator_history/<grid>".into()
        },
    };
    let mut trajectories = StageCount::default();
    for g in &estimates {
        trajectories.requested += g.trajectories.requested;
        trajectories.succeeded += g.trajectories.succeeded;
        trajectories.failed += g.trajectories.failed;
    }
    let estimator = if joint {
        JOINT_MODEL_ESTIMATOR.to_string()
    } else {
        request.estimator.name().to_string()
    };
    Ok(CausalErReport {
        schema_version: CAUSAL_ER_REPORT_SCHEMA.into(),
        request_digest: request.digest()?,
        request: request.clone(),
        provenance: Provenance {
            source_model_hash,
            fitted_model_hash,
            events_fingerprint: inputs.events_fingerprint.clone(),
            intervention_model_hash,
            threads: inputs
                .policy
                .num_threads
                .unwrap_or_else(mantra_exec::current_threads),
            reduction: format!("{:?}", inputs.policy.execution.reduction()),
        },
        estimator,
        identifying_functional,
        monte_carlo_approximation: MonteCarloApproximation {
            estimator: if doubly_robust {
                NO_MONTE_CARLO.into()
            } else if joint {
                JOINT_ESTIMATOR_NAME.into()
            } else {
                ESTIMATOR_NAME.into()
            },
            draws_per_subject: if doubly_robust {
                0
            } else {
                request.numerics.draws_per_subject
            },
            key_layout: if doubly_robust {
                "none: no draw is made".into()
            } else if joint {
                joint::key_layout(&keys)
            } else {
                keys.layout()
            },
            standard_error_scope: if doubly_robust {
                "none: the influence-curve standard error beside each estimate is its sampling \
error, not a Monte Carlo error"
                    .into()
            } else {
                "conditional on the fitted nuisance models and the target population's baselines: \
the error of the Monte Carlo integration alone"
                    .into()
            },
            floors: estimates.iter().flat_map(|g| g.floors.clone()).collect(),
        },
        statistical_uncertainty,
        continuous_time: request
            .joint_model
            .as_ref()
            .map(|route| ContinuousTimeStatement {
                hazard: format!(
                "the cumulative hazard of endpoint '{}' is the integral of its prediction along \
the solve over [0, b_k] for each grid boundary b_k; no discrete-time hazard is fit",
                route.event_endpoint.0
            ),
                latent:
                    "per draw, the random effects are L z with L the fitted covariance's Cholesky \
factor and z standard normal, keyed by the draw and subject; the exposure follows from them \
through the fitted model, never from a plug-in mode"
                        .into(),
                assumptions: route.assumptions.clone(),
                fitted_objective: inputs.fit.population_evaluation.objective_name.clone(),
            }),
        grids,
        grid_sensitivity,
        failures: FailureSummary {
            subjects: estimates
                .iter()
                .flat_map(|g| {
                    g.failures
                        .iter()
                        .filter(|f| f.stage != "trajectory")
                        .cloned()
                })
                .collect(),
            trajectories,
            trajectory_failures: estimates
                .iter()
                .flat_map(|g| {
                    g.failures
                        .iter()
                        .filter(|f| f.stage == "trajectory")
                        .cloned()
                })
                .collect(),
        },
    })
}
