//! One causal exposure-response analysis: the point estimate on every declared grid, then the
//! declared statistical uncertainty.
//!
//! The popPK stage reuses the fit crate's own entry points: the fitted plan is
//! `mantra_fit::compile_fitted_plan`, and a bootstrap refit is `mantra_fit::fit_with_optimizer`
//! with the default trust region, started at the original estimates, the call the design crate's
//! simulation-estimation makes. Resamples are drawn and materialized by
//! `mantra_data::replication`, as a project's bootstrap view is.

use crate::exposure::{modes_of, ExposureModel};
use crate::gcomp::{contrast, curves, simulate_subject, FittedModel, Keys, SubjectPaths};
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
use mantra_types::{MantraError, Result, SemanticId};
use std::collections::{BTreeMap, BTreeSet};

/// The iteration budget of each nuisance fit.
pub const NUISANCE_MAX_ITERATIONS: usize = 200;

/// What one analysis reads.
pub struct Inputs<'a> {
    pub package: &'a ModelPackage,
    pub fit: &'a FitResult,
    pub document: &'a CanonicalEventDocument,
    pub population: &'a SegmentedPopulation,
    pub policy: &'a RuntimePolicy,
    pub events_fingerprint: String,
}

/// The estimate on one grid, with what the bootstrap and the report read from it.
struct GridEstimate {
    analysis: GridAnalysis,
    floors: Vec<FloorUse>,
    failures: Vec<SubjectFailure>,
    trajectories: StageCount,
}

fn admissible(request: &CausalErRequest) -> (BTreeSet<String>, BTreeSet<String>) {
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
    let mut hazard = common;
    hazard.insert(FEATURE_EXPOSURE.into());
    hazard.extend(f.mediators.iter().map(|m| m.id.clone()));
    (transition, hazard)
}

/// The declared models, their predictors checked against what each may read: a transition reads
/// the previous interval's exposure and mediators (a mediator is read before its interval's dose),
/// the hazard the current interval's.
pub fn models(request: &CausalErRequest) -> Result<(Vec<Model>, Model)> {
    let (transition, hazard) = admissible(request);
    let transitions = request
        .factorization
        .mediators
        .iter()
        .map(|m| {
            Model::new(
                &format!("transition of mediator '{}'", m.id),
                &m.transition,
                &transition,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let hazard = Model::new("hazard", &request.factorization.hazard, &hazard)?;
    Ok((transitions, hazard))
}

/// Rows left out of each model's fit, counted by reason.
type ExcludedRows = BTreeMap<String, BTreeMap<String, usize>>;

/// The rows each model is fit to, and the rows left out of each by reason.
fn nuisance_rows(
    table: &Table,
    transitions: &[Model],
    hazard: &Model,
) -> (Vec<Vec<NuisanceRow>>, Vec<NuisanceRow>, ExcludedRows) {
    let mut excluded = ExcludedRows::new();
    let mut transition_rows = vec![Vec::new(); transitions.len()];
    let mut hazard_rows = Vec::new();
    for subject in &table.subjects {
        for (k, row) in subject.rows.iter().enumerate() {
            let features = table.features(subject, k);
            let missing = |model: &Model| -> Option<String> {
                model
                    .predictor
                    .features
                    .iter()
                    .find(|f| !features.contains_key(*f))
                    .map(|f| format!("missing_{f}"))
            };
            match missing(hazard) {
                None => hazard_rows.push(NuisanceRow {
                    subject: subject.index,
                    features: features.clone(),
                    response: f64::from(u8::from(row.event)),
                    weight: 1.0,
                }),
                Some(reason) => {
                    *excluded
                        .entry(hazard.role.clone())
                        .or_default()
                        .entry(reason)
                        .or_default() += 1
                }
            }
            if k == 0 {
                continue;
            }
            for (j, model) in transitions.iter().enumerate() {
                let reason = match row.mediators[j] {
                    None => Some(format!("missing_{}", table.mediators[j])),
                    Some(_) => missing(model),
                };
                match (reason, row.mediators[j]) {
                    (None, Some(value)) => transition_rows[j].push(NuisanceRow {
                        subject: subject.index,
                        features: features.clone(),
                        response: value,
                        weight: 1.0,
                    }),
                    (reason, _) => {
                        let reason = reason.unwrap_or_else(|| "missing_response".into());
                        *excluded
                            .entry(model.role.clone())
                            .or_default()
                            .entry(reason)
                            .or_default() += 1
                    }
                }
            }
        }
    }
    (transition_rows, hazard_rows, excluded)
}

fn count(requested: usize, failed: usize) -> StageCount {
    StageCount {
        requested,
        succeeded: requested - failed,
        failed,
    }
}

/// The estimate on one grid from an exposure model.
#[allow(clippy::too_many_arguments)]
fn estimate_grid(
    request: &CausalErRequest,
    grid: &IntervalGrid,
    population: &SegmentedPopulation,
    exposure: &ExposureModel<'_>,
    policy: &RuntimePolicy,
    run_id: Option<String>,
) -> Result<GridEstimate> {
    let order = policy.execution.reduction();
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
    let (transitions, hazard) = models(request)?;
    let (transition_rows, hazard_rows, excluded_rows) =
        nuisance_rows(&table, &transitions, &hazard);
    let mut fitted_transitions = Vec::new();
    let mut reports = Vec::new();
    for (model, rows) in transitions.into_iter().zip(&transition_rows) {
        let fitted = fit(
            &model,
            rows,
            order,
            request.numerics.nuisance_metric,
            NUISANCE_MAX_ITERATIONS,
        )?;
        reports.push(fitted.report.clone());
        fitted_transitions.push(FittedModel::new(model, fitted.theta));
    }
    let events = hazard_rows.iter().filter(|r| r.response == 1.0).count();
    if events == 0 || events == hazard_rows.len() {
        return Err(MantraError::Validation(format!(
            "the hazard's {} rows on grid '{}' hold {events} events: with no {} its maximum-likelihood \
estimate does not exist",
            hazard_rows.len(),
            grid.id,
            if events == 0 { "event" } else { "interval without one" }
        )));
    }
    let fitted_hazard = fit(
        &hazard,
        &hazard_rows,
        order,
        request.numerics.nuisance_metric,
        NUISANCE_MAX_ITERATIONS,
    )?;
    reports.push(fitted_hazard.report.clone());
    if let Some(report) = reports.iter().find(|r| !r.converged) {
        return Err(MantraError::Numerical(format!(
            "the {} fit did not converge ({} after {} iterations; gradient norm {:e}, estimates {:?})",
            report.role, report.stop, report.iterations, report.gradient_norm, report.estimates
        )));
    }
    let hazard = FittedModel::new(hazard, fitted_hazard.theta);

    // The target population: every subject with its first interval's mediators.
    let mut failures: Vec<SubjectFailure> = table
        .excluded
        .iter()
        .map(
            |Excluded {
                 subject,
                 stage,
                 reason,
             }| SubjectFailure {
                grid: grid.id.clone(),
                subject: subject.clone(),
                stage: stage.clone(),
                reason: reason.clone(),
            },
        )
        .collect();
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
    let levels = &request.estimand.interventions.levels;
    let keys = Keys {
        seed: request.numerics.seed,
        run_id,
        purpose: format!("causal_er/mediator_history/{}", grid.id),
    };
    let draws = request.numerics.draws_per_subject;
    let simulated = mantra_exec::map(mantra_exec::Axis::Subject, &target, |subject| {
        simulate_subject(
            &table,
            subject,
            levels,
            &fitted_transitions,
            &hazard,
            draws,
            &keys,
        )
    });
    let mut paths: Vec<SubjectPaths> = Vec::new();
    let mut trajectory_failures = 0;
    for (subject, outcome) in target.iter().zip(simulated) {
        match outcome {
            Ok(p) => paths.push(p),
            Err(error) => {
                trajectory_failures += 1;
                failures.push(SubjectFailure {
                    grid: grid.id.clone(),
                    subject: subject.id.clone(),
                    stage: "trajectory".into(),
                    reason: error.to_string(),
                });
            }
        }
    }
    if paths.is_empty() {
        return Err(MantraError::Numerical(format!(
            "no subject of grid '{}' could be simulated",
            grid.id
        )));
    }
    let n = grid.intervals();
    let level_curves = curves(&paths, levels.len(), n, order);
    let curve = levels
        .iter()
        .zip(&level_curves)
        .map(|(&level, c)| {
            let survival: Vec<f64> = c.cumulative_risk.iter().map(|r| 1.0 - r).collect();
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
                level,
                hazard,
                acerc: c.cumulative_risk[n - 1],
                cumulative_risk: c.cumulative_risk.clone(),
                survival,
                mc_standard_error: c.mc_standard_error,
                interval: None,
                cumulative_risk_band: None,
            }
        })
        .collect();
    let index = |level: f64| {
        levels
            .iter()
            .position(|l| *l == level)
            .expect("validated level")
    };
    let contrasts = request
        .estimand
        .contrasts
        .iter()
        .map(|c| {
            let (difference, se) = contrast(&paths, index(c.from), index(c.to), n, order);
            ContrastResult {
                from: c.from,
                to: c.to,
                risk_difference: difference,
                mc_standard_error: se,
                interval: None,
            }
        })
        .collect();
    let positivity = positivity::diagnose(&table, &paths, levels, &request.positivity);
    let floors = fitted_transitions
        .iter()
        .enumerate()
        .filter_map(|(j, t)| {
            t.model.floor.map(|floor| FloorUse {
                grid: grid.id.clone(),
                mediator: table.mediators[j].clone(),
                floor,
                floored_draws: paths.iter().map(|p| p.floored[j]).sum(),
                total_draws: paths.len() * draws * levels.len() * n.saturating_sub(1),
            })
        })
        .collect();
    let exposure_rows = table.rows();
    let exposure_failed = table
        .subjects
        .iter()
        .flat_map(|s| &s.rows)
        .filter(|r| r.exposure.is_err())
        .count();
    let analysis = GridAnalysis {
        grid: grid.id.clone(),
        boundaries: grid.boundaries.clone(),
        table: TableSummary {
            subjects: count(population.subjects.len(), table.excluded.len()),
            analysed_subjects: paths.len(),
            rows: table.rows(),
            events: table
                .subjects
                .iter()
                .filter(|s| s.event_interval.is_some())
                .count(),
            censored_subjects: table.subjects.iter().filter(|s| s.censored).count(),
            exposure_imputation: count(exposure_rows, exposure_failed),
            unconverged_modes: exposure.unconverged_modes(&table),
            excluded_rows,
        },
        nuisance_fits: reports,
        curve,
        contrasts,
        positivity,
        rows: request.outputs.person_interval_rows.then(|| {
            table
                .subjects
                .iter()
                .flat_map(|s| {
                    s.rows.iter().map(|row| PersonIntervalRow {
                        subject: s.id.clone(),
                        interval: row.interval,
                        start: row.start,
                        end: row.end,
                        event: row.event,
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
        }),
    };
    Ok(GridEstimate {
        analysis,
        floors,
        failures,
        trajectories: count(target.len(), trajectory_failures),
    })
}

/// The estimate on every grid, from a fitted popPK plan and its conditional modes.
fn estimate(
    request: &CausalErRequest,
    population: &SegmentedPopulation,
    plan: &ExecutableModelPlan,
    modes: BTreeMap<String, (Vec<f64>, bool)>,
    policy: &RuntimePolicy,
    run_id: Option<String>,
) -> Result<Vec<GridEstimate>> {
    let exposure = ExposureModel::new(plan, policy, &request.exposure.endpoint, modes)?;
    request
        .estimand
        .grids
        .iter()
        .map(|grid| estimate_grid(request, grid, population, &exposure, policy, run_id.clone()))
        .collect()
}

/// One bootstrap replicate's horizon values per grid: levels' `psi`, their cumulative risk by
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
                request,
                &population,
                &fitted,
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
            estimate(request, &population, plan, modes, inputs.policy, run_id)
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
    let estimates = estimate(
        request,
        inputs.population,
        &plan,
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
            refit_stages.push("nuisance_fits".into());
            refit_stages.push("g_computation".into());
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
                .map(|(a, p)| (a.level, a.acerc - p.acerc))
                .collect(),
            contrast_shift: g
                .contrasts
                .iter()
                .zip(&primary.contrasts)
                .map(|(a, p)| ContrastShift {
                    from: a.from,
                    to: a.to,
                    shift: a.risk_difference - p.risk_difference,
                })
                .collect(),
        })
        .collect();
    let (transitions, hazard) = models(request)?;
    let factorization = transitions
        .iter()
        .chain(std::iter::once(&hazard))
        .map(|m| FactorDescription {
            role: m.role.clone(),
            family: serde_json::to_value(&m.family.family)
                .ok()
                .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(String::from))
                .unwrap_or_default(),
            reads: m.predictor.features.iter().cloned().collect(),
        })
        .collect();
    let keys = Keys {
        seed: request.numerics.seed,
        run_id: request.numerics.run_id.clone(),
        purpose: "causal_er/mediator_history/<grid>".into(),
    };
    let mut trajectories = StageCount::default();
    for g in &estimates {
        trajectories.requested += g.trajectories.requested;
        trajectories.succeeded += g.trajectories.succeeded;
        trajectories.failed += g.trajectories.failed;
    }
    Ok(CausalErReport {
        schema_version: CAUSAL_ER_REPORT_SCHEMA.into(),
        request_digest: request.digest()?,
        request: request.clone(),
        provenance: Provenance {
            source_model_hash,
            fitted_model_hash,
            events_fingerprint: inputs.events_fingerprint.clone(),
            threads: inputs
                .policy
                .num_threads
                .unwrap_or_else(mantra_exec::current_threads),
            reduction: format!("{:?}", inputs.policy.execution.reduction()),
        },
        identifying_functional: IdentifyingFunctional {
            name: FUNCTIONAL_NAME.into(),
            formula:
                "psi(e) = E_{L, B^e}[1 - prod_{i=1..n} (1 - q_i(e, B_i^e, L))], B^e drawn from \
the declared transitions with every interval's exposure set to e"
                    .into(),
            factorization,
            declarations: request.identification.clone(),
            status: "identified under the declared assumptions; none was verified from the data"
                .into(),
            scope: "discrete time on the declared grids; no continuous-time causal validity is \
claimed"
                .into(),
        },
        monte_carlo_approximation: MonteCarloApproximation {
            estimator: ESTIMATOR_NAME.into(),
            draws_per_subject: request.numerics.draws_per_subject,
            key_layout: keys.layout(),
            standard_error_scope: "conditional on the fitted nuisance models and the target \
population's baselines: the error of the Monte Carlo integration alone"
                .into(),
            floors: estimates.iter().flat_map(|g| g.floors.clone()).collect(),
        },
        statistical_uncertainty,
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
