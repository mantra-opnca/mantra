//! Expected information of *reported* records under declared lower limits of quantification
//! (issue #51).
//!
//! An expected information averages over what a study would report. Where an assay has a lower
//! limit `L`, a record is reported as its value when `Y >= L` and as the event `Y < L` otherwise,
//! so the expectation is over both branches, and which branch a record takes is drawn with its
//! value. No existing operator says that by itself: a template whose records are ordinary
//! observations is a design with no limit, and a template with some records already censored holds
//! *one realized pattern*, in which a record that happened to be above the limit could never have
//! been below it.
//!
//! The limit is therefore declared, one per endpoint, with its unit ([`ObservationLimit`]). It is
//! a fact about the assay carried by an analysis request, never a default of a model package and
//! never inferred from the rows of a data set. [`with_declared_limits`] turns every observed or
//! left-censored record of a limited endpoint into a slot that carries the limit; the simulator
//! then draws each slot's value and reports it or the event, and the closures score the joint
//! reported history of each subject by the same likelihood a fit minimizes. The records of one
//! subject share its random effects, so their information is never a sum over records.
//!
//! Two operators read such a template, each under its own name:
//!
//! * [`laplace_expected_information_under_limits`]: the Laplace expected information of a design
//!   (`E[s s^T]` and `E[H]`, single-level plans), its expected fraction below the limit by
//!   endpoint and time, and the same quantity with every value reported, on the same draws;
//! * [`monte_carlo_information_under_limits`]: the score outer product of any latent structure's
//!   `LaplaceContinuous` closure, in independent batches, which is what a fit's uncertainty
//!   report reads.
//!
//! Both score simulated records by an approximation of their law, and censoring is where the
//! Laplace one can fail: a subject whose late records are all below the limit has a one-sided
//! conditional law. The scores then have a mean, which the true law's have not, and their outer
//! product is no longer the information. [`largest_score_shift`] says how far that mean moves the
//! estimates, in their own standard errors.

use std::collections::BTreeMap;

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::simulate::{simulate_subject_stochastic_record_keyed, SimulationConfig};
use mantra_engine::PredictionRecordState;
use mantra_model::{ExecutableModelPlan, LikelihoodFamily, ResidualError, RuntimePolicy};
use mantra_types::{CensoringDirection, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::laplace_expected::{
    expected_information_by_quadrature, FlaggedDraws, LaplaceDraws, LaplaceExpectedInformation,
    LaplaceInformationForm,
};
use crate::{BlockEvaluations, MonteCarloScoreInformation};

/// The name every report gives the Laplace expected information of records reported under declared
/// limits; `laplace_expected_information` is the same operator where every value is reported.
pub const LAPLACE_EXPECTED_UNDER_LIMITS: &str =
    "laplace_expected_information_under_declared_limits";

/// The same expectation by adaptive Gauss-Hermite quadrature.
pub const QUADRATURE_EXPECTED_UNDER_LIMITS: &str =
    "adaptive_gauss_hermite_expected_information_under_declared_limits";

/// The shift of an estimate, in its standard errors, above which an information built from a biased
/// score is not qualified: at a quarter, a nominal 95% interval covers about 94%.
pub const SCORE_SHIFT_LIMIT: f64 = 0.25;

/// How far the scored objective's mean score moves one coordinate's estimate from the parameters
/// the records are simulated at: `(M^-1 E[s])_i / sqrt((M^-1)_ii)`, zero where the objective is the
/// simulated law's own likelihood.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScoreShift {
    pub coordinate: String,
    /// The shift, in standard errors of the estimate.
    pub standard_errors: f64,
    /// Its Monte Carlo standard error, on the same scale.
    pub monte_carlo_error: f64,
}

impl ScoreShift {
    /// Whether the shift is above [`SCORE_SHIFT_LIMIT`] and resolved from the draws' own noise.
    pub fn is_material(&self) -> bool {
        self.standard_errors.abs() > SCORE_SHIFT_LIMIT
            && self.standard_errors.abs() > 4.0 * self.monte_carlo_error
    }
}

/// The coordinate whose estimate the mean score moves furthest. `mean_gradient` is the mean of the
/// gradient of the *negative* log-likelihood, and `covariance` the covariance of that mean over
/// the draws. An error where `information` has no Cholesky factor.
pub fn largest_score_shift(
    parameters: &[String],
    information: &[Vec<f64>],
    mean_gradient: &[f64],
    covariance: &[Vec<f64>],
) -> Result<ScoreShift> {
    let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(&mantra_model::cholesky(
        information,
    )?)?;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    (0..parameters.len())
        .map(|i| {
            let row = &inverse[i];
            let moved: Vec<f64> = covariance.iter().map(|c| dot(c, row)).collect();
            ScoreShift {
                coordinate: parameters[i].clone(),
                standard_errors: -dot(row, mean_gradient) / row[i].sqrt(),
                monte_carlo_error: (dot(row, &moved) / row[i]).sqrt(),
            }
        })
        .max_by(|a, b| a.standard_errors.abs().total_cmp(&b.standard_errors.abs()))
        .ok_or_else(|| MantraError::Validation("an information with no coordinate".into()))
}

/// Independent batches a fit report's Monte Carlo information is split into; their spread is its
/// Monte Carlo error.
pub const LIMIT_INFORMATION_BATCHES: usize = 8;

/// One endpoint's declared lower limit of quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationLimit {
    /// The endpoint the limit applies to; required for a multi-endpoint model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// A value below this is reported only as below it. Positive and finite.
    pub lloq: f64,
    /// The unit of `lloq`, which must be the unit the endpoint's observations are in: a limit is
    /// never converted.
    pub unit: String,
}

/// The endpoint index of each declared limit, with the limit.
pub type ResolvedLimits = BTreeMap<usize, f64>;

/// Resolves declared limits against a plan: each names one endpoint, once, whose likelihood has a
/// left-censored branch this operator is defined for, in the unit of its observations.
///
/// `observation_unit` is the unit the event document gives observations of an endpoint that
/// declares none itself; without either, the declared unit is recorded and nothing can check it.
pub fn resolve_limits(
    model: &ExecutableModelPlan,
    limits: &[ObservationLimit],
    observation_unit: Option<&str>,
) -> Result<ResolvedLimits> {
    if limits.is_empty() {
        return Err(MantraError::Validation(
            "declared observation limits: at least one endpoint's limit is required".into(),
        ));
    }
    let mut resolved = ResolvedLimits::new();
    for limit in limits {
        let id = limit
            .endpoint
            .as_ref()
            .map(|id| mantra_types::SemanticId(id.clone()));
        let endpoint = model.endpoint_index(id.as_ref())?;
        let name = &model.endpoints[endpoint].id.0;
        CensoringDirection::Left
            .validate_limits(Some(limit.lloq), None)
            .map_err(|e| {
                MantraError::Validation(format!("the declared limit of endpoint {name}: {e}"))
            })?;
        let expected = model
            .model
            .endpoints
            .iter()
            .find(|e| e.id.0 == *name)
            .and_then(|e| e.unit.as_ref().map(|u| u.symbol.as_str()))
            .or(observation_unit);
        if limit.unit.trim().is_empty() {
            return Err(MantraError::Validation(format!(
                "the declared limit of endpoint {name} has no unit"
            )));
        }
        if let Some(expected) = expected.filter(|u| *u != limit.unit) {
            return Err(MantraError::Validation(format!(
                "the declared limit of endpoint {name} is in {}, its observations in {expected}; \
                 a limit is never converted, so declare it in {expected}",
                limit.unit
            )));
        }
        require_left_censorable(model, endpoint)?;
        if resolved.insert(endpoint, limit.lloq).is_some() {
            return Err(MantraError::Validation(format!(
                "endpoint {name} has more than one declared limit; one fixed limit per endpoint is \
                 supported"
            )));
        }
    }
    Ok(resolved)
}

/// An ordinary continuous observation law with a left-censored branch, scored record by record
/// given the random effects.
fn require_left_censorable(model: &ExecutableModelPlan, endpoint: usize) -> Result<()> {
    let name = &model.endpoints[endpoint].id.0;
    let refuse = |why: &str| {
        Err(MantraError::Unsupported(format!(
            "endpoint {name} ({}) has no declared-limit expected information: {why}",
            model.endpoint_likelihood_kind(endpoint)
        )))
    };
    if mantra_engine::sde_kalman::applies(model) {
        return refuse("a plan with process noise scores a subject's records as one Kalman law");
    }
    let ResidualError::Custom(custom) = model.endpoint_residual(endpoint) else {
        return Ok(());
    };
    match custom.family {
        LikelihoodFamily::Distribution(family) if family.is_discrete() => {
            return refuse("its observations are discrete, and a limit of quantification is a statement about a continuous measurement")
        }
        LikelihoodFamily::Distribution(_) => {}
        LikelihoodFamily::UserDefined
            if model.endpoint_likelihood_kind(endpoint) == "transform_both_sides" => {}
        _ => {
            return refuse("it is supported for the built-in continuous error models, continuous library distributions and transform-both-sides laws")
        }
    }
    custom.censored_slot(CensoringDirection::Left)?;
    Ok(())
}

/// `population` with every record of a limited endpoint made a slot that carries its limit: what a
/// study *could* report there, whatever this data set did report.
///
/// The records are held to the declaration, because a limit that is not the one the records were
/// reported under would give an expectation over another assay: a value below the declared limit, a
/// record censored at another limit or in another direction, and a censored record of an endpoint
/// with no declared limit are each refused by name. Missing, excluded and dose records are
/// untouched.
pub fn with_declared_limits(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    limits: &ResolvedLimits,
) -> Result<SegmentedPopulation> {
    let mut out = population.clone();
    for subject in &mut out.subjects {
        for record in &mut subject.events {
            let at = |what: String| {
                Err(MantraError::Validation(format!(
                    "subject {} source row {}: {what}",
                    record.subject.0, record.source_row
                )))
            };
            let endpoint = match record.event {
                EventKind::Observation { .. } | EventKind::CensoredObservation { .. } => {
                    model.endpoint_index(record.endpoint.as_ref())?
                }
                _ => continue,
            };
            let name = &model.endpoints[endpoint].id.0;
            let declared = limits.get(&endpoint).copied();
            match (&record.event, declared) {
                (EventKind::Observation { value }, Some(limit)) if *value < limit => {
                    return at(format!(
                        "the value {value} of endpoint {name} is below the declared limit {limit}, \
                         so that limit is not the rule these records were reported under"
                    ));
                }
                (EventKind::Observation { .. }, None) => continue,
                (EventKind::Observation { .. }, Some(_)) => {}
                (
                    EventKind::CensoredObservation {
                        direction,
                        lloq,
                        uloq,
                    },
                    Some(limit),
                ) => {
                    if *direction != CensoringDirection::Left || uloq.is_some() {
                        return at(format!(
                            "the record is {}-censored; declared limits cover left (below the \
                             limit) censoring only",
                            direction.as_str()
                        ));
                    }
                    if *lloq != Some(limit) {
                        return at(format!(
                            "the record is censored at {}, endpoint {name}'s declared limit is \
                             {limit}; one fixed limit per endpoint is supported",
                            lloq.map_or("no limit".into(), |l| l.to_string())
                        ));
                    }
                }
                (EventKind::CensoredObservation { .. }, None) => {
                    return at(format!(
                        "the record is censored and endpoint {name} has no declared limit"
                    ));
                }
                _ => continue,
            }
            record.event = EventKind::CensoredObservation {
                direction: CensoringDirection::Left,
                lloq: declared,
                uloq: None,
            };
        }
    }
    Ok(out)
}

/// The expected share of one endpoint's records at one time that are reported below the limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExpectedBelowLimit {
    pub endpoint: String,
    /// The records' time; absent on an endpoint's overall row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<f64>,
    /// Slots of the template this row covers (records, over its subjects).
    pub records: usize,
    pub expected_fraction: f64,
    /// Its Monte Carlo standard error, from the spread over virtual replicates: the records of one
    /// virtual subject share its random effects and are not counted as independent.
    pub standard_error: f64,
}

/// The Laplace expected information of a design whose records are reported under declared limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LaplaceInformationUnderLimits {
    /// [`LAPLACE_EXPECTED_UNDER_LIMITS`].
    pub operator: String,
    /// The information of the reported records.
    pub reported: LaplaceExpectedInformation,
    /// The same operator, model, point, schedule and draws where every value is reported.
    pub every_value_reported: LaplaceExpectedInformation,
    /// By endpoint and time, then each endpoint overall.
    pub below_limit: Vec<ExpectedBelowLimit>,
}

/// `template`'s records of limited endpoints as ordinary observations: the design in which every
/// value is reported. The value written is never read, a simulated one replaces it.
fn every_value_reported(template: &SegmentedPopulation) -> SegmentedPopulation {
    let mut out = template.clone();
    for record in out.subjects.iter_mut().flat_map(|s| &mut s.events) {
        if let EventKind::CensoredObservation {
            lloq: Some(limit), ..
        } = record.event
        {
            record.event = EventKind::Observation { value: limit };
        }
    }
    out
}

/// The Laplace expected information of `template`, a template from [`with_declared_limits`], and
/// its every-value-reported reference on the same record-keyed draws. With `nodes_per_dimension`
/// both are the adaptive Gauss-Hermite likelihood's, under that operator's own name.
#[allow(clippy::too_many_arguments)]
pub fn laplace_expected_information_under_limits(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    conditional_hessian_flag_below: f64,
    flagged_draws: FlaggedDraws,
    policy: &RuntimePolicy,
    form: LaplaceInformationForm,
    nodes_per_dimension: Option<usize>,
) -> Result<LaplaceInformationUnderLimits> {
    let evaluate = |population: &SegmentedPopulation| {
        expected_information_by_quadrature(
            model,
            population,
            draws,
            conditional_hessian_flag_below,
            flagged_draws,
            policy,
            form,
            nodes_per_dimension,
        )
    };
    let mut reported = evaluate(template)?;
    reported.expectation = format!(
        "{}; each record of a limited endpoint is reported as its value at or above the declared \
         limit and as the event below it otherwise, the branch drawn with the value",
        reported.expectation
    );
    Ok(LaplaceInformationUnderLimits {
        operator: if nodes_per_dimension.is_some() {
            QUADRATURE_EXPECTED_UNDER_LIMITS
        } else {
            LAPLACE_EXPECTED_UNDER_LIMITS
        }
        .into(),
        reported,
        every_value_reported: evaluate(&every_value_reported(template))?,
        below_limit: expected_below_limit(model, template, draws, policy)?,
    })
}

/// The expected fraction of records below their limit, by endpoint and time and by endpoint, over
/// the virtual subjects of `draws`: the ones [`laplace_expected_information_under_limits`] scores.
pub fn expected_below_limit(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    draws: &LaplaceDraws,
    policy: &RuntimePolicy,
) -> Result<Vec<ExpectedBelowLimit>> {
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: draws.seed,
        replicates: draws.virtual_subjects,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: draws.run_id.clone(),
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };
    // (endpoint, time) of each limited slot, and its count below the limit in each replicate.
    type Cell = (usize, u64);
    let is_slot = |subject: &SubjectEvents, row: usize| {
        subject.events.iter().any(|r| {
            r.source_row == row && matches!(r.event, EventKind::CensoredObservation { .. })
        })
    };
    let replicates: Vec<usize> = (0..draws.virtual_subjects).collect();
    let tables = mantra_exec::scope(policy.num_threads, || {
        mantra_exec::try_map(
            mantra_exec::Axis::Replicate,
            &replicates,
            |&draw| -> Result<BTreeMap<Cell, (f64, usize, usize)>> {
                let mut table = BTreeMap::new();
                for subject in &template.subjects {
                    for record in
                        simulate_subject_stochastic_record_keyed(model, subject, draw, &config)?
                    {
                        if !is_slot(subject, record.source_row) {
                            continue;
                        }
                        let endpoint = model.endpoint_index(record.endpoint.as_ref())?;
                        let cell = table.entry((endpoint, record.time.to_bits())).or_insert((
                            record.time,
                            0,
                            0,
                        ));
                        cell.1 += 1;
                        cell.2 +=
                            usize::from(record.record_state == PredictionRecordState::Censored);
                    }
                }
                Ok(table)
            },
        )
    })??;
    let mut by_cell: BTreeMap<Cell, (f64, usize, Vec<f64>)> = BTreeMap::new();
    let mut by_endpoint: BTreeMap<usize, (usize, Vec<f64>)> = BTreeMap::new();
    for table in &tables {
        let mut overall: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (key, (time, records, below)) in table {
            by_cell
                .entry(*key)
                .or_insert((*time, *records, Vec::new()))
                .2
                .push(*below as f64 / *records as f64);
            let total = overall.entry(key.0).or_default();
            total.0 += records;
            total.1 += below;
        }
        for (endpoint, (records, below)) in overall {
            by_endpoint
                .entry(endpoint)
                .or_insert((records, Vec::new()))
                .1
                .push(below as f64 / records as f64);
        }
    }
    let row = |endpoint: usize, time: Option<f64>, records: usize, shares: &[f64]| {
        let (expected_fraction, standard_error) = mean_and_standard_error(shares);
        ExpectedBelowLimit {
            endpoint: model.endpoints[endpoint].id.0.clone(),
            time,
            records,
            expected_fraction,
            standard_error,
        }
    };
    let mut cells: Vec<_> = by_cell.into_iter().collect();
    cells.sort_by(|a, b| (a.0 .0, a.1 .0).partial_cmp(&(b.0 .0, b.1 .0)).unwrap());
    let mut rows: Vec<ExpectedBelowLimit> = cells
        .iter()
        .map(|((endpoint, _), (time, records, shares))| {
            row(*endpoint, Some(*time), *records, shares)
        })
        .collect();
    rows.extend(
        by_endpoint
            .iter()
            .map(|(endpoint, (records, shares))| row(*endpoint, None, *records, shares)),
    );
    Ok(rows)
}

fn mean_and_standard_error(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

/// A score outer product over simulated reported populations, in independent batches.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchedScoreInformation {
    /// The mean over the batches, with their counts and block records together.
    pub information: MonteCarloScoreInformation,
    /// Each batch's own estimate of the population information.
    pub batches: Vec<Vec<Vec<f64>>>,
}

/// The seed of one batch: streams of different batches never coincide, whatever seed is declared.
fn batch_seed(seed: u64, batch: usize) -> u64 {
    // SplitMix64's finalizer over the batch's own increment.
    let mut z = seed.wrapping_add((batch as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The expected information `sum over blocks of E[s s^T]` of the reported records of `template`
/// (from [`with_declared_limits`]) under the plan's own latent structure: subjects, subjects with
/// occasions, groups, or connected group trees. Each block's score is its `LaplaceContinuous`
/// closure's at its own conditional mode, so the joint reported history is scored, never its
/// records one by one. Coordinates are the closure's, `[fixed; residual; covariances]`.
///
/// `samples` population replicates are split into [`LIMIT_INFORMATION_BATCHES`] batches on
/// separate streams. A failed block evaluation is counted in `failed_subject_draws`.
pub fn monte_carlo_information_under_limits(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    policy: &RuntimePolicy,
    samples: usize,
    seed: u64,
) -> Result<BatchedScoreInformation> {
    if samples == 0 || !samples.is_multiple_of(LIMIT_INFORMATION_BATCHES) {
        return Err(MantraError::Validation(format!(
            "the information under declared limits is estimated in {LIMIT_INFORMATION_BATCHES} \
             equal batches, so its samples must be a positive multiple of \
             {LIMIT_INFORMATION_BATCHES}, not {samples}"
        )));
    }
    let estimate = if !model.group_chain.is_empty() && model.occasion_block.is_some() {
        crate::monte_carlo_group_occasion_score_information
    } else if model.group_chain.len() > 1 {
        crate::monte_carlo_group_chain_score_information
    } else if !model.group_chain.is_empty() {
        crate::monte_carlo_group_score_information
    } else if model.occasion_block.is_some() {
        crate::monte_carlo_occasion_score_information
    } else {
        crate::monte_carlo_score_information
    };
    let mut batches = Vec::with_capacity(LIMIT_INFORMATION_BATCHES);
    let mut blocks = BlockEvaluations::default();
    let mut total: Option<MonteCarloScoreInformation> = None;
    let mut record = None;
    for batch in 0..LIMIT_INFORMATION_BATCHES {
        let one = estimate(
            model,
            template,
            policy,
            samples / LIMIT_INFORMATION_BATCHES,
            batch_seed(seed, batch),
        )?;
        if let Some(report) = &one.block_evaluations {
            blocks.merge_report(report);
            record = Some((report.block_kind, report.total_blocks));
        }
        batches.push(one.values.clone());
        match &mut total {
            None => total = Some(one),
            Some(total) => {
                total.subject_draws += one.subject_draws;
                total.failed_subject_draws += one.failed_subject_draws;
                for (cell, value) in total.mean_gradient.iter_mut().zip(&one.mean_gradient) {
                    *cell += value;
                }
                for (row, other) in total.values.iter_mut().zip(&one.values) {
                    for (cell, value) in row.iter_mut().zip(other) {
                        *cell += value;
                    }
                }
            }
        }
    }
    let mut information = total.expect("at least one batch");
    for cell in information
        .values
        .iter_mut()
        .flatten()
        .chain(&mut information.mean_gradient)
    {
        *cell /= LIMIT_INFORMATION_BATCHES as f64;
    }
    information.samples = samples;
    information.seed = seed;
    information.block_evaluations = record.and_then(|(kind, total_blocks)| {
        crate::block_evaluations::report(
            &blocks,
            kind,
            total_blocks,
            &[],
            crate::BlockReader::MonteCarloInformation,
        )
    });
    Ok(BatchedScoreInformation {
        information,
        batches,
    })
}

impl BatchedScoreInformation {
    /// [`largest_score_shift`] of the simulated scores: the population score's covariance over one
    /// replicate is the information itself.
    pub fn largest_score_shift(&self) -> Result<ScoreShift> {
        let information = &self.information;
        let replicates = information.samples as f64;
        let covariance: Vec<Vec<f64>> = information
            .values
            .iter()
            .map(|row| row.iter().map(|v| v / replicates).collect())
            .collect();
        largest_score_shift(
            &information.parameters,
            &information.values,
            &information.mean_gradient,
            &covariance,
        )
    }

    /// The Monte Carlo relative standard error of each coordinate's standard error
    /// `sqrt((M^-1)_ii)`, by the delta method over the batches: a batch's estimate `M_k` moves the
    /// variance by `-(M^-1 (M_k - M) M^-1)_ii`. An error where `M` has no Cholesky factor.
    pub fn relative_standard_error_of_standard_errors(&self) -> Result<Vec<f64>> {
        let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(
            &mantra_model::cholesky(&self.information.values)?,
        )?;
        Ok(inverse
            .iter()
            .enumerate()
            .map(|(i, column)| {
                let moved: Vec<f64> = self
                    .batches
                    .iter()
                    .map(|m| {
                        m.iter()
                            .zip(column)
                            .map(|(row, a)| {
                                a * row.iter().zip(column).map(|(v, b)| v * b).sum::<f64>()
                            })
                            .sum()
                    })
                    .collect();
                0.5 * mean_and_standard_error(&moved).1 / inverse[i][i]
            })
            .collect())
    }
}
