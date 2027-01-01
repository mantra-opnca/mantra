//! Monte Carlo expected Fisher Information Matrix (FIM) provider.
//!
//! Evaluates the expected Fisher Information under the data-generating distribution:
//! `I_MC(theta) = E_{Y ~ p(Y|theta)} [ score(Y; theta) score(Y; theta)^T ]`
//! by drawing S stochastic population data realizations using deterministic keyed RNG
//! streams, evaluating the exact implicit-function-theorem score vector on each replicate,
//! and computing the empirical mean and entry-wise Monte Carlo standard errors.

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::simulate::{
    simulate_population_stochastic_replicates, SimulatedRecord, SimulationConfig,
};
use mantra_engine::time_to_event::{as_simulated, recurrent_endpoint_of};
use mantra_engine::PredictionRecordState;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mixture_information::population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached;
use crate::population_conditional_nll_closure::{
    population_laplace_nll_implicit_adjoint_gradient_batched_cached,
    population_laplace_nll_implicit_function_theorem_closure, PopulationGradientDecomposition,
};
use crate::{factorization_status, zero_matrix, InformationKind, InformationMatrix};

fn default_samples() -> usize {
    50
}

fn default_seed() -> u64 {
    20260904
}

/// Configuration for Monte Carlo expected information evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MonteCarloInformationConfig {
    /// Number of stochastic population data replicates to simulate (S).
    #[serde(default = "default_samples")]
    pub samples: usize,
    /// Master PRNG seed used to deterministically key simulation streams.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

impl Default for MonteCarloInformationConfig {
    fn default() -> Self {
        Self {
            samples: default_samples(),
            seed: default_seed(),
        }
    }
}

/// The result of a Monte Carlo expected information evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MonteCarloInformationResult {
    /// The estimated expected Fisher Information Matrix.
    pub information: InformationMatrix,
    /// Entry-wise standard error of the Monte Carlo mean estimator: SE_jk = s_jk / sqrt(S).
    pub monte_carlo_standard_error: Vec<Vec<f64>>,
    /// Number of Monte Carlo replicates evaluated.
    pub samples: usize,
    /// Seed used for the simulation streams.
    pub seed: u64,
}

/// One simulated replicate of `population` under `truth`, as data: replicate `replicate` of
/// `replicates`, its observations drawn through the truth's own observation law and its streams
/// keyed by `(seed, run, replicate, subject, purpose)`. A simulation failure is an error, never a
/// shorter dataset. (Issue #237's study simulator, shared since issue #238.)
#[allow(clippy::too_many_arguments)]
pub fn simulate_keyed_replicate(
    truth: &ExecutableModelPlan,
    truth_hash: &str,
    population: &SegmentedPopulation,
    run: &str,
    seed: u64,
    replicate: usize,
    replicates: usize,
    policy: &RuntimePolicy,
) -> Result<SegmentedPopulation> {
    let config = mantra_engine::SimulationConfig {
        seed,
        replicates,
        run_id: Some(run.into()),
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
        ..mantra_engine::SimulationConfig::default()
    };
    let range = replicate..replicate + 1;
    let report = if truth.occasion_block.is_some() {
        mantra_engine::simulate::simulate_population_occasion_aware_stochastic_replicates(
            std::slice::from_ref(truth),
            population,
            &config,
            policy,
            truth_hash,
            range,
        )?
    } else {
        mantra_engine::simulate::simulate_population_stochastic_replicates(
            std::slice::from_ref(truth),
            population,
            &config,
            policy,
            truth_hash,
            range,
        )?
    };
    if let Some(failure) = &report.simulation_failure {
        return Err(MantraError::Numerical(format!(
            "the study could not be simulated: {failure}"
        )));
    }
    construct_replicate_population(truth, population, &report.records)
}

/// Reconstructs a `SegmentedPopulation` representing a single simulated replicate dataset.
pub fn construct_replicate_population(
    model: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    replicate_records: &[SimulatedRecord],
) -> Result<SegmentedPopulation> {
    let mut subjects = Vec::with_capacity(template.subjects.len());

    for subject in &template.subjects {
        let subject_sims: Vec<_> = replicate_records
            .iter()
            .filter(|r| r.subject == subject.subject)
            .collect();

        let mut events = Vec::with_capacity(subject.events.len());
        let mut recurrent = Vec::new();
        for event_rec in &subject.events {
            // The records of the simulation this one stands for: its own, and for a recurrent
            // endpoint's first record every one the simulation drew (issue #401).
            let sims: Vec<&SimulatedRecord> =
                match (recurrent_endpoint_of(model, event_rec), &event_rec.event) {
                    (Some(index), _) if recurrent.contains(&index) => continue,
                    (Some(index), _) => {
                        recurrent.push(index);
                        subject_sims
                            .iter()
                            .copied()
                            .filter(|s| {
                                !s.grid
                                    && model.endpoint_index(s.endpoint.as_ref()).ok() == Some(index)
                            })
                            .collect()
                    }
                    (
                        None,
                        EventKind::Observation { .. } | EventKind::CensoredObservation { .. },
                    ) => subject_sims
                        .iter()
                        .copied()
                        .find(|s| mantra_engine::is_simulated_record_of(model, event_rec, s))
                        .into_iter()
                        .collect(),
                    _ => {
                        events.push(event_rec.clone());
                        continue;
                    }
                };
            if sims.is_empty() {
                return Err(MantraError::Validation(format!(
                    "missing simulated record for subject {} source row {}",
                    subject.subject.0, event_rec.source_row
                )));
            }
            for sim in sims {
                // A time_to_event record is placed at its drawn event or censoring time
                // (issue #387); every other record is simulated at its own time.
                let mut new_rec = as_simulated(model, event_rec, sim)?;
                match sim.record_state {
                        PredictionRecordState::Observed => {
                            let value = sim.simulated_observation.ok_or_else(|| {
                                MantraError::Numerical(format!(
                                    "simulated observed record missing value for subject {} row {}",
                                    subject.subject.0, event_rec.source_row
                                ))
                            })?;
                            new_rec.event = EventKind::Observation { value };
                        }
                        PredictionRecordState::Censored => {
                            let direction = sim.censoring().direction().ok_or_else(|| {
                                MantraError::Numerical(format!(
                                    "simulated censored record carries no censoring limit for subject {} row {}",
                                    subject.subject.0, event_rec.source_row
                                ))
                            })?;
                            new_rec.event = EventKind::CensoredObservation {
                                direction,
                                lloq: sim.lloq,
                                uloq: sim.uloq,
                            };
                        }
                        // A simulated replicate of an observed/censored template record is never
                        // an aggregate one: `simulate` only ever reports back the states it was
                        // given, and an aggregate template does not reach this arm at all.
                        PredictionRecordState::Aggregate => {
                            return Err(MantraError::Unsupported(format!(
                                "monte_carlo_expected_fim cannot rebuild an aggregate (summary-statistic) record (issue #206) for subject {} row {}",
                                subject.subject.0, event_rec.source_row
                            )))
                        }
                        PredictionRecordState::Missing => {
                            new_rec.event = EventKind::MissingObservation;
                        }
                        PredictionRecordState::Excluded => {
                            new_rec.event = EventKind::ExcludedObservation {
                                value: None,
                                reason: "retained simulated exclusion".into(),
                            };
                        }
                    }
                events.push(new_rec);
            }
        }
        // A placed record keeps the records' time order (a stable sort: a no-op where no record
        // moved).
        events.sort_by(|a, b| a.time.total_cmp(&b.time));
        subjects.push(SubjectEvents {
            subject: subject.subject.clone(),
            events,
        });
    }

    // A recurrent endpoint's simulation gives as many records as it draws.
    let count = |subjects: &[SubjectEvents]| subjects.iter().map(|s| s.events.len()).sum::<usize>();
    Ok(SegmentedPopulation {
        total_records: template.total_records + count(&subjects) - count(&template.subjects),
        subjects,
        declarations: template.declarations.clone(),
    })
}

/// Replicates simulated and scored together. Every estimator here is a sum over replicates folded
/// in replicate order, so a replicate's records are needed only until it is scored: holding one
/// chunk keeps memory flat in the sample count (issue #295; holding all of them took 34 GB at two
/// million samples). A chunk is still wide enough for a batched closure to fill every worker.
const REPLICATE_CHUNK: usize = 256;

/// Runs `samples` replicates a chunk at a time and in replicate order: `simulate` gives the records
/// of a range of replicates, which are rebuilt into one population per replicate and handed to
/// `score`. Streams are keyed by replicate, so the chunking moves no record and no result.
fn for_each_replicate_chunk(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    samples: usize,
    chunk: usize,
    mut simulate: impl FnMut(std::ops::Range<usize>) -> Result<Vec<SimulatedRecord>>,
    mut score: impl FnMut(Vec<SegmentedPopulation>) -> Result<()>,
) -> Result<()> {
    // Issue #76: the replicates scored; a chunk's own simulation counter would restart every chunk.
    let replicates_done = mantra_exec::progress::counter(
        mantra_exec::progress::Unit::Axis(mantra_exec::Axis::Replicate),
        Some(samples),
    );
    let mut start = 0;
    while start < samples {
        let end = (start + chunk.max(1)).min(samples);
        let records = mantra_exec::progress::nested(|| simulate(start..end))?;
        let mut by_replicate: Vec<Vec<SimulatedRecord>> = vec![Vec::new(); end - start];
        for record in records {
            by_replicate[record.replicate - start].push(record);
        }
        let populations = by_replicate
            .iter()
            .map(|records| construct_replicate_population(model, population, records))
            .collect::<Result<Vec<_>>>()?;
        mantra_exec::progress::nested(|| score(populations))?;
        for _ in start..end {
            replicates_done.tick();
        }
        start = end;
    }
    Ok(())
}

/// The records of a range of replicates of the population simulation `config` describes.
fn simulate_replicates(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &SimulationConfig,
    policy: &RuntimePolicy,
    model_hash: &str,
    replicates: std::ops::Range<usize>,
) -> Result<Vec<SimulatedRecord>> {
    simulate_population_stochastic_replicates(
        std::slice::from_ref(model),
        population,
        config,
        policy,
        model_hash,
        replicates,
    )
    .map(|report| report.records)
}

/// Evaluates the population Monte Carlo expected Fisher Information Matrix.
///
/// Simulates `config.samples` population replicates under the model's stochastic generative
/// distribution, evaluates each replicate's exact score vector via the implicit-function-theorem
/// closure, and accumulates the empirical score outer product:
/// `I_MC = (1 / S) * sum_{s=1}^S score(Y^(s)) score(Y^(s))^T`.
#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_expected_fim(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &MonteCarloInformationConfig,
) -> Result<MonteCarloInformationResult> {
    expected_fim(model, population, policy, config, false, REPLICATE_CHUNK)
        .map(|(result, _)| result)
}

/// [`monte_carlo_expected_fim`] together with the per-replicate fixed-effect scores it averaged
/// (`scores[s]` is the length-`p` exact Laplace score of replicate `s`). Callers that need the
/// sampling uncertainty of a *derived* quantity such as an eigenvalue (issue #61) cannot recover
/// it from the entry-wise standard errors alone, because those drop the entry covariances.
#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_expected_fim_with_scores(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &MonteCarloInformationConfig,
) -> Result<(MonteCarloInformationResult, Vec<Vec<f64>>)> {
    expected_fim(model, population, policy, config, true, REPLICATE_CHUNK)
}

/// The Monte Carlo expected FIM, with each replicate's score when `keep_scores`, simulated `chunk`
/// replicates at a time.
#[allow(clippy::needless_range_loop)]
fn expected_fim(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &MonteCarloInformationConfig,
    keep_scores: bool,
    chunk: usize,
) -> Result<(MonteCarloInformationResult, Vec<Vec<f64>>)> {
    if config.samples == 0 {
        return Err(MantraError::Validation(
            "Monte Carlo expected FIM requires at least 1 sample".into(),
        ));
    }

    // The closure's gradient is in the reduced theta layout, whose leading block is the *free*
    // fixed effects (held ones are dropped, as in `population_conditional_nll_closure`), so the
    // score is sliced and labelled over the free coordinates only (issue #61).
    let p = model.free_fixed_parameter_ids().len();
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: config.seed,
        replicates: config.samples,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };

    let mut sum_outer = zero_matrix(p);
    let mut sum_sq_outer = zero_matrix(p);
    let mut replicate_scores: Vec<Vec<f64>> = Vec::new();
    for_each_replicate_chunk(
        model,
        population,
        config.samples,
        chunk,
        |replicates| {
            simulate_replicates(
                model,
                population,
                &sim_config,
                policy,
                "monte_carlo_expected_fim_evaluation",
                replicates,
            )
        },
        |replicate_populations| {
            for replicate_pop in &replicate_populations {
                let closure = population_laplace_nll_implicit_function_theorem_closure(
                    model,
                    replicate_pop,
                    policy,
                )?;
                let score = &closure.0.gradient.values[..p];
                if keep_scores {
                    replicate_scores.push(score.to_vec());
                }
                for i in 0..p {
                    for j in 0..p {
                        let entry = score[i] * score[j];
                        sum_outer[i][j] += entry;
                        sum_sq_outer[i][j] += entry * entry;
                    }
                }
            }
            Ok(())
        },
    )?;

    let s = config.samples as f64;
    let mut mean_matrix = zero_matrix(p);
    let mut se_matrix = zero_matrix(p);

    for i in 0..p {
        for j in 0..p {
            let mean = sum_outer[i][j] / s;
            mean_matrix[i][j] = mean;
            if config.samples > 1 {
                let var = (sum_sq_outer[i][j] - s * mean * mean) / (s - 1.0);
                se_matrix[i][j] = (var.max(0.0) / s).sqrt();
            } else {
                se_matrix[i][j] = 0.0;
            }
        }
    }

    let information = InformationMatrix {
        kind: InformationKind::MonteCarloExpectedFim,
        parameters: model.free_fixed_coordinate_labels(),
        chart: model.free_fixed_chart_description(),
        expectation: format!(
            "Monte Carlo expectation over {} stochastic population data realizations: E_{{Y ~ p(Y|theta)}} [ score score^T ]",
            config.samples
        ),
        random_effect_treatment:
            "marginalized via Laplace approximation per replicate; conditional mode differentiated via implicit function theorem".into(),
        observation_model: crate::observation_model_label(model),
        censoring_treatment:
            "BLQ/M3 records simulated below LLOQ and evaluated via declared likelihood tail integral".into(),
        missing_treatment: "excluded from likelihood with explicit zero contribution".into(),
        regularization: 0.0,
        factorization_status: factorization_status(&mean_matrix),
        values: mean_matrix,
    };

    Ok((
        MonteCarloInformationResult {
            information,
            monte_carlo_standard_error: se_matrix,
            samples: config.samples,
            seed: config.seed,
        },
        replicate_scores,
    ))
}

/// The Monte Carlo expected information over every `theta` coordinate, subject by subject.
///
/// `theta = [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky]` (the closure's own
/// layout). The value is `(1 / S) * sum_s sum_i score_i(Y^(s)) score_i(Y^(s))^T`: each simulated
/// population replicate `s` contributes one independent score per subject, so `S` replicates give
/// `S * N` draws and the estimate is positive semi-definite with rank up to `min(S * N, dim theta)`.
/// Subjects are independent and each score has mean zero under the model, so this is the
/// population expected information (cross-subject terms have zero expectation).
///
/// This is what a likelihood that is not a sum of independent records (a
/// `hidden_markov_likelihood`) offers in place of per-record Fisher weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MonteCarloScoreInformation {
    pub parameters: Vec<String>,
    pub values: Vec<Vec<f64>>,
    /// Population replicates simulated.
    pub samples: usize,
    pub seed: u64,
    /// Subject scores averaged (each successful subject evaluation of each replicate).
    pub subject_draws: usize,
    /// Subject evaluations that failed on simulated data (a conditional-mode search that diverged, a
    /// record outside its support) and so are not in the average: failures stay in the report, never
    /// silently dropped.
    pub failed_subject_draws: usize,
    /// What the replicates' evaluations said of their Laplace blocks (issue #283): a block whose
    /// conditional-mode search stopped short, or whose latent vector was eliminated through a
    /// shifted factor, is in the average with a score read away from its mode. Absent where
    /// every search converged and every factor was the Hessian's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_evaluations: Option<crate::BlockEvaluationReport>,
    /// The mean over replicates of the population's gradient (of the negative log-likelihood), on
    /// the scale of `values`. It is zero in expectation for the law the records are simulated
    /// from, so what remains is the scored objective's departure from that law (issue #51).
    /// Computed, not serialized: a report states what it means for the estimates.
    #[serde(skip)]
    pub mean_gradient: Vec<f64>,
}

/// The record of a Monte Carlo score information's replicates (issue #283).
fn replicate_record(
    evaluations: &crate::BlockEvaluations,
    kind: crate::BlockKind,
    total_blocks: usize,
) -> Option<crate::BlockEvaluationReport> {
    crate::block_evaluations::report(
        evaluations,
        kind,
        total_blocks,
        &[],
        crate::BlockReader::MonteCarloInformation,
    )
}

#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_score_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    samples: usize,
    seed: u64,
) -> Result<MonteCarloScoreInformation> {
    if samples == 0 {
        return Err(MantraError::Validation(
            "Monte Carlo score information requires at least 1 sample".into(),
        ));
    }
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: samples,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };

    let parameters = crate::population_conditional_nll_closure::theta_parameter_names(model);
    let dimension = parameters.len();
    let mut values = zero_matrix(dimension);
    let mut mean_gradient = vec![0.0; dimension];
    let mut subject_draws = 0usize;
    let mut failed_subject_draws = 0usize;
    let mut blocks = crate::BlockEvaluations::default();
    // A subject whose simulated data break its own conditional-mode search must not abort the
    // estimate: it is counted and left out, as a fit's own failure accounting does.
    let capturing = RuntimePolicy {
        capture_subject_failures: true,
        ..policy.clone()
    };
    // Issue #229: each chunk's replicates are scored as one batched dispatch across all of their
    // subjects instead of one dispatch per replicate. Each replicate is independent (no warm-start
    // state carries between them), so this is a pure reordering: no replicate's evaluation depends
    // on another's outcome.
    for_each_replicate_chunk(
        model,
        population,
        samples,
        REPLICATE_CHUNK,
        |replicates| {
            simulate_replicates(
                model,
                population,
                &sim_config,
                policy,
                "monte_carlo_score_information",
                replicates,
            )
        },
        |replicate_populations| {
            let mut accumulate = |gradient: &PopulationGradientDecomposition| -> Result<()> {
                for subject in &gradient.subjects {
                    if subject.values.len() != dimension {
                        return Err(MantraError::Numerical(format!(
                            "subject {} score has {} coordinates, expected {dimension}",
                            subject.subject.0,
                            subject.values.len()
                        )));
                    }
                    for i in 0..dimension {
                        mean_gradient[i] += subject.values[i];
                        for j in 0..dimension {
                            values[i][j] += subject.values[i] * subject.values[j];
                        }
                    }
                    subject_draws += 1;
                }
                Ok(())
            };
            if model.population_mixture.is_some() {
                // Issue #175: `population_mixture_laplace_nll_implicit_function_theorem_closure_cached`
                // has no partial-subject-failure capture (any class evaluation failure for any
                // subject fails the whole closure call), unlike the ordinary adjoint gradient below
                // — so a failed replicate is skipped in its entirety (every subject counted as a
                // failed draw) rather than the per-subject skip the non-mixture path gets from
                // `capturing`. A replicate-level failure this coarse is rare in practice (it needs
                // every subject captured, or the specific subject whose simulated data broke a
                // class's conditional-mode search), and `samples` is chosen generously enough that a
                // few skipped replicates don't starve the estimate — but this is a real, documented
                // simplification, not full parity.
                let batched =
                    population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached(
                        model,
                        &replicate_populations,
                        &capturing,
                        None,
                    )?;
                for (replicate_population, result) in replicate_populations.iter().zip(batched) {
                    match result {
                        Ok(closure) => {
                            blocks.record(closure.block_evaluations());
                            accumulate(&closure.gradient)?
                        }
                        Err(_) => {
                            failed_subject_draws += replicate_population.subjects.len();
                        }
                    }
                }
            } else {
                // The implicit adjoint gives the same exact per-subject scores as the full closure
                // at a fraction of the cost (no Hessian or log-determinant curvature is needed here).
                let batched = population_laplace_nll_implicit_adjoint_gradient_batched_cached(
                    model,
                    &replicate_populations,
                    &capturing,
                    None,
                )?;
                for result in batched {
                    let scores = result?;
                    failed_subject_draws += scores.failed_subjects.len();
                    blocks.record(scores.block_evaluations());
                    accumulate(&scores.gradient)?;
                }
            }
            Ok(())
        },
    )?;
    if subject_draws == 0 {
        return Err(MantraError::Numerical(format!(
            "every simulated subject evaluation failed ({failed_subject_draws}); no score to average"
        )));
    }
    // The population information is the per-subject mean outer product times the subject count, so a
    // failed draw shrinks the denominator instead of a subject's contribution.
    let scale = population.subjects.len() as f64 / subject_draws as f64;
    for row in &mut values {
        for cell in row {
            *cell *= scale;
        }
    }
    for cell in &mut mean_gradient {
        *cell *= scale;
    }
    Ok(MonteCarloScoreInformation {
        parameters,
        values,
        mean_gradient,
        samples,
        seed,
        subject_draws,
        failed_subject_draws,
        block_evaluations: replicate_record(
            &blocks,
            crate::BlockKind::Subject,
            population.subjects.len(),
        ),
    })
}

/// [`monte_carlo_score_information`] for a model with an occasion-level block (IOV): each subject is
/// simulated with its eta and one kappa per occasion group (`simulate_subject_occasion_aware_stochastic`)
/// and scored by the occasion-aware Laplace closure at its joint conditional mode. `theta` then also
/// carries the Pi coordinates.
#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_occasion_score_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    samples: usize,
    seed: u64,
) -> Result<MonteCarloScoreInformation> {
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "monte_carlo_occasion_score_information needs an occasion-level block".into(),
        )
    })?;
    if samples == 0 {
        return Err(MantraError::Validation(
            "Monte Carlo score information requires at least 1 sample".into(),
        ));
    }
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: samples,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let capturing = RuntimePolicy {
        capture_subject_failures: true,
        ..policy.clone()
    };
    let parameters = crate::population_conditional_nll_closure::theta_parameter_names(model);
    let dimension = parameters.len();
    let mut values = zero_matrix(dimension);
    let mut mean_gradient = vec![0.0; dimension];
    let (mut subject_draws, mut failed_subject_draws) = (0usize, 0usize);
    let mut blocks = crate::BlockEvaluations::default();
    let mut schedules = Vec::with_capacity(population.subjects.len());
    for subject in &population.subjects {
        schedules.push(mantra_engine::occasions::build_subject_schedule(
            block.observed_rule("the Monte Carlo occasion score information")?,
            subject,
        )?);
    }
    // Issue #229: each chunk's replicates are scored as one batched dispatch (see
    // `monte_carlo_score_information`'s own comment for the general rationale).
    for_each_replicate_chunk(
        model,
        population,
        samples,
        REPLICATE_CHUNK,
        |replicates| {
            let mut records: Vec<SimulatedRecord> = Vec::new();
            for replicate in replicates {
                for (subject, schedule) in population.subjects.iter().zip(&schedules) {
                    records.extend(
                        mantra_engine::simulate::simulate_subject_occasion_aware_stochastic(
                            model, subject, schedule, replicate, &config,
                        )?
                        .records,
                    );
                }
            }
            Ok(records)
        },
        |replicate_populations| {
            let batched =
                crate::occasion_population_closure::population_occasion_laplace_nll_closure_batched(
                    model,
                    &replicate_populations,
                    &capturing,
                    &crate::occasion_population_closure::OccasionClosureSettings::default(),
                    None,
                )?;
            for result in batched {
                let closure = result?;
                failed_subject_draws += closure.conditional_hessian.failed_subjects.len();
                blocks.record(closure.block_evaluations());
                for subject in &closure.gradient.subjects {
                    if subject.values.len() != dimension {
                        return Err(MantraError::Numerical(format!(
                            "subject {} score has {} coordinates, expected {dimension}",
                            subject.subject.0,
                            subject.values.len()
                        )));
                    }
                    for i in 0..dimension {
                        mean_gradient[i] += subject.values[i];
                        for j in 0..dimension {
                            values[i][j] += subject.values[i] * subject.values[j];
                        }
                    }
                    subject_draws += 1;
                }
            }
            Ok(())
        },
    )?;
    if subject_draws == 0 {
        return Err(MantraError::Numerical(format!(
            "every simulated subject evaluation failed ({failed_subject_draws}); no score to average"
        )));
    }
    let scale = population.subjects.len() as f64 / subject_draws as f64;
    for row in &mut values {
        for cell in row {
            *cell *= scale;
        }
    }
    for cell in &mut mean_gradient {
        *cell *= scale;
    }
    Ok(MonteCarloScoreInformation {
        parameters,
        values,
        mean_gradient,
        samples,
        seed,
        subject_draws,
        failed_subject_draws,
        block_evaluations: replicate_record(
            &blocks,
            crate::BlockKind::SubjectWithOccasions,
            population.subjects.len(),
        ),
    })
}

/// [`monte_carlo_score_information`] for a model with a group-level (above-subject) random-effect
/// block (issue #81 axis 1): each **group**, not subject, is the scored unit. Every group is
/// simulated with its shared `kappa_g` and each member's own private `eta_i`
/// (`simulate_population_stochastic`, already group-aware), then scored by the group-hub Laplace
/// closure (`population_group_laplace_nll_closure`) at its own joint `[kappa_g; eta_1; ...;
/// eta_m]` conditional mode. `theta = [fixed_log; residual_log; omega_log_cholesky;
/// sigma_group_log_cholesky]` (`group_theta_coordinates`'s own layout). This is what a likelihood
/// with no per-record Fisher weight (a `hidden_markov_likelihood`) offers in place of the
/// expected-information path (`group_information::group_expected_information_blocks_cached`,
/// which requires one via `require_expected_information`) for a group-bearing model — this
/// function does not call that requirement.
///
/// `population_group_laplace_nll_closure` aborts the whole call on any single group's failure (its
/// own doc comment: no partial-group-failure capture this phase) — unlike the per-subject
/// occasion/eta-only Monte Carlo paths, a failed replicate here is skipped in its entirety, with
/// every group in it counted as a failed draw, the same treatment
/// [`monte_carlo_score_information`]'s mixture branch already gives a replicate-level-only failure
/// mode. `samples` is chosen generously enough that a few skipped replicates don't starve the
/// estimate, but this is a real, documented simplification, not full per-group parity.
#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_group_score_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    samples: usize,
    seed: u64,
) -> Result<MonteCarloScoreInformation> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "monte_carlo_group_score_information needs a group-level random-effect block".into(),
        ));
    }
    mantra_engine::group_membership::require_single_group_tier(
        model,
        "monte_carlo_group_score_information",
    )?;
    if samples == 0 {
        return Err(MantraError::Validation(
            "Monte Carlo score information requires at least 1 sample".into(),
        ));
    }
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: samples,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let parameters = crate::population_conditional_nll_closure::theta_parameter_names(model);
    let dimension = parameters.len();
    let mut values = zero_matrix(dimension);
    let mut mean_gradient = vec![0.0; dimension];
    let mut group_draws = 0usize;
    let mut failed_group_draws = 0usize;

    let membership = mantra_engine::group_membership::resolve_group_membership(model, population)?;
    let mut group_labels: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for path in membership.subject_group_path.values() {
        group_labels.insert(path[0].clone());
    }
    let total_groups = group_labels.len();

    // Issue #229: each chunk's replicates are scored as one batched dispatch across all of their
    // groups (see `monte_carlo_score_information`'s own comment for the general rationale).
    let mut blocks = crate::BlockEvaluations::default();
    for_each_replicate_chunk(
        model,
        population,
        samples,
        REPLICATE_CHUNK,
        |replicates| {
            simulate_replicates(
                model,
                population,
                &sim_config,
                policy,
                "monte_carlo_group_score_information",
                replicates,
            )
        },
        |replicate_populations| {
            let batched =
                crate::group_population_closure::population_group_laplace_nll_closure_batched(
                    model,
                    &replicate_populations,
                    policy,
                    1e-4,
                    None,
                )?;
            for result in batched {
                let closure = match result {
                    Ok(closure) => closure,
                    Err(_) => {
                        failed_group_draws += total_groups;
                        continue;
                    }
                };
                blocks.record(closure.block_evaluations());
                for group in &closure.group_closures {
                    if group.conditional_gradient.len() != dimension
                        || group.logdet_gradient.len() != dimension
                    {
                        return Err(MantraError::Numerical(format!(
                            "group {} score has {}/{} coordinates, expected {dimension}",
                            group.group_label,
                            group.conditional_gradient.len(),
                            group.logdet_gradient.len()
                        )));
                    }
                    for i in 0..dimension {
                        let score_i = group.conditional_gradient[i] + group.logdet_gradient[i];
                        mean_gradient[i] += score_i;
                        for j in 0..dimension {
                            let score_j = group.conditional_gradient[j] + group.logdet_gradient[j];
                            values[i][j] += score_i * score_j;
                        }
                    }
                    group_draws += 1;
                }
            }
            Ok(())
        },
    )?;
    if group_draws == 0 {
        return Err(MantraError::Numerical(format!(
            "every simulated group evaluation failed ({failed_group_draws}); no score to average"
        )));
    }
    // The population information is the per-group mean outer product times the group count, so a
    // failed draw shrinks the denominator instead of a group's contribution.
    let scale = total_groups as f64 / group_draws as f64;
    for row in &mut values {
        for cell in row {
            *cell *= scale;
        }
    }
    for cell in &mut mean_gradient {
        *cell *= scale;
    }
    Ok(MonteCarloScoreInformation {
        parameters,
        values,
        mean_gradient,
        samples,
        seed,
        // Each "subject" draw here is a group's own draw, not a single subject's -- see this
        // function's own doc comment.
        subject_draws: group_draws,
        failed_subject_draws: failed_group_draws,
        block_evaluations: replicate_record(&blocks, crate::BlockKind::Group, total_groups),
    })
}

/// [`monte_carlo_group_score_information`] generalized to a genuine multi-tier `group_chain`
/// (issue #81 axis 1 item D1): each top-level **unit** (a whole tree instance, not a single group)
/// is the scored unit, scored by the group-chain Laplace closure
/// (`population_group_chain_laplace_nll_closure`) at its own joint `[hub; eta_1; ...; eta_m]`
/// conditional mode. `theta = [fixed_log; residual_log; omega_log_cholesky;
/// sigma_tier_0_log_cholesky; ...]` (`group_chain_theta_coordinates`'s own layout, the multi-tier
/// generalization of `group_theta_coordinates`). Unlike the single-tier function, membership is
/// resolved via `require_connected_group_tree` (a chain of any depth is in scope; a forest of
/// unrelated root tiers is still rejected).
///
/// Same documented simplification as [`monte_carlo_group_score_information`]: a failed replicate
/// aborts the whole replicate, with every unit in it counted as a failed draw.
#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_group_chain_score_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    samples: usize,
    seed: u64,
) -> Result<MonteCarloScoreInformation> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "monte_carlo_group_chain_score_information needs a group-level random-effect block"
                .into(),
        ));
    }
    mantra_engine::group_membership::require_connected_group_tree(
        model,
        "monte_carlo_group_chain_score_information",
    )?;
    if samples == 0 {
        return Err(MantraError::Validation(
            "Monte Carlo score information requires at least 1 sample".into(),
        ));
    }
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: samples,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let parameters =
        crate::group_chain_population_closure::group_chain_theta_parameter_names(model);
    let dimension = parameters.len();
    let mut values = zero_matrix(dimension);
    let mut mean_gradient = vec![0.0; dimension];
    let mut unit_draws = 0usize;
    let mut failed_unit_draws = 0usize;

    let membership = mantra_engine::group_membership::resolve_group_membership(model, population)?;
    let total_units = mantra_engine::group_membership::group_chain_units(model, &membership).len();

    // Issue #229: each chunk's replicates are scored as one batched dispatch across all of their
    // units (see `monte_carlo_score_information`'s own comment for the general rationale).
    let mut blocks = crate::BlockEvaluations::default();
    for_each_replicate_chunk(
        model,
        population,
        samples,
        REPLICATE_CHUNK,
        |replicates| {
            simulate_replicates(
                model,
                population,
                &sim_config,
                policy,
                "monte_carlo_group_chain_score_information",
                replicates,
            )
        },
        |replicate_populations| {
            let batched =
                crate::group_chain_population_closure::population_group_chain_laplace_nll_closure_batched(
                    model,
                    &replicate_populations,
                    policy,
                    1e-4,
                    None,
                )?;
            for result in batched {
                let closure = match result {
                    Ok(closure) => closure,
                    Err(_) => {
                        failed_unit_draws += total_units;
                        continue;
                    }
                };
                blocks.record(closure.block_evaluations());
                for unit in &closure.unit_closures {
                    if unit.conditional_gradient.len() != dimension
                        || unit.logdet_gradient.len() != dimension
                    {
                        return Err(MantraError::Numerical(format!(
                            "unit {} score has {}/{} coordinates, expected {dimension}",
                            unit.root_label,
                            unit.conditional_gradient.len(),
                            unit.logdet_gradient.len()
                        )));
                    }
                    for i in 0..dimension {
                        let score_i = unit.conditional_gradient[i] + unit.logdet_gradient[i];
                        mean_gradient[i] += score_i;
                        for j in 0..dimension {
                            let score_j = unit.conditional_gradient[j] + unit.logdet_gradient[j];
                            values[i][j] += score_i * score_j;
                        }
                    }
                    unit_draws += 1;
                }
            }
            Ok(())
        },
    )?;
    if unit_draws == 0 {
        return Err(MantraError::Numerical(format!(
            "every simulated unit evaluation failed ({failed_unit_draws}); no score to average"
        )));
    }
    // The population information is the per-unit mean outer product times the unit count, so a
    // failed draw shrinks the denominator instead of a unit's contribution.
    let scale = total_units as f64 / unit_draws as f64;
    for row in &mut values {
        for cell in row {
            *cell *= scale;
        }
    }
    for cell in &mut mean_gradient {
        *cell *= scale;
    }
    Ok(MonteCarloScoreInformation {
        parameters,
        values,
        mean_gradient,
        samples,
        seed,
        // Each "subject" draw here is a top-level unit's own draw, not a single subject's -- see
        // this function's own doc comment.
        subject_draws: unit_draws,
        failed_subject_draws: failed_unit_draws,
        block_evaluations: replicate_record(&blocks, crate::BlockKind::GroupChainUnit, total_units),
    })
}

/// [`monte_carlo_group_score_information`] generalized to the group + occasion/period combination
/// (issue #81 axis 1 item C, phase C-xiv): each **group**, not subject, is still the scored unit,
/// but every group's own members are themselves occasion/period-block subjects. Every replicate is
/// drawn via `simulate_population_occasion_aware_stochastic`
/// (`mantra_engine::simulate::simulate_population_occasion_aware_stochastic`, real support for this
/// exact combination since this same phase), which already resolves and shares one group draw per
/// label while drawing each member's own eta/kappa_occasion independently — the same population-
/// level stochastic entry point `monte_carlo_group_score_information` reuses wholesale rather than
/// re-deriving a per-subject draw loop, just the occasion-aware sibling. Each replicate is then
/// scored by the group+occasion Laplace closure
/// (`crate::group_occasion_population_closure::population_group_occasion_laplace_nll_closure`) at
/// its own group's joint `[kappa_g; latent_1; ...; latent_m]` conditional mode. `theta =
/// [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?;
/// sigma_group_log_cholesky]` (`group_occasion_theta_coordinates`'s own layout, reusing
/// `population_conditional_nll_closure::theta_parameter_names` unchanged — that function already
/// produces this exact order for a plan carrying all of occasion/period/group).
///
/// Same documented simplification as [`monte_carlo_group_score_information`]/
/// [`monte_carlo_group_chain_score_information`]: a failed replicate aborts the whole replicate,
/// with every group in it counted as a failed draw. Scope is a single, unparented group tier only
/// (`mantra_engine::group_membership::require_single_group_tier`), mirroring every other item-C
/// module's own scope.
#[allow(clippy::needless_range_loop)]
pub fn monte_carlo_group_occasion_score_information(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    samples: usize,
    seed: u64,
) -> Result<MonteCarloScoreInformation> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "monte_carlo_group_occasion_score_information needs a group-level random-effect block"
                .into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "monte_carlo_group_occasion_score_information needs an occasion-level random-effect \
             block; use monte_carlo_group_score_information for a group-only model"
                .into(),
        ));
    }
    mantra_engine::group_membership::require_single_group_tier(
        model,
        "monte_carlo_group_occasion_score_information",
    )?;
    if samples == 0 {
        return Err(MantraError::Validation(
            "Monte Carlo score information requires at least 1 sample".into(),
        ));
    }
    let sim_config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: samples,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: policy.generic_ode_solver,
    };
    let parameters = crate::population_conditional_nll_closure::theta_parameter_names(model);
    let dimension = parameters.len();
    let mut values = zero_matrix(dimension);
    let mut mean_gradient = vec![0.0; dimension];
    let mut group_draws = 0usize;
    let mut failed_group_draws = 0usize;

    let membership = mantra_engine::group_membership::resolve_group_membership(model, population)?;
    let mut group_labels: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for path in membership.subject_group_path.values() {
        group_labels.insert(path[0].clone());
    }
    let total_groups = group_labels.len();

    // Issue #229: each chunk's replicates are scored as one batched dispatch across all of their
    // groups (see `monte_carlo_score_information`'s own comment for the general rationale).
    let mut blocks = crate::BlockEvaluations::default();
    for_each_replicate_chunk(
        model,
        population,
        samples,
        REPLICATE_CHUNK,
        |replicates| {
            mantra_engine::simulate::simulate_population_occasion_aware_stochastic_replicates(
                std::slice::from_ref(model),
                population,
                &sim_config,
                policy,
                "monte_carlo_group_occasion_score_information",
                replicates,
            )
            .map(|report| report.records)
        },
        |replicate_populations| {
            let batched =
                crate::group_occasion_population_closure::population_group_occasion_laplace_nll_closure_batched(
                    model,
                    &replicate_populations,
                    policy,
                    1e-4,
                    None,
                )?;
            for result in batched {
                let closure = match result {
                    Ok(closure) => closure,
                    Err(_) => {
                        failed_group_draws += total_groups;
                        continue;
                    }
                };
                blocks.record(closure.block_evaluations());
                for group in &closure.group_closures {
                    if group.conditional_gradient.len() != dimension
                        || group.logdet_gradient.len() != dimension
                    {
                        return Err(MantraError::Numerical(format!(
                            "group {} score has {}/{} coordinates, expected {dimension}",
                            group.group_label,
                            group.conditional_gradient.len(),
                            group.logdet_gradient.len()
                        )));
                    }
                    for i in 0..dimension {
                        let score_i = group.conditional_gradient[i] + group.logdet_gradient[i];
                        mean_gradient[i] += score_i;
                        for j in 0..dimension {
                            let score_j = group.conditional_gradient[j] + group.logdet_gradient[j];
                            values[i][j] += score_i * score_j;
                        }
                    }
                    group_draws += 1;
                }
            }
            Ok(())
        },
    )?;
    if group_draws == 0 {
        return Err(MantraError::Numerical(format!(
            "every simulated group evaluation failed ({failed_group_draws}); no score to average"
        )));
    }
    // The population information is the per-group mean outer product times the group count, so a
    // failed draw shrinks the denominator instead of a group's contribution.
    let scale = total_groups as f64 / group_draws as f64;
    for row in &mut values {
        for cell in row {
            *cell *= scale;
        }
    }
    for cell in &mut mean_gradient {
        *cell *= scale;
    }
    Ok(MonteCarloScoreInformation {
        parameters,
        values,
        mean_gradient,
        samples,
        seed,
        // Each "subject" draw here is a group's own draw, not a single subject's -- see this
        // function's own doc comment.
        subject_draws: group_draws,
        failed_subject_draws: failed_group_draws,
        block_evaluations: replicate_record(
            &blocks,
            crate::BlockKind::GroupWithOccasions,
            total_groups,
        ),
    })
}

/// The fixed-effect, Omega and residual diagonal blocks of a [`MonteCarloScoreInformation`], in
/// the order and shape the fitters' block-diagonal metric uses (`fixed`, `omega`, `residual`;
/// cross-block information is dropped, as the closed-form metric drops it).
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloMetricBlocks {
    pub fixed: Vec<Vec<f64>>,
    pub omega: Vec<Vec<f64>>,
    /// The occasion-level covariance block; empty for a model without an occasion block.
    pub pi: Vec<Vec<f64>>,
    pub residual: Vec<Vec<f64>>,
}

pub fn monte_carlo_metric_blocks(
    model: &ExecutableModelPlan,
    information: &MonteCarloScoreInformation,
) -> MonteCarloMetricBlocks {
    // The free counts, in the closure's own theta layout (a held residual has no coordinate).
    let p = model.fixed_parameter_ids.len();
    let r = model.free_residual_parameter_ids().len();
    let o = model.omega_coordinate_dimension();
    let pi_dim = model.pi_coordinate_dimension();
    let block = |start: usize, len: usize| -> Vec<Vec<f64>> {
        (0..len)
            .map(|i| {
                (0..len)
                    .map(|j| information.values[start + i][start + j])
                    .collect()
            })
            .collect()
    };
    MonteCarloMetricBlocks {
        fixed: block(0, p),
        residual: block(p, r),
        omega: block(p + r, o),
        pi: block(p + r + o, pi_dim),
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord};
    use mantra_model::load_model_package;
    use mantra_types::SubjectId;

    fn test_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let package = load_model_package(bytes).unwrap().package;
        let plan = package.compile().unwrap();

        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 5.2 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub1".into()),
                time: 4.0,
                order: None,
                source_row: 2,
                event: EventKind::Observation { value: 3.1 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub2".into()),
                time: 0.0,
                order: None,
                source_row: 3,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("sub2".into()),
                time: 2.0,
                order: None,
                source_row: 4,
                event: EventKind::Observation { value: 4.0 },
            },
        ];
        let population = compile_events(&records).unwrap();
        (plan, population)
    }

    #[test]
    fn monte_carlo_expected_fim_computes_psd_matrix_and_valid_standard_errors() {
        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let config = MonteCarloInformationConfig {
            samples: 5,
            seed: 42,
        };

        let result = monte_carlo_expected_fim(&model, &population, &policy, &config).unwrap();

        assert_eq!(result.samples, 5);
        assert_eq!(result.seed, 42);
        assert_eq!(
            result.information.kind,
            InformationKind::MonteCarloExpectedFim
        );

        let p = result.information.parameters.len();
        assert_eq!(result.information.values.len(), p);
        assert_eq!(result.monte_carlo_standard_error.len(), p);

        // Check symmetry and non-negativity of diagonals
        for i in 0..p {
            assert!(result.information.values[i][i] > 0.0);
            assert!(result.monte_carlo_standard_error[i][i] >= 0.0);
            for j in 0..p {
                assert!(
                    (result.information.values[i][j] - result.information.values[j][i]).abs()
                        < 1e-12
                );
            }
        }
    }

    /// Issue #61: a held fixed effect drops out of the Monte Carlo expected FIM as a row and a
    /// column and the score is the *free* leading block of the reduced theta gradient. Under one
    /// seed the data are the same simulation, so the held run is exactly the submatrix of the
    /// unheld run. Slicing the score by the full fixed count instead would pull a residual or
    /// Omega score into the information and fail the equality.
    #[test]
    fn held_fixed_effect_gives_the_free_submatrix_of_the_unheld_estimate() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};

        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let config = MonteCarloInformationConfig {
            samples: 6,
            seed: 11,
        };
        let full = monte_carlo_expected_fim(&model, &population, &policy, &config).unwrap();

        let held_id = model.fixed_parameter_ids[1].clone();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter { id: held_id }]);
        let held = resolve_held_parameters(&model.model, &request).unwrap();
        let held_model = model.with_held_parameters(&held).unwrap();
        let reduced =
            monte_carlo_expected_fim_with_scores(&held_model, &population, &policy, &config)
                .unwrap();
        let (reduced, scores) = reduced;

        // Positions of the free parameters in the unheld plan's coordinates (issue #320: the
        // held plan has no coordinate for the held one, so its own free positions are 0..p-1).
        let free = held_model.free_declared_fixed_indices();
        assert_eq!(free.len(), model.fixed_parameter_ids.len() - 1);
        assert_eq!(held_model.fixed_parameter_ids.len(), free.len());
        assert_eq!(
            reduced.information.parameters,
            held_model.free_fixed_coordinate_labels()
        );
        assert!(scores.iter().all(|s| s.len() == free.len()));
        for (a, &i) in free.iter().enumerate() {
            for (b, &j) in free.iter().enumerate() {
                let want = full.information.values[i][j];
                let got = reduced.information.values[a][b];
                assert!(
                    (want - got).abs() <= 1e-9 * want.abs().max(1.0),
                    "entry ({i},{j}): {want} vs {got}"
                );
            }
        }
    }

    /// Issue #295: replicates are simulated a chunk at a time, in order, and never all at once; a
    /// replicate's population is the same whichever chunk it was simulated in.
    #[test]
    fn replicates_are_simulated_a_chunk_at_a_time_and_unchanged_by_it() {
        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let config = SimulationConfig {
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
            seed: 11,
            replicates: 7,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: None,
            capture_failures: false,
            generic_ode_solver: policy.generic_ode_solver,
        };
        let simulate = |replicates| {
            simulate_replicates(&model, &population, &config, &policy, "test", replicates)
        };
        let whole = {
            let mut populations = Vec::new();
            for_each_replicate_chunk(&model, &population, 7, 7, simulate, |chunk| {
                populations.extend(chunk);
                Ok(())
            })
            .unwrap();
            populations
        };
        let mut requested = Vec::new();
        let mut chunked = Vec::new();
        for_each_replicate_chunk(
            &model,
            &population,
            7,
            3,
            |replicates| {
                requested.push(replicates.clone());
                simulate(replicates)
            },
            |chunk| {
                chunked.extend(chunk);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(requested, vec![0..3, 3..6, 6..7]);
        assert_eq!(chunked, whole);
        assert_ne!(
            whole[0], whole[1],
            "replicates must differ for the comparison to mean anything"
        );
    }

    /// Issue #295: the estimate and every replicate's score are bitwise the same at any chunk size.
    #[test]
    fn monte_carlo_expected_fim_is_bitwise_identical_across_chunk_sizes() {
        let (model, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let config = MonteCarloInformationConfig {
            samples: 7,
            seed: 5,
        };
        let whole = expected_fim(&model, &population, &policy, &config, true, 7).unwrap();
        let chunked = expected_fim(&model, &population, &policy, &config, true, 3).unwrap();
        assert_eq!(whole, chunked);
        assert_eq!(whole.1.len(), 7);
    }

    /// Issue #229: `monte_carlo_score_information` batches every Monte Carlo replicate's subject
    /// evaluation into one rayon dispatch instead of one dispatch per replicate. This locks in the
    /// property the whole fix depends on: bitwise-identical output regardless of `num_threads`,
    /// matching this crate's own `..._is_bitwise_identical_across_thread_counts` convention for
    /// every other population closure.
    #[test]
    fn monte_carlo_score_information_is_bitwise_identical_across_thread_counts() {
        let (model, population) = test_fixture();

        let single_threaded = monte_carlo_score_information(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(1),
                ..RuntimePolicy::default()
            },
            9,
            7,
        )
        .unwrap();
        let multi_threaded = monte_carlo_score_information(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(4),
                ..RuntimePolicy::default()
            },
            9,
            7,
        )
        .unwrap();

        assert_eq!(single_threaded, multi_threaded);
    }

    /// A minimal group-bearing fixture (one fixed effect, one eta, one group tier, additive-normal
    /// residual), mirroring `group_population_closure::tests::group_model`/`fixture`.
    fn group_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        use mantra_data::{
            CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations,
            EventKind, EventRecord, MissingnessDeclaration,
        };
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
            ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
            RandomEffectBlock, RandomEffectLevel, ScientificModel, SemanticId, StructuralComponent,
            Unit,
        };
        use mantra_types::SubjectId;

        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("monte-carlo-group-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: SemanticId("IIV_CL".into()),
                    effects: vec![SemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_SITE".into()),
                    effects: vec![SemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("SITE".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_SITE".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
        };
        let plan = model.compile().expect("a group-bearing model compiles");

        let subject = |id: &str, site: &str, dv: [f64; 2]| -> SubjectEvents {
            let covariate = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: 0.0,
                order: Some(-1),
                source_row: 0,
                event: EventKind::CovariateValue {
                    covariate: "SITE".into(),
                    value: Some(mantra_data::SeriesValue::Level(site.into())),
                    missing: None,
                },
            };
            let dose = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: 0.0,
                order: None,
                source_row: 1,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            };
            let observation_at = |time: f64, row: usize, value: f64| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time,
                order: None,
                source_row: row,
                event: EventKind::Observation { value },
            };
            SubjectEvents {
                subject: SubjectId(id.into()),
                events: vec![
                    covariate,
                    dose,
                    observation_at(1.0, 2, dv[0]),
                    observation_at(4.0, 3, dv[1]),
                ],
            }
        };
        let mut subjects = Vec::new();
        let mut levels = Vec::new();
        for g in 0..3 {
            let site = format!("S{g}");
            levels.push(site.clone());
            for s in 0..2 {
                let jitter = 0.05 * (g as f64) + 0.02 * (s as f64);
                subjects.push(subject(
                    &format!("g{g}s{s}"),
                    &site,
                    [2.4 + jitter, 0.9 + jitter],
                ));
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical { levels },
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..EventDeclarations::default()
            },
        };
        (plan, population)
    }

    /// The multi-tier (`SITE` parented by `STUDY`) sibling of `group_fixture`, used for
    /// `monte_carlo_group_chain_score_information`'s own tests.
    fn group_chain_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        use mantra_data::{
            CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations,
            EventKind, EventRecord, MissingnessDeclaration,
        };
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
            ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
            RandomEffectBlock, RandomEffectLevel, ScientificModel, SemanticId, StructuralComponent,
            Unit,
        };
        use mantra_types::SubjectId;

        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("monte-carlo-group-chain-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: SemanticId("IIV_CL".into()),
                    effects: vec![SemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_SITE".into()),
                    effects: vec![SemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("SITE".into()),
                        parent: Some(SemanticId("STUDY".into())),
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_STUDY".into()),
                    effects: vec![SemanticId("KAPPA_STUDY".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("STUDY".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_SITE".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_STUDY".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
        };
        let plan = model
            .compile()
            .expect("a two-tier group-bearing model compiles");

        let subject = |id: &str, site: &str, study: &str, dv: [f64; 2]| -> SubjectEvents {
            let site_covariate = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: 0.0,
                order: Some(-2),
                source_row: 0,
                event: EventKind::CovariateValue {
                    covariate: "SITE".into(),
                    value: Some(mantra_data::SeriesValue::Level(site.into())),
                    missing: None,
                },
            };
            let study_covariate = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: 0.0,
                order: Some(-1),
                source_row: 1,
                event: EventKind::CovariateValue {
                    covariate: "STUDY".into(),
                    value: Some(mantra_data::SeriesValue::Level(study.into())),
                    missing: None,
                },
            };
            let dose = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: 0.0,
                order: None,
                source_row: 2,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            };
            let observation_at = |time: f64, row: usize, value: f64| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time,
                order: None,
                source_row: row,
                event: EventKind::Observation { value },
            };
            SubjectEvents {
                subject: SubjectId(id.into()),
                events: vec![
                    site_covariate,
                    study_covariate,
                    dose,
                    observation_at(1.0, 3, dv[0]),
                    observation_at(4.0, 4, dv[1]),
                ],
            }
        };
        let mut subjects = Vec::new();
        let mut site_levels = Vec::new();
        let mut study_levels = Vec::new();
        for t in 0..2 {
            let study = format!("T{t}");
            study_levels.push(study.clone());
            for s in 0..2 {
                let site = format!("S{t}_{s}");
                site_levels.push(site.clone());
                for i in 0..2 {
                    let jitter = 0.05 * (t as f64) + 0.03 * (s as f64) + 0.01 * (i as f64);
                    subjects.push(subject(
                        &format!("t{t}s{s}i{i}"),
                        &site,
                        &study,
                        [2.4 + jitter, 0.9 + jitter],
                    ));
                }
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![
                    CovariateDeclaration {
                        id: "SITE".into(),
                        value: DeclaredValueType::Categorical {
                            levels: site_levels,
                        },
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                    CovariateDeclaration {
                        id: "STUDY".into(),
                        value: DeclaredValueType::Categorical {
                            levels: study_levels,
                        },
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                ],
                ..EventDeclarations::default()
            },
        };
        (plan, population)
    }

    /// Issue #81 axis 1 item A, ported to the multi-tier chain: `monte_carlo_group_chain_score_information`
    /// scores top-level units (whole tree instances), not subjects or single groups — the estimate
    /// must still be a symmetric, correctly-dimensioned matrix in `group_chain_theta_coordinates`'s
    /// own `theta` order, with every simulated unit's draw accounted for (converged or explicitly
    /// failed, never silently dropped). Run on a genuine 2-tier chain, not depth 1, to actually
    /// exercise the new generalization.
    #[test]
    fn monte_carlo_group_chain_score_information_is_symmetric_and_correctly_dimensioned() {
        let (model, population) = group_chain_fixture();
        let policy = RuntimePolicy {
            eta_tolerance: 1e-8,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        };
        let result =
            monte_carlo_group_chain_score_information(&model, &population, &policy, 20, 7).unwrap();
        let dimension =
            crate::group_chain_population_closure::group_chain_theta_parameter_names(&model).len();
        assert_eq!(result.values.len(), dimension);
        assert_eq!(result.parameters.len(), dimension);
        // 2 studies x 2 sites x 2 subjects share exactly 2 top-level units (one per study).
        assert_eq!(result.subject_draws + result.failed_subject_draws, 2 * 20);
        for row in &result.values {
            assert_eq!(row.len(), dimension);
        }
        for i in 0..dimension {
            for j in 0..dimension {
                assert!(
                    (result.values[i][j] - result.values[j][i]).abs()
                        < 1e-6 * result.values[i][j].abs().max(1.0),
                    "score outer product should be symmetric at ({i},{j})"
                );
            }
        }
        assert!(result.values[0][0] > 0.0, "CL should carry information");
    }

    /// A group-bearing model without a group-level block is rejected explicitly, never silently
    /// treated as an eta-only model.
    #[test]
    fn monte_carlo_group_chain_score_information_rejects_a_non_group_model() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let package = mantra_model::load_model_package(bytes).unwrap().package;
        let plan = package.compile().unwrap();
        let (_, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let error = monte_carlo_group_chain_score_information(&plan, &population, &policy, 5, 1)
            .err()
            .unwrap();
        assert!(error.to_string().contains("group-level"), "{error}");
    }

    /// Issue #81 axis 1 item A: `monte_carlo_group_score_information` scores groups, not
    /// subjects — the estimate must still be a symmetric, correctly-dimensioned matrix in
    /// `group_theta_coordinates`'s own `theta` order, with every simulated group's draw accounted
    /// for (converged or explicitly failed, never silently dropped).
    #[test]
    fn monte_carlo_group_score_information_is_symmetric_and_correctly_dimensioned() {
        let (model, population) = group_fixture();
        let policy = RuntimePolicy {
            eta_tolerance: 1e-8,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        };
        let result =
            monte_carlo_group_score_information(&model, &population, &policy, 20, 7).unwrap();
        let dimension =
            crate::population_conditional_nll_closure::theta_parameter_names(&model).len();
        assert_eq!(result.values.len(), dimension);
        assert_eq!(result.parameters.len(), dimension);
        assert_eq!(result.subject_draws + result.failed_subject_draws, 3 * 20);
        for row in &result.values {
            assert_eq!(row.len(), dimension);
        }
        for i in 0..dimension {
            for j in 0..dimension {
                assert!(
                    (result.values[i][j] - result.values[j][i]).abs()
                        < 1e-6 * result.values[i][j].abs().max(1.0),
                    "score outer product should be symmetric at ({i},{j})"
                );
            }
        }
        assert!(result.values[0][0] > 0.0, "CL should carry information");
    }

    /// A group-bearing model without a group-level block is rejected explicitly, never silently
    /// treated as an eta-only model.
    #[test]
    fn monte_carlo_group_score_information_rejects_a_non_group_model() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let package = mantra_model::load_model_package(bytes).unwrap().package;
        let plan = package.compile().unwrap();
        let (_, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let error = monte_carlo_group_score_information(&plan, &population, &policy, 5, 1)
            .err()
            .unwrap();
        assert!(error.to_string().contains("group-level"), "{error}");
    }

    /// The group + occasion/period sibling of `group_fixture` (issue #81 axis 1 item C, phase
    /// C-xiv): one fixed effect, one eta, one occasion-level kappa (two doses per subject, two
    /// occasions), one group tier, additive-normal residual.
    fn group_occasion_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        use mantra_data::{
            CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations,
            EventKind, EventRecord, MissingnessDeclaration,
        };
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
            OccasionRule, OccasionSharing, OccasionTrigger, ParameterDomain, ParameterRole,
            PopulationParameter, PreBoundaryPolicy, PredictionSource, RandomEffectBlock,
            RandomEffectLevel, ScientificModel, SemanticId, StructuralComponent, Unit,
        };
        use mantra_types::SubjectId;

        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("monte-carlo-group-occasion-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: SemanticId("IIV_CL".into()),
                    effects: vec![SemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOV_CL".into()),
                    effects: vec![SemanticId("KAPPA_CL".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Occasion(OccasionRule {
                        trigger: OccasionTrigger::Dose {
                            every_nth: None,
                            administration_change: false,
                            tag_change: None,
                        },
                        sharing: OccasionSharing::Independent,
                        before_first_boundary: PreBoundaryPolicy::OwnOccasion,
                        missing_value: None,
                    }),
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_SITE".into()),
                    effects: vec![SemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("SITE".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_SITE".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
        };
        let plan = model
            .compile()
            .expect("a group+occasion-bearing model compiles");

        let subject = |id: &str, site: &str, dv: [f64; 4]| -> SubjectEvents {
            let covariate = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: 0.0,
                order: Some(-1),
                source_row: 0,
                event: EventKind::CovariateValue {
                    covariate: "SITE".into(),
                    value: Some(mantra_data::SeriesValue::Level(site.into())),
                    missing: None,
                },
            };
            let dose_at = |time: f64, row: usize| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time,
                order: None,
                source_row: row,
                event: EventKind::Dose {
                    administration: DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            };
            let observation_at = |time: f64, row: usize, value: f64| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time,
                order: None,
                source_row: row,
                event: EventKind::Observation { value },
            };
            SubjectEvents {
                subject: SubjectId(id.into()),
                events: vec![
                    covariate,
                    dose_at(0.0, 1),
                    observation_at(1.0, 2, dv[0]),
                    observation_at(4.0, 3, dv[1]),
                    dose_at(12.0, 4),
                    observation_at(13.0, 5, dv[2]),
                    observation_at(16.0, 6, dv[3]),
                ],
            }
        };
        let mut subjects = Vec::new();
        let mut levels = Vec::new();
        for g in 0..3 {
            let site = format!("S{g}");
            levels.push(site.clone());
            for s in 0..2 {
                let jitter = 0.05 * (g as f64) + 0.02 * (s as f64);
                subjects.push(subject(
                    &format!("g{g}s{s}"),
                    &site,
                    [2.4 + jitter, 0.9 + jitter, 2.2 + jitter, 0.8 + jitter],
                ));
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical { levels },
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..EventDeclarations::default()
            },
        };
        (plan, population)
    }

    /// Issue #81 axis 1 item C, phase C-xiv: `monte_carlo_group_occasion_score_information`
    /// scores groups (each spanning occasion/period-block members), not subjects — the estimate
    /// must still be a symmetric, correctly-dimensioned matrix in
    /// `group_occasion_theta_coordinates`'s own `theta` order, with every simulated group's draw
    /// accounted for (converged or explicitly failed, never silently dropped). This is the exact
    /// primitive `GroupOccasionMetricField` now dispatches to for a Monte Carlo-score likelihood
    /// (mirroring `GroupMetricField`'s own item-A wiring), unblocking it where item A had not yet
    /// landed for this combination.
    #[test]
    fn monte_carlo_group_occasion_score_information_is_symmetric_and_correctly_dimensioned() {
        let (model, population) = group_occasion_fixture();
        let policy = RuntimePolicy {
            eta_tolerance: 1e-8,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        };
        let result =
            monte_carlo_group_occasion_score_information(&model, &population, &policy, 20, 7)
                .unwrap();
        let dimension =
            crate::population_conditional_nll_closure::theta_parameter_names(&model).len();
        assert_eq!(result.values.len(), dimension);
        assert_eq!(result.parameters.len(), dimension);
        assert_eq!(result.subject_draws + result.failed_subject_draws, 3 * 20);
        for row in &result.values {
            assert_eq!(row.len(), dimension);
        }
        for i in 0..dimension {
            for j in 0..dimension {
                assert!(
                    (result.values[i][j] - result.values[j][i]).abs()
                        < 1e-6 * result.values[i][j].abs().max(1.0),
                    "score outer product should be symmetric at ({i},{j})"
                );
            }
        }
        assert!(result.values[0][0] > 0.0, "CL should carry information");
    }

    /// A group+occasion-bearing model missing the occasion block is rejected explicitly, pointing
    /// at `monte_carlo_group_score_information` instead — never silently treated as group-only.
    #[test]
    fn monte_carlo_group_occasion_score_information_rejects_a_group_only_model() {
        let (model, population) = group_fixture();
        let policy = RuntimePolicy::default();
        let error =
            monte_carlo_group_occasion_score_information(&model, &population, &policy, 5, 1)
                .err()
                .unwrap();
        assert!(error.to_string().contains("occasion-level"), "{error}");
    }

    /// A group+occasion-bearing model without a group-level block is rejected explicitly, never
    /// silently treated as an occasion-only model.
    #[test]
    fn monte_carlo_group_occasion_score_information_rejects_a_non_group_model() {
        let bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.v1alpha1.json");
        let package = mantra_model::load_model_package(bytes).unwrap().package;
        let plan = package.compile().unwrap();
        let (_, population) = test_fixture();
        let policy = RuntimePolicy::default();
        let error = monte_carlo_group_occasion_score_information(&plan, &population, &policy, 5, 1)
            .err()
            .unwrap();
        assert!(error.to_string().contains("group-level"), "{error}");
    }
}
