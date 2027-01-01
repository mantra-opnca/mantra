//! Simulation-based normalized prediction distribution errors.

use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result, SubjectId};

use super::normal_scores::standard_normal_quantile;
use super::residuals::{ObservedRecords, SubjectNpde};
use super::whitening::CovarianceWhitening;
use super::DiagnosticsConfig;
use crate::rng::KeyedRng;
use crate::simulate::{SimulatedRecord, SimulationConfig};

/// The simulations a report's NPDE is read from: `config.npde_replicates` replicates on the run
/// `npde`, whose streams are keyed by seed, replicate and subject.
pub(super) fn simulation(
    config: &DiagnosticsConfig,
    seed: u64,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> SimulationConfig {
    SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: config.npde_replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some("npde".into()),
        capture_failures: false,
        generic_ode_solver,
    }
}

/// One subject's NPDE from `replicates` simulations of its records by `simulate`, which is given
/// the replicate's number and returns the subject's simulated rows. They are matched by source row and
/// endpoint, since a recurrent event's rows are as many as the replicate drew.
#[allow(clippy::needless_range_loop)]
pub(super) fn subject_npde(
    model: &ExecutableModelPlan,
    subject: &SubjectId,
    observed: &ObservedRecords,
    replicates: usize,
    base_seed: u64,
    simulate: impl Fn(usize) -> Result<Vec<SimulatedRecord>>,
) -> Result<SubjectNpde> {
    let n_obs = observed.values.len();
    if n_obs == 0 || replicates == 0 {
        return Ok(SubjectNpde::default());
    }
    let replicates_of_records = (0..replicates)
        .map(|replicate| {
            let rows = simulate(replicate)?;
            observed
                .indices
                .iter()
                .zip(&observed.source_rows)
                .map(|(&(index, endpoint), &source_row)| {
                    let id = &model.endpoints[endpoint].id;
                    let is_record = |row: &&SimulatedRecord| {
                        row.source_row == source_row
                            && row.endpoint.as_ref().is_none_or(|own| own == id)
                    };
                    rows.get(index)
                        .filter(is_record)
                        .or_else(|| rows.iter().find(is_record))
                        .and_then(|row| row.simulated_observation)
                        .ok_or_else(|| {
                            MantraError::Numerical(format!(
                                "replicate {replicate} of {} simulated no observation for the \
                                 record of source row {source_row}",
                                subject.0
                            ))
                        })
                })
                .collect()
        })
        .collect::<Result<Vec<Vec<f64>>>>()?;

    // Continuous rows are decorrelated jointly (Gaussian); discrete rows are not: a Gaussian
    // Cholesky transform of integer-valued data has no meaning and turns ties into spurious ranks.
    let continuous: Vec<usize> = (0..n_obs).filter(|&i| !observed.discrete[i]).collect();
    let mut npdes: Vec<Option<f64>> = vec![None; n_obs];
    let mut unavailable = None;

    if !continuous.is_empty() {
        let m = continuous.len();
        let sims: Vec<Vec<f64>> = replicates_of_records
            .iter()
            .map(|sim| continuous.iter().map(|&i| sim[i]).collect())
            .collect();
        let obs: Vec<f64> = continuous.iter().map(|&i| observed.values[i]).collect();

        let mut mean_sim = vec![0.0; m];
        for sim in &sims {
            for (i, &val) in sim.iter().enumerate() {
                mean_sim[i] += val;
            }
        }
        for val in &mut mean_sim {
            *val /= replicates as f64;
        }

        let mut cov_sim = vec![vec![0.0; m]; m];
        for sim in &sims {
            for i in 0..m {
                let diff_i = sim[i] - mean_sim[i];
                for j in 0..m {
                    let diff_j = sim[j] - mean_sim[j];
                    cov_sim[i][j] += diff_i * diff_j;
                }
            }
        }
        let denom = if replicates > 1 {
            (replicates - 1) as f64
        } else {
            1.0
        };
        for row in &mut cov_sim {
            for value in row.iter_mut() {
                *value /= denom;
            }
        }

        // Decorrelate observed and simulated data via Cholesky L: V = L L^T => L^{-1} (y - mean).
        // Nothing is added to the simulated covariance: where it cannot be factored these records
        // have no NPDE. A sample covariance of K replicates has rank at most K - 1, so K must
        // exceed the number of observations; that is decided by the count, not left to whether a
        // pivot that is zero in exact arithmetic happens to round above the threshold.
        let whitening = if replicates <= m {
            Err(MantraError::Numerical(format!(
                "the simulated covariance of a subject's {m} continuous observations has rank at \
most {} from {replicates} replicates",
                replicates.saturating_sub(1)
            )))
        } else {
            CovarianceWhitening::new(
                &cov_sim,
                "the simulated covariance of a subject's continuous observations",
            )
        };
        match whitening {
            Ok(whitening) => {
                let y_diff: Vec<f64> = obs.iter().zip(&mean_sim).map(|(&y, &mu)| y - mu).collect();
                let y_star = whitening.whiten(&y_diff)?;

                let mut sim_stars = Vec::with_capacity(replicates);
                for sim in &sims {
                    let diff: Vec<f64> =
                        sim.iter().zip(&mean_sim).map(|(&v, &mu)| v - mu).collect();
                    sim_stars.push(whitening.whiten(&diff)?);
                }

                // Empirical percentile pde and npde = Phi^{-1}(pde). The whitened values are of
                // order one whatever the units of the data, so the tie tolerance is absolute.
                for (slot, &i) in continuous.iter().enumerate() {
                    let mut count_less = 0;
                    let mut count_equal = 0;
                    for star in &sim_stars {
                        if star[slot] < y_star[slot] {
                            count_less += 1;
                        } else if (star[slot] - y_star[slot]).abs() < 1e-12 {
                            count_equal += 1;
                        }
                    }
                    // Continuous continuity-corrected empirical quantile estimator
                    let pde = (count_less as f64 + 0.5 * count_equal as f64 + 0.5)
                        / (replicates as f64 + 1.0);
                    npdes[i] = Some(standard_normal_quantile(pde));
                }
            }
            Err(error) => {
                unavailable = Some(format!(
                    "{error}; NPDE needs more replicates than a subject has continuous observations"
                ));
            }
        }
    }

    // Discrete rows: randomized ranks. With `less` simulated values below the observation and
    // `equal` ties, `pde = (less + U (equal + 1)) / (K + 1)` with `U ~ U(0, 1)` is exactly uniform
    // under the model (the observation is exchangeable with the K replicates), where mid-ranks are
    // not: a tied atom always maps to the same interior point.
    for i in (0..n_obs).filter(|&i| observed.discrete[i]) {
        let y = observed.values[i];
        let mut less = 0usize;
        let mut equal = 0usize;
        for sim in &replicates_of_records {
            if (sim[i] - y).abs() < 1e-9 {
                equal += 1;
            } else if sim[i] < y {
                less += 1;
            }
        }
        let mut rng = KeyedRng::new(
            base_seed,
            None,
            0,
            &subject.0,
            &format!("npde_tie:{}", observed.source_rows[i]),
        );
        let pde =
            (less as f64 + rng.sample_uniform() * (equal as f64 + 1.0)) / (replicates as f64 + 1.0);
        npdes[i] = Some(standard_normal_quantile(pde));
    }

    Ok(SubjectNpde {
        values: npdes,
        unavailable,
    })
}
