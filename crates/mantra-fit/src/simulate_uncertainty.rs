//! Population-parameter-uncertainty simulation (issue #24): samples one joint fixed-effect/
//! Omega/residual draw per replicate from the model's observed-information covariance at its
//! current point, then hands `mantra-engine`'s existing per-subject stochastic simulation (#11:
//! random-effects/residual-noise draws) that replicate's drawn model instead of the shared base
//! model — standard NLME "simulate with parameter uncertainty" nesting: population-parameter
//! uncertainty at the outer (replicate) level, individual variability/residual error at the
//! inner (subject) level.
//!
//! This is a first-order asymptotic-normal (delta-method) draw around the supplied model's
//! current point, not a re-fit or a resampling of the data. Bootstrap (re-fit on resampled
//! subjects) and sampling-importance-resampling (reweighting this same normal proposal against
//! the true posterior/likelihood) are natural, **not-implemented** extensions of this module —
//! both would plug in by producing an alternative `replicate_models`/reweighting scheme feeding
//! the same [`simulate_population_stochastic_with_replicate_models`] reduction
//! [`simulate_population_with_parameter_uncertainty`] itself calls.

use crate::{
    apply_coordinates, block_diagonal_curvature, read_coordinates, Block, JointCoordinates,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    simulate_population_stochastic_with_replicate_models,
    solve_cholesky_transpose_back_substitution, KeyedRng, SimulationConfig, SimulationReport,
};
use mantra_information::population_observed_hessian_decomposition;
use mantra_model::{cholesky, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA: &str =
    "mantra.simulation-report-with-parameter-uncertainty/v1alpha1";

/// `simulate_population_with_parameter_uncertainty`'s inputs beyond the model/population/policy:
/// the usual per-subject stochastic `simulation` config (#11) and the finite-difference step used
/// to compute the fixed-effect observed Hessian (mirrors `FitConfig::finite_difference_step`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintySimulationConfig {
    pub simulation: SimulationConfig,
    pub finite_difference_step: f64,
}

/// A named natural-scale parameter value, e.g. `{"parameter": "CL", "value": 9.4}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedParameterValue {
    pub parameter: String,
    pub value: f64,
}

fn named_parameter_values(values: Vec<(String, f64)>) -> Vec<NamedParameterValue> {
    values
        .into_iter()
        .map(|(parameter, value)| NamedParameterValue { parameter, value })
        .collect()
}

/// The natural-scale fixed-effect/Omega/residual values actually used to simulate one replicate
/// — an explicit audit trail, since these are population-scoped facts distinct from any single
/// `SimulatedRecord` and from the base model's own values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReplicateParameterDraw {
    pub replicate: usize,
    pub fixed_effect_values: Vec<NamedParameterValue>,
    pub omega: Vec<Vec<f64>>,
    pub residual_values: Vec<NamedParameterValue>,
}

/// Declares the information source, chart, random-effect treatment, approximation, and
/// sampling-stream keying behind the per-replicate parameter draws, mirroring
/// `UncertaintyProvenance`'s language: a covariance-derived quantity never travels without this
/// context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintyProvenance {
    pub objective: String,
    pub information_source: String,
    pub source_chart: String,
    pub random_effect_treatment: String,
    pub approximation: String,
    pub sampling_stream: String,
    pub finite_difference_step: f64,
    pub not_yet_implemented: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterUncertaintySimulationReport {
    pub schema_version: String,
    pub base_model_hash: String,
    pub provenance: ParameterUncertaintyProvenance,
    pub replicate_draws: Vec<ReplicateParameterDraw>,
    pub simulation: SimulationReport,
}

/// Draws `Δcoordinate_i = z_i / sqrt(curvature_i)` independently per coordinate — the diagonal
/// sampling counterpart to the dense fixed-effect draw below, matching this crate's existing
/// diagonal-only observed-curvature treatment for the Omega/residual blocks (see
/// `block_diagonal_curvature`'s doc comment; not closed by this module).
fn sample_diagonal_block(
    base_block: &[f64],
    curvature: &[f64],
    rng: &mut KeyedRng,
) -> Result<Vec<f64>> {
    if base_block.len() != curvature.len() {
        return Err(MantraError::Validation(
            "coordinate/curvature dimension mismatch".into(),
        ));
    }
    let z = rng.sample_standard_normal_vector(base_block.len());
    Ok(base_block
        .iter()
        .zip(z.iter().zip(curvature))
        .map(|(b, (zi, ci))| b + zi / ci.sqrt())
        .collect())
}

/// Draws one joint fixed-effect/Omega/residual parameter sample around `base` (the model's
/// current point). Draw order — fixed effects, then Omega, then residual — is fixed and
/// documented since all three draws are consumed sequentially from one `KeyedRng` stream, which
/// is what makes a given replicate's draw reproducible.
///
/// Fixed effects: a *correlated* draw from the dense population-observed Hessian `H` in
/// log-positive fixed-effect coordinates. `fixed_effect_cholesky_lower` is `L` where
/// `H = L L^T`; `solve_cholesky_transpose_back_substitution` maps a standard-normal `z` to
/// `x = L^{-T} z ~ N(0, H^{-1})` (derivation in that function's doc comment), so
/// `base.fixed + x` is a draw from `N(base.fixed, H^{-1})`.
///
/// Omega / residual: independent per-coordinate draws from the diagonal observed curvature —
/// this crate's already-documented diagonal-only approximation for those two blocks.
fn sample_parameter_draw(
    base: &JointCoordinates,
    fixed_effect_cholesky_lower: &[Vec<f64>],
    omega_curvature: &[f64],
    residual_curvature: &[f64],
    rng: &mut KeyedRng,
) -> Result<JointCoordinates> {
    let z_fixed = rng.sample_standard_normal_vector(base.fixed.len());
    let delta_fixed =
        solve_cholesky_transpose_back_substitution(fixed_effect_cholesky_lower, &z_fixed)?;
    let fixed = base
        .fixed
        .iter()
        .zip(&delta_fixed)
        .map(|(b, d)| b + d)
        .collect();
    let omega = sample_diagonal_block(&base.omega, omega_curvature, rng)?;
    let residual = sample_diagonal_block(&base.residual, residual_curvature, rng)?;
    Ok(JointCoordinates {
        fixed,
        omega,
        residual,
    })
}

fn checked_positive_curvature(curvature: Vec<f64>, block_label: &str) -> Result<Vec<f64>> {
    for (index, value) in curvature.iter().enumerate() {
        if !value.is_finite() || *value <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "non-positive observed curvature for {block_label} coordinate {index}"
            )));
        }
    }
    Ok(curvature)
}

/// Simulates a population under both existing per-subject stochastic variability (#11: random
/// effects, residual noise) and, layered on top, uncertainty in the fixed effects/Omega/residual
/// parameters themselves, drawn once per replicate from `model`'s observed-information
/// covariance at its current point and shared by every subject in that replicate.
///
/// `model` must already be compiled at the point uncertainty should be sampled around (e.g. the
/// `.model` field of a prior [`crate::fit_natural_gradient`] result, recompiled) — this function
/// does not fit or re-fit anything; it evaluates curvature at the point it is given.
///
/// The population-parameter draw itself is keyed by a new, independent `KeyedRng` stream
/// (`(seed, run_id, replicate, "__population__", "parameter_uncertainty")`) — a population-level
/// placeholder in place of a per-subject ID, since the draw is population-scoped. Subject-level
/// eta/residual draws then proceed exactly as in #11, via the existing per-subject
/// `"random_effects"`/`"residual_error"` streams, conditioned on that replicate's drawn model.
pub fn simulate_population_with_parameter_uncertainty(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &ParameterUncertaintySimulationConfig,
    model_hash: &str,
) -> Result<ParameterUncertaintySimulationReport> {
    let base = read_coordinates(model)?;

    let hessian = population_observed_hessian_decomposition(
        model,
        population,
        policy,
        config.finite_difference_step,
    )?
    .information
    .values;
    let fixed_effect_cholesky_lower = cholesky(&hessian).map_err(|_| {
        MantraError::Numerical(
            "observed fixed-effect Hessian is not positive definite; cannot sample \
             parameter uncertainty"
                .into(),
        )
    })?;

    let omega_curvature = checked_positive_curvature(
        block_diagonal_curvature(model, population, policy, &base, Block::Omega)?,
        "Omega log-Cholesky",
    )?;
    let residual_curvature = checked_positive_curvature(
        block_diagonal_curvature(model, population, policy, &base, Block::Residual)?,
        "residual log-positive",
    )?;

    let num_replicates = config.simulation.replicates.max(1);
    let mut replicate_models = Vec::with_capacity(num_replicates);
    let mut replicate_draws = Vec::with_capacity(num_replicates);
    for replicate in 0..num_replicates {
        let mut rng = KeyedRng::new(
            config.simulation.seed,
            config.simulation.run_id.as_deref(),
            replicate,
            "__population__",
            "parameter_uncertainty",
        );
        let drawn = sample_parameter_draw(
            &base,
            &fixed_effect_cholesky_lower,
            &omega_curvature,
            &residual_curvature,
            &mut rng,
        )?;
        let drawn_model = apply_coordinates(model, &drawn)?;

        replicate_draws.push(ReplicateParameterDraw {
            replicate,
            fixed_effect_values: named_parameter_values(drawn_model.fixed_parameter_values()),
            omega: drawn_model.omega.clone(),
            residual_values: named_parameter_values(drawn_model.residual_parameter_values()),
        });
        replicate_models.push(drawn_model);
    }

    let simulation = simulate_population_stochastic_with_replicate_models(
        &replicate_models,
        population,
        &config.simulation,
        policy,
        model_hash,
    )?;

    Ok(ParameterUncertaintySimulationReport {
        schema_version: PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA.into(),
        base_model_hash: model_hash.into(),
        provenance: ParameterUncertaintyProvenance {
            objective: "LaplaceContinuous".into(),
            information_source: "dense population observed Hessian (fixed effects); diagonal \
                 population observed curvature (Omega log-Cholesky, residual log-positive \
                 coordinates)"
                .into(),
            source_chart: "log-positive fixed-effect coordinates; log-Cholesky Omega \
                 coordinates; log-positive residual coordinates"
                .into(),
            random_effect_treatment:
                "conditional eta modes profiled per subject; Laplace log-determinant included"
                    .into(),
            approximation: "first-order asymptotic normal (delta method) draw around the \
                 supplied model's current point; cross-coordinate observed curvature is omitted \
                 for the Omega/residual blocks (diagonal only), matching this crate's existing \
                 uncertainty-reporting approximation for those two blocks"
                .into(),
            sampling_stream: "KeyedRng(seed, run_id, replicate, \"__population__\", \
                 \"parameter_uncertainty\"), independent of the per-subject \
                 \"random_effects\"/\"residual_error\" streams"
                .into(),
            finite_difference_step: config.finite_difference_step,
            not_yet_implemented: "bootstrap (re-fit on resampled subjects) and \
                 sampling-importance-resampling are not implemented; both would supply an \
                 alternative replicate_models/reweighting scheme to the same reduction this \
                 function calls"
                .into(),
        },
        replicate_draws,
        simulation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, load_event_document, EventKind, EventRecord};
    use mantra_engine::simulate_subject_stochastic;
    use mantra_model::load_model_package;
    use mantra_types::SubjectId;

    fn oral_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model_bytes: &[u8] =
            include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let events_bytes: &[u8] =
            include_bytes!("../../../fixtures/one_compartment_oral.events.json");
        let package = load_model_package(model_bytes).unwrap().package;
        let plan = package.compile().unwrap();
        let events = load_event_document(events_bytes).unwrap();
        let population = compile_events(&events.document.records).unwrap();
        (plan, population)
    }

    fn default_config(seed: u64, replicates: usize) -> ParameterUncertaintySimulationConfig {
        ParameterUncertaintySimulationConfig {
            simulation: SimulationConfig {
                seed,
                replicates,
                with_random_effects: true,
                with_residual_noise: true,
                run_id: None,
                capture_failures: false,
            },
            finite_difference_step: 1e-4,
        }
    }

    #[test]
    fn sample_parameter_draw_recovers_the_hessian_implied_covariance() {
        // H = [[4, 1], [1, 3]] is chosen so its inverse can be hand-computed with the standard
        // 2x2 formula H^{-1} = (1/det(H)) * [[H22, -H12], [-H21, H11]], independent of
        // `cholesky`/`solve_cholesky_transpose_back_substitution`, the code under test:
        // det(H) = 4*3 - 1*1 = 11, H^{-1} = (1/11) * [[3, -1], [-1, 4]].
        let hessian = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let lower = cholesky(&hessian).unwrap();
        let expected_inverse = [[3.0 / 11.0, -1.0 / 11.0], [-1.0 / 11.0, 4.0 / 11.0]];

        let base = JointCoordinates {
            fixed: vec![0.0, 0.0],
            omega: vec![0.0],
            residual: vec![0.0],
        };
        let omega_curvature = vec![5.0];
        let residual_curvature = vec![2.0];

        let n = 60_000;
        let mut sum = [0.0, 0.0];
        let mut cov = [[0.0, 0.0], [0.0, 0.0]];
        let mut omega_sum_sq = 0.0;
        let mut residual_sum_sq = 0.0;
        for replicate in 0..n {
            let mut rng = KeyedRng::new(42, None, replicate, "__population__", "test");
            let draw = sample_parameter_draw(
                &base,
                &lower,
                &omega_curvature,
                &residual_curvature,
                &mut rng,
            )
            .unwrap();
            sum[0] += draw.fixed[0];
            sum[1] += draw.fixed[1];
            cov[0][0] += draw.fixed[0] * draw.fixed[0];
            cov[0][1] += draw.fixed[0] * draw.fixed[1];
            cov[1][1] += draw.fixed[1] * draw.fixed[1];
            omega_sum_sq += draw.omega[0] * draw.omega[0];
            residual_sum_sq += draw.residual[0] * draw.residual[0];
        }
        let mean = [sum[0] / n as f64, sum[1] / n as f64];
        let s00 = cov[0][0] / n as f64 - mean[0] * mean[0];
        let s01 = cov[0][1] / n as f64 - mean[0] * mean[1];
        let s11 = cov[1][1] / n as f64 - mean[1] * mean[1];

        assert!(mean[0].abs() < 0.02, "mean[0] was {}", mean[0]);
        assert!(mean[1].abs() < 0.02, "mean[1] was {}", mean[1]);
        assert!((s00 - expected_inverse[0][0]).abs() < 0.01, "s00 was {s00}");
        assert!((s01 - expected_inverse[0][1]).abs() < 0.01, "s01 was {s01}");
        assert!((s11 - expected_inverse[1][1]).abs() < 0.01, "s11 was {s11}");

        let omega_variance = omega_sum_sq / n as f64;
        assert!(
            (omega_variance - 1.0 / omega_curvature[0]).abs() < 0.01,
            "omega_variance was {omega_variance}"
        );
        let residual_variance = residual_sum_sq / n as f64;
        assert!(
            (residual_variance - 1.0 / residual_curvature[0]).abs() < 0.01,
            "residual_variance was {residual_variance}"
        );
    }

    #[test]
    fn parameter_uncertainty_is_deterministic_and_replicate_draws_condition_subject_streams() {
        let (plan, population) = oral_fixture();
        let policy = RuntimePolicy::default();
        let config = default_config(20260901, 3);

        let report_a = simulate_population_with_parameter_uncertainty(
            &plan,
            &population,
            &policy,
            &config,
            "hash",
        )
        .unwrap();
        let report_b = simulate_population_with_parameter_uncertainty(
            &plan,
            &population,
            &policy,
            &config,
            "hash",
        )
        .unwrap();
        assert_eq!(report_a, report_b);

        // Rebuild replicate 1's drawn model directly and confirm the per-subject stochastic
        // draws for one subject match calling `simulate_subject_stochastic` against it directly
        // — i.e. the parameter-uncertainty stream and the per-subject streams are independent
        // and the replicate model actually reached the inner simulation call.
        let base = read_coordinates(&plan).unwrap();
        let hessian = population_observed_hessian_decomposition(
            &plan,
            &population,
            &policy,
            config.finite_difference_step,
        )
        .unwrap()
        .information
        .values;
        let lower = cholesky(&hessian).unwrap();
        let omega_curvature =
            block_diagonal_curvature(&plan, &population, &policy, &base, Block::Omega).unwrap();
        let residual_curvature =
            block_diagonal_curvature(&plan, &population, &policy, &base, Block::Residual).unwrap();
        let mut rng0 = KeyedRng::new(
            config.simulation.seed,
            None,
            0,
            "__population__",
            "parameter_uncertainty",
        );
        let _ = sample_parameter_draw(
            &base,
            &lower,
            &omega_curvature,
            &residual_curvature,
            &mut rng0,
        )
        .unwrap();
        let mut rng1 = KeyedRng::new(
            config.simulation.seed,
            None,
            1,
            "__population__",
            "parameter_uncertainty",
        );
        let drawn1 = sample_parameter_draw(
            &base,
            &lower,
            &omega_curvature,
            &residual_curvature,
            &mut rng1,
        )
        .unwrap();
        let model1 = apply_coordinates(&plan, &drawn1).unwrap();

        let subject = population.subjects.first().unwrap();
        let direct = simulate_subject_stochastic(&model1, subject, 1, &config.simulation).unwrap();
        let from_report: Vec<_> = report_a
            .simulation
            .records
            .iter()
            .filter(|r| r.replicate == 1 && r.subject == subject.subject)
            .cloned()
            .collect();
        assert_eq!(direct, from_report);
    }

    #[test]
    fn replicate_draws_vary_materially_across_replicates() {
        let (plan, population) = oral_fixture();
        let policy = RuntimePolicy::default();
        let config = default_config(7, 4);

        let report = simulate_population_with_parameter_uncertainty(
            &plan,
            &population,
            &policy,
            &config,
            "hash",
        )
        .unwrap();

        assert_eq!(report.replicate_draws.len(), 4);
        let first = &report.replicate_draws[0].fixed_effect_values;
        let second = &report.replicate_draws[1].fixed_effect_values;
        assert!(first
            .iter()
            .zip(second)
            .any(|(a, b)| (a.value - b.value).abs() > 1e-9));

        let omega_differs = report.replicate_draws[0]
            .omega
            .iter()
            .flatten()
            .zip(report.replicate_draws[1].omega.iter().flatten())
            .any(|(a, b)| (a - b).abs() > 1e-9);
        assert!(omega_differs);
    }

    #[test]
    fn simulation_report_is_well_formed_and_thread_count_invariant() {
        let (plan, population) = oral_fixture();
        let config = default_config(20260901, 6);

        let policy_1 = RuntimePolicy {
            num_threads: Some(1),
            ..RuntimePolicy::default()
        };
        let policy_4 = RuntimePolicy {
            num_threads: Some(4),
            ..RuntimePolicy::default()
        };

        let report_1 = simulate_population_with_parameter_uncertainty(
            &plan,
            &population,
            &policy_1,
            &config,
            "hash",
        )
        .unwrap();
        let report_4 = simulate_population_with_parameter_uncertainty(
            &plan,
            &population,
            &policy_4,
            &config,
            "hash",
        )
        .unwrap();
        // `SimulationProvenance.threads` legitimately differs between the two policies; every
        // other field, including the reduction-order-sensitive `records`, must not.
        assert_eq!(report_1.replicate_draws, report_4.replicate_draws);
        assert_eq!(report_1.simulation.records, report_4.simulation.records);

        assert_eq!(report_1.replicate_draws.len(), 6);
        assert!(!report_1.simulation.records.is_empty());
        assert!(report_1
            .simulation
            .records
            .iter()
            .all(|record| record.prediction.is_finite()));
        let replicate_0_count = report_1
            .simulation
            .records
            .iter()
            .filter(|r| r.replicate == 0)
            .count();
        assert!(replicate_0_count > 0);
        for replicate in 0..6 {
            let count = report_1
                .simulation
                .records
                .iter()
                .filter(|r| r.replicate == replicate)
                .count();
            assert_eq!(count, replicate_0_count);
        }
    }

    #[test]
    fn a_hessian_that_is_not_positive_definite_is_an_explicit_error_not_a_silent_default() {
        let (plan, _) = oral_fixture();
        // A single dose with no observations carries no data-term curvature with respect to the
        // fixed effects, so the observed Hessian is singular (all zero) rather than SPD.
        let records = vec![EventRecord {
            subject: SubjectId("ID_NO_OBS".into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::ExtravascularDose { amount: 100.0 },
        }];
        let population = compile_events(&records).unwrap();
        let policy = RuntimePolicy::default();
        let config = default_config(1, 1);

        let error = simulate_population_with_parameter_uncertainty(
            &plan,
            &population,
            &policy,
            &config,
            "hash",
        )
        .unwrap_err();
        assert!(matches!(error, MantraError::Numerical(_)));
    }
}
