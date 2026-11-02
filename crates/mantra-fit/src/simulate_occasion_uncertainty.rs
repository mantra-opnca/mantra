//! Occasion-aware (issue #184) population-parameter-uncertainty simulation: the sibling of
//! `simulate_uncertainty.rs` for a model with an occasion-level random-effect block. Successful
//! draw `i` supplies the complete fixed/Omega/Pi/residual point for replicate `i`; individual
//! random effects (both eta and kappa) and residual noise remain inner, independently keyed
//! streams. Unqualified reports require caller opt-in and failed draws are never replaced —
//! exactly `simulate_population_with_uncertainty_report`'s contract, extended to the `Pi` block.

use crate::occasion_uncertainty::{
    OccasionParameterUncertaintyReport, OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA,
};
use crate::uncertainty::{DrawConstruction, UncertaintyProvider};
use crate::{apply_coordinates, read_coordinates, ConsumedUncertaintyDraw};
use mantra_data::SegmentedPopulation;
use mantra_engine::{
    simulate_population_occasion_aware_stochastic_with_replicate_models, SimulationConfig,
    SimulationReport,
};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const OCCASION_PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA: &str =
    "mantra.occasion-simulation-report-with-parameter-uncertainty/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionUncertaintySimulationConfig {
    pub simulation: SimulationConfig,
    #[serde(default)]
    pub allow_unqualified_parameter_uncertainty: bool,
}

/// The occasion-aware sibling of [`crate::UncertaintySimulationSource`]: no `metric_operator`
/// field, mirroring [`crate::occasion_uncertainty::OccasionParameterUncertaintyRequest`]'s own
/// omission of it — only one occasion-aware metric kind is in scope, so there is nothing to
/// select.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionUncertaintySimulationSource {
    pub report_schema_version: String,
    pub provider: UncertaintyProvider,
    pub draw_construction: DrawConstruction,
    pub qualified: bool,
    pub accepted_unqualified: bool,
    pub source_model_hash: String,
    pub fitted_model_hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionUncertaintySimulationReport {
    pub schema_version: String,
    pub source: OccasionUncertaintySimulationSource,
    pub consumed_draws: Vec<ConsumedUncertaintyDraw>,
    pub simulation: SimulationReport,
}

/// Applies one uncertainty draw's flat `[fixed; omega; pi; residual]` coordinates to `base`,
/// reusing this crate's own pi-aware `JointCoordinates`/`apply_coordinates` machinery (the same
/// chart `estimate_occasion_parameter_uncertainty` reads draws from) instead of
/// `simulate_uncertainty`'s eta-only `apply_uncertainty_coordinates`, which only knows
/// `[fixed; residual; omega]` and would reject any draw carrying a nonempty `pi` block.
fn apply_occasion_uncertainty_coordinates(
    base: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<ExecutableModelPlan> {
    let template = read_coordinates(base)?;
    let expected = template.to_vec().len();
    if coordinates.len() != expected {
        return Err(MantraError::Validation(format!(
            "occasion uncertainty draw coordinate dimension mismatch: expected {expected}, got {}",
            coordinates.len()
        )));
    }
    apply_coordinates(base, &template.with_vec(coordinates))
}

/// Consumes a supported occasion-aware uncertainty report without resampling: successful draw `i`
/// supplies the complete population parameter vector (including `Pi`) for simulation replicate `i`
/// exactly once. The occasion-aware sibling of
/// [`crate::simulate_population_with_uncertainty_report`].
pub fn simulate_occasion_population_with_uncertainty_report(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &OccasionUncertaintySimulationConfig,
    uncertainty: &OccasionParameterUncertaintyReport,
) -> Result<OccasionUncertaintySimulationReport> {
    if uncertainty.schema_version != OCCASION_PARAMETER_UNCERTAINTY_REPORT_SCHEMA {
        return Err(MantraError::Validation(format!(
            "unsupported occasion parameter uncertainty report schema {}",
            uncertainty.schema_version
        )));
    }
    let source_model_hash = package.semantic_hash()?;
    if uncertainty.source_model_hash != source_model_hash {
        return Err(MantraError::Validation(
            "occasion parameter uncertainty report does not match the supplied model package"
                .into(),
        ));
    }
    if !uncertainty.qualification.qualified && !config.allow_unqualified_parameter_uncertainty {
        return Err(MantraError::Validation(
            "occasion parameter uncertainty report is unqualified; explicit caller opt-in is \
             required"
                .into(),
        ));
    }
    let draw_request = uncertainty.request.draws.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "occasion parameter uncertainty report contains covariance only; simulation requires \
             draws"
                .into(),
        )
    })?;
    let replicate_count = config.simulation.replicates.max(1);
    if uncertainty.counts.requested != replicate_count
        || draw_request.count != replicate_count
        || uncertainty.counts.evaluated != replicate_count
        || uncertainty.counts.successful != replicate_count
        || uncertainty.counts.failed != 0
        || uncertainty.draws.len() != replicate_count
    {
        return Err(MantraError::Validation(format!(
            "simulation requires exactly {replicate_count} evaluated successful occasion \
             uncertainty draws and no replacement; report has {} requested, {} evaluated, {} \
             successful, {} failed, and {} draw records",
            uncertainty.counts.requested,
            uncertainty.counts.evaluated,
            uncertainty.counts.successful,
            uncertainty.counts.failed,
            uncertainty.draws.len()
        )));
    }
    let base = package.compile()?;
    // Issue #60, Stage 2: see `estimate_parameter_uncertainty`'s identical comment — this
    // recompiled plan needs its own classify-then-bind pass, a provable no-op for every model
    // that reads no covariate.
    let base =
        mantra_engine::covariates::bind_series_backed_covariates(base, &population.declarations)?;
    if base.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "simulate_occasion_population_with_uncertainty_report needs an occasion-level \
             random-effect block; use simulate_population_with_uncertainty_report for an \
             eta-only model"
                .into(),
        ));
    }
    let mut replicate_models = Vec::with_capacity(replicate_count);
    let mut consumed_draws = Vec::with_capacity(replicate_count);
    for (replicate, draw) in uncertainty.draws.iter().enumerate() {
        if draw.draw != replicate || draw.status != Status::Ok {
            return Err(MantraError::Validation(format!(
                "occasion uncertainty draw record {replicate} must have matching index and ok \
                 status"
            )));
        }
        let coordinates = draw.coordinates.as_ref().ok_or_else(|| {
            MantraError::Validation(format!(
                "occasion uncertainty draw {} has no successful coordinates",
                draw.draw
            ))
        })?;
        let natural_values = draw.natural_values.as_ref().ok_or_else(|| {
            MantraError::Validation(format!(
                "occasion uncertainty draw {} has no successful natural values",
                draw.draw
            ))
        })?;
        if natural_values.len() != uncertainty.parameters.len() {
            return Err(MantraError::Validation(format!(
                "occasion uncertainty draw {} natural-value dimension mismatch: expected {}, got {}",
                draw.draw,
                uncertainty.parameters.len(),
                natural_values.len()
            )));
        }
        replicate_models.push(apply_occasion_uncertainty_coordinates(&base, coordinates)?);
        consumed_draws.push(ConsumedUncertaintyDraw {
            replicate,
            source_draw: draw.draw,
            coordinates: coordinates.clone(),
            natural_values: natural_values.clone(),
        });
    }
    let simulation = simulate_population_occasion_aware_stochastic_with_replicate_models(
        &replicate_models,
        population,
        &config.simulation,
        policy,
        &uncertainty.fitted_model_hash,
    )?;
    Ok(OccasionUncertaintySimulationReport {
        schema_version: OCCASION_PARAMETER_UNCERTAINTY_SIMULATION_REPORT_SCHEMA.into(),
        source: OccasionUncertaintySimulationSource {
            report_schema_version: uncertainty.schema_version.clone(),
            provider: uncertainty.request.provider,
            draw_construction: draw_request.construction,
            qualified: uncertainty.qualification.qualified,
            accepted_unqualified: !uncertainty.qualification.qualified
                && config.allow_unqualified_parameter_uncertainty,
            source_model_hash,
            fitted_model_hash: uncertainty.fitted_model_hash.clone(),
        },
        consumed_draws,
        simulation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometric_uncertainty_occasion::OccasionNaturalParameterKind;
    use crate::occasion_fit::tests::{fit_config, iov_plan, synthetic_cohort, START, TRUTH};
    use crate::occasion_fit::{fit_trust_region_occasion, OccasionInnerTreatment};
    use crate::occasion_uncertainty::{
        estimate_occasion_parameter_uncertainty, OccasionParameterUncertaintyRequest,
    };
    use crate::uncertainty::UncertaintyDrawRequest;
    use mantra_model::load_model_package;
    use serde_json::json;

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-7,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    fn package_for(model: &ExecutableModelPlan) -> ModelPackage {
        load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": model.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
    }

    /// Fits the standard issue #52 IOV fixture (`iov_plan`/`synthetic_cohort`, shared with
    /// `occasion_fit`/`occasion_uncertainty`'s own tests), then estimates occasion-aware parameter
    /// uncertainty with `replicates` draws. Also returns the fitted plan itself (compiled from
    /// `fit.model`) so callers can check simulated IOV against what was actually fitted, not just
    /// the unfit starting value.
    fn fitted_report(
        replicates: usize,
    ) -> (
        ModelPackage,
        SegmentedPopulation,
        OccasionParameterUncertaintyReport,
        ExecutableModelPlan,
    ) {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let policy = policy();
        let fit = fit_trust_region_occasion(
            &start,
            &population,
            &policy,
            &fit_config(OccasionInnerTreatment::WarmStartWithPredictor),
        )
        .unwrap();
        assert!(fit.converged);
        let package = package_for(&start);
        let request = OccasionParameterUncertaintyRequest {
            draws: Some(UncertaintyDrawRequest {
                count: replicates,
                seed: 20260924,
                ..UncertaintyDrawRequest::default()
            }),
            ..OccasionParameterUncertaintyRequest::default()
        };
        let report =
            estimate_occasion_parameter_uncertainty(&package, &fit, &population, &policy, &request)
                .unwrap();
        let fitted_package = load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": fit.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package;
        let fitted_plan = fitted_package.compile().unwrap();
        (package, population, report, fitted_plan)
    }

    #[test]
    fn consumes_one_draw_per_replicate_and_guards_qualification() {
        let (package, population, mut uncertainty, _fitted_plan) = fitted_report(2);
        assert!(uncertainty.qualification.qualified);

        let mut config = OccasionUncertaintySimulationConfig {
            simulation: SimulationConfig {
                grid_rows: Default::default(),
                seed: 11,
                replicates: 2,
                with_random_effects: false,
                with_residual_noise: false,
                run_id: Some("occasion-supported-consumption-test".into()),
                capture_failures: false,
                generic_ode_solver: mantra_model::GenericOdeSolverPolicy::default(),
            },
            allow_unqualified_parameter_uncertainty: false,
        };
        let report = simulate_occasion_population_with_uncertainty_report(
            &package,
            &population,
            &RuntimePolicy::default(),
            &config,
            &uncertainty,
        )
        .unwrap();
        assert_eq!(report.consumed_draws.len(), 2);
        assert_eq!(report.consumed_draws[0].source_draw, 0);
        assert_eq!(report.consumed_draws[1].source_draw, 1);
        assert!(report
            .simulation
            .records
            .iter()
            .any(|row| row.replicate == 0));
        assert!(report
            .simulation
            .records
            .iter()
            .any(|row| row.replicate == 1));

        uncertainty.qualification.qualified = false;
        assert!(simulate_occasion_population_with_uncertainty_report(
            &package,
            &population,
            &RuntimePolicy::default(),
            &config,
            &uncertainty,
        )
        .is_err());
        config.allow_unqualified_parameter_uncertainty = true;
        let accepted = simulate_occasion_population_with_uncertainty_report(
            &package,
            &population,
            &RuntimePolicy::default(),
            &config,
            &uncertainty,
        )
        .unwrap();
        assert!(accepted.source.accepted_unqualified);
    }

    #[test]
    fn draws_with_different_pi_coordinates_produce_materially_different_kappa_driven_predictions() {
        // Regression guard for the actual gap issue #184 is about: a wrong implementation that
        // silently drops the `pi` block (e.g. reusing the eta-only `[fixed; residual; omega]`
        // splitter) would still pass the draw-count/qualification tests above but would apply the
        // same base model's `Pi` to every replicate, making every replicate's kappa-driven
        // variation identical up to the shared eta/residual streams. This checks the replicate
        // models drawn from two different-Pi draws actually simulate materially different
        // predictions when random effects are enabled (so kappa is actually exercised).
        let (package, population, uncertainty, _fitted_plan) = fitted_report(4);
        let config = OccasionUncertaintySimulationConfig {
            simulation: SimulationConfig {
                grid_rows: Default::default(),
                seed: 20260924,
                replicates: 4,
                with_random_effects: true,
                with_residual_noise: true,
                run_id: Some("occasion-pi-varies-test".into()),
                capture_failures: false,
                generic_ode_solver: mantra_model::GenericOdeSolverPolicy::default(),
            },
            allow_unqualified_parameter_uncertainty: false,
        };
        let report = simulate_occasion_population_with_uncertainty_report(
            &package,
            &population,
            &RuntimePolicy::default(),
            &config,
            &uncertainty,
        )
        .unwrap();

        let subject = population.subjects.first().unwrap().subject.clone();
        let mut predictions_by_replicate: Vec<Vec<f64>> = Vec::new();
        for replicate in 0..4 {
            let mut values: Vec<f64> = report
                .simulation
                .records
                .iter()
                .filter(|r| r.replicate == replicate && r.subject == subject)
                .map(|r| r.prediction)
                .collect();
            values.sort_by(|a, b| a.partial_cmp(b).unwrap());
            predictions_by_replicate.push(values);
        }
        let all_identical = predictions_by_replicate
            .windows(2)
            .all(|pair| pair[0] == pair[1]);
        assert!(
            !all_identical,
            "expected materially different predictions across replicates with different Pi \
             draws, got identical predictions for every replicate: {predictions_by_replicate:?}"
        );
    }

    /// Answers "does the simulated IOV from a fit match the fitted IOV?" directly, for the plain
    /// stochastic path (`mantra simulate --with-variability` on a model freshly fitted at the occasion level, no
    /// uncertainty report involved): simulate at scale from the *fitted* model — not the unfit
    /// starting model, which has a materially different Pi (`START.3 = 0.01` vs the fit's own
    /// value, asserted below to have actually moved away from `START.3`) — and check the empirical
    /// kappa variance recovers the fitted Pi. This draws through
    /// `mantra_engine::simulate_subject_occasion_aware_stochastic` directly rather than the new
    /// `simulate_population_occasion_aware_stochastic` population loop only because
    /// `SimulationReport`'s records carry `eta`, not `kappa` (mirroring the eta-only report's own
    /// convention) — `simulate.rs::tests::occasion_aware::
    /// population_records_match_direct_per_subject_calls_and_are_thread_count_invariant` already
    /// establishes that the population loop's records are bit-for-bit identical to calling this
    /// same per-subject function directly, so this is transitively evidence about the population
    /// loop too, not just the underlying kernel.
    #[test]
    fn simulated_kappa_variance_recovers_the_fitted_pi() {
        let (_package, population, _uncertainty, fitted_plan) = fitted_report(2);
        let fitted_pi = fitted_plan.occasion_block.as_ref().unwrap().pi[0][0];
        assert!(
            (fitted_pi - START.3).abs() > 0.005,
            "fitted Pi variance {fitted_pi} is suspiciously close to the unfit starting value \
             {}; this test needs the fit to have actually moved Pi to be meaningful",
            START.3
        );

        let subject = population.subjects.first().unwrap();
        let rule = &fitted_plan.occasion_block.as_ref().unwrap().rule;
        let schedule = mantra_engine::occasions::build_subject_schedule(rule, subject).unwrap();
        let config = SimulationConfig {
            with_residual_noise: false,
            ..SimulationConfig::default()
        };
        let n = 4000;
        let kappas: Vec<f64> = (0..n)
            .map(|replicate| {
                mantra_engine::simulate_subject_occasion_aware_stochastic(
                    &fitted_plan,
                    subject,
                    &schedule,
                    replicate,
                    &config,
                )
                .unwrap()
                .latent[1]
            })
            .collect();
        let mean = kappas.iter().sum::<f64>() / n as f64;
        let variance = kappas.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
        let relative_error = (variance - fitted_pi).abs() / fitted_pi;
        assert!(
            relative_error < 0.12,
            "simulated kappa variance {variance} does not match the fitted Pi {fitted_pi} \
             (relative error {relative_error})"
        );
    }

    /// Answers the same question for the `--parameter-uncertainty-report`-consuming path: the
    /// `ExecutableModelPlan` this crate's coordinate machinery actually builds for replicate `i`
    /// must carry exactly the Pi the report says draw `i` has (not the base model's Pi, and not
    /// some other draw's), where "the report" is itself built from the fit
    /// (`estimate_occasion_parameter_uncertainty` samples draws around the fitted point). A
    /// deterministic per-draw check, not a Monte Carlo recovery — the machinery under test
    /// (`apply_occasion_uncertainty_coordinates`) is a pure coordinate transform with no
    /// randomness of its own, so an exact-equality check is the right-strength test, and would
    /// directly catch e.g. an off-by-one in which draw's coordinates get applied to which
    /// replicate.
    #[test]
    fn applied_replicate_model_pi_matches_the_reported_draws_natural_pi_value() {
        let (package, _population, uncertainty, _fitted_plan) = fitted_report(3);
        let pi_index = uncertainty
            .parameters
            .iter()
            .position(|descriptor| descriptor.kind == OccasionNaturalParameterKind::PiVariance)
            .unwrap();
        let base = package.compile().unwrap();
        for draw in &uncertainty.draws {
            let coordinates = draw.coordinates.as_ref().unwrap();
            let natural_values = draw.natural_values.as_ref().unwrap();
            let expected_pi = natural_values[pi_index];
            let applied = apply_occasion_uncertainty_coordinates(&base, coordinates).unwrap();
            let applied_pi = applied.occasion_block.as_ref().unwrap().pi[0][0];
            assert!(
                (applied_pi - expected_pi).abs() < 1e-8,
                "draw {}: applied replicate model Pi {applied_pi} does not match the reported \
                 draw's natural Pi value {expected_pi}",
                draw.draw
            );
        }
    }

    /// A report is consumed one draw per replicate or not at all: another schema, another model,
    /// an unqualified report without the caller's opt-in, a covariance-only report, a draw count
    /// that is not the replicate count, a draw record that is out of order or incomplete, and a
    /// model with no occasion block are each refused by name.
    #[test]
    fn a_report_that_does_not_line_up_with_the_request_is_refused_by_name() {
        let (package, population, report, _fitted_plan) = fitted_report(2);
        let policy = RuntimePolicy::default();
        let config = |replicates: usize| OccasionUncertaintySimulationConfig {
            simulation: SimulationConfig {
                grid_rows: Default::default(),
                seed: 11,
                replicates,
                with_random_effects: false,
                with_residual_noise: false,
                run_id: Some("occasion-refusals".into()),
                capture_failures: false,
                generic_ode_solver: mantra_model::GenericOdeSolverPolicy::default(),
            },
            allow_unqualified_parameter_uncertainty: false,
        };
        let refusal = |package: &ModelPackage,
                       report: &OccasionParameterUncertaintyReport,
                       config: &OccasionUncertaintySimulationConfig| {
            match simulate_occasion_population_with_uncertainty_report(
                package,
                &population,
                &policy,
                config,
                report,
            ) {
                Err(MantraError::Validation(message)) => message,
                other => panic!("expected a validation error, got {:?}", other.err()),
            }
        };

        let mut wrong_schema = report.clone();
        wrong_schema.schema_version = "mantra.occasion-parameter-uncertainty-report/v0".into();
        assert_eq!(
            refusal(&package, &wrong_schema, &config(2)),
            "unsupported occasion parameter uncertainty report schema \
             mantra.occasion-parameter-uncertainty-report/v0"
        );
        let mut other_model = report.clone();
        other_model.source_model_hash = "0".repeat(64);
        assert_eq!(
            refusal(&package, &other_model, &config(2)),
            "occasion parameter uncertainty report does not match the supplied model package"
        );
        let mut unqualified = report.clone();
        unqualified.qualification.qualified = false;
        assert_eq!(
            refusal(&package, &unqualified, &config(2)),
            "occasion parameter uncertainty report is unqualified; explicit caller opt-in is \
             required"
        );
        let mut covariance_only = report.clone();
        covariance_only.request.draws = None;
        assert_eq!(
            refusal(&package, &covariance_only, &config(2)),
            "occasion parameter uncertainty report contains covariance only; simulation requires \
             draws"
        );
        assert_eq!(
            refusal(&package, &report, &config(3)),
            "simulation requires exactly 3 evaluated successful occasion uncertainty draws and no \
             replacement; report has 2 requested, 2 evaluated, 2 successful, 0 failed, and 2 draw \
             records"
        );

        let mut out_of_order = report.clone();
        out_of_order.draws[1].draw = 7;
        let order = "occasion uncertainty draw record 1 must have matching index and ok status";
        assert_eq!(refusal(&package, &out_of_order, &config(2)), order);
        let mut not_ok = report.clone();
        not_ok.draws[1].status = Status::Failed;
        assert_eq!(refusal(&package, &not_ok, &config(2)), order);
        let mut no_coordinates = report.clone();
        no_coordinates.draws[1].coordinates = None;
        assert_eq!(
            refusal(&package, &no_coordinates, &config(2)),
            "occasion uncertainty draw 1 has no successful coordinates"
        );
        let mut no_natural_values = report.clone();
        no_natural_values.draws[0].natural_values = None;
        assert_eq!(
            refusal(&package, &no_natural_values, &config(2)),
            "occasion uncertainty draw 0 has no successful natural values"
        );
        let mut short_natural_values = report.clone();
        let parameters = short_natural_values.parameters.len();
        short_natural_values.draws[0]
            .natural_values
            .as_mut()
            .unwrap()
            .pop();
        assert_eq!(
            refusal(&package, &short_natural_values, &config(2)),
            format!(
                "occasion uncertainty draw 0 natural-value dimension mismatch: expected \
                 {parameters}, got {}",
                parameters - 1
            )
        );
        let mut short_coordinates = report.clone();
        short_coordinates.draws[0]
            .coordinates
            .as_mut()
            .unwrap()
            .pop();
        let expected = short_coordinates.draws[1]
            .coordinates
            .as_ref()
            .unwrap()
            .len();
        assert_eq!(
            refusal(&package, &short_coordinates, &config(2)),
            format!(
                "occasion uncertainty draw coordinate dimension mismatch: expected {expected}, \
                 got {}",
                expected - 1
            )
        );

        // A model with no occasion-level block is for the eta-only consumer.
        let eta_only = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package;
        let mut for_eta_only = report.clone();
        for_eta_only.source_model_hash = eta_only.semantic_hash().unwrap();
        assert_eq!(
            refusal(&eta_only, &for_eta_only, &config(2)),
            "simulate_occasion_population_with_uncertainty_report needs an occasion-level \
             random-effect block; use simulate_population_with_uncertainty_report for an \
             eta-only model"
        );
    }
}
