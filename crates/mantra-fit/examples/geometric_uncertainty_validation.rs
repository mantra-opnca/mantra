//! Issue #39 research harness: single-pass geometric uncertainty, heterogeneous charts, and an
//! iterative SIR extension.
//! Generates `validation/geometric_uncertainty/reports/draws.json`.
use mantra_types::math;

use std::fs;
use std::path::{Path, PathBuf};

use mantra_data::compile_events;
use mantra_fit::geometric_uncertainty::{
    affine_draw, apply_box_cox, box_cox_log_abs_jacobian, connection_corrected_draw,
    deterministic_resample_without_replacement, fit_box_cox_transforms, invert_box_cox,
    normalize_log_weights, standard_normal_draws, summarize_parameter_draws, BoxCoxTransform,
    ExperimentalMetricKind, ParameterPoint, PopulationMetricField,
};
use mantra_fit::FitResult;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_manifolds::{exponential_map, levi_civita_connection, GeodesicConfig, MetricTensor};
use mantra_model::{cholesky, RuntimePolicy};
use serde_json::{json, Value};

const SEED: u64 = 20_260_908;
// Full-mode draw count and SIR schedule (issue #75/#39). Two matched SIR iterations are enough
// for the conventional block-covariance arm's resampled dOFV quantile curve to lie at or below
// the chi-square reference within sampling noise on both qualified fixtures — a bounded
// comparator, not an ESS- or covariance-convergence loop, so the smoke schedule below keeps the
// same two-iteration shape and each iteration's resample:sample ratio, only shrinking the raw
// sample volume (issue #168 — same trade-off `calibration_ladder.rs`'s `--replicates` makes).
const DRAW_COUNT_FULL: usize = 128;
const SIR_SCHEDULE_FULL: &[(usize, usize)] = &[(1000, 200), (1000, 400)];
const DRAW_COUNT_SMOKE: usize = 32;
const SIR_SCHEDULE_SMOKE: &[(usize, usize)] = &[(250, 50), (250, 100)];

/// Issue #168: this harness ran the full draw/SIR schedule above every commit inside
/// `just validation`. `--mode smoke` selects the reduced schedule (same two-iteration structure
/// and resample ratios, ~4x less raw Monte Carlo volume) for the inline `just validation` slice;
/// `--mode full` (default, matching every invocation before this flag existed) is the on-demand
/// `just geometric-uncertainty-full` recipe.
fn parse_args() -> (usize, &'static [(usize, usize)], PathBuf) {
    let mut mode = "full";
    let mut output = None;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = match args[i + 1].as_str() {
                    "smoke" => "smoke",
                    "full" => "full",
                    other => panic!("--mode expects smoke|full, got '{other}'"),
                };
                i += 2;
            }
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    // Without `--output`, a smoke run writes the smoke-marked report, never the full one (issue
    // #273).
    let output = output.unwrap_or_else(|| {
        root.join("validation/geometric_uncertainty/reports")
            .join(if mode == "smoke" {
                "draws_smoke.json"
            } else {
                "draws.json"
            })
    });
    if mode == "smoke" {
        (DRAW_COUNT_SMOKE, SIR_SCHEDULE_SMOKE, output)
    } else {
        (DRAW_COUNT_FULL, SIR_SCHEDULE_FULL, output)
    }
}

fn regularized_metric(
    values: Vec<Vec<f64>>,
    initial_ridge: f64,
) -> Result<(MetricTensor, f64), Box<dyn std::error::Error>> {
    let mut ridge = initial_ridge;
    for _ in 0..14 {
        let mut candidate = values.clone();
        for (i, row) in candidate.iter_mut().enumerate() {
            row[i] += ridge * row[i].abs().max(1.0);
        }
        if let Ok(metric) = MetricTensor::new(candidate) {
            return Ok((metric, ridge));
        }
        ridge *= 10.0;
    }
    Err("metric could not be stabilized by the declared diagonal ridge sequence".into())
}

/// Plain (unweighted) sample covariance of the resampled vectors. PsN computes
/// `empirical_statistics` on the `resampled_params_arr` (the actual resampled set), which gives
/// an unweighted sample covariance — not a weighted second moment over all candidates.
fn sample_covariance(values: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = values.len();
    let d = if n > 0 { values[0].len() } else { 0 };
    let center: Vec<f64> = (0..d)
        .map(|j| values.iter().map(|v| v[j]).sum::<f64>() / n as f64)
        .collect();
    let mut cov = vec![vec![0.0; d]; d];
    for v in values {
        for i in 0..d {
            for j in 0..d {
                cov[i][j] += (v[i] - center[i]) * (v[j] - center[j]);
            }
        }
    }
    let denom = (n - 1).max(1) as f64;
    for row in &mut cov {
        for val in row.iter_mut() {
            *val /= denom;
        }
    }
    cov
}

fn cap_correlations(covariance: &mut [Vec<f64>], cap: f64) {
    for i in 0..covariance.len() {
        for j in 0..i {
            let denominator = (covariance[i][i] * covariance[j][j]).sqrt();
            if denominator > 0.0 {
                let correlation = covariance[i][j] / denominator;
                if correlation.abs() > cap {
                    covariance[i][j] = correlation.signum() * cap * denominator;
                    covariance[j][i] = covariance[i][j];
                }
            }
        }
    }
}

fn stabilized_covariance(
    mut covariance: Vec<Vec<f64>>,
) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
    cap_correlations(&mut covariance, 0.8);
    let mut ridge = 1e-10;
    for _ in 0..12 {
        let mut candidate = covariance.clone();
        for (i, row) in candidate.iter_mut().enumerate() {
            row[i] += ridge * row[i].abs().max(1.0);
        }
        if cholesky(&candidate).is_ok() {
            return Ok(candidate);
        }
        ridge *= 10.0;
    }
    Err("adapted Box-Cox covariance is not positive definite".into())
}

fn natural_covariance_from_coordinate_precision(
    metric: &MetricTensor,
    fitted: &ParameterPoint,
) -> Result<Vec<Vec<f64>>, mantra_types::MantraError> {
    let dimension = fitted.coordinates.len();
    let mut coordinate_covariance = vec![vec![0.0; dimension]; dimension];
    for column in 0..dimension {
        let mut basis = vec![0.0; dimension];
        basis[column] = 1.0;
        let solution = metric.inverse_action(&basis)?;
        for row in 0..dimension {
            coordinate_covariance[row][column] = solution[row];
        }
    }
    let jacobian = &fitted.natural_jacobian;
    let mut natural_covariance = vec![vec![0.0; dimension]; dimension];
    for i in 0..dimension {
        for j in 0..dimension {
            for a in 0..dimension {
                for b in 0..dimension {
                    natural_covariance[i][j] +=
                        jacobian[i][a] * coordinate_covariance[a][b] * jacobian[j][b];
                }
            }
        }
    }
    Ok(natural_covariance)
}

fn audit_draws<F>(
    label: &str,
    field: &PopulationMetricField<'_>,
    normals: &[Vec<f64>],
    draw: F,
    base_nll: f64,
) -> Value
where
    F: Fn(&[f64]) -> Result<Vec<f64>, mantra_types::MantraError>,
{
    let mut successful = Vec::new();
    let mut points = Vec::new();
    let mut failures = Vec::new();
    let mut below_base = 0usize;
    for (index, normal) in normals.iter().enumerate() {
        let outcome = draw(normal).and_then(|coordinates| {
            let point = field.parameter_point_at(&coordinates)?;
            field.laplace_nll_at(&coordinates).map(|nll| (point, nll))
        });
        match outcome {
            Ok((point, nll)) => {
                let delta_nll = nll - base_nll;
                below_base += usize::from(delta_nll < -1e-8);
                successful.push(json!({
                    "replicate": index,
                    "standard_normal": normal,
                    "coordinates": point.coordinates,
                    "natural_values": point.natural_values,
                    "nll": nll,
                    "delta_nll": delta_nll,
                    "d_ofv": 2.0 * delta_nll,
                }));
                points.push(point);
            }
            Err(error) => failures.push(json!({"replicate":index,"error":error.to_string()})),
        }
    }
    let fitted = field
        .parameter_point_at(&field.coordinates().expect("fitted coordinates"))
        .expect("fitted point");
    let summaries = summarize_parameter_draws(
        &field
            .natural_parameter_descriptors()
            .expect("parameter descriptors"),
        &fitted,
        &points,
    )
    .expect("draw summaries");
    json!({
        "method": label,
        "attempted": normals.len(),
        "successful": successful.len(),
        "failed": failures.len(),
        "below_base_objective": below_base,
        "parameter_summaries": summaries,
        "draws": successful,
        "failures": failures,
    })
}

#[derive(Clone)]
struct Candidate {
    attempt: usize,
    z: Vec<f64>,
    point: ParameterPoint,
    delta_nll: f64,
    log_q_natural: f64,
    log_q_declared: f64,
    log_weight_conventional: f64,
    log_weight_natural: f64,
    log_weight_declared: f64,
}

struct AdaptedProposal {
    transforms: Vec<BoxCoxTransform>,
    transformed_center: Vec<f64>,
    lower: Vec<Vec<f64>>,
}

fn draw_from_adapted(
    field: &PopulationMetricField<'_>,
    proposal: &AdaptedProposal,
    z: &[f64],
) -> Result<(ParameterPoint, f64, f64, f64), mantra_types::MantraError> {
    let mut transformed = proposal.transformed_center.clone();
    for (i, value) in transformed.iter_mut().enumerate() {
        *value += (0..=i).map(|j| proposal.lower[i][j] * z[j]).sum::<f64>();
    }
    let natural = invert_box_cox(&transformed, &proposal.transforms)?;
    let coordinates = field.coordinates_from_natural_values(&natural)?;
    let point = field.parameter_point_at(&coordinates)?;
    let log_q_y = -0.5 * z.iter().map(|value| value * value).sum::<f64>();
    let log_q_natural = log_q_y + box_cox_log_abs_jacobian(&natural, &proposal.transforms)?;
    let log_q_declared = log_q_natural + point.log_abs_natural_jacobian_determinant;
    Ok((point, log_q_y, log_q_natural, log_q_declared))
}

fn candidate_json(candidate: &Candidate, natural_weight: f64, declared_weight: f64) -> Value {
    json!({
        "attempt": candidate.attempt,
        "standard_normal": candidate.z,
        "coordinates": candidate.point.coordinates,
        "natural_values": candidate.point.natural_values,
        "delta_nll": candidate.delta_nll,
        "d_ofv": 2.0 * candidate.delta_nll,
        "log_q_natural": candidate.log_q_natural,
        "log_q_declared": candidate.log_q_declared,
        "log_weight_conventional": candidate.log_weight_conventional,
        "log_weight_natural": candidate.log_weight_natural,
        "log_weight_declared": candidate.log_weight_declared,
        "normalized_weight_natural": natural_weight,
        "normalized_weight_declared": declared_weight,
    })
}

fn run_sir_arm(
    arm: &str,
    field: &PopulationMetricField<'_>,
    initial_metric: &MetricTensor,
    fixture_seed: u64,
    base_nll: f64,
    sir_schedule: &[(usize, usize)],
) -> Result<Value, Box<dyn std::error::Error>> {
    let base_coordinates = field.coordinates()?;
    let fitted = field.parameter_point_at(&base_coordinates)?;
    let descriptors = field.natural_parameter_descriptors()?;
    let dimension = base_coordinates.len();
    let initial_natural_covariance =
        natural_covariance_from_coordinate_precision(initial_metric, &fitted)?;
    let initial_natural_lower = cholesky(&initial_natural_covariance)?;
    let mut proposal: Option<AdaptedProposal> = None;
    let mut iterations = Vec::new();

    for (iteration_index, &(sample_count, resample_count)) in sir_schedule.iter().enumerate() {
        let normals = standard_normal_draws(
            fixture_seed + 10_000 * iteration_index as u64,
            sample_count,
            dimension,
        );
        let mut candidates = Vec::new();
        let mut failures = Vec::new();
        for (attempt, z) in normals.iter().enumerate() {
            let drawn = if let Some(proposal) = &proposal {
                draw_from_adapted(field, proposal, z)
            } else {
                let mut natural_values = fitted.natural_values.clone();
                for (i, value) in natural_values.iter_mut().enumerate() {
                    *value += (0..=i)
                        .map(|j| initial_natural_lower[i][j] * z[j])
                        .sum::<f64>();
                }
                field
                    .coordinates_from_natural_values(&natural_values)
                    .and_then(|coordinates| {
                        let point = field.parameter_point_at(&coordinates)?;
                        let log_q_natural = -0.5 * z.iter().map(|value| value * value).sum::<f64>();
                        let log_q_declared =
                            log_q_natural + point.log_abs_natural_jacobian_determinant;
                        Ok((point, log_q_natural, log_q_natural, log_q_declared))
                    })
            };
            match drawn.and_then(
                |(point, log_q_transformed, log_q_natural, log_q_declared)| {
                    field
                        .laplace_nll_at(&point.coordinates)
                        .map(|nll| (point, log_q_transformed, log_q_natural, log_q_declared, nll))
                },
            ) {
                Ok((point, log_q_transformed, log_q_natural, log_q_declared, nll)) => {
                    let delta_nll = nll - base_nll;
                    candidates.push(Candidate {
                        attempt,
                        z: z.clone(),
                        point,
                        delta_nll,
                        log_q_natural,
                        log_q_declared,
                        log_weight_conventional: -delta_nll - log_q_transformed,
                        log_weight_natural: -delta_nll - log_q_natural,
                        log_weight_declared: -delta_nll - log_q_declared,
                    });
                }
                Err(error) => failures.push(json!({"attempt":attempt,"error":error.to_string()})),
            }
        }
        if candidates.len() < resample_count {
            return Err(format!(
                "{arm} iteration {} has {} successful candidates for {} resamples",
                iteration_index + 1,
                candidates.len(),
                resample_count
            )
            .into());
        }
        let natural_logs: Vec<f64> = candidates
            .iter()
            .map(|candidate| candidate.log_weight_natural)
            .collect();
        let declared_logs: Vec<f64> = candidates
            .iter()
            .map(|candidate| candidate.log_weight_declared)
            .collect();
        let conventional_logs: Vec<f64> = candidates
            .iter()
            .map(|candidate| candidate.log_weight_conventional)
            .collect();
        let (conventional_weights, conventional_ess) = normalize_log_weights(&conventional_logs)?;
        let (natural_weights, natural_ess) = normalize_log_weights(&natural_logs)?;
        let (declared_weights, declared_ess) = normalize_log_weights(&declared_logs)?;
        let resample_seed = fixture_seed + 500_000 + iteration_index as u64;
        // PsN cap_resampling=1: without-replacement resampling for all three measure arms.
        let conventional_indices = deterministic_resample_without_replacement(
            &conventional_weights,
            resample_count,
            resample_seed,
        )?;
        let natural_indices = deterministic_resample_without_replacement(
            &natural_weights,
            resample_count,
            resample_seed,
        )?;
        let declared_indices = deterministic_resample_without_replacement(
            &declared_weights,
            resample_count,
            resample_seed,
        )?;
        let conventional_points: Vec<ParameterPoint> = conventional_indices
            .iter()
            .map(|&index| candidates[index].point.clone())
            .collect();
        let natural_points: Vec<ParameterPoint> = natural_indices
            .iter()
            .map(|&index| candidates[index].point.clone())
            .collect();
        let declared_points: Vec<ParameterPoint> = declared_indices
            .iter()
            .map(|&index| candidates[index].point.clone())
            .collect();

        // Covariance adaptation: PsN calls empirical_statistics on the resampled_params_arr
        // (the actual resampled set, unweighted). Fit Box-Cox transforms from the resampled
        // natural values, compute sample covariance in Box-Cox space, then build the proposal
        // as MVN(boxcox(MLE), Σ_boxcox) with back-transformation to natural scale.
        let resampled_natural_values: Vec<Vec<f64>> = conventional_indices
            .iter()
            .map(|&index| candidates[index].point.natural_values.clone())
            .collect();
        let transforms = fit_box_cox_transforms(&resampled_natural_values, &fitted.natural_values)?;
        let transformed_center = apply_box_cox(&fitted.natural_values, &transforms)?;
        let resampled_boxcox: Vec<Vec<f64>> = resampled_natural_values
            .iter()
            .map(|v| apply_box_cox(v, &transforms))
            .collect::<mantra_types::Result<Vec<_>>>()?;
        let covariance = stabilized_covariance(sample_covariance(&resampled_boxcox))?;
        proposal = Some(AdaptedProposal {
            transformed_center,
            transforms: transforms.clone(),
            lower: cholesky(&covariance)?,
        });
        let candidate_audit_sample: Vec<Value> = candidates
            .iter()
            .zip(natural_weights.iter().zip(&declared_weights))
            .take(8)
            .map(|(candidate, (&natural_weight, &declared_weight))| {
                candidate_json(candidate, natural_weight, declared_weight)
            })
            .collect();
        let is_final = iteration_index + 1 == sir_schedule.len();
        iterations.push(json!({
            "iteration": iteration_index + 1,
            "candidate_attempts": sample_count,
            "candidate_successes": candidates.len(),
            "candidate_failures": failures.len(),
            "resamples": resample_count,
            "conventional_sir_measure": {
                "effective_sample_size": conventional_ess,
                "maximum_normalized_weight": conventional_weights.iter().copied().fold(0.0_f64, f64::max),
                "resampled_d_ofv": conventional_indices.iter().map(|&index| 2.0 * candidates[index].delta_nll).collect::<Vec<_>>(),
                "source_attempts": conventional_indices.iter().map(|&index| candidates[index].attempt).collect::<Vec<_>>(),
                "final_natural_values": is_final.then(|| conventional_points.iter().map(|point| point.natural_values.clone()).collect::<Vec<_>>()),
                "parameter_summaries": summarize_parameter_draws(&descriptors, &fitted, &conventional_points)?,
            },
            "natural_measure": {
                "effective_sample_size": natural_ess,
                "maximum_normalized_weight": natural_weights.iter().copied().fold(0.0_f64, f64::max),
                "resampled_d_ofv": natural_indices.iter().map(|&index| 2.0 * candidates[index].delta_nll).collect::<Vec<_>>(),
                "source_attempts": natural_indices.iter().map(|&index| candidates[index].attempt).collect::<Vec<_>>(),
                "final_natural_values": is_final.then(|| natural_points.iter().map(|point| point.natural_values.clone()).collect::<Vec<_>>()),
                "parameter_summaries": summarize_parameter_draws(&descriptors, &fitted, &natural_points)?,
            },
            "declared_coordinate_measure": {
                "effective_sample_size": declared_ess,
                "maximum_normalized_weight": declared_weights.iter().copied().fold(0.0_f64, f64::max),
                "resampled_d_ofv": declared_indices.iter().map(|&index| 2.0 * candidates[index].delta_nll).collect::<Vec<_>>(),
                "source_attempts": declared_indices.iter().map(|&index| candidates[index].attempt).collect::<Vec<_>>(),
                "final_natural_values": is_final.then(|| declared_points.iter().map(|point| point.natural_values.clone()).collect::<Vec<_>>()),
                "parameter_summaries": summarize_parameter_draws(&descriptors, &fitted, &declared_points)?,
            },
            "box_cox_for_next_iteration": transforms,
            "adapted_covariance_for_next_iteration": covariance,
            "candidate_d_ofv": candidates.iter().map(|candidate| 2.0 * candidate.delta_nll).collect::<Vec<_>>(),
            // Resampled natural values (from the conventional without-replacement resample set)
            // provided so the independent oracle can verify the Box-Cox-space sample covariance.
            "resampled_natural_values_for_covariance_oracle": (arm == "current_block_covariance" && iteration_index < 2).then(|| resampled_natural_values.clone()),
            "natural_log_weights": natural_logs,
            "declared_log_weights": declared_logs,
            "conventional_log_weights": conventional_logs,
            "candidate_audit_sample": candidate_audit_sample,
            "failures": failures,
        }));
    }
    Ok(json!({
        "arm": arm,
        "initial_proposal": "multivariate normal on the natural fitted parameter vector, using the delta-transformed coordinate covariance and rejection of invalid bounded/SPD candidates",
        "adaptation_measure": "PsN-matched: Box-Cox transforms fitted from the resampled set (without-replacement resample); sample covariance computed in Box-Cox space from the resampled vectors",
        "sensitivity_measures": ["natural fitted theta/residual/Omega-lower-triangle Lebesgue measure", "declared fitted-coordinate Lebesgue measure with coordinate Jacobian"],
        "recenter": false,
        "correlation_cap": 0.8,
        "resampling": "without-replacement sampling-importance-resampling (PsN cap_resampling=1 default); Box-Cox adaptation from resampled vectors",
        "iterations": iterations,
    }))
}

fn run_fixture(
    root: &Path,
    fixture: &str,
    fit_path: &str,
    fixture_seed: u64,
    draw_count: usize,
    sir_schedule: &[(usize, usize)],
) -> Result<Value, Box<dyn std::error::Error>> {
    let fit: FitResult = serde_json::from_slice(&fs::read(root.join(fit_path))?)?;
    if !fit.converged {
        return Err(format!("{fixture} fit did not converge").into());
    }
    let model = fit.model.compile()?;
    let event_bytes =
        fs::read(root.join("validation/geometric_uncertainty/fixtures/population.events.json"))?;
    let events = mantra_data::load_event_document(&event_bytes)?;
    let population = compile_events(&events.document.records)?;
    let omega_free_parameters = fit.model.random_effects[0].effects.len()
        * (fit.model.random_effects[0].effects.len() + 1)
        / 2;
    if population.subjects.len() < 10 * omega_free_parameters {
        return Err(format!(
            "{fixture} has {} subjects for {omega_free_parameters} free Omega terms; validation requires at least ten subjects per term",
            population.subjects.len()
        )
        .into());
    }
    if fit.population_evaluation.failed_subjects != 0
        || fit.population_evaluation.evaluated_subjects != population.subjects.len()
    {
        return Err(format!("{fixture} did not evaluate every subject successfully").into());
    }
    if !fit.boundary_diagnostics.is_empty() {
        return Err(format!("{fixture} triggered fitted-point boundary diagnostics").into());
    }
    let diagnostics = fit
        .diagnostics
        .as_ref()
        .ok_or_else(|| format!("{fixture} has no population diagnostics"))?;
    if diagnostics
        .eta_shrinkage
        .iter()
        .any(|entry| entry.sd_shrinkage_percent.abs() > 20.0)
    {
        return Err(format!("{fixture} exceeded the 20% empirical eta SD shrinkage gate").into());
    }
    let policy = RuntimePolicy::default();
    let observed_field = PopulationMetricField::new(
        &model,
        &population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        1e-6,
    )?;
    let expected_field = PopulationMetricField::new(
        &model,
        &population,
        &policy,
        ExperimentalMetricKind::ExpectedBlockProduct,
        1e-4,
        1e-6,
    )?;
    let coordinates = observed_field.coordinates()?;
    let dimension = coordinates.len();
    let fitted_point = observed_field.parameter_point_at(&coordinates)?;
    let descriptors = observed_field.natural_parameter_descriptors()?;
    let base_nll = observed_field.laplace_nll_at(&coordinates)?;
    let (_, observed_closure) =
        population_laplace_nll_implicit_function_theorem_closure(&model, &population, &policy)?;
    let (observed_metric, observed_ridge_used) =
        regularized_metric(observed_closure.information.values.clone(), 1e-6)?;
    let expected_metric = expected_field.metric_at(&coordinates)?;
    let metric_jet = expected_field.metric_jet(2e-4)?;
    let connection = levi_civita_connection(&metric_jet)?;
    let normals = standard_normal_draws(fixture_seed, draw_count, dimension);

    let p = model.fixed_log_coordinates().len();
    let full = &observed_closure.information.values;
    let mut current_values = vec![vec![0.0; dimension]; dimension];
    for i in 0..p {
        for j in 0..p {
            current_values[i][j] = full[i][j];
        }
    }
    for i in p..dimension {
        current_values[i][i] = full[i][i];
    }
    let (current_metric, current_ridge_used) = regularized_metric(current_values, 1e-6)?;
    let methods = vec![
        audit_draws(
            "current_dense_fixed_diagonal_variance_blocks",
            &observed_field,
            &normals,
            |z| affine_draw(&coordinates, &current_metric, z, 1.0),
            base_nll,
        ),
        audit_draws(
            "full_observed_hessian_affine_retraction",
            &observed_field,
            &normals,
            |z| affine_draw(&coordinates, &observed_metric, z, 1.0),
            base_nll,
        ),
        audit_draws(
            "expected_block_product_affine_retraction",
            &expected_field,
            &normals,
            |z| affine_draw(&coordinates, &expected_metric, z, 1.0),
            base_nll,
        ),
        audit_draws(
            "expected_block_product_connection_corrected",
            &expected_field,
            &normals,
            |z| connection_corrected_draw(&coordinates, &expected_metric, &connection, z, 1.0),
            base_nll,
        ),
    ];
    let sir_arms = vec![
        run_sir_arm(
            "current_block_covariance",
            &observed_field,
            &current_metric,
            fixture_seed + 1_000_000,
            base_nll,
            sir_schedule,
        )?,
        run_sir_arm(
            "full_observed_hessian",
            &observed_field,
            &observed_metric,
            fixture_seed + 1_000_000,
            base_nll,
            sir_schedule,
        )?,
        run_sir_arm(
            "expected_block_product",
            &observed_field,
            &expected_metric,
            fixture_seed + 1_000_000,
            base_nll,
            sir_schedule,
        )?,
    ];
    Ok(json!({
        "fixture": fixture,
        "fit_report": fit_path,
        "fit_objective": fit.objective,
        "dimension": dimension,
        "conditional_eta_dimension_per_subject": model.eta_dimension(),
        "subjects": population.subjects.len(),
        "qualification": {
            "minimum_subjects_per_free_omega_term": 10,
            "free_omega_terms": omega_free_parameters,
            "subjects_per_free_omega_term": population.subjects.len() as f64 / omega_free_parameters as f64,
            "failed_subjects": fit.population_evaluation.failed_subjects,
            "boundary_diagnostics": &fit.boundary_diagnostics,
            "eta_sd_shrinkage_percent": diagnostics.eta_shrinkage.iter().map(|entry| (&entry.name, entry.sd_shrinkage_percent)).collect::<Vec<_>>(),
        },
        "parameter_descriptors": descriptors,
        "base_coordinates": fitted_point.coordinates,
        "base_natural_values": fitted_point.natural_values,
        "base_nll": base_nll,
        "metrics": {
            "observed": observed_field.provenance()?,
            "expected": expected_field.provenance()?,
            "observed_log_determinant": observed_metric.log_determinant(),
            "expected_log_determinant": expected_metric.log_determinant(),
            "observed_effective_ridge": observed_ridge_used,
            "current_approximation_effective_ridge": current_ridge_used,
            "observed_values": observed_metric.values(),
            "expected_values": expected_metric.values(),
            "expected_derivatives": metric_jet.derivatives,
            "expected_christoffel_symbols": connection.coefficients,
        },
        "methods": methods,
        "sir_arms": sir_arms,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (draw_count, sir_schedule, output) = parse_args();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let analytic_geodesic = exponential_map(
        &[0.2],
        &[0.4],
        GeodesicConfig {
            integration_steps: 64,
            metric_derivative_step: 1e-5,
        },
        |x| MetricTensor::new(vec![vec![math::exp(2.0 * x[0])]]),
    )?;
    let fixtures = vec![
        run_fixture(
            &root,
            "positive_only_well_characterized_oral",
            "validation/geometric_uncertainty/reports/positive_fit.json",
            SEED,
            draw_count,
            sir_schedule,
        )?,
        run_fixture(
            &root,
            "mixed_real_bounded_well_characterized_oral",
            "validation/geometric_uncertainty/reports/mixed_domain_fit.json",
            SEED + 100,
            draw_count,
            sir_schedule,
        )?,
    ];
    let report = json!({
        "schema_version": "mantra.geometric-uncertainty-spike/v1alpha3",
        "research_status": "experimental_not_supported_api",
        "objective": "LaplaceContinuous",
        "parameter_measures": {
            "primary": "single-pass dOFV and uncertainty summaries in declared and natural parameter scales",
            "secondary": "declared fitted-coordinate Lebesgue measure; sensitivity analysis only",
            "claim_limit": "neither measure is coordinate invariant or asserted to define a posterior/confidence distribution",
        },
        "draw_count": draw_count,
        "sir_schedule": sir_schedule,
        "sir_role": "secondary extension; current block covariance is the conventional reference initializer",
        "seed": SEED,
        "analytical_geodesic_fixture": {
            "metric": "g(x)=exp(2x)",
            "initial_coordinate": 0.2,
            "initial_velocity": 0.4,
            "expected_endpoint": 0.2 + math::ln_1p(0.4_f64),
            "computed_endpoint": analytic_geodesic.coordinates[0],
        },
        "fixtures": fixtures,
    });
    if let Some(report_dir) = output.parent() {
        fs::create_dir_all(report_dir)?;
    }
    fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "wrote single-pass geometric uncertainty and SIR-extension validation report to {}",
        output.display()
    );
    Ok(())
}
