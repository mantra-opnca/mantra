//! Draws from a population prior and its prior-predictive simulation (issue #202,
//! `mantra prior predictive`): each draw sets the coordinates the prior covers, every other
//! population parameter stays at the model's value, and the drawn models are simulated as one
//! stochastic replicate each. A check of what a prior implies for the data before any fit.
//!
//! Each factor is drawn exactly in its own variable and measure: a normal or Student-t on a
//! natural value is truncated to the parameter's domain by rejection (counted), a lognormal,
//! beta or inverse-gamma by its own sampler, an inverse-Wishart by Bartlett's construction.
//! An improper (`flat`) factor has no draws, and a prior with one is refused.

use super::bound::{BoundPopulationPrior, VectorOrder};
use super::families::ScalarKind;
use super::ordered_normal::OrderedNormalDensity;
use super::resolve::{PriorVariable, ResolvedFactor, ResolvedPopulationPrior};
use mantra_data::SegmentedPopulation;
use mantra_engine::rng::KeyedRng;
use mantra_engine::{SimulationConfig, SimulationReport};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The schema id of a prior-predictive report.
pub const PRIOR_PREDICTIVE_REPORT_SCHEMA: &str = "mantra.population-prior-predictive/v1alpha1";

/// The most attempts a truncated draw takes before the prior is refused as giving its domain too
/// little probability to sample.
const MAX_REJECTIONS: usize = 100_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriorPredictiveReport {
    pub schema_version: String,
    pub population_prior_digest: String,
    pub seed: u64,
    /// One draw per simulated replicate.
    pub draws: usize,
    /// Draws of a truncated factor refused because they fell outside the parameter's domain.
    pub truncation_rejections: usize,
    /// The chart coordinates the prior covers, in the model's chart order.
    pub coordinate_labels: Vec<String>,
    /// Each draw's values of those coordinates.
    pub draw_coordinates: Vec<Vec<f64>>,
    /// Each draw's population parameter values, by id.
    pub draw_parameters: Vec<Vec<(String, f64)>>,
    pub simulation: SimulationReport,
}

fn normal(rng: &mut KeyedRng) -> f64 {
    rng.sample_standard_normal()
}

/// One draw of a scalar family's variable.
fn draw_scalar(kind: &ScalarKind, rng: &mut KeyedRng) -> f64 {
    match *kind {
        ScalarKind::Normal { mean, sd } => mean + sd * normal(rng),
        ScalarKind::Lognormal { mu, sigma } => math::exp(mu + sigma * normal(rng)),
        ScalarKind::StudentT {
            nu,
            location,
            scale,
        } => {
            let chi_square = 2.0 * rng.sample_gamma(0.5 * nu);
            location + scale * normal(rng) / (chi_square / nu).sqrt()
        }
        ScalarKind::Beta { alpha, beta } => rng.sample_beta(alpha, beta),
        ScalarKind::InverseGamma { alpha, beta } => beta / rng.sample_gamma(alpha),
    }
}

/// Whether a natural value lies inside a truncation interval.
fn inside(value: f64, truncation: Option<(Option<f64>, Option<f64>)>) -> bool {
    match truncation {
        None => true,
        Some((lower, upper)) => lower.is_none_or(|l| value > l) && upper.is_none_or(|u| value < u),
    }
}

fn to_chart(variable: &PriorVariable, value: f64) -> Result<f64> {
    match variable {
        PriorVariable::Chart => Ok(value),
        PriorVariable::Natural { chart } => chart.to_coordinate(value),
    }
}

fn lower_cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    mantra_model::cholesky(matrix)
}

/// One draw of an inverse-Wishart's log-Cholesky coordinates: `Omega = (L_Psi A^-T)(L_Psi A^-T)^T`
/// with `A` Bartlett's factor of a `Wishart(nu, I)`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn draw_inverse_wishart(
    density: &super::inverse_wishart::InverseWishartDensity,
    rng: &mut KeyedRng,
) -> Result<Vec<f64>> {
    if !density.held.is_empty() {
        return Err(MantraError::Validation(
            "population prior: a prior-predictive draw of an inverse-Wishart over a unit that holds \
             a covariance cell (issue #209) is refused: the Bartlett draw is of the whole matrix, \
             which is not on the held slice, and the prior on the slice has no sampler here"
                .into(),
        ));
    }
    let q = density.q;
    let mut a = vec![vec![0.0; q]; q];
    for i in 0..q {
        a[i][i] = (2.0 * rng.sample_gamma(0.5 * (density.nu - i as f64))).sqrt();
        for j in 0..i {
            a[i][j] = normal(rng);
        }
    }
    // A^-T, column by column: solve A^T x = e_j (A^T upper triangular).
    let mut a_inv_t = vec![vec![0.0; q]; q];
    for j in 0..q {
        let mut x = vec![0.0; q];
        for i in (0..q).rev() {
            let mut sum = if i == j { 1.0 } else { 0.0 };
            for k in i + 1..q {
                sum -= a[k][i] * x[k];
            }
            x[i] = sum / a[i][i];
        }
        for i in 0..q {
            a_inv_t[i][j] = x[i];
        }
    }
    let p = &density.scale_lower;
    let m: Vec<Vec<f64>> = (0..q)
        .map(|i| {
            (0..q)
                .map(|j| (0..q).map(|k| p[i][k] * a_inv_t[k][j]).sum())
                .collect()
        })
        .collect();
    let omega: Vec<Vec<f64>> = (0..q)
        .map(|i| {
            (0..q)
                .map(|j| (0..q).map(|k| m[i][k] * m[j][k]).sum())
                .collect()
        })
        .collect();
    let lower = lower_cholesky(&omega)?;
    Ok(super::inverse_wishart::lower_entries(q)
        .into_iter()
        .map(|(i, j)| {
            if i == j {
                math::ln(lower[i][i])
            } else {
                lower[i][j]
            }
        })
        .collect())
}

/// `count` draws of `prior`'s covered coordinates, as full chart vectors of `plan` (every other
/// coordinate at the plan's value), with the number of truncation rejections.
pub(crate) fn draw_population_prior(
    prior: &Arc<ResolvedPopulationPrior>,
    plan: &ExecutableModelPlan,
    seed: u64,
    count: usize,
) -> Result<(Vec<Vec<f64>>, Vec<usize>, usize)> {
    let (draws, order, rejections, _) =
        draw_population_prior_with_auxiliary(prior, plan, seed, count)?;
    Ok((draws, order, rejections))
}

/// Chart draws, the covered coordinates' order, the truncation rejections and each draw's
/// auxiliary block.
pub(crate) type PriorDraws = (Vec<Vec<f64>>, Vec<usize>, usize, Vec<Vec<f64>>);

/// [`draw_population_prior`] with each draw's auxiliary block (issue #379): the hyperparameters a
/// hierarchical factor's coefficients were drawn under, on their log scales.
pub(crate) fn draw_population_prior_with_auxiliary(
    prior: &Arc<ResolvedPopulationPrior>,
    plan: &ExecutableModelPlan,
    seed: u64,
    count: usize,
) -> Result<PriorDraws> {
    refuse_undrawable(prior)?;
    let base = crate::read_coordinates(plan)?;
    let bound = BoundPopulationPrior::bind(Arc::clone(prior), base.layout(), VectorOrder::Chart)?;
    let base = base.to_vec();
    let mut rejections = 0;
    let mut draws = Vec::with_capacity(count);
    let mut auxiliaries = Vec::with_capacity(count);
    for draw in 0..count {
        let (x, auxiliary) = draw_one(prior, &bound, &base, seed, draw, &mut rejections)?;
        draws.push(x);
        auxiliaries.push(auxiliary);
    }
    let order: Vec<usize> = (0..prior.factors.len())
        .flat_map(|f| bound.factor_indices(f).to_vec())
        .collect();
    Ok((draws, order, rejections, auxiliaries))
}

/// A prior with no exact draws (a network roughness, an improper factor) is refused by name.
fn refuse_undrawable(prior: &ResolvedPopulationPrior) -> Result<()> {
    if let Some(label) = prior
        .factors
        .iter()
        .zip(&prior.labels)
        .find_map(|(factor, label)| {
            matches!(factor, ResolvedFactor::NetworkRoughness { .. }).then_some(label)
        })
    {
        return Err(MantraError::Unsupported(format!(
            "population prior: factor {label} is a network roughness, whose density has no \
             known normalizer and no exact draws (issue #103); a prior-predictive simulation \
             needs factors it can draw from"
        )));
    }
    if prior.improper {
        return Err(MantraError::Validation(
            "population prior: an improper (`flat`) factor has no draws; a prior-predictive \
             simulation needs a proper prior"
                .into(),
        ));
    }
    Ok(())
}

/// One keyed draw of `document` applied to `plan` (issue #383): the plan of draw `index`, the
/// same draw a prior-predictive simulation with `seed` makes for its replicate `index` (every
/// coordinate the prior does not cover at `plan`'s value), with the truncation rejections it
/// took. What a study's generating distribution draws one replicate's truth from.
pub fn population_prior_draw(
    document: &super::PopulationPriorDocument,
    plan: &ExecutableModelPlan,
    seed: u64,
    index: usize,
) -> Result<(ExecutableModelPlan, usize)> {
    let prior = Arc::new(ResolvedPopulationPrior::resolve(document, plan)?);
    refuse_undrawable(&prior)?;
    let base = crate::read_coordinates(plan)?;
    let bound = BoundPopulationPrior::bind(Arc::clone(&prior), base.layout(), VectorOrder::Chart)?;
    let mut rejections = 0;
    let (x, _) = draw_one(&prior, &bound, &base.to_vec(), seed, index, &mut rejections)?;
    Ok((
        crate::apply_coordinates(plan, &base.with_vec(&x))?,
        rejections,
    ))
}

/// Draw `draw` of `prior` over the chart vector `base`, on the stream keyed
/// `(seed, draw, "population_prior", factor)`: the covered coordinates drawn, every other one
/// `base`'s, with the auxiliary block; truncation rejections are added to `rejections`.
fn draw_one(
    prior: &ResolvedPopulationPrior,
    bound: &BoundPopulationPrior,
    base: &[f64],
    seed: u64,
    draw: usize,
    rejections: &mut usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut x = base.to_vec();
    let mut auxiliary = Vec::new();
    for (index, factor) in prior.factors.iter().enumerate() {
        let mut rng = KeyedRng::new(
            seed,
            None,
            draw,
            "population_prior",
            &format!("factor_{index}"),
        );
        let indices = bound.factor_indices(index);
        let local: Vec<f64> = match factor {
            ResolvedFactor::Scalar {
                variable, density, ..
            } => {
                let mut tries = 0;
                let value = loop {
                    let value = draw_scalar(&density.kind, &mut rng);
                    if inside(value, density.truncation) {
                        break value;
                    }
                    tries += 1;
                    *rejections += 1;
                    if tries >= MAX_REJECTIONS {
                        return Err(MantraError::Validation(format!(
                            "population prior: {} draws of factor {index} all fell outside \
                                 the parameter's domain",
                            MAX_REJECTIONS
                        )));
                    }
                };
                vec![to_chart(variable, value)?]
            }
            ResolvedFactor::Gaussian {
                variables,
                mean,
                precision,
                ..
            } => {
                let covariance =
                    super::linear::inverse_from_lower(&mantra_model::cholesky(precision)?);
                let lower = lower_cholesky(&covariance)?;
                let k = mean.len();
                let mut tries = 0;
                loop {
                    let z: Vec<f64> = (0..k).map(|_| normal(&mut rng)).collect();
                    let value: Vec<f64> = (0..k)
                        .map(|i| mean[i] + (0..=i).map(|j| lower[i][j] * z[j]).sum::<f64>())
                        .collect();
                    let charted: Result<Vec<f64>> = value
                        .iter()
                        .zip(variables)
                        .map(|(v, variable)| to_chart(variable, *v))
                        .collect();
                    match charted {
                        Ok(charted) if charted.iter().all(|c| c.is_finite()) => break charted,
                        _ => {
                            tries += 1;
                            *rejections += 1;
                            if tries >= MAX_REJECTIONS {
                                return Err(MantraError::Validation(format!(
                                    "population prior: {MAX_REJECTIONS} draws of factor \
                                         {index} all fell outside the parameters' domains"
                                )));
                            }
                        }
                    }
                }
            }
            ResolvedFactor::InverseWishart { density, .. } => {
                draw_inverse_wishart(density, &mut rng)?
            }
            ResolvedFactor::Dirichlet { density, .. } => {
                density.draw(|alpha| rng.sample_gamma(alpha))
            }
            ResolvedFactor::OrderedNormal { density, .. } => {
                let mut tries = 0;
                loop {
                    let thresholds: Vec<f64> = (density.mean.iter().zip(&density.sd))
                        .map(|(mean, sd)| mean + sd * normal(&mut rng))
                        .collect();
                    if let Some(chart) = OrderedNormalDensity::chart(&thresholds) {
                        break chart;
                    }
                    tries += 1;
                    *rejections += 1;
                    if tries >= MAX_REJECTIONS {
                        return Err(MantraError::Validation(format!(
                            "population prior: {MAX_REJECTIONS} draws of factor {index} all had \
                             thresholds out of order"
                        )));
                    }
                }
            }
            ResolvedFactor::Shrinkage { prior, .. } => {
                let (beta, a) = prior.draw(&mut rng)?;
                auxiliary.extend(a);
                beta
            }
            ResolvedFactor::Flat { .. } | ResolvedFactor::NetworkRoughness { .. } => {
                unreachable!("refused above")
            }
        };
        for (&i, value) in indices.iter().zip(local) {
            x[i] = value;
        }
    }
    Ok((x, auxiliary))
}

/// The prior-predictive simulation of `prior` over `population`: `config.replicates` draws, each
/// simulated as one stochastic replicate.
pub fn prior_predictive(
    document: &super::PopulationPriorDocument,
    package: &mantra_model::ModelPackage,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &SimulationConfig,
) -> Result<PriorPredictiveReport> {
    let prior = Arc::new(ResolvedPopulationPrior::resolve(document, plan)?);
    let count = config.replicates.max(1);
    let (draws, covered, rejections) = draw_population_prior(&prior, plan, config.seed, count)?;
    let template = crate::read_coordinates(plan)?;
    let labels: Vec<String> = prior.coordinate_labels.iter().flatten().cloned().collect();
    let mut models = Vec::with_capacity(count);
    let mut draw_parameters = Vec::with_capacity(count);
    for x in &draws {
        let model = crate::apply_coordinates(plan, &template.with_vec(x))?;
        draw_parameters.push(
            model
                .model
                .parameters
                .iter()
                .map(|p| (p.id.0.clone(), p.value))
                .collect(),
        );
        models.push(model);
    }
    let simulation = mantra_engine::simulate_population_stochastic_with_replicate_models(
        &models,
        population,
        config,
        policy,
        &package.semantic_hash()?,
    )?;
    Ok(PriorPredictiveReport {
        schema_version: PRIOR_PREDICTIVE_REPORT_SCHEMA.into(),
        population_prior_digest: prior.digest.clone(),
        seed: config.seed,
        draws: count,
        truncation_rejections: rejections,
        coordinate_labels: labels,
        draw_coordinates: draws
            .iter()
            .map(|x| covered.iter().map(|&i| x[i]).collect())
            .collect(),
        draw_parameters,
        simulation,
    })
}
