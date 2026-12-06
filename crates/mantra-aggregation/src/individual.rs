//! One virtual individual of an arm: its reported-scale moments at each of the arm's records,
//! with their derivatives in every coordinate of the objective and in the shared effects.
//!
//! The individual is the arm's template with its covariates written, run through the engine's
//! joint second-order pass on a plan that carries the continuously varying covariates as
//! coordinates. Nothing here approximates: the derivatives are the engine's, chained through the
//! fixed maps from a standard normal point to covariates and effects.

use crate::coordinates::{image, Layout, Point};
use crate::population::{write_covariate, Arm, NormalPart};
use crate::request::CovariateScale;
use mantra_data::declared_values::SeriesValue;
use mantra_data::SubjectEvents;
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{
    simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities_with_group, variance_joint_derivatives,
};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError};
use mantra_types::{math, MantraError, Result};

/// What every individual of one arm shares at one point of the objective.
pub struct ArmContext<'a> {
    pub layout: &'a Layout,
    pub point: &'a Point,
    pub arm: &'a Arm,
    pub arm_index: usize,
    pub solver: GenericOdeSolverPolicy,
}

impl ArmContext<'_> {
    /// The number of derivative directions: the objective's coordinates, then the whitened
    /// shared effects of every tier in `group_chain` order.
    pub fn directions(&self) -> usize {
        self.layout.dimension() + self.point.plan.group_dimension()
    }
}

/// One component of an arm's law, ready to run individuals: the plan carrying the component's
/// normal covariates as coordinates, the template with the component's levels and fixed values
/// written, and the normal part at this point.
pub struct ComponentSetup {
    pub plan: ExecutableModelPlan,
    pub subject: SubjectEvents,
    pub normal: Option<NormalPart>,
}

impl ComponentSetup {
    pub fn new(context: &ArmContext<'_>, component: usize) -> Result<Self> {
        let component = &context.arm.components[component];
        let mut subject = context.arm.template.clone();
        for (id, level) in &component.levels {
            write_covariate(&mut subject, id, SeriesValue::Level(level.clone()));
        }
        for (id, value) in &component.fixed {
            write_covariate(&mut subject, id, SeriesValue::Number(*value));
        }
        let mut normal = component.normal.clone();
        if let Some(normal) = &mut normal {
            if let Some((_, mean, lower)) = context
                .point
                .laws
                .iter()
                .find(|(arm, _, _)| *arm == context.arm_index)
            {
                normal.mean.clone_from(mean);
                normal.lower.clone_from(lower);
            }
            for id in &normal.ids {
                // A placeholder, so the record exists; every individual writes its own value.
                write_covariate(&mut subject, &id.0, SeriesValue::Number(1.0));
            }
        }
        let ids = normal.as_ref().map_or(&[][..], |normal| &normal.ids[..]);
        let plan = context.point.plan.with_covariate_coordinates(ids)?;
        Ok(Self {
            plan,
            subject,
            normal,
        })
    }

    /// The dimension of a standard normal point: the component's normal covariates, then the
    /// subject effects.
    pub fn latent_dimension(&self) -> usize {
        self.normal.as_ref().map_or(0, |normal| normal.ids.len()) + self.plan.eta_dimension()
    }
}

/// First and second derivatives of an individual's moments in its standard normal point, for
/// the Taylor baselines and the control variate.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentJet {
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

/// One individual's moments at each record of its arm.
#[derive(Debug, Clone, PartialEq)]
pub struct Local {
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
    /// `d mean[t] / d direction`.
    pub d_mean: Vec<Vec<f64>>,
    pub d_variance: Vec<Vec<f64>>,
    /// Filled only where asked for.
    pub mean_jet: Vec<LatentJet>,
    pub variance_jet: Vec<LatentJet>,
}

/// The reported-scale mean and variance of one observation as functions of its structural
/// prediction and its residual parameters: values, first and second derivatives in the
/// prediction, and first derivatives in each residual parameter (natural values, in the
/// likelihood's own order).
struct Reported {
    mean: f64,
    variance: f64,
    mean_1: f64,
    mean_2: f64,
    variance_1: f64,
    variance_2: f64,
    mean_scale: Vec<f64>,
    variance_scale: Vec<f64>,
}

fn reported(residual: &ResidualError, prediction: f64) -> Result<Reported> {
    match residual {
        ResidualError::Custom(_) => Err(MantraError::Validation(
            "aggregation: a custom likelihood has no declared reported-scale mean".into(),
        )),
        ResidualError::LogNormal { sigma_log } => {
            // The prediction is the median: E[Y] = pred exp(s^2/2), Var(Y) = pred^2 e^(s^2)
            // (e^(s^2) - 1).
            let s2 = sigma_log * sigma_log;
            let half = math::exp(0.5 * s2);
            let spread = math::exp(s2) * math::exp_m1(s2);
            Ok(Reported {
                mean: prediction * half,
                variance: prediction * prediction * spread,
                mean_1: half,
                mean_2: 0.0,
                variance_1: 2.0 * prediction * spread,
                variance_2: 2.0 * spread,
                mean_scale: vec![prediction * half * sigma_log],
                variance_scale: vec![
                    prediction
                        * prediction
                        * 2.0
                        * sigma_log
                        * math::exp(s2)
                        * (2.0 * math::exp(s2) - 1.0),
                ],
            })
        }
        _ => {
            let (variance, gradient, hessian) = variance_joint_derivatives(residual, prediction);
            Ok(Reported {
                mean: prediction,
                variance,
                mean_1: 1.0,
                mean_2: 0.0,
                variance_1: gradient[0],
                variance_2: hessian[0][0],
                mean_scale: vec![0.0; gradient.len() - 1],
                variance_scale: gradient[1..].to_vec(),
            })
        }
    }
}

fn add_scaled(target: &mut [f64], source: &[f64], factor: f64) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += factor * s;
    }
}

/// Runs the individual at standard normal `u` (the component's covariate coordinates, then the
/// subject effects) and whitened shared effects `x`.
pub fn evaluate(
    context: &ArmContext<'_>,
    setup: &ComponentSetup,
    u: &[f64],
    x: &[f64],
    with_latent_jets: bool,
) -> Result<Local> {
    let layout = context.layout;
    let point = context.point;
    let plan = &setup.plan;
    let p = point.plan.fixed_parameter_ids.len();
    let k = setup.normal.as_ref().map_or(0, |normal| normal.ids.len());
    let q = plan.eta_dimension();
    let g = plan.group_dimension();
    let n_phi = layout.dimension();
    let directions = n_phi + g;

    // The covariates, and how each moves with its normal coordinate.
    let mut subject = setup.subject.clone();
    let mut covariate_slope = vec![0.0; k];
    let mut covariate_curve = vec![0.0; k];
    if let Some(normal) = &setup.normal {
        let zeta = image(&normal.lower, &u[..k]);
        for j in 0..k {
            let located = normal.mean[j] + zeta[j];
            let value = match normal.scales[j] {
                CovariateScale::Identity => {
                    covariate_slope[j] = 1.0;
                    located
                }
                CovariateScale::Log => {
                    let value = math::exp(located);
                    covariate_slope[j] = value;
                    covariate_curve[j] = value;
                    value
                }
            };
            write_covariate(&mut subject, &normal.ids[j].0, SeriesValue::Number(value));
        }
    }
    let eta = image(&point.omega_lower, &u[k..]);
    let mut group = Vec::with_capacity(g);
    let mut tier_offsets = Vec::with_capacity(point.group_lower.len());
    for lower in &point.group_lower {
        let offset = group.len();
        tier_offsets.push(offset);
        group.extend(image(lower, &x[offset..offset + lower.len()]));
    }

    let bound = bind_subject_covariates(plan, &subject)?;
    let bound = bound.as_ref().unwrap_or(plan);
    let pass = if g > 0 {
        simulate_subject_with_joint_second_order_sensitivities_with_group(
            bound,
            &subject,
            &eta,
            &group,
            context.solver,
        )?
    } else {
        simulate_subject_with_joint_second_order_sensitivities(
            bound,
            &subject,
            &eta,
            context.solver,
        )?
    };
    let residual_chart = bound.residual_chart_derivatives();

    // The engine's joint coordinate is `[fixed (p); covariates (k); eta (q); group (g)]`. Each
    // direction of the objective is a fixed combination of those, the same for every record.
    let law = layout.law_of(context.arm_index);
    let chain = |gradient: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; directions];
        out[..p].copy_from_slice(&gradient[..p]);
        for (coordinate, row, value) in layout.omega.image_derivatives(&point.omega_lower, &u[k..])
        {
            out[layout.omega_offset() + coordinate] += gradient[p + k + row] * value;
        }
        for (tier, lower) in point.group_lower.iter().enumerate() {
            let offset = tier_offsets[tier];
            let own = &x[offset..offset + lower.len()];
            for (coordinate, row, value) in layout.groups[tier].image_derivatives(lower, own) {
                out[layout.group_offset(tier) + coordinate] +=
                    gradient[p + k + q + offset + row] * value;
            }
            for (row, factor) in lower.iter().enumerate() {
                for (column, entry) in factor.iter().enumerate().take(row + 1) {
                    out[n_phi + offset + column] += gradient[p + k + q + offset + row] * entry;
                }
            }
        }
        if let (Some(law), Some(normal)) = (law, &setup.normal) {
            for j in 0..k {
                out[law.offset + j] += gradient[p + j] * covariate_slope[j];
            }
            for (coordinate, row, value) in law.chart.image_derivatives(&normal.lower, &u[..k]) {
                out[law.offset + k + coordinate] +=
                    gradient[p + row] * covariate_slope[row] * value;
            }
        }
        out
    };

    // The map from the standard normal point to `[covariates; eta]`, for the latent jets:
    // `y_i = h_i(c_i + sum_a A_ia u_a)`.
    let latent = k + q;
    let mut factor = vec![vec![0.0; latent]; latent];
    if with_latent_jets {
        if let Some(normal) = &setup.normal {
            for i in 0..k {
                factor[i][..=i].copy_from_slice(&normal.lower[i][..=i]);
            }
        }
        for i in 0..q {
            for a in 0..=i {
                factor[k + i][k + a] = point.omega_lower[i][a];
            }
        }
    }
    let slope = |i: usize| if i < k { covariate_slope[i] } else { 1.0 };
    let curve = |i: usize| if i < k { covariate_curve[i] } else { 0.0 };
    let prediction_jet = |gradient: &[f64], hessian: &[Vec<f64>]| -> LatentJet {
        let jacobian: Vec<Vec<f64>> = (0..latent)
            .map(|i| (0..latent).map(|a| slope(i) * factor[i][a]).collect())
            .collect();
        let mut out_gradient = vec![0.0; latent];
        let mut out_hessian = vec![vec![0.0; latent]; latent];
        for i in 0..latent {
            add_scaled(&mut out_gradient, &jacobian[i], gradient[p + i]);
            for a in 0..latent {
                for b in 0..latent {
                    out_hessian[a][b] += gradient[p + i] * curve(i) * factor[i][a] * factor[i][b];
                }
            }
            for j in 0..latent {
                let second = hessian[p + i][p + j];
                if second == 0.0 {
                    continue;
                }
                for a in 0..latent {
                    for b in 0..latent {
                        out_hessian[a][b] += second * jacobian[i][a] * jacobian[j][b];
                    }
                }
            }
        }
        LatentJet {
            gradient: out_gradient,
            hessian: out_hessian,
        }
    };
    // A function `f(pred)` of the prediction, as a jet in the standard normal point.
    let compose = |jet: &LatentJet, first: f64, second: f64| -> LatentJet {
        let mut hessian = vec![vec![0.0; latent]; latent];
        for a in 0..latent {
            for b in 0..latent {
                hessian[a][b] =
                    first * jet.hessian[a][b] + second * jet.gradient[a] * jet.gradient[b];
            }
        }
        LatentJet {
            gradient: jet.gradient.iter().map(|g| first * g).collect(),
            hessian,
        }
    };

    let records = context.arm.records.len();
    let mut local = Local {
        mean: vec![0.0; records],
        variance: vec![0.0; records],
        d_mean: vec![vec![0.0; directions]; records],
        d_variance: vec![vec![0.0; directions]; records],
        mean_jet: Vec::new(),
        variance_jet: Vec::new(),
    };
    for (t, record) in context.arm.records.iter().enumerate() {
        let endpoint = &bound.endpoints[record.endpoint];
        let residual = bound.endpoint_residual(record.endpoint);
        let mut second_moment = 0.0;
        let mut d_second_moment = vec![0.0; directions];
        let mut mean_jet = LatentJet {
            gradient: vec![0.0; latent],
            hessian: vec![vec![0.0; latent]; latent],
        };
        let mut second_jet = mean_jet.clone();
        for &(row, weight) in &record.readings {
            let sensitivity = pass
                .iter()
                .find(|s| s.prediction.source_row == row)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "arm '{}': the model gave no prediction at source row {row}",
                        context.arm.subject
                    ))
                })?;
            let prediction = sensitivity.prediction.prediction;
            let at = reported(residual, prediction)?;
            if !at.mean.is_finite() || !at.variance.is_finite() || at.variance < 0.0 {
                return Err(MantraError::Validation(format!(
                    "arm '{}': an individual's moments at source row {} are not finite",
                    context.arm.subject, record.source_row
                )));
            }
            let d_prediction = chain(&sensitivity.gradient);
            let mut d_mean: Vec<f64> = d_prediction.iter().map(|d| at.mean_1 * d).collect();
            let mut d_variance: Vec<f64> = d_prediction.iter().map(|d| at.variance_1 * d).collect();
            for (index, coordinate) in endpoint.residual_range.clone().enumerate() {
                let natural = residual_chart[coordinate].0;
                d_mean[p + coordinate] += at.mean_scale[index] * natural;
                d_variance[p + coordinate] += at.variance_scale[index] * natural;
            }
            // Over a window the individual is observed at one time drawn with these weights:
            // its mean is the weighted mean, its variance the weighted second moment less that
            // mean squared.
            local.mean[t] += weight * at.mean;
            add_scaled(&mut local.d_mean[t], &d_mean, weight);
            second_moment += weight * (at.variance + at.mean * at.mean);
            add_scaled(&mut d_second_moment, &d_variance, weight);
            add_scaled(&mut d_second_moment, &d_mean, weight * 2.0 * at.mean);
            if with_latent_jets {
                let base = prediction_jet(&sensitivity.gradient, &sensitivity.hessian);
                let m = compose(&base, at.mean_1, at.mean_2);
                let v = compose(&base, at.variance_1, at.variance_2);
                for a in 0..latent {
                    mean_jet.gradient[a] += weight * m.gradient[a];
                    second_jet.gradient[a] +=
                        weight * (v.gradient[a] + 2.0 * at.mean * m.gradient[a]);
                    for b in 0..latent {
                        mean_jet.hessian[a][b] += weight * m.hessian[a][b];
                        second_jet.hessian[a][b] += weight
                            * (v.hessian[a][b]
                                + 2.0 * m.gradient[a] * m.gradient[b]
                                + 2.0 * at.mean * m.hessian[a][b]);
                    }
                }
            }
        }
        let mean = local.mean[t];
        local.variance[t] = second_moment - mean * mean;
        local.d_variance[t] = d_second_moment;
        let d_mean = local.d_mean[t].clone();
        add_scaled(&mut local.d_variance[t], &d_mean, -2.0 * mean);
        if with_latent_jets {
            let mut variance_jet = second_jet;
            for a in 0..latent {
                variance_jet.gradient[a] -= 2.0 * mean * mean_jet.gradient[a];
                for b in 0..latent {
                    variance_jet.hessian[a][b] -= 2.0 * mean_jet.gradient[a] * mean_jet.gradient[b]
                        + 2.0 * mean * mean_jet.hessian[a][b];
                }
            }
            local.mean_jet.push(mean_jet);
            local.variance_jet.push(variance_jet);
        }
    }
    Ok(local)
}
