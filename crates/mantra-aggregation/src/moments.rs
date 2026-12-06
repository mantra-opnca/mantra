//! An arm's integrated moments: the mean and covariance of one of its individuals' records under
//! the arm's law and the plan's subject-level covariance, at given shared effects, by the
//! request's method.

use crate::individual::{evaluate, ArmContext, ComponentSetup, LatentJet, Local};
use crate::particles::Particle;
use crate::request::{Method, Sampling};
use mantra_exec::Axis;
use mantra_types::Result;

/// `mean[t] = E[m_t]` and `covariance[t][s] = Cov[m_t, m_s] + [t = s] E[v_t]`: the covariance of
/// one individual's records. The covariance of the arm's means is this over `n`.
#[derive(Debug, Clone, PartialEq)]
pub struct Moments {
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    /// `d mean[t] / d direction`; empty where the method has no exact gradient.
    pub d_mean: Vec<Vec<f64>>,
    pub d_covariance: Vec<Vec<Vec<f64>>>,
    /// Individuals evaluated. Never a sample size.
    pub particles: usize,
    /// The variance of the plain `rqmc` mean of the first record over the same points, divided
    /// by the control variate's: reported by `control_variate` alone.
    pub variance_ratio: Option<f64>,
}

/// One component's raw moments: `E[m]`, `E[m m']` and `E[v]`, with gradients where the method
/// has them.
struct Raw {
    first: Vec<f64>,
    second: Vec<Vec<f64>>,
    residual: Vec<f64>,
    d_first: Vec<Vec<f64>>,
    d_second: Vec<Vec<Vec<f64>>>,
    d_residual: Vec<Vec<f64>>,
    particles: usize,
    variance_ratio: Option<f64>,
}

fn trace(hessian: &[Vec<f64>]) -> f64 {
    (0..hessian.len()).map(|i| hessian[i][i]).sum()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn trace_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let d = a.len();
    let mut total = 0.0;
    for i in 0..d {
        for j in 0..d {
            total += a[i][j] * b[j][i];
        }
    }
    total
}

/// The value of the second-order polynomial of `jet` about zero at `u`.
fn polynomial(value: f64, jet: &LatentJet, u: &[f64]) -> f64 {
    let mut total = value + dot(&jet.gradient, u);
    for (a, row) in jet.hessian.iter().enumerate() {
        total += 0.5 * u[a] * dot(row, u);
    }
    total
}

/// The Taylor moments of one component from the individual at zero: order 1 keeps the value and
/// the gradient's spread, order 2 integrates the quadratic exactly.
fn taylor(at_zero: &Local, order: usize) -> Raw {
    let records = at_zero.mean.len();
    let second_order = order == 2;
    let first: Vec<f64> = (0..records)
        .map(|t| {
            at_zero.mean[t]
                + if second_order {
                    0.5 * trace(&at_zero.mean_jet[t].hessian)
                } else {
                    0.0
                }
        })
        .collect();
    let residual: Vec<f64> = (0..records)
        .map(|t| {
            at_zero.variance[t]
                + if second_order {
                    0.5 * trace(&at_zero.variance_jet[t].hessian)
                } else {
                    0.0
                }
        })
        .collect();
    let mut second = vec![vec![0.0; records]; records];
    for t in 0..records {
        for s in 0..records {
            let (a, b) = (&at_zero.mean_jet[t], &at_zero.mean_jet[s]);
            let mut covariance = dot(&a.gradient, &b.gradient);
            if second_order {
                covariance += 0.5 * trace_product(&a.hessian, &b.hessian);
            }
            second[t][s] = covariance + first[t] * first[s];
        }
    }
    Raw {
        first,
        second,
        residual,
        d_first: Vec::new(),
        d_second: Vec::new(),
        d_residual: Vec::new(),
        particles: 1,
        variance_ratio: None,
    }
}

fn weighted(locals: &[Local], particles: &[Particle], with_gradient: bool) -> Raw {
    let records = locals[0].mean.len();
    let directions = locals[0].d_mean[0].len();
    let mut raw = Raw {
        first: vec![0.0; records],
        second: vec![vec![0.0; records]; records],
        residual: vec![0.0; records],
        d_first: Vec::new(),
        d_second: Vec::new(),
        d_residual: Vec::new(),
        particles: locals.len(),
        variance_ratio: None,
    };
    if with_gradient {
        raw.d_first = vec![vec![0.0; directions]; records];
        raw.d_second = vec![vec![vec![0.0; directions]; records]; records];
        raw.d_residual = vec![vec![0.0; directions]; records];
    }
    for (local, particle) in locals.iter().zip(particles) {
        let w = particle.weight;
        for t in 0..records {
            raw.first[t] += w * local.mean[t];
            raw.residual[t] += w * local.variance[t];
            for s in 0..records {
                raw.second[t][s] += w * local.mean[t] * local.mean[s];
            }
            if with_gradient {
                for d in 0..directions {
                    raw.d_first[t][d] += w * local.d_mean[t][d];
                    raw.d_residual[t][d] += w * local.d_variance[t][d];
                }
                for s in 0..records {
                    for d in 0..directions {
                        raw.d_second[t][s][d] += w
                            * (local.d_mean[t][d] * local.mean[s]
                                + local.mean[t] * local.d_mean[s][d]);
                    }
                }
            }
        }
    }
    raw
}

/// The control variate: each expectation is its second-order polynomial's, in closed form, plus
/// the mean over the points of what the polynomial leaves.
fn control_variate(at_zero: &Local, locals: &[Local], particles: &[Particle]) -> Raw {
    let mut raw = taylor(at_zero, 2);
    let records = at_zero.mean.len();
    let count = locals.len() as f64;
    let polynomials: Vec<Vec<f64>> = particles
        .iter()
        .map(|particle| {
            (0..records)
                .map(|t| polynomial(at_zero.mean[t], &at_zero.mean_jet[t], &particle.u))
                .collect()
        })
        .collect();
    let mut plain = vec![0.0; locals.len()];
    let mut controlled = vec![0.0; locals.len()];
    for (index, (local, particle)) in locals.iter().zip(particles).enumerate() {
        let w = particle.weight;
        let q = &polynomials[index];
        for t in 0..records {
            raw.first[t] += w * (local.mean[t] - q[t]);
            raw.residual[t] += w
                * (local.variance[t]
                    - polynomial(at_zero.variance[t], &at_zero.variance_jet[t], &particle.u));
            for s in 0..records {
                raw.second[t][s] += w * (local.mean[t] * local.mean[s] - q[t] * q[s]);
            }
        }
        plain[index] = local.mean[0];
        controlled[index] = local.mean[0] - q[0];
    }
    let spread = |values: &[f64]| {
        let mean = values.iter().sum::<f64>() / count;
        values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count
    };
    let (plain, controlled) = (spread(&plain), spread(&controlled));
    raw.particles = locals.len() + 1;
    raw.variance_ratio = (controlled > 0.0).then(|| plain / controlled);
    raw
}

fn component_moments(
    context: &ArmContext<'_>,
    component: usize,
    particles: &[Particle],
    x: &[f64],
    method: &Method,
) -> Result<Raw> {
    let setup = ComponentSetup::new(context, component)?;
    let zero = vec![0.0; setup.latent_dimension()];
    match method {
        Method::PlugIn => {
            let at_zero = evaluate(context, &setup, &zero, x, false)?;
            let mut raw = weighted(
                std::slice::from_ref(&at_zero),
                &[Particle {
                    u: zero,
                    weight: 1.0,
                }],
                true,
            );
            raw.particles = 1;
            Ok(raw)
        }
        Method::TaylorFirst => Ok(taylor(&evaluate(context, &setup, &zero, x, true)?, 1)),
        Method::TaylorSecond => Ok(taylor(&evaluate(context, &setup, &zero, x, true)?, 2)),
        Method::Analytical => crate::analytical::component_moments(context, &setup, x),
        Method::GaussHermite { .. } | Method::Rqmc { .. } | Method::ControlVariate { .. } => {
            let locals: Vec<Result<Local>> = mantra_exec::map(Axis::Node, particles, |particle| {
                evaluate(context, &setup, &particle.u, x, false)
            });
            let locals: Vec<Local> = locals.into_iter().collect::<Result<_>>()?;
            if matches!(method, Method::ControlVariate { .. }) {
                let at_zero = evaluate(context, &setup, &zero, x, true)?;
                Ok(control_variate(&at_zero, &locals, particles))
            } else {
                Ok(weighted(&locals, particles, true))
            }
        }
    }
}

/// Whether `method` gives the exact gradient of the moments it reports. Where it does not, a
/// caller that needs a gradient differences the objective and says so.
pub fn has_exact_gradient(method: &Method) -> bool {
    matches!(
        method,
        Method::PlugIn | Method::Analytical | Method::GaussHermite { .. } | Method::Rqmc { .. }
    )
}

/// The arm's integrated moments at whitened shared effects `x`.
pub fn arm_moments(
    context: &ArmContext<'_>,
    rule: &[Vec<Particle>],
    x: &[f64],
    method: &Method,
) -> Result<Moments> {
    let arm = context.arm;
    let records = arm.records.len();
    let directions = context.directions();
    let with_gradient = has_exact_gradient(method);
    let mut mean = vec![0.0; records];
    let mut second = vec![vec![0.0; records]; records];
    let mut within = vec![vec![0.0; records]; records];
    let mut residual = vec![0.0; records];
    let mut d_mean = vec![vec![0.0; directions]; records];
    let mut d_second = vec![vec![vec![0.0; directions]; records]; records];
    let mut d_within = vec![vec![vec![0.0; directions]; records]; records];
    let mut d_residual = vec![vec![0.0; directions]; records];
    let mut particles = 0;
    let mut variance_ratio = None;
    for (index, component) in arm.components.iter().enumerate() {
        let raw = component_moments(context, index, &rule[index], x, method)?;
        let w = component.weight;
        particles += raw.particles;
        variance_ratio = variance_ratio.or(raw.variance_ratio);
        for t in 0..records {
            mean[t] += w * raw.first[t];
            residual[t] += w * raw.residual[t];
            for s in 0..records {
                second[t][s] += w * raw.second[t][s];
                within[t][s] += w * (raw.second[t][s] - raw.first[t] * raw.first[s]);
            }
            if !with_gradient {
                continue;
            }
            for d in 0..directions {
                d_mean[t][d] += w * raw.d_first[t][d];
                d_residual[t][d] += w * raw.d_residual[t][d];
            }
            for s in 0..records {
                for d in 0..directions {
                    d_second[t][s][d] += w * raw.d_second[t][s][d];
                    d_within[t][s][d] += w
                        * (raw.d_second[t][s][d]
                            - raw.d_first[t][d] * raw.first[s]
                            - raw.first[t] * raw.d_first[s][d]);
                }
            }
        }
    }
    // Individuals drawn from the law differ by which component they come from as well; a fixed
    // roster's components are its individuals, and their differences are not sampling variation.
    let roster = arm.sampling == Sampling::FixedRoster;
    let mut covariance = vec![vec![0.0; records]; records];
    let mut d_covariance = vec![vec![vec![0.0; directions]; records]; records];
    for t in 0..records {
        for s in 0..records {
            covariance[t][s] = if roster {
                within[t][s]
            } else {
                second[t][s] - mean[t] * mean[s]
            };
            if t == s {
                covariance[t][s] += residual[t];
            }
            if !with_gradient {
                continue;
            }
            for d in 0..directions {
                d_covariance[t][s][d] = if roster {
                    d_within[t][s][d]
                } else {
                    d_second[t][s][d] - d_mean[t][d] * mean[s] - mean[t] * d_mean[s][d]
                };
                if t == s {
                    d_covariance[t][s][d] += d_residual[t][d];
                }
            }
        }
    }
    if !with_gradient {
        d_mean.clear();
        d_covariance.clear();
    }
    Ok(Moments {
        mean,
        covariance,
        d_mean,
        d_covariance,
        particles,
        variance_ratio,
    })
}
