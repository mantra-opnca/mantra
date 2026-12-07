//! `AggregateMomentGaussianNestedQuadrature` (`docs/aggregate-integration.md`, section 5): the
//! value and gradient of the objective at a point.
//!
//! The data are a forest: each group of the plan's top tier holds groups of the tier below it,
//! and so on down to arms and individuals. A leaf's log density is conditional on the whitened
//! shared effects `x` of every tier above it, and each group integrates its own effect out of the
//! product of everything below it.
//!
//! Every integral over a shared effect, and over an individual's own effects, is a Gauss-Hermite
//! rule centred at the integrand's mode and scaled by its curvature there. Centres and scales
//! are numerical policy, like the particles: [`Problem::refresh`] finds them, and
//! [`Problem::evaluate`] holds them, so that what it returns is a finite sum of smooth terms and
//! its gradient is that sum's.

use crate::coordinates::{image, Layout, Point};
use crate::individual::ArmContext;
use crate::moments::{arm_moments, has_exact_gradient, Moments};
use crate::particles::{rules, Rules};
use crate::population::Data;
use crate::request::{AggregationRequest, SharedRuleKind};
use mantra_engine::covariates::bind_subject_covariates;
use mantra_engine::{
    observation_nll_joint_gradient_hessian, observation_nll_with_group_joint_gradient_hessian,
};
use mantra_exec::Axis;
use mantra_model::gauss_hermite::standard_normal_rule;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, Result};
use std::collections::BTreeMap;

/// A rule's centre and lower scale factor in whitened coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Centre {
    pub centre: Vec<f64>,
    pub scale: Vec<Vec<f64>>,
}

/// The centres of every rule under one root of the forest, by the path of nodes that leads to
/// the rule.
pub type RootCentres = BTreeMap<String, Centre>;

/// Every root's centres.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Centres {
    pub roots: Vec<RootCentres>,
}

#[derive(Debug, Clone)]
enum Node {
    Group {
        tier: usize,
        label: String,
        children: Vec<Node>,
    },
    Arm(usize),
    Individual(usize),
}

/// One arm's part of an evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ArmEvaluation {
    pub subject: String,
    /// The arm's moments where no shared effect conditions them; `None` under a group tier,
    /// where they are a function of the shared effects.
    pub moments: Option<Moments>,
    pub particles: usize,
}

/// The objective at a point.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// The negative log-likelihood, not doubled.
    pub value: f64,
    /// Empty where the method has no exact gradient.
    pub gradient: Vec<f64>,
    /// Each root's negative log-likelihood and its gradient: a study, or an arm or individual
    /// outside any tier.
    pub roots: Vec<(f64, Vec<f64>)>,
    pub arms: Vec<ArmEvaluation>,
    /// Individuals evaluated in total. Never a sample size.
    pub particles: usize,
}

/// Everything fixed through a fit.
pub struct Problem<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub data: &'a Data,
    pub request: &'a AggregationRequest,
    pub policy: &'a RuntimePolicy,
    pub layout: Layout,
    pub rules: Rules,
    /// The plan's tiers from the top down, as indices into `group_chain`.
    order: Vec<usize>,
    /// The offset of each tier's effects in the flat group vector.
    offsets: Vec<usize>,
    forest: Vec<Node>,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Find centres and store them.
    Refresh,
    /// Find centres and keep none: the integrand of an enclosing search.
    Search,
    /// Read stored centres.
    Frozen,
}

fn tier_order(plan: &ExecutableModelPlan) -> Result<Vec<usize>> {
    let chain = &plan.group_chain;
    let mut order = Vec::with_capacity(chain.len());
    let mut parent = None;
    for _ in 0..chain.len() {
        let below: Vec<usize> = (0..chain.len())
            .filter(|index| chain[*index].parent.as_ref() == parent)
            .collect();
        if below.len() != 1 {
            return Err(MantraError::Validation(
                "mantra aggregate is defined for nested group tiers, one below another; crossed \
                 tiers are not supported"
                    .into(),
            ));
        }
        order.push(below[0]);
        parent = Some(&chain[below[0]].covariate);
    }
    Ok(order)
}

fn build(
    data: &Data,
    order: &[usize],
    depth: usize,
    arms: &[usize],
    individuals: &[usize],
) -> Vec<Node> {
    if depth == order.len() {
        return arms
            .iter()
            .map(|index| Node::Arm(*index))
            .chain(individuals.iter().map(|index| Node::Individual(*index)))
            .collect();
    }
    let tier = order[depth];
    let mut labels: Vec<&String> = Vec::new();
    for label in arms
        .iter()
        .map(|index| &data.arms[*index].path[tier])
        .chain(
            individuals
                .iter()
                .map(|index| &data.individuals[*index].path[tier]),
        )
    {
        if !labels.contains(&label) {
            labels.push(label);
        }
    }
    labels
        .into_iter()
        .map(|label| {
            let own_arms: Vec<usize> = arms
                .iter()
                .copied()
                .filter(|index| &data.arms[*index].path[tier] == label)
                .collect();
            let own_individuals: Vec<usize> = individuals
                .iter()
                .copied()
                .filter(|index| &data.individuals[*index].path[tier] == label)
                .collect();
            Node::Group {
                tier,
                label: label.clone(),
                children: build(data, order, depth + 1, &own_arms, &own_individuals),
            }
        })
        .collect()
}

fn invert_lower(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    let mut inverse = vec![vec![0.0; n]; n];
    for column in 0..n {
        for row in column..n {
            let mut value = if row == column { 1.0 } else { 0.0 };
            for k in column..row {
                value -= lower[row][k] * inverse[k][column];
            }
            inverse[row][column] = value / lower[row][row];
        }
    }
    inverse
}

fn tensor_nodes(dimension: usize, order: usize) -> Result<Vec<(Vec<f64>, f64)>> {
    let (nodes, weights) = standard_normal_rule(order)?;
    let mut points = vec![(Vec::new(), 1.0)];
    for _ in 0..dimension {
        let mut next = Vec::with_capacity(points.len() * order);
        for (point, weight) in &points {
            for (node, w) in nodes.iter().zip(&weights) {
                let mut extended = point.clone();
                extended.push(*node);
                next.push((extended, weight * w));
            }
        }
        points = next;
    }
    Ok(points)
}

/// An integrand's value, gradient and, where it has one, Hessian.
type Integrand = (f64, Vec<f64>, Option<Vec<Vec<f64>>>);

/// The lower factor `S` with `S S' = (L L')^-1`.
fn scale_of(factor: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let dimension = factor.len();
    let inverse = invert_lower(factor);
    let mut covariance = vec![vec![0.0; dimension]; dimension];
    for a in 0..dimension {
        for b in 0..dimension {
            covariance[a][b] = (0..dimension).map(|k| inverse[k][a] * inverse[k][b]).sum();
        }
    }
    mantra_model::cholesky(&covariance)
}

/// The mode of `h(s) - |s|^2 / 2` and the lower factor `S` with `S S' = (I - h'')^-1` there,
/// by damped Newton steps from `start` (the prior mean without one). `at(s)` returns `h`, its
/// gradient and, where it has one, its Hessian; without one the Hessian is differenced from the
/// gradient.
///
/// Any centre and scale give a valid rule, so a search that stalls (on the integrand's own
/// evaluation error, where it is an integral itself) places the rule where it stopped.
fn centre_of(
    dimension: usize,
    what: &str,
    start: Option<&Centre>,
    at: &mut dyn FnMut(&[f64]) -> Result<Integrand>,
) -> Result<Centre> {
    let penalized = |value: f64, s: &[f64]| value - 0.5 * s.iter().map(|x| x * x).sum::<f64>();
    let mut s = start.map_or_else(|| vec![0.0; dimension], |centre| centre.centre.clone());
    let (mut value, mut gradient, mut hessian) = match at(&s) {
        Ok(found) => found,
        Err(_) if start.is_some() => {
            s = vec![0.0; dimension];
            at(&s)?
        }
        Err(error) => return Err(error),
    };
    let mut precision = vec![vec![0.0; dimension]; dimension];
    let mut scale = Vec::new();
    // Where the integrand gives no Hessian, a model of it: the starting rule's own curvature
    // where there is one, the gradient's central difference otherwise, and then symmetric
    // rank-one updates from the gradients the search meets (in one dimension, the secant).
    // Differencing at every step costs two more evaluations a dimension, each of them every
    // integral below this one.
    let mut model: Option<Vec<Vec<f64>>> = start.and_then(|centre| {
        let inverse = invert_lower(&centre.scale);
        (centre.scale.len() == dimension).then(|| {
            (0..dimension)
                .map(|a| {
                    (0..dimension)
                        .map(|b| {
                            f64::from(a == b)
                                - (0..dimension)
                                    .map(|k| inverse[k][a] * inverse[k][b])
                                    .sum::<f64>()
                        })
                        .collect()
                })
                .collect()
        })
    });
    for _ in 0..40 {
        let hessian_matrix = match (hessian.take(), model.clone()) {
            (Some(hessian), _) => hessian,
            (None, Some(model)) => model,
            (None, None) => {
                let mut differenced = vec![vec![0.0; dimension]; dimension];
                for a in 0..dimension {
                    let step = 1e-4 * (1.0 + s[a].abs());
                    let mut up = s.clone();
                    up[a] += step;
                    let mut down = s.clone();
                    down[a] -= step;
                    let (g_up, g_down) = (at(&up)?.1, at(&down)?.1);
                    for b in 0..dimension {
                        differenced[b][a] = (g_up[b] - g_down[b]) / (2.0 * step);
                    }
                }
                for a in 0..dimension {
                    for b in 0..a {
                        let mean = 0.5 * (differenced[a][b] + differenced[b][a]);
                        differenced[a][b] = mean;
                        differenced[b][a] = mean;
                    }
                }
                model = Some(differenced.clone());
                differenced
            }
        };
        // The precision of the integrand, `I - h''`, damped until it has a factor: a search
        // device, and a scale that is still a valid rule's.
        let mut damping = 0.0;
        let factor = loop {
            for a in 0..dimension {
                for b in 0..dimension {
                    precision[a][b] =
                        -hessian_matrix[a][b] + if a == b { 1.0 + damping } else { 0.0 };
                }
            }
            match mantra_model::cholesky(&precision) {
                Ok(factor) => break factor,
                Err(_) if damping < 1e12 => {
                    damping = if damping == 0.0 { 1e-3 } else { damping * 10.0 }
                }
                Err(error) => {
                    return Err(MantraError::Validation(format!(
                        "{what}: the integrand has no curvature to scale a rule by ({error})"
                    )))
                }
            }
        };
        scale = scale_of(&factor)?;
        let slope: Vec<f64> = (0..dimension).map(|a| gradient[a] - s[a]).collect();
        // Solve `precision step = slope` through the factor.
        let mut forward = vec![0.0; dimension];
        for a in 0..dimension {
            let mut rest = slope[a];
            for b in 0..a {
                rest -= factor[a][b] * forward[b];
            }
            forward[a] = rest / factor[a][a];
        }
        let mut step = vec![0.0; dimension];
        for a in (0..dimension).rev() {
            let mut rest = forward[a];
            for b in a + 1..dimension {
                rest -= factor[b][a] * step[b];
            }
            step[a] = rest / factor[a][a];
        }
        let decrement: f64 = slope.iter().zip(&step).map(|(g, d)| g * d).sum();
        if decrement.abs() < 1e-8 {
            break;
        }
        let current = penalized(value, &s);
        let mut length = 1.0;
        let mut moved = false;
        while length > 1e-6 {
            let trial: Vec<f64> = (0..dimension).map(|a| s[a] + length * step[a]).collect();
            if let Ok((trial_value, trial_gradient, trial_hessian)) = at(&trial) {
                if penalized(trial_value, &trial) >= current + 1e-4 * length * decrement {
                    if let (None, Some(model)) = (&trial_hessian, model.as_mut()) {
                        let moved: Vec<f64> = (0..dimension).map(|a| trial[a] - s[a]).collect();
                        let rest: Vec<f64> = (0..dimension)
                            .map(|a| {
                                trial_gradient[a]
                                    - gradient[a]
                                    - (0..dimension).map(|b| model[a][b] * moved[b]).sum::<f64>()
                            })
                            .collect();
                        let along: f64 = rest.iter().zip(&moved).map(|(r, d)| r * d).sum();
                        let lengths = rest.iter().map(|r| r * r).sum::<f64>().sqrt()
                            * moved.iter().map(|d| d * d).sum::<f64>().sqrt();
                        if along.abs() > 1e-8 * lengths {
                            for a in 0..dimension {
                                for b in 0..dimension {
                                    model[a][b] += rest[a] * rest[b] / along;
                                }
                            }
                        }
                    }
                    s = trial;
                    value = trial_value;
                    gradient = trial_gradient;
                    hessian = trial_hessian;
                    moved = true;
                    break;
                }
            }
            length *= 0.5;
        }
        if !moved {
            break;
        }
    }
    Ok(Centre { centre: s, scale })
}

/// `ln int N(s) exp(h(s)) ds` by the rule at `centre`: the value, its gradient with the rule
/// held, and its derivative in the centre. `terms[k] = (h, grad h)` at node `k` and `latent[k]`
/// is `dh/ds` there.
fn rule_value(
    centre: &Centre,
    nodes: &[(Vec<f64>, f64)],
    points: &[Vec<f64>],
    terms: &[(f64, Vec<f64>)],
    latent: &[Vec<f64>],
) -> (f64, Vec<f64>, Vec<f64>) {
    let log_terms: Vec<f64> = nodes
        .iter()
        .zip(points)
        .zip(terms)
        .map(|(((z, weight), s), (h, _))| {
            let s2: f64 = s.iter().map(|x| x * x).sum();
            let z2: f64 = z.iter().map(|x| x * x).sum();
            math::ln(*weight) + h - 0.5 * s2 + 0.5 * z2
        })
        .collect();
    let total = math::log_sum_exp(&log_terms);
    let dimension = centre.scale.len();
    let log_scale: f64 = (0..dimension).map(|a| math::ln(centre.scale[a][a])).sum();
    let directions = terms[0].1.len();
    let mut gradient = vec![0.0; directions];
    let mut d_centre = vec![0.0; dimension];
    for (index, (log_term, (_, term_gradient))) in log_terms.iter().zip(terms).enumerate() {
        let share = math::exp(log_term - total);
        for d in 0..directions {
            gradient[d] += share * term_gradient[d];
        }
        for a in 0..dimension {
            d_centre[a] += share * (latent[index][a] - points[index][a]);
        }
    }
    (total + log_scale, gradient, d_centre)
}

/// Adds to `gradient` what the centre's own movement contributes: `dV/dc . dc/dtheta`, with
/// `dc/dtheta = S S' d(grad_s h)/dtheta` from the centre's stationarity and the cross derivative
/// read as the central difference in `s` of `at`, the gradient of `h` over every direction.
///
/// An exact rule does not depend on its centre, so this term is the rule's error's; it is what
/// makes the gradient the value's where an integrand is sharp and its mode moves by many of its
/// own widths. The scale is held: following it would need third derivatives.
fn follow_centre(
    centre: &Centre,
    d_centre: &[f64],
    gradient: &mut [f64],
    at: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
) -> Result<()> {
    let dimension = centre.centre.len();
    let transposed: Vec<f64> = (0..dimension)
        .map(|b| {
            (b..dimension)
                .map(|a| centre.scale[a][b] * d_centre[a])
                .sum()
        })
        .collect();
    let weight = image(&centre.scale, &transposed);
    for a in 0..dimension {
        let step = 1e-3 * centre.scale[a][a];
        let mut up = centre.centre.clone();
        up[a] += step;
        let mut down = centre.centre.clone();
        down[a] -= step;
        let (g_up, g_down) = (at(&up)?, at(&down)?);
        for d in 0..gradient.len() {
            gradient[d] += weight[a] * (g_up[d] - g_down[d]) / (2.0 * step);
        }
    }
    Ok(())
}

impl<'a> Problem<'a> {
    /// `replicate` and `order_factor` select the rule over individuals as
    /// [`crate::particles::rules`] reads them: 0 and 1 for the rule a fit uses.
    pub fn new(
        plan: &'a ExecutableModelPlan,
        data: &'a Data,
        request: &'a AggregationRequest,
        policy: &'a RuntimePolicy,
        replicate: usize,
        order_factor: usize,
    ) -> Result<Self> {
        let order = tier_order(plan)?;
        let mut offsets = vec![0; plan.group_chain.len()];
        let mut offset = 0;
        for (tier, compiled) in plan.group_chain.iter().enumerate() {
            offsets[tier] = offset;
            offset += compiled.group_effect_ids.len();
        }
        let all_arms: Vec<usize> = (0..data.arms.len()).collect();
        let all_individuals: Vec<usize> = (0..data.individuals.len()).collect();
        let forest = build(data, &order, 0, &all_arms, &all_individuals);
        Ok(Self {
            plan,
            data,
            request,
            policy,
            layout: Layout::new(plan, data),
            rules: rules(data, plan.eta_dimension(), request, replicate, order_factor)?,
            order,
            offsets,
            forest,
        })
    }

    pub fn start(&self) -> Result<Vec<f64>> {
        self.layout.start(self.plan, self.data)
    }

    /// Whether the gradient this problem returns is exact, or absent and to be differenced.
    pub fn has_exact_gradient(&self) -> bool {
        has_exact_gradient(&self.request.method)
    }

    fn directions(&self) -> usize {
        self.layout.dimension() + self.plan.group_dimension()
    }

    fn arm_context<'b>(&'b self, point: &'b Point, arm: usize) -> ArmContext<'b> {
        ArmContext {
            layout: &self.layout,
            point,
            arm: &self.data.arms[arm],
            arm_index: arm,
            solver: self.policy.generic_ode_solver,
        }
    }

    /// An arm's log density at shared effects `x`, with its gradient over every direction.
    fn arm(&self, point: &Point, arm: usize, x: &[f64]) -> Result<(f64, Vec<f64>, Moments)> {
        let context = self.arm_context(point, arm);
        let directions = self.directions();
        let n_phi = self.layout.dimension();
        let moments = arm_moments(&context, &self.rules.arms[arm], x, &self.request.method)?;
        let (value, mut gradient) = self.arm_density(arm, &moments, directions)?;
        if moments.d_mean.is_empty() {
            // No exact gradient: the shared effects' are differenced here, for the searches
            // that need them; the coordinates' are differenced by the caller.
            for d in n_phi..directions {
                let step = 1e-5;
                let mut up = x.to_vec();
                up[d - n_phi] += step;
                let mut down = x.to_vec();
                down[d - n_phi] -= step;
                let at = |x: &[f64]| -> Result<f64> {
                    let moments =
                        arm_moments(&context, &self.rules.arms[arm], x, &self.request.method)?;
                    Ok(self.arm_density(arm, &moments, directions)?.0)
                };
                gradient[d] = (at(&up)? - at(&down)?) / (2.0 * step);
            }
        }
        let (law_value, law_gradient) = self.covariate_summary(point, arm);
        for (d, g) in law_gradient {
            gradient[d] += g;
        }
        Ok((value + law_value, gradient, moments))
    }

    /// `ln N(ybar; mean, covariance / n)` and its gradient from the moments'.
    fn arm_density(
        &self,
        arm: usize,
        moments: &Moments,
        directions: usize,
    ) -> Result<(f64, Vec<f64>)> {
        let arm = &self.data.arms[arm];
        let records = arm.records.len();
        let variance: Vec<Vec<f64>> = moments
            .covariance
            .iter()
            .map(|row| row.iter().map(|cell| cell / arm.n).collect())
            .collect();
        let factor = mantra_model::cholesky(&variance).map_err(|error| {
            MantraError::Validation(format!(
                "arm '{}': the covariance of its means is not positive definite ({error})",
                arm.subject
            ))
        })?;
        let inverse_factor = invert_lower(&factor);
        let mut precision = vec![vec![0.0; records]; records];
        for a in 0..records {
            for b in 0..records {
                precision[a][b] = (0..records)
                    .map(|k| inverse_factor[k][a] * inverse_factor[k][b])
                    .sum();
            }
        }
        let residual: Vec<f64> = arm
            .records
            .iter()
            .zip(&moments.mean)
            .map(|(record, mean)| record.mean - mean)
            .collect();
        let alpha: Vec<f64> = (0..records)
            .map(|a| (0..records).map(|b| precision[a][b] * residual[b]).sum())
            .collect();
        let quadratic: f64 = residual.iter().zip(&alpha).map(|(r, a)| r * a).sum();
        let log_determinant: f64 = 2.0 * (0..records).map(|a| math::ln(factor[a][a])).sum::<f64>();
        let value = -0.5
            * (records as f64 * math::ln(2.0 * std::f64::consts::PI) + log_determinant + quadratic);
        let mut gradient = vec![0.0; directions];
        if !moments.d_mean.is_empty() {
            for d in 0..directions {
                let mut total = 0.0;
                for a in 0..records {
                    total += moments.d_mean[a][d] * alpha[a];
                    for b in 0..records {
                        let dv = moments.d_covariance[a][b][d] / arm.n;
                        total += 0.5 * dv * (alpha[a] * alpha[b] - precision[a][b]);
                    }
                }
                gradient[d] = total;
            }
        }
        Ok((value, gradient))
    }

    /// The reported covariate mean of a law whose parameters are coordinates, scored by its own
    /// sampling law `N(mean, covariance / n)`: the value and its nonzero gradient entries.
    fn covariate_summary(&self, point: &Point, arm: usize) -> (f64, Vec<(usize, f64)>) {
        let described = &self.data.arms[arm];
        let (Some(reported), Some(law)) =
            (&described.reported_covariate_mean, self.layout.law_of(arm))
        else {
            return (0.0, Vec::new());
        };
        let (_, mean, lower) = point
            .laws
            .iter()
            .find(|(index, _, _)| *index == arm)
            .expect("a coordinate law has a point");
        let k = mean.len();
        let n = described.n;
        let inverse = invert_lower(lower);
        let residual: Vec<f64> = (0..k).map(|j| reported[j] - mean[j]).collect();
        let whitened: Vec<f64> = (0..k)
            .map(|a| (0..=a).map(|b| inverse[a][b] * residual[b]).sum())
            .collect();
        let back: Vec<f64> = (0..k)
            .map(|a| (a..k).map(|b| inverse[b][a] * whitened[b]).sum())
            .collect();
        let quadratic: f64 = n * whitened.iter().map(|w| w * w).sum::<f64>();
        let log_determinant: f64 =
            2.0 * (0..k).map(|a| math::ln(lower[a][a])).sum::<f64>() - k as f64 * math::ln(n);
        let value =
            -0.5 * (k as f64 * math::ln(2.0 * std::f64::consts::PI) + log_determinant + quadratic);
        let mut gradient = Vec::new();
        for j in 0..k {
            gradient.push((law.offset + j, n * back[j]));
        }
        for (coordinate, &(a, b)) in law.chart.entries.iter().enumerate() {
            let mut entry = n * back[a] * whitened[b];
            if a == b {
                entry -= 1.0 / lower[a][a];
                entry *= lower[a][a];
            }
            gradient.push((law.offset + k + coordinate, entry));
        }
        (value, gradient)
    }

    /// An individual's observation log density at whitened own effects `w` and shared effects
    /// `x`: the value, its gradient over every direction, and its gradient and Hessian in `w`.
    #[allow(clippy::type_complexity)]
    fn individual_at(
        &self,
        point: &Point,
        individual: usize,
        w: &[f64],
        x: &[f64],
    ) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)> {
        let subject = &self.data.individuals[individual].subject;
        let plan = &point.plan;
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let q = plan.eta_dimension();
        let g = plan.group_dimension();
        let n_phi = self.layout.dimension();
        let eta = image(&point.omega_lower, w);
        let mut group = vec![0.0; g];
        for (tier, lower) in point.group_lower.iter().enumerate() {
            let offset = self.offsets[tier];
            let own = image(lower, &x[offset..offset + lower.len()]);
            group[offset..offset + lower.len()].copy_from_slice(&own);
        }
        let bound = bind_subject_covariates(plan, subject)?;
        let bound = bound.as_ref().unwrap_or(plan);
        let solver = self.policy.generic_ode_solver;
        let (nll, gradient, hessian) = if g > 0 {
            observation_nll_with_group_joint_gradient_hessian(bound, subject, &eta, &group, solver)?
        } else {
            observation_nll_joint_gradient_hessian(bound, subject, &eta, solver)?
        };
        let mut out = vec![0.0; n_phi + g];
        for d in 0..p + r {
            out[d] = -gradient[d];
        }
        for (coordinate, row, value) in self.layout.omega.image_derivatives(&point.omega_lower, w) {
            out[self.layout.omega_offset() + coordinate] -= gradient[p + r + row] * value;
        }
        for (tier, lower) in point.group_lower.iter().enumerate() {
            let offset = self.offsets[tier];
            let own = &x[offset..offset + lower.len()];
            for (coordinate, row, value) in self.layout.groups[tier].image_derivatives(lower, own) {
                out[self.layout.group_offset(tier) + coordinate] -=
                    gradient[p + r + q + offset + row] * value;
            }
            for (row, factor) in lower.iter().enumerate() {
                for (column, entry) in factor.iter().enumerate().take(row + 1) {
                    out[n_phi + offset + column] -= gradient[p + r + q + offset + row] * entry;
                }
            }
        }
        let lower = &point.omega_lower;
        let d_w: Vec<f64> = (0..q)
            .map(|a| {
                -(a..q)
                    .map(|i| gradient[p + r + i] * lower[i][a])
                    .sum::<f64>()
            })
            .collect();
        let mut h_w = vec![vec![0.0; q]; q];
        for a in 0..q {
            for b in 0..q {
                let mut total = 0.0;
                for i in a..q {
                    for j in b..q {
                        total += lower[i][a] * hessian[p + r + i][p + r + j] * lower[j][b];
                    }
                }
                h_w[a][b] = -total;
            }
        }
        Ok((-nll, out, d_w, h_w))
    }

    /// `ln int N(w) p(y | L w, x) dw` for one individual.
    fn individual(
        &self,
        point: &Point,
        individual: usize,
        x: &[f64],
        key: &str,
        mode: Mode,
        centres: &mut RootCentres,
    ) -> Result<(f64, Vec<f64>)> {
        let q = point.plan.eta_dimension();
        let name = &self.data.individuals[individual].subject.subject.0;
        if q == 0 {
            let (value, gradient, _, _) = self.individual_at(point, individual, &[], x)?;
            return Ok((value, gradient));
        }
        let centre = match mode {
            Mode::Frozen => centres.get(key).cloned().ok_or_else(|| {
                MantraError::Validation(format!("subject '{name}': its rule has no centre"))
            })?,
            Mode::Refresh | Mode::Search => {
                // A centre found here before (an enclosing search's last point) starts this
                // one.
                let centre = centre_of(
                    q,
                    &format!("subject '{name}'"),
                    centres.get(key),
                    &mut |w: &[f64]| {
                        let (value, _, d_w, h_w) = self.individual_at(point, individual, w, x)?;
                        Ok((value, d_w, Some(h_w)))
                    },
                )?;
                centres.insert(key.to_owned(), centre.clone());
                centre
            }
        };
        let order = self
            .request
            .individual_rule
            .expect("resolved with the data")
            .order;
        let nodes = tensor_nodes(q, order)?;
        let points: Vec<Vec<f64>> = nodes
            .iter()
            .map(|(z, _)| {
                let moved = image(&centre.scale, z);
                (0..q).map(|a| centre.centre[a] + moved[a]).collect()
            })
            .collect();
        let mut terms = Vec::with_capacity(points.len());
        let mut latent = Vec::with_capacity(points.len());
        for w in &points {
            let (value, gradient, d_w, _) = self.individual_at(point, individual, w, x)?;
            terms.push((value, gradient));
            latent.push(d_w);
        }
        let (value, mut gradient, d_centre) = rule_value(&centre, &nodes, &points, &terms, &latent);
        if mode != Mode::Frozen {
            follow_centre(&centre, &d_centre, &mut gradient, &mut |w: &[f64]| {
                Ok(self.individual_at(point, individual, w, x)?.1)
            })?;
        }
        Ok((value, gradient))
    }

    /// A node's log density at shared effects `x`, with its gradient over every direction.
    #[allow(clippy::too_many_arguments)]
    fn node(
        &self,
        point: &Point,
        node: &Node,
        x: &[f64],
        key: &str,
        mode: Mode,
        centres: &mut RootCentres,
        arms: &mut BTreeMap<usize, (Option<Moments>, usize)>,
    ) -> Result<(f64, Vec<f64>)> {
        match node {
            Node::Arm(index) => {
                let (value, gradient, moments) = self.arm(point, *index, x)?;
                let entry = arms.entry(*index).or_insert((None, 0));
                entry.1 += moments.particles;
                if self.order.is_empty() {
                    entry.0 = Some(moments);
                }
                Ok((value, gradient))
            }
            Node::Individual(index) => {
                let key = format!("{key}/individual:{index}");
                self.individual(point, *index, x, &key, mode, centres)
            }
            Node::Group {
                tier,
                label,
                children,
            } => {
                let key = format!("{key}/{tier}:{label}");
                let dimension = point.group_lower[*tier].len();
                let offset = self.offsets[*tier];
                let n_phi = self.layout.dimension();
                let what = format!(
                    "group '{label}' of '{}'",
                    self.plan.group_chain[*tier].covariate.0
                );
                let below = |s: &[f64],
                             mode: Mode,
                             suffix: &str,
                             centres: &mut RootCentres,
                             arms: &mut BTreeMap<usize, (Option<Moments>, usize)>|
                 -> Result<(f64, Vec<f64>)> {
                    let mut moved = x.to_vec();
                    moved[offset..offset + dimension].copy_from_slice(s);
                    let mut value = 0.0;
                    let mut gradient = vec![0.0; self.directions()];
                    for child in children {
                        let (child_value, child_gradient) = self.node(
                            point,
                            child,
                            &moved,
                            &format!("{key}{suffix}"),
                            mode,
                            centres,
                            arms,
                        )?;
                        value += child_value;
                        for (total, part) in gradient.iter_mut().zip(&child_gradient) {
                            *total += part;
                        }
                    }
                    Ok((value, gradient))
                };
                let rule = self.request.shared_rule.expect("resolved with the data");
                let centre = match (mode, rule.kind) {
                    (_, SharedRuleKind::PriorCentred) => Centre {
                        centre: vec![0.0; dimension],
                        scale: (0..dimension)
                            .map(|a| (0..dimension).map(|b| f64::from(a == b)).collect())
                            .collect(),
                    },
                    (Mode::Frozen, SharedRuleKind::Centred) => {
                        centres.get(&key).cloned().ok_or_else(|| {
                            MantraError::Validation(format!("{what}: its rule has no centre"))
                        })?
                    }
                    (Mode::Refresh | Mode::Search, SharedRuleKind::Centred) => {
                        // The search's own evaluations keep their centres under `?`, so each
                        // starts where the last one ended, and so does this search where an
                        // enclosing one comes back to it.
                        let start = centres.get(&key).cloned();
                        let mut unused = BTreeMap::new();
                        let centre =
                            centre_of(dimension, &what, start.as_ref(), &mut |s: &[f64]| {
                                let (value, gradient) =
                                    below(s, Mode::Search, "?", centres, &mut unused)?;
                                Ok((
                                    value,
                                    gradient[n_phi + offset..n_phi + offset + dimension].to_vec(),
                                    None,
                                ))
                            })?;
                        centres.insert(key.clone(), centre.clone());
                        centre
                    }
                };
                let nodes = tensor_nodes(dimension, rule.order)?;
                let points: Vec<Vec<f64>> = nodes
                    .iter()
                    .map(|(z, _)| {
                        let moved = image(&centre.scale, z);
                        (0..dimension)
                            .map(|a| centre.centre[a] + moved[a])
                            .collect()
                    })
                    .collect();
                if mode != Mode::Frozen {
                    // Each node's searches start from the centres the search ended with.
                    let prefix = format!("{key}?/");
                    let found: Vec<(String, Centre)> = centres
                        .range(prefix.clone()..)
                        .take_while(|(name, _)| name.starts_with(&prefix))
                        .map(|(name, centre)| (name[prefix.len()..].to_owned(), centre.clone()))
                        .collect();
                    for index in 0..points.len() {
                        for (rest, centre) in &found {
                            centres
                                .entry(format!("{key}@{index}/{rest}"))
                                .or_insert_with(|| centre.clone());
                        }
                    }
                }
                let mut terms = Vec::with_capacity(points.len());
                for (index, s) in points.iter().enumerate() {
                    terms.push(below(s, mode, &format!("@{index}"), centres, arms)?);
                }
                let latent: Vec<Vec<f64>> = terms
                    .iter()
                    .map(|(_, gradient): &(f64, Vec<f64>)| {
                        gradient[n_phi + offset..n_phi + offset + dimension].to_vec()
                    })
                    .collect();
                let (value, mut gradient, d_centre) =
                    rule_value(&centre, &nodes, &points, &terms, &latent);
                if mode != Mode::Frozen && rule.kind == SharedRuleKind::Centred {
                    let mut unused = BTreeMap::new();
                    follow_centre(&centre, &d_centre, &mut gradient, &mut |s: &[f64]| {
                        Ok(below(s, Mode::Search, "?", centres, &mut unused)?.1)
                    })?;
                }
                // This tier's effect is integrated: nothing above reads a derivative in it.
                for d in 0..dimension {
                    gradient[n_phi + offset + d] = 0.0;
                }
                Ok((value, gradient))
            }
        }
    }

    fn run(&self, phi: &[f64], mode: Mode, centres: &Centres) -> Result<(Evaluation, Centres)> {
        let point = self.layout.at(self.plan, phi)?;
        let n_phi = self.layout.dimension();
        let x = vec![0.0; self.plan.group_dimension()];
        if mode == Mode::Frozen && centres.roots.len() != self.forest.len() {
            return Err(MantraError::Validation(
                "aggregation: the rules have no centres; refresh them first".into(),
            ));
        }
        let outcomes = mantra_exec::map_outer(
            Axis::Group,
            self.policy.num_threads,
            self.forest.len(),
            |index| {
                let mut own = if mode == Mode::Frozen {
                    centres.roots[index].clone()
                } else {
                    RootCentres::new()
                };
                let mut arms = BTreeMap::new();
                self.node(
                    &point,
                    &self.forest[index],
                    &x,
                    &format!("root:{index}"),
                    mode,
                    &mut own,
                    &mut arms,
                )
                .map(|(value, gradient)| (value, gradient, own, arms))
            },
        )?;
        let exact = self.has_exact_gradient();
        let mut value = 0.0;
        let mut gradient = vec![0.0; if exact { n_phi } else { 0 }];
        let mut roots = Vec::with_capacity(outcomes.len());
        let mut found = Centres::default();
        let mut by_arm: BTreeMap<usize, (Option<Moments>, usize)> = BTreeMap::new();
        for outcome in outcomes {
            let (root_value, root_gradient, own, arms) = outcome?;
            value -= root_value;
            let root_gradient: Vec<f64> = if exact {
                root_gradient[..n_phi].iter().map(|g| -g).collect()
            } else {
                Vec::new()
            };
            for (total, part) in gradient.iter_mut().zip(&root_gradient) {
                *total += part;
            }
            roots.push((-root_value, root_gradient));
            found.roots.push(own);
            by_arm.extend(arms);
        }
        if !value.is_finite() {
            return Err(MantraError::Validation(
                "aggregation: the objective is not finite at this point".into(),
            ));
        }
        let arms: Vec<ArmEvaluation> = self
            .data
            .arms
            .iter()
            .enumerate()
            .map(|(index, arm)| {
                let (moments, particles) = by_arm.remove(&index).unwrap_or((None, 0));
                ArmEvaluation {
                    subject: arm.subject.clone(),
                    moments,
                    particles,
                }
            })
            .collect();
        let particles = arms.iter().map(|arm| arm.particles).sum();
        Ok((
            Evaluation {
                value,
                gradient,
                roots,
                arms,
                particles,
            },
            found,
        ))
    }

    /// Every arm's moments at `phi` with the shared effects at zero.
    pub fn moments(&self, phi: &[f64]) -> Result<Vec<Moments>> {
        let point = self.layout.at(self.plan, phi)?;
        let x = vec![0.0; self.plan.group_dimension()];
        mantra_exec::map_outer(
            Axis::Group,
            self.policy.num_threads,
            self.data.arms.len(),
            |arm| {
                arm_moments(
                    &self.arm_context(&point, arm),
                    &self.rules.arms[arm],
                    &x,
                    &self.request.method,
                )
            },
        )?
        .into_iter()
        .collect()
    }

    /// The objective at `phi` with every rule re-centred, and the centres found.
    pub fn refresh(&self, phi: &[f64]) -> Result<(Evaluation, Centres)> {
        self.run(phi, Mode::Refresh, &Centres::default())
    }

    /// The objective at `phi` with every rule held at `centres`.
    pub fn evaluate(&self, phi: &[f64], centres: &Centres) -> Result<Evaluation> {
        Ok(self.run(phi, Mode::Frozen, centres)?.0)
    }
}
