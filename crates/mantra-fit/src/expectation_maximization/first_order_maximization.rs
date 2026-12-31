//! The M-step's conditional maximization by first derivatives alone (issue #177): the surrogate
//! `Q` of [`surrogate`](super::surrogate) over a sample of draws, descended by limited-memory BFGS.
//!
//! The trust region of `surrogate::conditional_maximization` forms every coordinate's second
//! derivatives, whose cost grows with the square of the coordinates. A network has hundreds. Here
//! each draw costs one joint gradient by the plan's own route
//! ([`mantra_information::subject_gradient`]), which for a network's weights is one reverse sweep.
//! The objective, its coordinates and its minimum are the same; only the path differs, so an EM
//! driver declares which it takes.

use super::surrogate::{
    coordinates_after, ConditionalMaximization, ConditionalSurrogate, SurrogateBlock,
};
use crate::bfgs::{dot, l2_norm, QuasiNewton};
use mantra_data::SegmentedPopulation;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_information::subject_gradient::PopulationPoint;
use mantra_information::SubjectGradientProgram;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, SemanticId};
use mantra_types::Result;

const HISTORY: usize = 20;
const HALVINGS: usize = 25;

/// A draw of the prior-whitened latent vector (of the base plan's Omega) and its weight.
pub(crate) struct WeightedDraw {
    pub w: Vec<f64>,
    pub weight: f64,
    /// The mixture class the draw is of, as [`super::surrogate::SurrogatePoint::class`].
    pub class: Option<usize>,
}

/// `Q` and its gradient over the surrogate's coordinates at `plan`.
fn evaluate(
    surrogate: &ConditionalSurrogate<'_>,
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    draws: &[Vec<WeightedDraw>],
) -> Result<(f64, Vec<f64>)> {
    let class_plans = super::classes::class_plans(plan)?;
    let plans = if class_plans.is_empty() {
        std::slice::from_ref(plan)
    } else {
        &class_plans[..]
    };
    let points = plans
        .iter()
        .map(|plan| PopulationPoint::new(plan, None, policy.generic_ode_solver))
        .collect::<Result<Vec<_>>>()?;
    let fixed = plan.free_fixed_parameter_ids().len();
    let slots: Vec<usize> = surrogate
        .coordinates()
        .iter()
        .map(|c| {
            c.free_position
                + if c.block == SurrogateBlock::Residual {
                    fixed
                } else {
                    0
                }
        })
        .collect();
    let indices: Vec<usize> = (0..population.subjects.len()).collect();
    let terms = mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<(f64, Vec<f64>)> {
        let subjects = points
            .iter()
            .map(|point| point.subject(&population.subjects[i]))
            .collect::<Result<Vec<_>>>()?;
        let mut programs: Vec<_> = points
            .iter()
            .map(|_| SubjectGradientProgram::default())
            .collect();
        let mut value = 0.0;
        let mut gradient = vec![0.0; slots.len()];
        for draw in &draws[i] {
            let class = draw.class.unwrap_or(0);
            let at = subjects[class].joint_gradient(&draw.w, &mut programs[class])?;
            // The gradient's own pass adds the prior `0.5 w'w`, which `Q` holds fixed.
            let prior = 0.5 * dot(&draw.w, &draw.w);
            value += draw.weight * (at.conditional_nll - prior);
            for (g, &slot) in gradient.iter_mut().zip(&slots) {
                *g += draw.weight * at.theta_gradient[slot];
            }
        }
        Ok((value, gradient))
    })?;
    let order = policy.execution.reduction();
    let mut value = Accumulator::scalar(order);
    let mut gradient = Accumulator::vector(order, slots.len());
    for (v, g) in &terms {
        value.add(v);
        gradient.add(g);
    }
    let (mut value, mut gradient) = (value.finish(), gradient.finish());
    if let Some((term, index)) = surrogate.prior_term(plan)? {
        value += term.value;
        for (g, i) in gradient.iter_mut().zip(index) {
            *g += term.gradient[i];
        }
    }
    Ok((value, gradient))
}

/// At most `steps` limited-memory BFGS steps on `Q` from `base`, each accepted on a sufficient
/// decrease. The inner `Err` is a refusal of the M-step, in the words a trace records.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conditional_maximization(
    base: ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    draws: &[Vec<WeightedDraw>],
    moved: &[(SemanticId, f64)],
    prior: Option<&crate::population_prior::BoundPopulationPrior>,
    steps: usize,
    gradient_tolerance: f64,
) -> Result<std::result::Result<ConditionalMaximization, String>> {
    let coordinates = coordinates_after(&base, moved);
    if coordinates.is_empty() {
        return Ok(Ok(ConditionalMaximization {
            plan: base,
            before: None,
            after: None,
            iterations: 0,
            stop: None,
            evaluations: 0,
        }));
    }
    let no_points = population.subjects.iter().map(|_| Vec::new()).collect();
    let surrogate =
        ConditionalSurrogate::new(base.clone(), population, policy, no_points, coordinates)?
            .with_population_prior(prior);
    let mut x = surrogate.start()?;
    let mut plan = base;
    let (mut value, mut gradient) = match evaluate(&surrogate, &plan, population, policy, draws) {
        Ok(found) if found.0.is_finite() => found,
        Ok(_) => return Ok(Err("the surrogate is not finite at its start".into())),
        Err(error) => return Ok(Err(crate::result::rejection_detail(&error))),
    };
    let before = value;
    let mut memory = QuasiNewton::new(x.len(), Some(HISTORY));
    let (mut evaluations, mut iterations, mut stop) = (1, 0, "MaxIterations");
    while iterations < steps {
        if l2_norm(&gradient) <= gradient_tolerance {
            stop = "Converged";
            break;
        }
        let (direction, slope) = memory.direction(&gradient);
        let mut size = 1.0;
        let mut accepted = None;
        for _ in 0..HALVINGS {
            let trial: Vec<f64> = x
                .iter()
                .zip(&direction)
                .map(|(x, d)| x + size * d)
                .collect();
            evaluations += 1;
            let found = surrogate.plan_at(&trial).and_then(|plan| {
                let (v, g) = evaluate(&surrogate, &plan, population, policy, draws)?;
                Ok((plan, v, g))
            });
            if let Ok((plan, v, g)) = found {
                if v <= value + crate::stopping_policy::DEFAULT_ARMIJO_C1 * size * slope {
                    accepted = Some((trial, plan, v, g));
                    break;
                }
            }
            size *= 0.5;
        }
        let Some((x_new, plan_new, value_new, gradient_new)) = accepted else {
            stop = "NoDecrease";
            break;
        };
        let s: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gradient_new
            .iter()
            .zip(&gradient)
            .map(|(a, b)| a - b)
            .collect();
        if dot(&s, &y) > 1e-8 {
            memory.update(s, y);
        }
        (x, plan, value, gradient) = (x_new, plan_new, value_new, gradient_new);
        iterations += 1;
    }
    Ok(Ok(ConditionalMaximization {
        plan,
        before: Some(before),
        after: Some(value),
        iterations,
        stop: Some(stop.into()),
        evaluations,
    }))
}
