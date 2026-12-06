//! The particles a method evaluates the individual model at: fixed standard normal points with
//! probability weights, one set per component of each arm's law. They are numerical, never
//! patients, and they are fixed through a fit: a rule is built once from the request and a
//! replicate index, and every evaluation reads the same points.

use crate::population::{Arm, Data};
use crate::request::{AggregationRequest, Method};
use mantra_engine::derive_stream_seed;
use mantra_engine::diagnostics::refined_standard_normal_quantile;
use mantra_engine::sobol::{ScrambledSobol, MAX_DIMENSIONS};
use mantra_model::gauss_hermite::standard_normal_rule;
use mantra_types::{MantraError, Result};

/// One point of a rule over `[covariate coordinates; subject effects]`, both standard normal.
#[derive(Debug, Clone, PartialEq)]
pub struct Particle {
    pub u: Vec<f64>,
    pub weight: f64,
}

/// Every arm's particles, by component.
#[derive(Debug, Clone, PartialEq)]
pub struct Rules {
    pub arms: Vec<Vec<Vec<Particle>>>,
}

impl Rules {
    pub fn particles(&self) -> usize {
        self.arms
            .iter()
            .flat_map(|arm| arm.iter().map(Vec::len))
            .sum()
    }
}

fn tensor(dimension: usize, order: usize, budget: usize, arm: &str) -> Result<Vec<Particle>> {
    let count = order.checked_pow(dimension as u32).filter(|n| *n <= budget);
    let Some(count) = count else {
        return Err(MantraError::Validation(format!(
            "arm '{arm}': gauss_hermite of order {order} over {dimension} dimensions is past the \
             declared node_budget of {budget}"
        )));
    };
    let (nodes, weights) = standard_normal_rule(order)?;
    let mut particles = Vec::with_capacity(count);
    let mut index = vec![0usize; dimension];
    loop {
        particles.push(Particle {
            u: index.iter().map(|i| nodes[*i]).collect(),
            weight: index.iter().map(|i| weights[*i]).product(),
        });
        // Last coordinate fastest.
        let mut position = dimension;
        loop {
            if position == 0 {
                return Ok(particles);
            }
            position -= 1;
            index[position] += 1;
            if index[position] < order {
                break;
            }
            index[position] = 0;
        }
    }
}

fn scrambled(
    dimension: usize,
    points: usize,
    seed: u64,
    replicate: usize,
    arm: &str,
    component: usize,
) -> Result<Vec<Particle>> {
    if dimension == 0 {
        return Ok(vec![Particle {
            u: Vec::new(),
            weight: 1.0,
        }]);
    }
    if dimension > MAX_DIMENSIONS {
        return Err(MantraError::Validation(format!(
            "arm '{arm}': rqmc over {dimension} dimensions is past the {MAX_DIMENSIONS} the \
             Sobol' sequence has"
        )));
    }
    let key = derive_stream_seed(
        seed,
        Some("aggregate-rqmc-v1"),
        replicate,
        arm,
        &format!("component/{component}"),
    );
    let stream = u64::from_le_bytes(key[..8].try_into().expect("eight bytes"));
    let sequence = ScrambledSobol::new(dimension, stream, replicate as u64, true)
        .map_err(MantraError::Validation)?;
    let weight = 1.0 / points as f64;
    Ok((0..points)
        .map(|index| Particle {
            u: sequence
                .point(index as u64)
                .into_iter()
                .map(refined_standard_normal_quantile)
                .collect(),
            weight,
        })
        .collect())
}

fn arm_rules(
    arm: &Arm,
    effects: usize,
    request: &AggregationRequest,
    replicate: usize,
    order_factor: usize,
) -> Result<Vec<Vec<Particle>>> {
    arm.components
        .iter()
        .enumerate()
        .map(|(index, component)| {
            let dimension = component
                .normal
                .as_ref()
                .map_or(0, |normal| normal.ids.len())
                + effects;
            match request.method {
                Method::PlugIn
                | Method::TaylorFirst
                | Method::TaylorSecond
                | Method::Analytical => Ok(vec![Particle {
                    u: vec![0.0; dimension],
                    weight: 1.0,
                }]),
                Method::GaussHermite { order, node_budget } => tensor(
                    dimension,
                    order * order_factor,
                    node_budget.saturating_mul(order_factor.pow(dimension as u32)),
                    &arm.subject,
                ),
                Method::Rqmc { points } | Method::ControlVariate { points } => scrambled(
                    dimension,
                    points,
                    request.seed,
                    replicate,
                    &arm.subject,
                    index,
                ),
            }
        })
        .collect()
}

/// The request's rule for every arm. `replicate` selects an independent scramble of the
/// randomized methods, and `order_factor` multiplies a Gauss-Hermite rule's order (the audit
/// reads the rule against twice its order); both are 0 and 1 for the rule a fit uses.
pub fn rules(
    data: &Data,
    effects: usize,
    request: &AggregationRequest,
    replicate: usize,
    order_factor: usize,
) -> Result<Rules> {
    Ok(Rules {
        arms: data
            .arms
            .iter()
            .map(|arm| arm_rules(arm, effects, request, replicate, order_factor))
            .collect::<Result<_>>()?,
    })
}
