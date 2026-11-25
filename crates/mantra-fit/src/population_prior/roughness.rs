//! The network roughness factor (issue #103, `docs/population-priors.md` section 15).
//!
//! `R(W) = (1 / (2 tau^2)) sum_lines int (d2t/du2)^2 du`, by composite Simpson on each line's
//! nodes, plus an optional `normal(0, weight_sd)` on every free weight. `t''` and its slot
//! gradient at a node are one forward and one reverse sweep of the network on a second-order jet
//! in `u` (`mantra_model::networks::transform_curvature`); a column of the exact Hessian is the
//! same sweeps on a tangent of that jet (`transform_curvature_along`). Nothing here is
//! approximated but the integral, whose rule is declared.
//!
//! The factor is evaluated serially, line by line, node by node and slot by slot, outside every
//! parallel region and every likelihood cache, so a fit that reads it is as thread-invariant as
//! one that does not.

use mantra_model::networks::{transform_curvature, transform_curvature_along, NetworkDeclaration};
use mantra_types::{math, Result};

/// Where a slot's value comes from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SlotSource {
    /// The factor's coordinate at this index.
    Coordinate(usize),
    /// A frozen constant or a held weight, at its value.
    Value(f64),
}

/// One node of a line: the input coordinates, the input it varies and its Simpson weight in `u`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RoughnessNode {
    pub(crate) coordinates: Vec<f64>,
    pub(crate) along: usize,
    pub(crate) weight: f64,
}

/// A roughness factor resolved against a plan.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedRoughness {
    pub(crate) network: NetworkDeclaration,
    pub(crate) output: usize,
    /// One entry per slot in the documented order.
    pub(crate) slots: Vec<SlotSource>,
    pub(crate) nodes: Vec<RoughnessNode>,
    pub(crate) lines: usize,
    pub(crate) held: usize,
    pub(crate) tau: f64,
    pub(crate) weight_sd: Option<f64>,
}

/// What a caller needs of the factor; the Hessian costs one sweep pair per coordinate per node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Need {
    Value,
    Gradient,
    Hessian,
    Metric,
}

/// The factor's terms over its own coordinates; a matrix is empty when it was not needed.
pub(crate) struct RoughnessTerm {
    pub(crate) value: f64,
    pub(crate) gradient: Vec<f64>,
    pub(crate) hessian: Vec<Vec<f64>>,
    pub(crate) metric: Vec<Vec<f64>>,
}

/// Composite Simpson nodes and weights on `[a, b]` with `points` (odd, at least 5) nodes.
pub(crate) fn simpson(a: f64, b: f64, points: usize) -> Vec<(f64, f64)> {
    let step = (b - a) / (points - 1) as f64;
    (0..points)
        .map(|k| {
            let factor = if k == 0 || k == points - 1 {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            (a + step * k as f64, factor * step / 3.0)
        })
        .collect()
}

impl ResolvedRoughness {
    fn slot_values(&self, x: &[f64]) -> Vec<f64> {
        self.slots
            .iter()
            .map(|source| match *source {
                SlotSource::Coordinate(i) => x[i],
                SlotSource::Value(value) => value,
            })
            .collect()
    }

    /// A slot vector's sum into the factor's coordinates (a shared weight sums its slots).
    fn fold(&self, by_slot: &[f64], dimension: usize) -> Vec<f64> {
        let mut out = vec![0.0; dimension];
        for (source, value) in self.slots.iter().zip(by_slot) {
            if let SlotSource::Coordinate(i) = *source {
                out[i] += value;
            }
        }
        out
    }

    /// `-log pi` and what `need` asks for, at the factor's coordinates `x`.
    pub(crate) fn term(&self, x: &[f64], need: Need) -> Result<RoughnessTerm> {
        let k = x.len();
        let values = self.slot_values(x);
        let weight = |slot: usize| values[slot];
        let inverse_tau2 = 1.0 / (self.tau * self.tau);
        let mut value = 0.0;
        let mut gradient = vec![0.0; k];
        let wants_matrix = matches!(need, Need::Hessian | Need::Metric);
        let mut metric = if wants_matrix {
            vec![vec![0.0; k]; k]
        } else {
            Vec::new()
        };
        let mut second = if need == Need::Hessian {
            vec![vec![0.0; k]; k]
        } else {
            Vec::new()
        };
        for node in &self.nodes {
            if need == Need::Value {
                let (curvature, _) = transform_curvature(
                    &self.network,
                    weight,
                    self.output,
                    node.along,
                    &node.coordinates,
                )?;
                value += 0.5 * inverse_tau2 * node.weight * curvature * curvature;
                continue;
            }
            let (curvature, by_slot) = transform_curvature(
                &self.network,
                weight,
                self.output,
                node.along,
                &node.coordinates,
            )?;
            let jacobian = self.fold(&by_slot, k);
            let w = inverse_tau2 * node.weight;
            value += 0.5 * w * curvature * curvature;
            for (g, j) in gradient.iter_mut().zip(&jacobian) {
                *g += w * curvature * j;
            }
            if wants_matrix {
                for (row, ja) in metric.iter_mut().zip(&jacobian) {
                    for (entry, jb) in row.iter_mut().zip(&jacobian) {
                        *entry += w * ja * jb;
                    }
                }
            }
            if need == Need::Hessian {
                // Column `b` of `nabla^2 t''`: the derivative of the slot gradient along the
                // direction that moves coordinate `b` (every slot it fills).
                for b in 0..k {
                    let direction: Vec<f64> = self
                        .slots
                        .iter()
                        .map(|source| match *source {
                            SlotSource::Coordinate(i) if i == b => 1.0,
                            _ => 0.0,
                        })
                        .collect();
                    let (_, _, column) = transform_curvature_along(
                        &self.network,
                        weight,
                        &direction,
                        self.output,
                        node.along,
                        &node.coordinates,
                    )?;
                    let column = self.fold(&column, k);
                    for (row, entry) in second.iter_mut().zip(&column) {
                        row[b] += w * curvature * entry;
                    }
                }
            }
        }
        if let Some(sd) = self.weight_sd {
            let precision = 1.0 / (sd * sd);
            let normalizer = 0.5 * 1.837_877_066_409_345_5 + math::ln(sd);
            for (i, xi) in x.iter().enumerate() {
                value += 0.5 * precision * xi * xi + normalizer;
                if need != Need::Value {
                    gradient[i] += precision * xi;
                }
                if wants_matrix {
                    metric[i][i] += precision;
                }
            }
        }
        let hessian = if need == Need::Hessian {
            metric
                .iter()
                .zip(&second)
                .map(|(m, s)| m.iter().zip(s).map(|(a, b)| a + b).collect())
                .collect()
        } else {
            Vec::new()
        };
        Ok(RoughnessTerm {
            value,
            gradient,
            hessian,
            metric: if need == Need::Metric {
                metric
            } else {
                Vec::new()
            },
        })
    }
}
