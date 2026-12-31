//! A resolved population prior bound to one fitter's coordinate vector.
//!
//! The prior is addressed by `(block, offset)`, never by a flat index: a fitter steps in the chart
//! order of its [`CoordinateLayout`], while the closures, the uncertainty fields and the global
//! search work in theta order. Binding fixes the vector index of every coordinate the prior reads
//! for one of those orders, and refuses a layout that lacks a targeted block.
//!
//! Nothing here depends on the latent effects: the prior is a function of the population
//! parameters alone, added once, outside every likelihood routine (and every cache of one).

use super::resolve::{ResolvedFactor, ResolvedPopulationPrior};
pub(super) use super::roughness::Need;
use crate::CoordinateLayout;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use std::sync::Arc;

/// The order of the vector a prior is bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VectorOrder {
    /// The layout's chart order (`JointCoordinates`'s flat values).
    Chart,
    /// The closures' theta order (`CoordinateLayout::to_theta_order`), a mixture's fitted weights
    /// after theta: the uncertainty fields'.
    Theta,
}

/// `-log pi`, its gradient and its exact Hessian over a whole coordinate vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PopulationPriorTerm {
    pub(crate) value: f64,
    pub(crate) gradient: Vec<f64>,
    pub(crate) hessian: Vec<Vec<f64>>,
}

/// One factor's contribution over its own coordinates.
pub(super) struct LocalTerm {
    pub(super) value: f64,
    pub(super) gradient: Vec<f64>,
    pub(super) hessian: Vec<Vec<f64>>,
    metric: Vec<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub(crate) struct BoundPopulationPrior {
    resolved: Arc<ResolvedPopulationPrior>,
    /// The vector index of each coordinate each factor reads.
    indices: Vec<Vec<usize>>,
    dimension: usize,
}

/// One factor's terms at its own coordinates `x`. `need` says what the caller reads; every factor
/// but a network roughness computes all four at no real cost and ignores it.
pub(super) fn local_term(factor: &ResolvedFactor, x: &[f64], need: Need) -> Result<LocalTerm> {
    if let ResolvedFactor::Shrinkage { prior, .. } = factor {
        return Err(MantraError::Unsupported(format!(
            "population prior: a {} is a density of its coefficients and their sampled scales \
             (issue #379); it has no term at the coefficients alone, and only a posterior sampler \
             reads it",
            prior.family().name()
        )));
    }
    Ok(match factor {
        ResolvedFactor::Shrinkage { .. } => unreachable!("refused above"),
        ResolvedFactor::Scalar {
            variable, density, ..
        } => {
            let (v, dv, d2v) = variable.at(x[0])?;
            let jet = density.jet(v);
            LocalTerm {
                value: jet.value,
                gradient: vec![dv * jet.first],
                hessian: vec![vec![dv * dv * jet.second + d2v * jet.first]],
                metric: vec![vec![dv * dv * jet.second.max(0.0)]],
            }
        }
        ResolvedFactor::Gaussian {
            variables,
            mean,
            precision,
            log_normalizer,
            ..
        } => {
            let k = x.len();
            let mut v = vec![0.0; k];
            let mut dv = vec![0.0; k];
            let mut d2v = vec![0.0; k];
            for i in 0..k {
                let (value, first, second) = variables[i].at(x[i])?;
                v[i] = value;
                dv[i] = first;
                d2v[i] = second;
            }
            let r: Vec<f64> = v.iter().zip(mean).map(|(a, b)| a - b).collect();
            let qr: Vec<f64> = precision
                .iter()
                .map(|row| row.iter().zip(&r).map(|(q, ri)| q * ri).sum())
                .collect();
            let quadratic: f64 = r.iter().zip(&qr).map(|(a, b)| a * b).sum();
            let metric: Vec<Vec<f64>> = (0..k)
                .map(|i| (0..k).map(|j| dv[i] * precision[i][j] * dv[j]).collect())
                .collect();
            let mut hessian = metric.clone();
            for i in 0..k {
                hessian[i][i] += d2v[i] * qr[i];
            }
            LocalTerm {
                value: 0.5 * quadratic + log_normalizer,
                gradient: (0..k).map(|i| dv[i] * qr[i]).collect(),
                hessian,
                metric,
            }
        }
        ResolvedFactor::InverseWishart { density, .. } => {
            let (value, gradient, hessian) = density.term(x);
            LocalTerm {
                value,
                gradient,
                hessian,
                metric: density.metric(x),
            }
        }
        ResolvedFactor::Dirichlet { density, .. } => {
            let (value, gradient, hessian) = density.term(x);
            LocalTerm {
                value,
                gradient,
                hessian,
                metric: density.metric(x),
            }
        }
        ResolvedFactor::OrderedNormal { density, .. } => {
            let (value, gradient, hessian, metric) = density.term(x);
            LocalTerm {
                value,
                gradient,
                hessian,
                metric,
            }
        }
        ResolvedFactor::NetworkRoughness { roughness, .. } => {
            let term = roughness.term(x, need)?;
            LocalTerm {
                value: term.value,
                gradient: term.gradient,
                hessian: term.hessian,
                metric: term.metric,
            }
        }
        ResolvedFactor::Flat { addresses, .. } => {
            let k = addresses.len();
            LocalTerm {
                value: 0.0,
                gradient: vec![0.0; k],
                hessian: vec![vec![0.0; k]; k],
                metric: vec![vec![0.0; k]; k],
            }
        }
    })
}

impl BoundPopulationPrior {
    /// Binds `resolved` to vectors of `layout` in `order`.
    pub(crate) fn bind(
        resolved: Arc<ResolvedPopulationPrior>,
        layout: &CoordinateLayout,
        order: VectorOrder,
    ) -> Result<Self> {
        let mut indices = Vec::with_capacity(resolved.factors.len());
        for (factor, label) in resolved.factors.iter().zip(&resolved.labels) {
            let mut factor_indices = Vec::new();
            for address in factor.addresses() {
                let kind = address.block.kind();
                let range = match order {
                    VectorOrder::Chart => layout.range(kind),
                    VectorOrder::Theta => layout.theta_order_range(kind),
                };
                if address.offset >= range.len() {
                    return Err(MantraError::Validation(format!(
                        "population prior: factor {label} reads the {} block, which this fitter's \
                         coordinates do not carry (coordinate {} of {})",
                        address.block.label(),
                        address.offset,
                        range.len()
                    )));
                }
                factor_indices.push(range.start + address.offset);
            }
            indices.push(factor_indices);
        }
        Ok(Self {
            resolved,
            indices,
            dimension: layout.dimension(),
        })
    }

    /// The record of this prior at `x` with the likelihood `likelihood` of `objective_name`.
    pub(crate) fn record(
        &self,
        x: &[f64],
        objective_name: &str,
        likelihood: f64,
    ) -> Result<super::PopulationPriorRecord> {
        Ok(self
            .resolved
            .record(objective_name, likelihood, &self.factor_values(x)?))
    }

    /// [`Self::record`] where no objective was evaluated at `x`.
    pub(crate) fn record_alone(&self, x: &[f64]) -> Result<super::PopulationPriorAlone> {
        Ok(self.resolved.record_alone(&self.factor_values(x)?))
    }

    /// The vector indices factor `factor` reads, in its own order.
    pub(crate) fn factor_indices(&self, factor: usize) -> &[usize] {
        &self.indices[factor]
    }

    /// The resolved factors this prior binds.
    pub(crate) fn resolved_factors(&self) -> Vec<super::resolve::ResolvedFactor> {
        self.resolved.factors.clone()
    }

    fn gather(&self, factor: usize, x: &[f64]) -> Vec<f64> {
        self.indices[factor].iter().map(|&i| x[i]).collect()
    }

    fn check(&self, x: &[f64]) -> Result<()> {
        if x.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "population prior: a vector of {} coordinates given to a prior bound to {}",
                x.len(),
                self.dimension
            )));
        }
        Ok(())
    }

    /// Each factor's `-log pi`, in document order.
    pub(crate) fn factor_values(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.check(x)?;
        (0..self.indices.len())
            .map(|f| {
                Ok(local_term(&self.resolved.factors[f], &self.gather(f, x), Need::Value)?.value)
            })
            .collect()
    }

    /// One factor's `-log pi`.
    pub(crate) fn factor_value(&self, factor: usize, x: &[f64]) -> Result<f64> {
        self.check(x)?;
        Ok(local_term(
            &self.resolved.factors[factor],
            &self.gather(factor, x),
            Need::Value,
        )?
        .value)
    }

    /// `-log pi`, summed over the factors left to right in document order.
    pub(crate) fn value(&self, x: &[f64]) -> Result<f64> {
        Ok(self
            .factor_values(x)?
            .into_iter()
            .fold(0.0, |sum, value| sum + value))
    }

    /// Value, gradient and exact Hessian over the whole vector.
    pub(crate) fn term(&self, x: &[f64]) -> Result<PopulationPriorTerm> {
        self.check(x)?;
        let n = self.dimension;
        let mut term = PopulationPriorTerm {
            value: 0.0,
            gradient: vec![0.0; n],
            hessian: vec![vec![0.0; n]; n],
        };
        for (f, factor_indices) in self.indices.iter().enumerate() {
            let local = local_term(&self.resolved.factors[f], &self.gather(f, x), Need::Hessian)?;
            term.value += local.value;
            for (a, &i) in factor_indices.iter().enumerate() {
                term.gradient[i] += local.gradient[a];
                for (b, &j) in factor_indices.iter().enumerate() {
                    term.hessian[i][j] += local.hessian[a][b];
                }
            }
        }
        Ok(term)
    }

    /// Adds the gradient of `-log pi` at `x` to `gradient`.
    pub(crate) fn add_gradient(&self, x: &[f64], gradient: &mut [f64]) -> Result<()> {
        self.check(x)?;
        for (f, factor_indices) in self.indices.iter().enumerate() {
            let local = local_term(
                &self.resolved.factors[f],
                &self.gather(f, x),
                Need::Gradient,
            )?;
            for (a, &i) in factor_indices.iter().enumerate() {
                gradient[i] += local.gradient[a];
            }
        }
        Ok(())
    }

    /// Adds the exact Hessian of `-log pi` at `x` to `hessian`.
    pub(crate) fn add_hessian(&self, x: &[f64], hessian: &mut [Vec<f64>]) -> Result<()> {
        self.add_local(x, hessian, Need::Hessian, |local| &local.hessian)
    }

    /// Adds the prior's positive semidefinite metric contribution at `x` to `metric`: a Gaussian's
    /// precision pulled back by the chart, a scalar's `p'^2 [h]_+`, an inverse-Wishart's
    /// affine-invariant metric (`docs/population-priors.md` section 10).
    pub(crate) fn add_metric(&self, x: &[f64], metric: &mut [Vec<f64>]) -> Result<()> {
        self.add_local(x, metric, Need::Metric, |local| &local.metric)
    }

    fn add_local(
        &self,
        x: &[f64],
        target: &mut [Vec<f64>],
        need: Need,
        pick: impl Fn(&LocalTerm) -> &Vec<Vec<f64>>,
    ) -> Result<()> {
        self.check(x)?;
        for (f, factor_indices) in self.indices.iter().enumerate() {
            let local = local_term(&self.resolved.factors[f], &self.gather(f, x), need)?;
            let matrix = pick(&local);
            for (a, &i) in factor_indices.iter().enumerate() {
                for (b, &j) in factor_indices.iter().enumerate() {
                    target[i][j] += matrix[a][b];
                }
            }
        }
        Ok(())
    }

    /// The length of the vector this prior is bound to.
    pub(crate) fn dimension(&self) -> usize {
        self.dimension
    }

    /// The resolved prior this binds.
    pub(super) fn resolved(&self) -> &ResolvedPopulationPrior {
        &self.resolved
    }

    /// Factor `factor`'s own coordinates of `x`, after checking `x`'s length.
    pub(super) fn gather_factor(&self, factor: usize, x: &[f64]) -> Result<Vec<f64>> {
        self.check(x)?;
        Ok(self.gather(factor, x))
    }

    /// Each factor's range in the prior's auxiliary block (issue #379): empty for every
    /// closed-form factor.
    pub(crate) fn auxiliary_ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut start = 0;
        self.resolved
            .factors
            .iter()
            .map(|factor| {
                let range = start..start + factor.auxiliary_labels().len();
                start = range.end;
                range
            })
            .collect()
    }

    /// The auxiliary block's labels.
    pub(crate) fn resolved_auxiliary_labels(&self) -> Vec<String> {
        self.resolved.auxiliary_labels()
    }

    /// The shrinkage factors: each with its index, its coefficients' vector indices and its
    /// range of the auxiliary block.
    pub(crate) fn shrinkage_factors(
        &self,
    ) -> Vec<(
        usize,
        &super::shrinkage::ShrinkagePrior,
        std::ops::Range<usize>,
    )> {
        let ranges = self.auxiliary_ranges();
        self.resolved
            .factors
            .iter()
            .enumerate()
            .filter_map(|(f, factor)| match factor {
                ResolvedFactor::Shrinkage { prior, .. } => {
                    Some((f, prior.as_ref(), ranges[f].clone()))
                }
                _ => None,
            })
            .collect()
    }

    /// The vector indices any factor reads, ascending.
    pub(crate) fn covered(&self) -> Vec<usize> {
        let mut covered: Vec<usize> = self.indices.iter().flatten().copied().collect();
        covered.sort_unstable();
        covered
    }
}

impl ResolvedPopulationPrior {
    /// This prior on a plan's own coordinates, every tier of a group chain among them, and the
    /// plan's point.
    pub(crate) fn at_plan(
        self: &Arc<Self>,
        plan: &ExecutableModelPlan,
    ) -> Result<(BoundPopulationPrior, Vec<f64>)> {
        let layout = crate::geometric_uncertainty::layout_of(plan)?;
        let point = crate::geometric_uncertainty::coordinates_of(plan)?;
        let bound = BoundPopulationPrior::bind(Arc::clone(self), &layout, VectorOrder::Theta)?;
        Ok((bound, point))
    }

    /// `-log pi` at a plan's own point.
    pub(crate) fn value_at_plan(self: &Arc<Self>, plan: &ExecutableModelPlan) -> Result<f64> {
        let (bound, point) = self.at_plan(plan)?;
        bound.value(&point)
    }

    /// Each factor's `-log pi` at a plan's own point.
    pub(crate) fn factor_values_at_plan(
        self: &Arc<Self>,
        plan: &ExecutableModelPlan,
    ) -> Result<Vec<f64>> {
        let (bound, point) = self.at_plan(plan)?;
        bound.factor_values(&point)
    }
}
