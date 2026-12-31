//! A population prior written on the chart a posterior sampler steps in (issue #304,
//! `docs/extended-inference.md` section 1, "The measure of a population prior under sampling").
//!
//! A MAP fit reads each factor's density at the chart's point with no Jacobian (issue #202): a
//! mode moves with the measure, so the measure is declared. A sampler targets a distribution,
//! which does not depend on the coordinates it is written in, so it must read each factor as the
//! distribution the factor declared, written on the chart:
//!
//! - a **chart-measure** factor is already a density on the chart coordinate and adds nothing;
//! - a **natural-measure** factor on fixed effects or residual parameters, `pi(v)` on the value
//!   `v = p(c)`, is `pi(p(c)) |p'(c)|` on the chart: it adds `-sum_j ln|p_j'(c_j)|`, with
//!   gradient `-p_j''/p_j'`;
//! - an **inverse-Wishart**, or a natural-measure `flat` on a covariance unit, is a density on the
//!   unit's distinct entries (Lebesgue measure on `Omega`). With `Omega = L L^T` and
//!   `c_jj = ln L_jj`, `|dOmega/dc| = 2^q prod_j L_jj^(q - j + 2)` (1-indexed), so it adds
//!   `-(q ln 2 + sum_j (q - j + 2) c_jj)`, linear in the chart.
//!
//! - a **dirichlet** is a density on the class weights, and an **ordered normal** one on an
//!   ordinal covariate's thresholds (issue #494): each adds its own chart's Jacobian.
//!
//! Refused here, by name: a chart-measure `flat` on a covariance unit (`p(ln tau) ∝ 1` is
//! `p(tau) ∝ 1/tau`, under which a hierarchical posterior is improper; Gelman 2006), and a held
//! cell inside a natural-measure unit, whose slice has no Jacobian written yet.

use super::bound::{local_term, BoundPopulationPrior};
use super::dirichlet::DirichletDensity;
use super::document::PriorMeasure;
use super::inverse_wishart::lower_entries;
use super::resolve::{FlatTarget, PriorVariable, ResolvedFactor, ResolvedPopulationPrior};
use mantra_model::ParameterDomain;
use mantra_types::{math, MantraError, Result};

/// `-ln` of the prior's density on the chart at one point, in two parts, and its gradient.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ChartDensity {
    /// Each factor's own `-ln pi_f(v_f(c))` summed in document order: the MAP fit's prior term.
    pub(crate) prior: f64,
    /// `-sum ln|det dv_f/dc_f|` over the natural-measure factors, in document order.
    pub(crate) jacobian: f64,
    /// The gradient of `prior + jacobian` over the whole bound vector.
    pub(crate) gradient: Vec<f64>,
}

/// How one factor's declared distribution reaches the chart.
enum Jacobian {
    /// A chart-measure factor: none.
    None,
    /// Natural-measure coordinates, each through its fit chart's retraction.
    Coordinates(Vec<ParameterDomain>),
    /// A covariance unit of `q` effects on its log-Cholesky chart, its coordinates in
    /// `lower_entries(q)` order.
    Unit { q: usize },
    /// The weights of this many classes on their additive-log-ratio chart.
    Weights { classes: usize },
    /// Ordered thresholds: the first as it is, then the log of each gap.
    Thresholds,
}

fn coordinates_of(variables: &[PriorVariable]) -> Jacobian {
    let charts: Vec<ParameterDomain> = variables
        .iter()
        .filter_map(|variable| match variable {
            PriorVariable::Natural { chart } => Some(*chart),
            PriorVariable::Chart => None,
        })
        .collect();
    if charts.is_empty() {
        Jacobian::None
    } else {
        // A factor's variables share one measure (resolved from its one `measure` field).
        debug_assert_eq!(charts.len(), variables.len());
        Jacobian::Coordinates(charts)
    }
}

fn jacobian_of(factor: &ResolvedFactor) -> Jacobian {
    match factor {
        ResolvedFactor::Scalar { variable, .. } => coordinates_of(std::slice::from_ref(variable)),
        ResolvedFactor::Gaussian { variables, .. } => coordinates_of(variables),
        ResolvedFactor::InverseWishart { density, .. } => Jacobian::Unit { q: density.q },
        ResolvedFactor::Dirichlet { density, .. } => Jacobian::Weights {
            classes: density.alpha.len(),
        },
        ResolvedFactor::OrderedNormal { .. } => Jacobian::Thresholds,
        // Weights, and regression coefficients, on identity charts: the chart is the natural
        // value.
        ResolvedFactor::NetworkRoughness { .. } | ResolvedFactor::Shrinkage { .. } => {
            Jacobian::None
        }
        ResolvedFactor::Flat {
            measure: PriorMeasure::Chart,
            ..
        } => Jacobian::None,
        ResolvedFactor::Flat {
            measure: PriorMeasure::Natural,
            target,
            ..
        } => match target {
            FlatTarget::Parameters(charts) => Jacobian::Coordinates(charts.clone()),
            FlatTarget::Unit { q, .. } => Jacobian::Unit { q: *q },
        },
    }
}

/// `-ln|det dv/dc|` over a factor's own coordinates `x`, and its gradient.
fn local_jacobian(jacobian: &Jacobian, x: &[f64], label: &str) -> Result<(f64, Vec<f64>)> {
    match jacobian {
        Jacobian::None => Ok((0.0, vec![0.0; x.len()])),
        Jacobian::Coordinates(charts) => {
            let mut value = 0.0;
            let mut gradient = Vec::with_capacity(x.len());
            for (chart, &c) in charts.iter().zip(x) {
                let natural = chart.from_coordinate(c)?;
                let (first, second, _, _) = chart.coordinate_derivatives(natural);
                if first == 0.0 || !first.is_finite() {
                    return Err(MantraError::Numerical(format!(
                        "population prior {label}: the {} chart's derivative is {first} at \
                         coordinate {c}, so the factor has no density on the chart there",
                        chart.chart_name()
                    )));
                }
                value -= math::ln(first.abs());
                gradient.push(-second / first);
            }
            Ok((value, gradient))
        }
        Jacobian::Unit { q } => {
            let mut value = -(*q as f64) * std::f64::consts::LN_2;
            let mut gradient = vec![0.0; x.len()];
            for (a, &(i, j)) in lower_entries(*q).iter().enumerate() {
                if i == j {
                    // 1-indexed row `i + 1`: the exponent `q - (i + 1) + 2`.
                    let weight = (*q - i + 1) as f64;
                    value -= weight * x[a];
                    gradient[a] = -weight;
                }
            }
            Ok((value, gradient))
        }
        Jacobian::Weights { classes } => Ok(DirichletDensity::jacobian(*classes, x)),
        Jacobian::Thresholds => {
            let mut gradient = vec![-1.0; x.len()];
            gradient[0] = 0.0;
            Ok((-x[1..].iter().sum::<f64>(), gradient))
        }
    }
}

impl ResolvedPopulationPrior {
    /// Refuses, by name, a prior a sampler cannot write on its chart. `what` names the sampler.
    pub(crate) fn refuse_for_sampling(&self, what: &str) -> Result<()> {
        for (factor, label) in self.factors.iter().zip(&self.labels) {
            let held = match factor {
                ResolvedFactor::Flat {
                    measure: PriorMeasure::Chart,
                    target: FlatTarget::Unit { .. },
                    ..
                } => {
                    return Err(MantraError::Unsupported(format!(
                        "{what}: factor {label} is flat on the log-Cholesky chart of a covariance \
                         unit: `p(ln tau)` constant is `p(tau)` proportional to `1/tau`, under \
                         which a hierarchical posterior is improper (Gelman 2006); declare an \
                         inverse-Wishart, or a natural-measure `flat`"
                    )))
                }
                ResolvedFactor::InverseWishart { density, .. } => density.held.len(),
                ResolvedFactor::NetworkRoughness { roughness, .. }
                    if roughness.weight_sd.is_none() =>
                {
                    return Err(MantraError::Unsupported(format!(
                        "{what}: factor {label} is a network roughness without `weight_sd`, an \
                         improper density (a saturated unit has no roughness, so the weights \
                         can run off to infinity); declare its `weight_sd`"
                    )))
                }
                ResolvedFactor::Flat {
                    measure: PriorMeasure::Natural,
                    target: FlatTarget::Unit { held, .. },
                    ..
                } => *held,
                _ => 0,
            };
            if held > 0 {
                return Err(MantraError::Unsupported(format!(
                    "{what}: factor {label} is a density on a covariance unit's entries with a \
                     cell held inside it (issue #325); its Jacobian on the held chart's slice is \
                     not written"
                )));
            }
        }
        Ok(())
    }
}

impl BoundPopulationPrior {
    /// The bound vector's indices no factor reads, ascending.
    pub(crate) fn uncovered(&self) -> Vec<usize> {
        let covered = self.covered();
        (0..self.dimension())
            .filter(|index| covered.binary_search(index).is_err())
            .collect()
    }

    /// `-ln` of the prior's density on the chart at `x`, as a sampler reads it (see the module
    /// documentation). The prior must have passed
    /// [`ResolvedPopulationPrior::refuse_for_sampling`].
    #[cfg(test)]
    pub(crate) fn chart_density(&self, x: &[f64]) -> Result<ChartDensity> {
        Ok(self.chart_density_with(x, &[])?.0)
    }

    /// [`Self::chart_density`] of a prior with hierarchical factors (issue #379) at their
    /// hyperparameters `auxiliary` (the prior's auxiliary block, each on its log scale with its
    /// Jacobian), and the gradient over that block. A shrinkage factor is read centred: the
    /// coefficients' normal density at its scales plus the scales' own.
    pub(crate) fn chart_density_with(
        &self,
        x: &[f64],
        auxiliary: &[f64],
    ) -> Result<(ChartDensity, Vec<f64>)> {
        // Only a hierarchical factor reads a range; a prior with none builds no list (issue
        // #341's allocation count).
        let hierarchical = self
            .resolved()
            .factors
            .iter()
            .any(|factor| matches!(factor, ResolvedFactor::Shrinkage { .. }));
        let ranges = if hierarchical {
            self.auxiliary_ranges()
        } else {
            Vec::new()
        };
        let expected = ranges.last().map_or(0, |range| range.end);
        if auxiliary.len() != expected {
            return Err(MantraError::Validation(format!(
                "population prior: {} hyperparameters given to a prior that carries {expected}",
                auxiliary.len()
            )));
        }
        let mut auxiliary_gradient = vec![0.0; expected];
        let mut density = ChartDensity {
            prior: 0.0,
            jacobian: 0.0,
            gradient: vec![0.0; self.dimension()],
        };
        let resolved = self.resolved();
        for (f, factor) in resolved.factors.iter().enumerate() {
            let local_x = self.gather_factor(f, x)?;
            if let ResolvedFactor::Shrinkage { prior, .. } = factor {
                let term = prior.centred(&local_x, &auxiliary[ranges[f].clone()])?;
                density.prior += term.value;
                for (a, &i) in self.factor_indices(f).iter().enumerate() {
                    density.gradient[i] += term.gradient_coefficients[a];
                }
                auxiliary_gradient[ranges[f].clone()].copy_from_slice(&term.gradient_auxiliary);
                continue;
            }
            let own = local_term(factor, &local_x, super::bound::Need::Gradient)?;
            let (jacobian, jacobian_gradient) =
                local_jacobian(&jacobian_of(factor), &local_x, &resolved.labels[f])?;
            density.prior += own.value;
            density.jacobian += jacobian;
            for (a, &i) in self.factor_indices(f).iter().enumerate() {
                density.gradient[i] += own.gradient[a] + jacobian_gradient[a];
            }
        }
        Ok((density, auxiliary_gradient))
    }

    /// The prior's exact Hessian over the bound vector at `x` and `auxiliary`: [`Self::term`]'s
    /// where the prior has no hierarchical factor, and with one its coefficients' conditional
    /// precision `diag((u_k / s_g)^2)` at the given scales.
    pub(crate) fn hessian_with(&self, x: &[f64], auxiliary: &[f64]) -> Result<Vec<Vec<f64>>> {
        if self.shrinkage_factors().is_empty() {
            return Ok(self.term(x)?.hessian);
        }
        let n = self.dimension();
        let ranges = self.auxiliary_ranges();
        let mut hessian = vec![vec![0.0; n]; n];
        let resolved = self.resolved();
        for (f, factor) in resolved.factors.iter().enumerate() {
            let indices = self.factor_indices(f);
            if let ResolvedFactor::Shrinkage { prior, .. } = factor {
                let sd = prior.standard_deviations(&auxiliary[ranges[f].clone()])?;
                for (&i, sd) in indices.iter().zip(sd) {
                    hessian[i][i] += 1.0 / (sd * sd);
                }
                continue;
            }
            let local = local_term(
                factor,
                &self.gather_factor(f, x)?,
                super::bound::Need::Hessian,
            )?;
            for (a, &i) in indices.iter().enumerate() {
                for (b, &j) in indices.iter().enumerate() {
                    hessian[i][j] += local.hessian[a][b];
                }
            }
        }
        Ok(hessian)
    }
}
