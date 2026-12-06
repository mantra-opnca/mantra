//! The coordinates of an aggregation's objective and the map from them to a plan.
//!
//! `phi = [fixed | residual | Omega | each group tier | each coordinate law]`:
//!
//! - fixed effects on the plan's own chart, and residual scales on its log chart;
//! - every covariance by its lower factor, a diagonal entry by its logarithm and an entry below
//!   it as it is, over the entries the plan lists as free;
//! - a law whose parameters are coordinates by its mean and its factor on the same chart.
//!
//! A factor's entries are coordinates here, and not the plan's own covariance chart, because
//! every particle is `L` times a fixed standard normal point: the derivative of a particle in a
//! factor entry is that point's coordinate, with nothing else to compose.

use crate::population::{Arm, Data};
use mantra_model::ExecutableModelPlan;
use mantra_types::{math, MantraError, Result};

/// A lower factor's free entries as coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorChart {
    pub dimension: usize,
    /// `(row, column)`, `column <= row`, in coordinate order.
    pub entries: Vec<(usize, usize)>,
}

impl FactorChart {
    pub fn dense(dimension: usize) -> Self {
        Self {
            dimension,
            entries: (0..dimension)
                .flat_map(|a| (0..=a).map(move |b| (a, b)))
                .collect(),
        }
    }

    pub fn coordinates(&self, lower: &[Vec<f64>]) -> Vec<f64> {
        self.entries
            .iter()
            .map(|&(a, b)| {
                if a == b {
                    math::ln(lower[a][b])
                } else {
                    lower[a][b]
                }
            })
            .collect()
    }

    pub fn lower(&self, coordinates: &[f64]) -> Vec<Vec<f64>> {
        let mut lower = vec![vec![0.0; self.dimension]; self.dimension];
        for (&(a, b), c) in self.entries.iter().zip(coordinates) {
            lower[a][b] = if a == b { math::exp(*c) } else { *c };
        }
        lower
    }

    /// `d (L u)_row / d coordinate` for each coordinate, as `(coordinate, row, value)`.
    pub fn image_derivatives(&self, lower: &[Vec<f64>], u: &[f64]) -> Vec<(usize, usize, f64)> {
        self.entries
            .iter()
            .enumerate()
            .map(|(index, &(a, b))| {
                let scale = if a == b { lower[a][b] } else { 1.0 };
                (index, a, scale * u[b])
            })
            .collect()
    }
}

/// `lower u`.
pub fn image(lower: &[Vec<f64>], u: &[f64]) -> Vec<f64> {
    lower
        .iter()
        .enumerate()
        .map(|(a, row)| (0..=a).map(|b| row[b] * u[b]).sum())
        .collect()
}

/// Where a law's coordinates sit.
#[derive(Debug, Clone, PartialEq)]
pub struct LawCoordinates {
    pub arm: usize,
    pub offset: usize,
    pub chart: FactorChart,
}

impl LawCoordinates {
    pub fn dimension(&self) -> usize {
        self.chart.dimension + self.chart.entries.len()
    }
}

/// The layout of `phi`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub fixed: usize,
    pub residual: usize,
    pub omega: FactorChart,
    pub groups: Vec<FactorChart>,
    pub laws: Vec<LawCoordinates>,
    pub names: Vec<String>,
}

/// A point of the objective: the plan at `phi`, and the factors every particle is an image of.
#[derive(Debug, Clone)]
pub struct Point {
    pub phi: Vec<f64>,
    pub plan: ExecutableModelPlan,
    pub omega_lower: Vec<Vec<f64>>,
    pub group_lower: Vec<Vec<Vec<f64>>>,
    /// Each coordinate law's mean and factor, by arm index.
    pub laws: Vec<(usize, Vec<f64>, Vec<Vec<f64>>)>,
}

impl Layout {
    pub fn new(plan: &ExecutableModelPlan, data: &Data) -> Self {
        let fixed = plan.fixed_parameter_ids.len();
        let residual = plan.residual_parameter_count();
        let omega = FactorChart {
            dimension: plan.eta_dimension(),
            entries: plan.omega_free_coordinate_entries(),
        };
        let groups: Vec<FactorChart> = (0..plan.group_chain.len())
            .map(|tier| FactorChart {
                dimension: plan.group_chain[tier].group_effect_ids.len(),
                entries: plan.group_free_coordinate_entries(tier),
            })
            .collect();
        let mut names: Vec<String> = plan
            .fixed_parameter_ids
            .iter()
            .map(|id| id.0.clone())
            .collect();
        names.extend(plan.residual_parameter_ids().iter().map(|id| id.0.clone()));
        let cell = |a: &str, b: &str, diagonal: bool| {
            if diagonal {
                format!("ln_factor({a})")
            } else {
                format!("factor({a},{b})")
            }
        };
        for &(a, b) in &omega.entries {
            names.push(cell(&plan.eta_ids[a].0, &plan.eta_ids[b].0, a == b));
        }
        for (tier, chart) in groups.iter().enumerate() {
            let ids = &plan.group_chain[tier].group_effect_ids;
            for &(a, b) in &chart.entries {
                names.push(cell(&ids[a].0, &ids[b].0, a == b));
            }
        }
        let mut offset = names.len();
        let mut laws = Vec::new();
        for (index, arm) in data.arms.iter().enumerate() {
            if !arm.law_is_coordinates {
                continue;
            }
            let normal = arm.components[0]
                .normal
                .as_ref()
                .expect("a coordinate law is one normal component");
            let chart = FactorChart::dense(normal.ids.len());
            for id in &normal.ids {
                names.push(format!("{}:mean({})", arm.subject, id.0));
            }
            for &(a, b) in &chart.entries {
                names.push(format!(
                    "{}:{}",
                    arm.subject,
                    cell(&normal.ids[a].0, &normal.ids[b].0, a == b)
                ));
            }
            let law = LawCoordinates {
                arm: index,
                offset,
                chart,
            };
            offset += law.dimension();
            laws.push(law);
        }
        Self {
            fixed,
            residual,
            omega,
            groups,
            laws,
            names,
        }
    }

    pub fn dimension(&self) -> usize {
        self.names.len()
    }

    pub fn omega_offset(&self) -> usize {
        self.fixed + self.residual
    }

    pub fn group_offset(&self, tier: usize) -> usize {
        self.omega_offset()
            + self.omega.entries.len()
            + self.groups[..tier]
                .iter()
                .map(|chart| chart.entries.len())
                .sum::<usize>()
    }

    pub fn law_of(&self, arm: usize) -> Option<&LawCoordinates> {
        self.laws.iter().find(|law| law.arm == arm)
    }

    /// `phi` at the plan's own values and the description's.
    pub fn start(&self, plan: &ExecutableModelPlan, data: &Data) -> Result<Vec<f64>> {
        let mut phi = plan.fixed_coordinates();
        phi.extend(plan.residual_log_coordinates());
        phi.extend(self.omega.coordinates(plan.omega_lower()?));
        for (tier, chart) in self.groups.iter().enumerate() {
            phi.extend(chart.coordinates(plan.sigma_group_lower(tier)?));
        }
        for law in &self.laws {
            let normal = law_normal(&data.arms[law.arm]);
            phi.extend(normal.mean.iter().copied());
            phi.extend(law.chart.coordinates(&normal.lower));
        }
        debug_assert_eq!(phi.len(), self.dimension());
        Ok(phi)
    }

    /// The plan and factors at `phi`.
    pub fn at(&self, plan: &ExecutableModelPlan, phi: &[f64]) -> Result<Point> {
        if phi.len() != self.dimension() || phi.iter().any(|x| !x.is_finite()) {
            return Err(MantraError::Validation(
                "aggregation: a coordinate is not finite".into(),
            ));
        }
        let omega_offset = self.omega_offset();
        let omega_lower = self
            .omega
            .lower(&phi[omega_offset..omega_offset + self.omega.entries.len()]);
        let mut moved = plan
            .with_fixed_coordinates(&phi[..self.fixed])?
            .with_residual_log_coordinates(&phi[self.fixed..omega_offset])?;
        if self.omega.dimension > 0 {
            moved = moved.with_omega_factor(&omega_lower)?;
        }
        let mut group_lower = Vec::with_capacity(self.groups.len());
        for (tier, chart) in self.groups.iter().enumerate() {
            let offset = self.group_offset(tier);
            let lower = chart.lower(&phi[offset..offset + chart.entries.len()]);
            moved = moved.with_sigma_group_tier_factor(tier, &lower)?;
            group_lower.push(lower);
        }
        let laws = self
            .laws
            .iter()
            .map(|law| {
                let d = law.chart.dimension;
                let mean = phi[law.offset..law.offset + d].to_vec();
                let lower = law
                    .chart
                    .lower(&phi[law.offset + d..law.offset + law.dimension()]);
                (law.arm, mean, lower)
            })
            .collect();
        Ok(Point {
            phi: phi.to_vec(),
            plan: moved,
            omega_lower,
            group_lower,
            laws,
        })
    }
}

fn law_normal(arm: &Arm) -> &crate::population::NormalPart {
    arm.components[0]
        .normal
        .as_ref()
        .expect("a coordinate law is one normal component")
}
