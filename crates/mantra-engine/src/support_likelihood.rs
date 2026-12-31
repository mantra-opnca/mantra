//! Each subject's likelihood at each support point of a discrete mixing distribution (issue #304,
//! `docs/extended-inference.md` section 6, NPAG).
//!
//! A support point is a random-effect vector `eta_k` in the plan's effect order. A subject's
//! likelihood there is its observation term with its own covariates applied,
//! `Psi_ik = exp(-obs_i(eta_k))`. This module returns `ln Psi_ik`: every subject's plan is bound to
//! its covariates once, the subjects run on the subject axis and each subject's points in order, so
//! the matrix is the same bits at any thread count.
//!
//! A point of zero density for a subject is a zero (`ln Psi = -inf`): an observation term that is
//! infinite, or a record refused for zero residual variance whose observation lies outside its
//! model there ([`crate::zero_variance::is_zero_density`]). Any other evaluation failure fails the
//! point: it is recorded with the first failing subject and its reason, and its column is never
//! read (the global search's failed-candidate rule). The caller refuses a subject with no finite
//! likelihood at any point that did not fail.

use mantra_data::SegmentedPopulation;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::sobol::ScrambledSobol;

/// A support point whose evaluation failed for some subject: never weighted or expanded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FailedSupportPoint {
    /// The first subject, in the population's order, whose evaluation failed there.
    pub subject: String,
    pub reason: String,
}

/// `ln Psi` for a set of support points.
#[derive(Debug, Clone, PartialEq)]
pub struct SupportLikelihoods {
    /// `log_psi[i][k] = -obs_i(eta_k)`, `-inf` where the density is zero. A failed point's column
    /// holds `NaN` and is never read.
    pub log_psi: Vec<Vec<f64>>,
    /// Per point, its failure, if it failed.
    pub failed: Vec<Option<FailedSupportPoint>>,
    /// The subjects at points whose nested mode search stopped short
    /// ([`support_log_likelihoods_over`]); zero where nothing is integrated.
    pub unconverged_modes: usize,
}

impl SupportLikelihoods {
    pub fn subjects(&self) -> usize {
        self.log_psi.len()
    }

    pub fn points(&self) -> usize {
        self.failed.len()
    }
}

/// `ln Psi_ik` for every subject of `population` at every point of `points` (random-effect vectors
/// of `plan.eta_dimension()` entries).
pub fn support_log_likelihoods(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    points: &[Vec<f64>],
    solver: GenericOdeSolverPolicy,
) -> Result<SupportLikelihoods> {
    let q = plan.eta_dimension();
    if let Some(point) = points.iter().find(|p| p.len() != q) {
        return Err(MantraError::Validation(format!(
            "a support point of {} coordinates for {q} random effects",
            point.len()
        )));
    }
    let entry = |found: Result<f64>| match found {
        Ok(value) if value.is_nan() => Err("the observation term is not a number".to_string()),
        Ok(value) => Ok(-value),
        Err(error) => Err(error.to_string()),
    };
    let rows: Vec<Result<Row>> = if crate::ode_batch::is_installed() {
        let bound = mantra_exec::try_map(Axis::Subject, &population.subjects, |subject| {
            crate::covariates::bind_subject_covariates(plan, subject)
        })?;
        let subjects: Vec<_> = bound
            .iter()
            .zip(&population.subjects)
            .map(|(bound, subject)| (bound.as_ref().unwrap_or(plan), subject))
            .collect();
        let items: Vec<usize> = (0..subjects.len() * points.len())
            .map(|item| item / points.len())
            .collect();
        let found =
            crate::ode_batch::batched_terms(Axis::Node, &solver, &subjects, &items, |item| {
                let (plan, subject) = subjects[items[item]];
                let eta = &points[item % points.len()];
                entry(
                    crate::zero_variance::observation_nll_at_eta_or_zero_density(
                        plan, subject, eta, solver,
                    ),
                )
            })?;
        let mut found = found.into_iter();
        subjects
            .iter()
            .map(|_| Ok(found.by_ref().take(points.len()).collect()))
            .collect()
    } else {
        mantra_exec::map(Axis::Subject, &population.subjects, |subject| {
            let bound = crate::covariates::bind_subject_covariates(plan, subject)?;
            let plan = bound.as_ref().unwrap_or(plan);
            // The plan and the subject are the same at every support point (issue #425).
            let mut value =
                crate::kernel_program::SubjectValue::of_bound_plan(plan, subject, solver);
            Ok(points
                .iter()
                .map(|eta| {
                    entry(crate::zero_variance::or_zero_density(
                        plan,
                        subject,
                        eta,
                        solver,
                        value.observation_nll(eta),
                    ))
                })
                .collect())
        })
    };
    collected(population, rows, points.len())
}

/// `ln Psi_ik` where `plan` has effects after a point's coordinates, integrated under their own
/// Gaussian law by `grid` ([`crate::occasion_integral`], issue #494): a point has one entry per
/// given effect. A record with no density at the integrand's mode, or a mode whose Hessian has no
/// Cholesky factor, fails the point.
pub fn support_log_likelihoods_over(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    points: &[Vec<f64>],
    grid: &crate::occasion_integral::NestedGrid,
    policy: &mantra_model::RuntimePolicy,
) -> Result<SupportLikelihoods> {
    if let Some(point) = points.iter().find(|p| p.len() != grid.given()) {
        return Err(MantraError::Validation(format!(
            "a support point of {} coordinates for {} random effects",
            point.len(),
            grid.given()
        )));
    }
    let rows: Vec<Result<(Row, usize)>> =
        mantra_exec::map(Axis::Subject, &population.subjects, |subject| {
            let bound = crate::covariates::bind_subject_covariates(plan, subject)?;
            let plan = bound.as_ref().unwrap_or(plan);
            let mut value = crate::kernel_program::SubjectValue::of_bound_plan(
                plan,
                subject,
                policy.generic_ode_solver,
            );
            let mut short = 0;
            let row = points
                .iter()
                .map(|given| {
                    let found = grid
                        .integrate(plan, subject, given, policy, &mut value, |_, _, _| {})
                        .map_err(|error| error.to_string())?;
                    short += usize::from(!found.converged);
                    Ok(found.log_likelihood)
                })
                .collect();
            Ok((row, short))
        });
    let mut unconverged_modes = 0;
    let rows = rows
        .into_iter()
        .map(|row| {
            row.map(|(row, short)| {
                unconverged_modes += short;
                row
            })
        })
        .collect();
    let found = collected(population, rows, points.len())?;
    Ok(SupportLikelihoods {
        unconverged_modes,
        ..found
    })
}

/// One subject's entries, or why each has none.
type Row = Vec<std::result::Result<f64, String>>;

/// The rows as a matrix, a point failed at its first subject without an entry.
fn collected(
    population: &SegmentedPopulation,
    rows: Vec<Result<Row>>,
    points: usize,
) -> Result<SupportLikelihoods> {
    let mut log_psi = Vec::with_capacity(rows.len());
    let mut failed: Vec<Option<FailedSupportPoint>> = vec![None; points];
    for (subject, row) in population.subjects.iter().zip(rows) {
        let row = row?;
        let mut values = Vec::with_capacity(points);
        for (k, entry) in row.into_iter().enumerate() {
            match entry {
                Ok(value) => values.push(value),
                Err(reason) => {
                    values.push(f64::NAN);
                    if failed[k].is_none() {
                        failed[k] = Some(FailedSupportPoint {
                            subject: subject.subject.0.clone(),
                            reason,
                        });
                    }
                }
            }
        }
        log_psi.push(values);
    }
    Ok(SupportLikelihoods {
        log_psi,
        failed,
        unconverged_modes: 0,
    })
}

/// A box of random-effect coordinates, one interval per effect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportBox {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl SupportBox {
    pub fn validate(&self, dimension: usize) -> Result<()> {
        if self.lower.len() != dimension || self.upper.len() != dimension {
            return Err(MantraError::Validation(format!(
                "a support box of {} lower and {} upper bounds for {dimension} random effects",
                self.lower.len(),
                self.upper.len()
            )));
        }
        for (d, (a, b)) in self.lower.iter().zip(&self.upper).enumerate() {
            if !(a.is_finite() && b.is_finite() && a < b) {
                return Err(MantraError::Validation(format!(
                    "the support box's interval {d} is [{a}, {b}]; it must be finite and non-empty"
                )));
            }
        }
        Ok(())
    }

    pub fn dimension(&self) -> usize {
        self.lower.len()
    }

    pub fn widths(&self) -> Vec<f64> {
        self.lower
            .iter()
            .zip(&self.upper)
            .map(|(a, b)| b - a)
            .collect()
    }

    pub fn contains(&self, point: &[f64]) -> bool {
        point
            .iter()
            .zip(self.lower.iter().zip(&self.upper))
            .all(|(x, (a, b))| a <= x && x <= b)
    }
}

/// The first `count` points of an Owen-scrambled Sobol' sequence (`seed`) mapped into `region`.
/// Nested: a larger count keeps the smaller one's points. At most 20 effects.
pub fn sobol_grid(region: &SupportBox, count: usize, seed: u64) -> Result<Vec<Vec<f64>>> {
    let sequence =
        ScrambledSobol::new(region.dimension(), seed, 0, true).map_err(MantraError::Validation)?;
    let widths = region.widths();
    Ok((0..count as u64)
        .map(|index| {
            sequence
                .point(index)
                .iter()
                .zip(region.lower.iter().zip(&widths))
                .map(|(u, (a, w))| a + u * w)
                .collect()
        })
        .collect())
}
