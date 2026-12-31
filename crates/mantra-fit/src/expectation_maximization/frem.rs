//! The M-step's joint block on a FREM plan (issues #212 and #308).
//!
//! A FREM subject's complete data are its records, its effects and every covariate coordinate:
//! `x = (eta, z) ~ N((0, mu), Omega)`, `Omega = L L'` with the joint factor
//! `L = [[Lee, 0], [Lze, Lzz]]`. An E-step gives points of the response effects alone, `eta = Lee w`,
//! drawn from (or a Gaussian of) their distribution given the records and the observed covariates.
//! Given `w`, the covariate coordinates are `z = mu + Lze w + Lzz u` with `u ~ N(0, I)`, and the
//! observed ones fix `Lzz_O u = z_O - mu_O - Lze_O w`. With `T T' = Lzz_O Lzz_O'`,
//! `A = T^-1 Lzz_O` (orthonormal rows), `M = T^-1 Lze_O` and `b = T^-1 (z_O - mu_O)`,
//!
//! ```text
//! u | w, z_O ~ N(A' (b - M w), I - A' A),
//! ```
//!
//! exactly, so each point lifts to a point of the joint whitened vector `(w, u)` with a covariance
//! around it: a missing covariate enters by its conditional mean and variance and is never drawn or
//! filled in. The shared M-step then reads the lifted points as it reads any other, over `L`.

use mantra_data::SegmentedPopulation;
use mantra_exec::Axis;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, ReductionOrder, Result};

use super::statistics::{LatentPoint, SubjectLatentSet, SufficientStatistics};

/// Refuses, by name, the FREM plans whose missing or interval-observed coordinates have no
/// closed-form conditional moments, or whose joint factor the M-step cannot move freely.
pub(crate) fn refuse_unsupported_block(plan: &ExecutableModelPlan, what: &str) -> Result<()> {
    let Some(block) = plan.frem() else {
        return Ok(());
    };
    let why = if (0..block.dimension()).any(|k| block.is_ordinal(k)) {
        "an ordinal covariate's latent coordinate is observed as an interval, so its conditional \
         distribution is a truncated Gaussian and the M-step's moments of it have no closed form"
    } else if !plan.omega_replicas.is_empty() {
        "a `same` replica ties response effects, and the joint block's constrained maximizer with \
         one is not derived"
    } else if !plan.omega_held.is_empty() || !plan.omega_held_cells.is_empty() {
        "a held covariance fixes part of the joint block, whose constrained maximizer is not \
         derived"
    } else {
        return Ok(());
    };
    Err(MantraError::Unsupported(format!(
        "{what} covers a FREM plan's continuous and categorical baseline covariates under a free \
         joint covariance: {why}"
    )))
}

/// The joint factor `[[Lee, 0], [Lze, Lzz]]` of a FREM plan.
fn joint_factor(plan: &ExecutableModelPlan) -> Result<Option<Vec<Vec<f64>>>> {
    let Some(block) = plan.frem() else {
        return Ok(None);
    };
    let n = block.response_dimension + block.dimension();
    let mut joint: Vec<Vec<f64>> = plan
        .omega_lower()?
        .iter()
        .map(|row| {
            let mut row = row.clone();
            row.resize(n, 0.0);
            row
        })
        .collect();
    joint.extend(block.rows.iter().cloned());
    Ok(Some(joint))
}

/// A subject's lift from `w` to `(w, u)`.
struct SubjectLift {
    /// `A' b` and `A' M`: `u`'s conditional mean is `offset - slope w`.
    offset: Vec<f64>,
    slope: Vec<Vec<f64>>,
    /// `I - A' A`.
    spread: Vec<Vec<f64>>,
}

impl SubjectLift {
    /// `plan` bound to the subject's covariates.
    fn new(plan: &ExecutableModelPlan) -> Result<Self> {
        let (Some(block), Some(term)) = (plan.frem(), plan.frem_subject_term()?) else {
            return Err(MantraError::Validation(
                "a joint lift of a plan without a FREM block".into(),
            ));
        };
        let (q, k) = (block.response_dimension, block.dimension());
        let observed = &term.observed;
        // The columns of `A = T^-1 Lzz_O`, each by one triangular solve.
        let mut a = vec![vec![0.0; k]; observed.len()];
        if !observed.is_empty() {
            let t = block.conditional_factor(observed)?;
            let lzz = block.covariate_factor();
            for column in 0..k {
                let right: Vec<f64> = observed.iter().map(|&o| lzz[o][column]).collect();
                let solved = mantra_engine::solve_cholesky_forward_substitution(&t, &right)?;
                for (row, value) in a.iter_mut().zip(solved) {
                    row[column] = value;
                }
            }
        }
        let sum = |f: &dyn Fn(usize) -> f64| (0..observed.len()).map(f).sum::<f64>();
        Ok(Self {
            offset: (0..k).map(|i| sum(&|r| a[r][i] * term.b[r])).collect(),
            slope: (0..k)
                .map(|i| (0..q).map(|j| sum(&|r| a[r][i] * term.m[r][j])).collect())
                .collect(),
            spread: (0..k)
                .map(|i| {
                    (0..k)
                        .map(|j| f64::from(u8::from(i == j)) - sum(&|r| a[r][i] * a[r][j]))
                        .collect()
                })
                .collect(),
        })
    }

    fn point(&self, point: &LatentPoint) -> LatentPoint {
        let (q, k) = (point.z.len(), self.offset.len());
        let mut z = point.z.clone();
        z.extend(self.slope.iter().zip(&self.offset).map(|(row, offset)| {
            offset - row.iter().zip(&point.z).map(|(s, w)| s * w).sum::<f64>()
        }));
        let mut covariance = vec![vec![0.0; q + k]; q + k];
        for i in 0..k {
            covariance[q + i][q..].copy_from_slice(&self.spread[i]);
        }
        // A Gaussian around `w` carries `J C J'`, `J = [I; -slope]`.
        if let Some(c) = &point.covariance {
            let row = |i: usize| -> Vec<f64> {
                if i < q {
                    (0..q).map(|j| f64::from(u8::from(i == j))).collect()
                } else {
                    self.slope[i - q].iter().map(|s| -s).collect()
                }
            };
            let rows: Vec<Vec<f64>> = (0..q + k).map(row).collect();
            for i in 0..q + k {
                for j in 0..q + k {
                    for a in 0..q {
                        for b in 0..q {
                            covariance[i][j] += rows[i][a] * c[a][b] * rows[j][b];
                        }
                    }
                }
            }
        }
        LatentPoint {
            z,
            weight: point.weight,
            covariance: Some(covariance),
        }
    }
}

/// The M-step's statistics from an E-step's sets of whitened response effects at `plan`, whose
/// Omega factor is `lower`: over the effects' own block, or over a FREM plan's joint one.
pub(crate) fn statistics(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    sets: &[SubjectLatentSet],
    classes: Option<&super::statistics::PointClasses>,
    lower: &[Vec<f64>],
    order: ReductionOrder,
) -> Result<SufficientStatistics> {
    let Some(joint) = joint_factor(plan)? else {
        return SufficientStatistics::accumulate_by_class(sets, classes, lower, order);
    };
    // A cell of a categorical covariate shifts the covariates' means, so a point is lifted under
    // the cell it is of (issue #494).
    let of_class = super::classes::class_plans(plan)?;
    let indices: Vec<usize> = (0..sets.len()).collect();
    let lifted = mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<_> {
        let SubjectLatentSet::Points { subject, points } = &sets[i] else {
            return Ok(sets[i].clone());
        };
        let lift_of = |plan: &ExecutableModelPlan| -> Result<SubjectLift> {
            let bound =
                mantra_engine::covariates::bind_subject_covariates(plan, &population.subjects[i])?;
            SubjectLift::new(bound.as_ref().unwrap_or(plan))
        };
        let points = match classes.and_then(|classes| classes.of_subject.get(i)) {
            None => {
                let lift = lift_of(plan)?;
                points.iter().map(|point| lift.point(point)).collect()
            }
            Some(found) => {
                let mut lifts: Vec<Option<SubjectLift>> = of_class.iter().map(|_| None).collect();
                let mut lifted = Vec::with_capacity(points.len());
                for (point, &class) in points.iter().zip(found) {
                    if lifts[class].is_none() {
                        lifts[class] = Some(lift_of(&of_class[class])?);
                    }
                    lifted.extend(lifts[class].as_ref().map(|lift| lift.point(point)));
                }
                lifted
            }
        };
        Ok(SubjectLatentSet::Points {
            subject: subject.clone(),
            points,
        })
    })?;
    SufficientStatistics::accumulate_by_class(&lifted, classes, &joint, order)
}

/// The group of each joint coordinate: coordinates the covariance's structure leaves uncorrelated
/// are in different ones.
pub(super) fn joint_groups(plan: &ExecutableModelPlan) -> Vec<usize> {
    let Some(block) = plan.frem() else {
        return Vec::new();
    };
    let q = block.response_dimension;
    let mut group: Vec<usize> = (0..q + block.dimension()).collect();
    let mut join = |a: usize, b: usize| {
        let (keep, drop) = (group[a].min(group[b]), group[a].max(group[b]));
        for g in &mut group {
            if *g == drop {
                *g = keep;
            }
        }
    };
    match plan.free_omega_structure() {
        Some(groups) => {
            for members in groups.iter() {
                for pair in members.windows(2) {
                    join(pair[0], pair[1]);
                }
            }
        }
        None => (1..q).for_each(|i| join(0, i)),
    }
    for &(i, j) in &block.factor_entries {
        join(i, j);
    }
    group
}

/// What the closed form moved of a FREM block: the covariate means, their shifts by category and
/// the covariate rows `[Lze Lzz]` of the joint factor.
#[derive(Debug, Clone, PartialEq)]
pub struct FremUpdate {
    pub means: Vec<f64>,
    pub rows: Vec<Vec<f64>>,
    /// The categorical covariates' moved shifts of the covariate means, each beside its position
    /// in the cell table's shifts (issue #494).
    pub shifts: Vec<(usize, f64)>,
}

impl FremUpdate {
    /// `plan`, whose response block is already the new one, with these rows and means.
    pub(super) fn apply_to(&self, plan: &ExecutableModelPlan) -> Result<ExecutableModelPlan> {
        let mut block = plan
            .frem()
            .ok_or_else(|| {
                MantraError::Validation("a FREM update for a plan without a FREM block".into())
            })?
            .clone();
        block.means.clone_from(&self.means);
        block.rows.clone_from(&self.rows);
        if let Some(categories) = &mut block.categories {
            for &(index, value) in &self.shifts {
                categories.shifts[index].value = value;
            }
        }
        plan.with_frem_coordinates(&block.coordinates())
    }
}
