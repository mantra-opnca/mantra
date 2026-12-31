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
//!
//! An ordinal covariate (issue #494) is seen as the interval its latent coordinate falls in. With `S`
//! that covariance and `R` the observed ordinals' rows, their latent coordinates given `(w, z_O)` are
//! Gaussian with covariance `V = Lzz_R S Lzz_R'`, so given the intervals too `u` has
//!
//! ```text
//! mean  A' (b - M w) - S Lzz_R' g,    covariance  S - S Lzz_R' H Lzz_R S,
//! ```
//!
//! `g` and `H` the gradient and Hessian of `-ln P(rectangle)` in the latent means: the truncated
//! Gaussian's moments, exactly. The latent coordinate has mean zero and a unit factor diagonal by
//! definition. The closed form moves both freely with the thresholds held and then reads the same
//! law off with the definition restored, which moves the thresholds
//! ([`restore_latent_scales`]): the expanded model is the declared one at every value of the two.
//! Two thresholds or fewer have no other freedom; a third gap or more is moved by
//! [`move_thresholds`] on the intervals' own probability.

use mantra_data::SegmentedPopulation;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_model::frem::OrdinalTerm;
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, ReductionOrder, Result};

use super::statistics::{LatentPoint, PointClasses, SubjectLatentSet, SufficientStatistics};

use crate::population_prior::resolve::ResolvedFactor;
use crate::population_prior::BoundPopulationPrior;
use crate::rtr_core::{ManifoldObjective, ObjectiveEvaluation};

/// The nodes of the Gauss-Hermite rule along each ordinal covariate's own direction, by which a
/// Gaussian point (the moment E-step's) is averaged over the intervals' terms.
const INTERVAL_NODES: usize = 11;

/// Refuses, by name, a population prior on the parts of a FREM block with ordinal covariates that
/// the closed form moves by a change of location and scale ([`restore_latent_scales`]).
pub(crate) fn refuse_unsupported_prior(
    plan: &ExecutableModelPlan,
    prior: Option<&BoundPopulationPrior>,
    what: &str,
) -> Result<()> {
    let (Some(block), Some(prior)) = (plan.frem(), prior) else {
        return Ok(());
    };
    if !(0..block.dimension()).any(|k| block.is_ordinal(k)) {
        return Ok(());
    }
    let layout = crate::read_coordinates(plan)?;
    let start = layout.layout().range(crate::ParameterBlockKind::Frem).start;
    // The means and level shifts are the regression's; the thresholds and rows come after them.
    let by_scale = start + block.free_means().len() + block.free_shifts().len()
        ..start + block.coordinate_dimension();
    for (f, factor) in prior.resolved_factors().iter().enumerate() {
        let part = match factor {
            ResolvedFactor::Flat { .. } => continue,
            ResolvedFactor::InverseWishart { .. } => "the covariance they share a block with",
            _ if (prior.factor_indices(f).iter()).any(|i| by_scale.contains(i)) => {
                "their thresholds or latent loadings"
            }
            _ => continue,
        };
        return Err(MantraError::Unsupported(format!(
            "{what}: the model has ordinal FREM covariates and the population prior a factor on \
             {part}. The M-step moves a latent coordinate's thresholds, loadings and covariances \
             together, by a change of its location and scale that the data cannot see and such a \
             density can, so its maximizer has no closed form; `rtr` fits it, and `nuts` samples it"
        )));
    }
    Ok(())
}

/// Refuses, by name, the FREM plans whose joint factor the M-step cannot move freely.
pub(crate) fn refuse_unsupported_block(plan: &ExecutableModelPlan, what: &str) -> Result<()> {
    if plan.frem().is_none() {
        return Ok(());
    }
    let why = if !plan.omega_replicas.is_empty() {
        "a `same` replica ties response effects, and the joint block's constrained maximizer with \
         one is not derived"
    } else if !plan.omega_held.is_empty() || !plan.omega_held_cells.is_empty() {
        "a held covariance fixes part of the joint block, whose constrained maximizer is not \
         derived"
    } else {
        return Ok(());
    };
    Err(MantraError::Unsupported(format!(
        "{what} covers a FREM plan's baseline covariates under a free joint covariance: {why}"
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
    /// The observed ordinal covariates' term, with `S Lzz_R'`.
    intervals: Option<(OrdinalTerm, Vec<Vec<f64>>)>,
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
        let spread: Vec<Vec<f64>> = (0..k)
            .map(|i| {
                (0..k)
                    .map(|j| f64::from(u8::from(i == j)) - sum(&|r| a[r][i] * a[r][j]))
                    .collect()
            })
            .collect();
        let intervals = term.ordinal.clone().map(|ordinal| {
            let rows = plan.frem_binding().into_iter().flat_map(|b| &b.ordinal);
            let rows: Vec<usize> = rows.map(|&(row, _)| row).collect();
            let lzz = block.covariate_factor();
            let gain = spread
                .iter()
                .map(|s| {
                    let of = |r: &usize| s.iter().zip(&lzz[*r]).map(|(s, l)| s * l).sum();
                    rows.iter().map(of).collect()
                })
                .collect();
            (ordinal, gain)
        });
        Ok(Self {
            offset: (0..k).map(|i| sum(&|r| a[r][i] * term.b[r])).collect(),
            slope: (0..k)
                .map(|i| (0..q).map(|j| sum(&|r| a[r][i] * term.m[r][j])).collect())
                .collect(),
            spread,
            intervals,
        })
    }

    /// The point's joint points: itself, or a Gaussian one's nodes where intervals are observed.
    fn points(&self, point: &LatentPoint) -> Result<Vec<LatentPoint>> {
        let Some((ordinal, gain)) = &self.intervals else {
            return Ok(vec![self.point(point)]);
        };
        let q = point.z.len();
        interval_nodes(ordinal, point)?
            .iter()
            .map(|node| {
                let nll = ordinal.at(&node.z)?;
                let mut lifted = self.point(node);
                for (i, by_row) in gain.iter().enumerate() {
                    let along = |g: &[f64]| by_row.iter().zip(g).map(|(a, g)| a * g).sum::<f64>();
                    lifted.z[q + i] -= along(&nll.gradient);
                    let half: Vec<f64> = (0..by_row.len())
                        .map(|b| along(&nll.hessian.iter().map(|row| row[b]).collect::<Vec<_>>()))
                        .collect();
                    if let Some(covariance) = &mut lifted.covariance {
                        for (j, other) in gain.iter().enumerate() {
                            covariance[q + i][q + j] -=
                                half.iter().zip(other).map(|(h, o)| h * o).sum::<f64>();
                        }
                    }
                }
                Ok(lifted)
            })
            .collect()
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

/// `point` where its latent means `a + D w` are fixed: itself without a covariance, and for a
/// Gaussian around `w` the nodes of a Gauss-Hermite rule along the directions the means move in,
/// each with the covariance left across them.
fn interval_nodes(ordinal: &OrdinalTerm, point: &LatentPoint) -> Result<Vec<LatentPoint>> {
    let Some(covariance) = &point.covariance else {
        return Ok(vec![point.clone()]);
    };
    let q = point.z.len();
    let root = mantra_model::cholesky(covariance)?;
    // `w = m + root e`: the means move with `D root e`, whose rows' span gets an orthonormal basis.
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for row in &ordinal.d {
        let mut along: Vec<f64> = (0..q)
            .map(|c| (0..q).map(|i| row[i] * root[i][c]).sum())
            .collect();
        let size = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let whole = size(&along);
        // Twice, so that the second pass takes the first one's rounding.
        for _ in 0..2 {
            for unit in &basis {
                let part: f64 = along.iter().zip(unit).map(|(a, u)| a * u).sum();
                along.iter_mut().zip(unit).for_each(|(a, u)| *a -= part * u);
            }
        }
        let left = size(&along);
        // A row the others span to rounding adds no direction.
        if left > 1e-12 * whole {
            basis.push(along.iter().map(|a| a / left).collect());
        }
    }
    let through = |e: &[f64]| -> Vec<f64> {
        (0..q)
            .map(|i| (0..=i).map(|c| root[i][c] * e[c]).sum())
            .collect()
    };
    let directions: Vec<Vec<f64>> = basis.iter().map(|unit| through(unit)).collect();
    let mut across = covariance.clone();
    for (i, row) in across.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell -= directions.iter().map(|d| d[i] * d[j]).sum::<f64>();
        }
    }
    let (nodes, weights) = mantra_model::gauss_hermite::standard_normal_rule(INTERVAL_NODES)?;
    let mut points = vec![LatentPoint {
        covariance: Some(across),
        ..point.clone()
    }];
    for direction in &directions {
        points = points
            .iter()
            .flat_map(|point| {
                nodes
                    .iter()
                    .zip(&weights)
                    .map(|(node, weight)| LatentPoint {
                        z: point
                            .z
                            .iter()
                            .zip(direction)
                            .map(|(z, d)| z + node * d)
                            .collect(),
                        weight: weight * point.weight,
                        covariance: point.covariance.clone(),
                    })
            })
            .collect();
    }
    Ok(points)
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
        let found = classes.and_then(|classes| classes.of_subject.get(i));
        let SubjectLatentSet::Points { subject, points } = &sets[i] else {
            return Ok((sets[i].clone(), found.cloned().unwrap_or_default()));
        };
        let lift_of = |plan: &ExecutableModelPlan| -> Result<SubjectLift> {
            let bound =
                mantra_engine::covariates::bind_subject_covariates(plan, &population.subjects[i])?;
            SubjectLift::new(bound.as_ref().unwrap_or(plan))
        };
        let mut lifted = Vec::with_capacity(points.len());
        let mut of_points = Vec::new();
        match found {
            None => {
                let lift = lift_of(plan)?;
                for point in points {
                    lifted.extend(lift.points(point)?);
                }
            }
            Some(found) => {
                let mut lifts: Vec<Option<SubjectLift>> = of_class.iter().map(|_| None).collect();
                for (point, &class) in points.iter().zip(found) {
                    let lift = match &mut lifts[class] {
                        Some(lift) => lift,
                        empty => empty.insert(lift_of(&of_class[class])?),
                    };
                    lifted.extend(lift.points(point)?);
                    of_points.resize(lifted.len(), class);
                }
            }
        }
        let set = SubjectLatentSet::Points {
            subject: subject.clone(),
            points: lifted,
        };
        Ok((set, of_points))
    })?;
    let (lifted, of_subject): (Vec<_>, Vec<_>) = lifted.into_iter().unzip();
    let classes = classes.map(|classes| PointClasses {
        count: classes.count,
        of_subject,
    });
    SufficientStatistics::accumulate_by_class(&lifted, classes.as_ref(), &joint, order)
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
    /// The ordinal covariates whose thresholds moved.
    pub latents: Vec<LatentUpdate>,
}

/// An ordinal covariate's moved thresholds.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentUpdate {
    /// Its position among the block's covariates.
    pub covariate: usize,
    pub thresholds: Vec<f64>,
    /// What its latent coordinate was divided by to have a unit factor diagonal again.
    pub scale: f64,
}

/// The ordinal covariates' definition put back into the closed form's expanded joint law: each
/// latent coordinate has mean zero and a unit diagonal in the joint factor's covariate `rows`.
/// `latent_means` holds the means the regression gave. Free thresholds take the change of location
/// and scale, `tau' = (tau - m) / s`, and are returned. Held ones leave the latent coordinate where
/// it was: its regression on the coordinates before it is the maximizer at any scale, and a later
/// coordinate's coefficient on it is on the latent coordinate itself.
pub(super) fn restore_latent_scales(
    block: &mantra_model::frem::CompiledFremBlock,
    rows: &mut [Vec<f64>],
    latent_means: &[f64],
) -> Vec<LatentUpdate> {
    let q = block.response_dimension;
    let free = block.free_thresholds();
    let mut moved = Vec::new();
    for k in 0..block.dimension() {
        let Some(ordinal) = &block.covariates[k].ordinal else {
            continue;
        };
        let scale = rows[k][q + k];
        if free.contains(&k) {
            rows[k].iter_mut().for_each(|value| *value /= scale);
            let thresholds = ordinal.values.iter();
            let thresholds = thresholds.map(|tau| (tau - latent_means[k]) / scale);
            moved.push(LatentUpdate {
                covariate: k,
                thresholds: thresholds.collect(),
                scale,
            });
        } else {
            for row in &mut rows[k + 1..] {
                row[q + k] /= scale;
            }
        }
        rows[k][q + k] = 1.0;
    }
    moved
}

impl FremUpdate {
    /// Joint statistics formed before this update, with each ordinal covariate's latent coordinate
    /// on the scale it has after it.
    pub(crate) fn rescale(
        &self,
        plan: &ExecutableModelPlan,
        statistics: &mut SufficientStatistics,
    ) {
        for latent in &self.latents {
            let row = plan.eta_ids.len() + latent.covariate;
            // `x = L z`, so `x_row / s` is the same `z` under a basis with that row over `s`.
            let row = &mut statistics.blocks[0].basis[row];
            row.iter_mut().for_each(|value| *value /= latent.scale);
        }
    }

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
        for latent in &self.latents {
            if let Some(ordinal) = &mut block.covariates[latent.covariate].ordinal {
                ordinal.values.clone_from(&latent.thresholds);
            }
        }
        plan.with_frem_coordinates(&block.coordinates())
    }
}

/// One point's part of the intervals' probability with everything but the thresholds held.
struct IntervalPoint {
    weight: f64,
    means: Vec<f64>,
}

/// One subject's points of one class, whose latent law and recorded levels they share.
struct IntervalUnit {
    sds: Vec<f64>,
    rho: f64,
    /// Each observed ordinal covariate's position among the block's, with its level.
    levels: Vec<(usize, usize)>,
    points: Vec<IntervalPoint>,
}

/// `-sum w ln P(rectangle)` over the thresholds of the covariates that have three or more free,
/// each by its first threshold and the logarithms of its gaps.
struct ThresholdObjective {
    units: Vec<Vec<IntervalUnit>>,
    /// Every ordinal covariate's thresholds, by position in the block, with the moved ones' offset
    /// among the coordinates.
    thresholds: Vec<(Vec<f64>, Option<usize>)>,
    dimension: usize,
    order: ReductionOrder,
}

impl ThresholdObjective {
    fn start(&self) -> Vec<f64> {
        let moved = self
            .thresholds
            .iter()
            .filter(|(_, offset)| offset.is_some());
        moved
            .flat_map(|(values, _)| {
                let gaps = values.windows(2);
                let gaps = gaps.map(|pair| mantra_types::math::ln(pair[1] - pair[0]));
                std::iter::once(values[0]).chain(gaps)
            })
            .collect()
    }

    fn values(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.thresholds
            .iter()
            .map(|(values, offset)| {
                let Some(offset) = *offset else {
                    return values.clone();
                };
                let mut at = x[offset];
                let gaps = x[offset + 1..offset + values.len()].iter();
                let gaps = gaps.map(|gap| {
                    at += mantra_types::math::exp(*gap);
                    at
                });
                std::iter::once(x[offset]).chain(gaps).collect()
            })
            .collect()
    }

    fn at(&self, x: &[f64]) -> Result<super::surrogate::SurrogateValue> {
        let values = self.values(x);
        let n = self.dimension;
        // Threshold `t` of a covariate at `offset` moves with coordinates `offset..=offset + t`, by
        // one for the first and by the gap for each other.
        let slope = |offset: usize, a: usize| {
            if a == offset {
                1.0
            } else {
                mantra_types::math::exp(x[a])
            }
        };
        let terms = mantra_exec::try_map(Axis::Subject, &self.units, |units| -> Result<_> {
            let mut value = 0.0;
            let mut gradient = vec![0.0; n];
            let mut hessian = vec![vec![0.0; n]; n];
            for unit in units {
                // Each bound's threshold: its covariate's offset and its place there.
                let mut bounds = Vec::with_capacity(unit.levels.len());
                let mut places: Vec<Option<(usize, usize)>> = Vec::new();
                for &(k, level) in &unit.levels {
                    let (of, offset) = (&values[k], self.thresholds[k].1);
                    let lower = level.checked_sub(1);
                    let upper = (level < of.len()).then_some(level);
                    bounds.push((lower.map(|t| of[t]), upper.map(|t| of[t])));
                    places.push(offset.zip(lower));
                    places.push(offset.zip(upper));
                }
                let k = places.len();
                let mut first = vec![0.0; k];
                let mut second = vec![vec![0.0; k]; k];
                for point in &unit.points {
                    let found = mantra_model::frem_ordinal::RectangleNll::by_bounds(
                        &point.means,
                        &unit.sds,
                        unit.rho,
                        &bounds,
                    )?;
                    value += point.weight * found.value;
                    for a in 0..k {
                        first[a] += point.weight * found.gradient[a];
                        for (sum, term) in second[a].iter_mut().zip(&found.hessian[a]) {
                            *sum += point.weight * term;
                        }
                    }
                }
                for (a, place) in places.iter().enumerate() {
                    let Some((offset, t)) = *place else { continue };
                    for i in offset..=offset + t {
                        gradient[i] += first[a] * slope(offset, i);
                        if i > offset {
                            hessian[i][i] += first[a] * slope(offset, i);
                        }
                        for (b, other) in places.iter().enumerate() {
                            let Some((start, u)) = *other else { continue };
                            let moved = second[a][b] * slope(offset, i);
                            let entries = hessian[i].iter_mut().enumerate();
                            for (j, entry) in entries.take(start + u + 1).skip(start) {
                                *entry += moved * slope(start, j);
                            }
                        }
                    }
                }
            }
            Ok((value, gradient, hessian))
        })?;
        let mut value = Accumulator::scalar(self.order);
        let mut gradient = Accumulator::vector(self.order, n);
        let mut hessian = Accumulator::matrix(self.order, n, n);
        for (v, g, h) in &terms {
            value.add(v);
            gradient.add(g);
            hessian.add(h);
        }
        Ok(super::surrogate::SurrogateValue {
            value: value.finish(),
            gradient: gradient.finish(),
            hessian: hessian.finish(),
        })
    }
}

impl ManifoldObjective for ThresholdObjective {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(super::surrogate::as_evaluation(self.at(natural)))
    }
}

/// Moves the thresholds of an ordinal covariate with four levels or more, whose gaps have freedom
/// the closed form's change of location and scale does not reach: at most `steps` trust-region
/// iterations on the intervals' probability at `points`, everything else where the closed form left
/// it. Both steps raise the one expected log-density of records, effects and covariates.
pub(crate) fn move_thresholds(
    closed: &mut super::ClosedFormUpdate,
    population: &SegmentedPopulation,
    points: impl FnOnce() -> Vec<Vec<super::surrogate::SurrogatePoint>>,
    order: ReductionOrder,
    steps: usize,
    gradient_tolerance: f64,
) -> Result<()> {
    use crate::rtr_core::{minimize_on_manifold, RtrCoreConfig};
    use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};

    let Some(block) = closed.base.frem() else {
        return Ok(());
    };
    let free = block.free_thresholds();
    let covariates = block.covariates.iter();
    let more = |k: usize, count: usize| count > 2 && free.contains(&k);
    let mut dimension = 0;
    let offsets: Vec<Option<usize>> = covariates
        .enumerate()
        .map(|(k, covariate)| {
            let count = covariate.ordinal.as_ref().map_or(0, |o| o.values.len());
            more(k, count).then(|| {
                dimension += count;
                dimension - count
            })
        })
        .collect();
    if dimension == 0 {
        return Ok(());
    }
    let plan = closed.with_covariance(&closed.base)?;
    let covariates = plan.frem().into_iter().flat_map(|block| &block.covariates);
    let thresholds = covariates
        .map(|c| c.ordinal.as_ref().map_or(Vec::new(), |o| o.values.clone()))
        .zip(offsets)
        .collect();
    let lower = plan.omega_lower()?.to_vec();
    let of_class = super::classes::class_plans(&plan)?;
    let points = points();
    let indices: Vec<usize> = (0..points.len()).collect();
    let units = mantra_exec::try_map(Axis::Subject, &indices, |&i| -> Result<Vec<IntervalUnit>> {
        let mut units = Vec::new();
        let plans = if of_class.is_empty() {
            std::slice::from_ref(&plan)
        } else {
            &of_class[..]
        };
        for (class, plan) in plans.iter().enumerate() {
            let of_unit = points[i].iter().filter(|p| p.class.unwrap_or(0) == class);
            let of_unit: Vec<_> = of_unit.collect();
            if of_unit.is_empty() {
                continue;
            }
            let bound =
                mantra_engine::covariates::bind_subject_covariates(plan, &population.subjects[i])?;
            let plan = bound.as_ref().unwrap_or(plan);
            let Some(ordinal) = plan.frem_subject_term()?.and_then(|term| term.ordinal) else {
                continue;
            };
            let mut found = Vec::with_capacity(of_unit.len());
            for point in of_unit {
                let covariance = point.covariance.as_ref();
                let point = LatentPoint {
                    z: mantra_engine::solve_cholesky_forward_substitution(&lower, &point.eta)?,
                    weight: point.weight,
                    covariance: covariance.map(|c| whitened(&lower, c)).transpose()?,
                };
                found.extend(interval_nodes(&ordinal, &point)?.iter().map(|node| {
                    let means = ordinal.a.iter().zip(&ordinal.d);
                    let means = means.map(|(a, row)| {
                        a + row.iter().zip(&node.z).map(|(d, z)| d * z).sum::<f64>()
                    });
                    IntervalPoint {
                        weight: node.weight,
                        means: means.collect(),
                    }
                }));
            }
            units.push(IntervalUnit {
                sds: ordinal.sds,
                rho: ordinal.rho,
                levels: plan
                    .frem_binding()
                    .map_or(Vec::new(), |b| b.ordinal.clone()),
                points: found,
            });
        }
        Ok(units)
    })?;
    let mut objective = ThresholdObjective {
        units,
        thresholds,
        dimension,
        order,
    };
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real { dimension }]);
    let point = ProductPoint::from_coordinates(&manifold, &objective.start())?;
    let config = RtrCoreConfig {
        max_iterations: steps,
        gradient_tolerance,
        ..RtrCoreConfig::default()
    };
    let outcome = minimize_on_manifold(&manifold, &mut objective, &point, &config)?;
    let values = objective.values(&outcome.natural);
    if let Some(frem) = &mut closed.frem {
        for latent in &mut frem.latents {
            if objective.thresholds[latent.covariate].1.is_some() {
                latent.thresholds.clone_from(&values[latent.covariate]);
            }
        }
    }
    Ok(())
}

/// `L^-1 C L^-T`.
fn whitened(lower: &[Vec<f64>], covariance: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let solve = mantra_engine::solve_cholesky_forward_substitution;
    let half = covariance
        .iter()
        .map(|row| solve(lower, row))
        .collect::<Result<Vec<_>>>()?;
    let q = lower.len();
    (0..q)
        .map(|j| solve(lower, &half.iter().map(|row| row[j]).collect::<Vec<_>>()))
        .collect()
}

#[cfg(test)]
#[path = "frem_ordinal_tests.rs"]
mod ordinal_tests;
