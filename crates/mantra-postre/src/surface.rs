//! Subject surfaces fitted to a bank, and their support certificate (`docs/postre.md` section 6).
//!
//! Coordinates are whitened by the bank's own scaling, `x = L^-1 (z - z_0)`, so a kernel width is
//! a distance in the design's units on every axis. Two surfaces:
//!
//! - **shared radial**: a Gaussian kernel centred at every training point plus a full quadratic
//!   trend (cross terms included), `f(x) = t(x)'c + k(x)'w`, fitted by the generalized least
//!   squares form of the smoothing interpolant, `(K + lambda I) w + T c = y`, `T'w = 0`: with
//!   `A = K + lambda I`, `c = (T'A^-1 T)^-1 T'A^-1 y` and `w = A^-1 (y - T c)`. One operator for
//!   every subject whose training rows are all usable; a subject with an unusable row gets its own
//!   operator over its usable rows, the same basis otherwise.
//! - **local quadratic**: the trend alone, by least squares weighted `exp(-|x|^2 / 2 b^2)` about the
//!   anchor.
//!
//! The width and ridge (or bandwidth) are chosen on the training points only, by leaving out one
//! training scramble at a time; the diagnostic scramble is never read by the tuning. A quadratic is
//! reproduced exactly by both, since it lies in the trend. Every value, gradient and Hessian is
//! analytic.

#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};

use mantra_engine::prior_whitening::inverse_from_cholesky;
use mantra_model::cholesky;
use mantra_types::{math, MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bank::{PointRole, SurfaceBank};

pub const POSTRE_SURFACE_REPORT_SCHEMA: &str = "mantra.postre-surface-report/v1alpha1";

/// Which surface.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceKind {
    SharedRadial,
    LocalQuadratic,
}

/// The surface section of a PostRe request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurfaceRequest {
    #[serde(default = "default_primary")]
    /// The surface the later stages read; the others are fitted beside it as comparators.
    pub primary: SurfaceKind,
    #[serde(default = "default_comparators")]
    pub comparators: Vec<SurfaceKind>,
    /// Kernel widths, as multiples of the training points' median whitened pairwise distance.
    #[serde(default = "default_widths")]
    pub width_multiples: Vec<f64>,
    /// Ridges added to the kernel matrix's unit diagonal.
    #[serde(default = "default_ridges")]
    pub ridges: Vec<f64>,
    /// Local-quadratic bandwidths, as multiples of the training points' median whitened radius.
    #[serde(default = "default_bandwidths")]
    pub bandwidth_multiples: Vec<f64>,
    #[serde(default)]
    pub support: SupportRule,
}

fn default_primary() -> SurfaceKind {
    SurfaceKind::SharedRadial
}
fn default_comparators() -> Vec<SurfaceKind> {
    vec![SurfaceKind::LocalQuadratic]
}
fn default_widths() -> Vec<f64> {
    vec![0.5, 1.0, 2.0, 4.0]
}
fn default_ridges() -> Vec<f64> {
    vec![1e-8, 1e-6, 1e-4, 1e-2]
}
fn default_bandwidths() -> Vec<f64> {
    vec![1.0, 2.0, 4.0, 1e6]
}

/// When a query point is qualified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SupportRule {
    /// The region the design covers: whitened radius up to this quantile of the training points'
    /// radii (covariance designs) or the box (box designs). A query outside is `refit_required`.
    pub region_quantile: f64,
    /// A query farther than this multiple of the design's median nearest-neighbour distance from
    /// the subject's nearest usable training point is `augmentation_required`.
    pub nearest_distance_multiple: f64,
    /// A query whose nearest diagnostic points have a mean absolute surface error above this (in
    /// nats of the subject's negative log-likelihood) is `augmentation_required`.
    pub local_error_max: f64,
    /// How many of the subject's nearest diagnostic points the local error reads.
    pub local_points: usize,
}

impl Default for SupportRule {
    fn default() -> Self {
        Self {
            region_quantile: 1.0,
            nearest_distance_multiple: 2.0,
            local_error_max: 0.25,
            local_points: 3,
        }
    }
}

impl SurfaceRequest {
    pub fn validate(&self) -> Result<()> {
        let bad = |message: &str| Err(MantraError::Validation(message.into()));
        if self.comparators.contains(&self.primary) {
            return bad("a comparator surface is not the primary one");
        }
        if self.width_multiples.is_empty() || self.ridges.is_empty() {
            return bad("a radial surface needs at least one width and one ridge");
        }
        if self.bandwidth_multiples.is_empty() {
            return bad("a local quadratic needs at least one bandwidth");
        }
        if self
            .width_multiples
            .iter()
            .chain(&self.ridges)
            .chain(&self.bandwidth_multiples)
            .any(|v| !(v.is_finite() && *v > 0.0))
        {
            return bad("widths, ridges and bandwidths are positive and finite");
        }
        let support = &self.support;
        if !(support.region_quantile > 0.0 && support.region_quantile <= 1.0)
            || support.nearest_distance_multiple.is_nan()
            || support.nearest_distance_multiple <= 0.0
            || support.local_error_max.is_nan()
            || support.local_error_max <= 0.0
            || support.local_points == 0
        {
            return bad("the support rule's quantile is in (0, 1] and its limits are positive");
        }
        Ok(())
    }
}

/// The full quadratic trend in whitened coordinates: `1, x_a, x_a x_b (a <= b)`.
pub fn trend_dimension(dims: usize) -> usize {
    1 + dims + dims * (dims + 1) / 2
}

fn trend(x: &[f64]) -> Vec<f64> {
    let d = x.len();
    let mut t = Vec::with_capacity(trend_dimension(d));
    t.push(1.0);
    t.extend_from_slice(x);
    for a in 0..d {
        for b in a..d {
            t.push(x[a] * x[b]);
        }
    }
    t
}

/// The trend's gradient (`p x d`) and Hessian (`p` matrices `d x d`) at `x`.
fn trend_derivatives(x: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>) {
    let d = x.len();
    let p = trend_dimension(d);
    let mut gradient = vec![vec![0.0; d]; p];
    let mut hessian = vec![vec![vec![0.0; d]; d]; p];
    for a in 0..d {
        gradient[1 + a][a] = 1.0;
    }
    let mut k = 1 + d;
    for a in 0..d {
        for b in a..d {
            gradient[k][a] += x[b];
            gradient[k][b] += x[a];
            hessian[k][a][b] += 1.0;
            hessian[k][b][a] += 1.0;
            k += 1;
        }
    }
    (gradient, hessian)
}

fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn kernel(squared: f64, width: f64) -> f64 {
    math::exp(-0.5 * squared / (width * width))
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let inner = b.len();
    let cols = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..cols)
                .map(|j| (0..inner).map(|k| row[k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let cols = a.first().map_or(0, Vec::len);
    (0..cols)
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn invert_spd(matrix: &[Vec<f64>], what: &str) -> Result<Vec<Vec<f64>>> {
    let lower = cholesky(matrix).map_err(|error| {
        MantraError::Numerical(format!(
            "{what} is not numerically positive definite: {error}"
        ))
    })?;
    inverse_from_cholesky(&lower)
}

/// The linear map from a subject's training values to its coefficients, over a set of centres.
#[derive(Debug, Clone)]
struct Operator {
    centres: Vec<Vec<f64>>,
    /// `p x n`: trend coefficients from values.
    trend_map: Vec<Vec<f64>>,
    /// `n x n` (radial) or empty (local quadratic): kernel weights from values.
    weight_map: Vec<Vec<f64>>,
}

impl Operator {
    fn radial(centres: &[Vec<f64>], width: f64, ridge: f64) -> Result<Self> {
        let n = centres.len();
        let p = trend_dimension(centres[0].len());
        if n < p {
            return Err(MantraError::Validation(format!(
                "a radial surface over {} axes needs at least {p} training points, not {n}",
                centres[0].len()
            )));
        }
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let value = kernel(squared_distance(&centres[i], &centres[j]), width);
                a[i][j] = value;
                a[j][i] = value;
            }
            a[i][i] += ridge;
        }
        let a_inverse = invert_spd(&a, "the radial surface's kernel matrix")?;
        let t: Vec<Vec<f64>> = centres.iter().map(|x| trend(x)).collect();
        let b = matmul(&a_inverse, &t);
        let s = matmul(&transpose(&t), &b);
        let s_inverse = invert_spd(&s, "the radial surface's trend system")?;
        let trend_map = matmul(&s_inverse, &transpose(&b));
        let correction = matmul(&b, &trend_map);
        let weight_map = (0..n)
            .map(|i| (0..n).map(|j| a_inverse[i][j] - correction[i][j]).collect())
            .collect();
        Ok(Self {
            centres: centres.to_vec(),
            trend_map,
            weight_map,
        })
    }

    fn local_quadratic(centres: &[Vec<f64>], bandwidth: f64) -> Result<Self> {
        let p = trend_dimension(centres[0].len());
        if centres.len() < p {
            return Err(MantraError::Validation(format!(
                "a local quadratic over {} axes needs at least {p} training points",
                centres[0].len()
            )));
        }
        let weights: Vec<f64> = centres
            .iter()
            .map(|x| kernel(squared_distance(x, &vec![0.0; x.len()]), bandwidth))
            .collect();
        let t: Vec<Vec<f64>> = centres.iter().map(|x| trend(x)).collect();
        let weighted: Vec<Vec<f64>> = t
            .iter()
            .zip(&weights)
            .map(|(row, w)| row.iter().map(|v| v * w).collect())
            .collect();
        let normal = matmul(&transpose(&t), &weighted);
        let inverse = invert_spd(&normal, "the local quadratic's normal equations")?;
        Ok(Self {
            centres: centres.to_vec(),
            trend_map: matmul(&inverse, &transpose(&weighted)),
            weight_map: Vec::new(),
        })
    }

    fn coefficients(&self, values: &[f64]) -> Coefficients {
        let apply = |map: &[Vec<f64>]| -> Vec<f64> {
            map.iter()
                .map(|row| row.iter().zip(values).map(|(a, y)| a * y).sum())
                .collect()
        };
        Coefficients {
            trend: apply(&self.trend_map),
            weights: apply(&self.weight_map),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Coefficients {
    trend: Vec<f64>,
    weights: Vec<f64>,
}

/// One subject's realized surface.
#[derive(Debug, Clone)]
pub struct SubjectSurface {
    centres: Vec<Vec<f64>>,
    coefficients: Coefficients,
    width: f64,
}

impl SubjectSurface {
    /// Value, gradient and Hessian in whitened coordinates.
    fn jet_whitened(&self, x: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let d = x.len();
        let t = trend(x);
        let (tg, th) = trend_derivatives(x);
        let c = &self.coefficients.trend;
        let mut value: f64 = t.iter().zip(c).map(|(a, b)| a * b).sum();
        let mut gradient = vec![0.0; d];
        let mut hessian = vec![vec![0.0; d]; d];
        for (k, ck) in c.iter().enumerate() {
            for a in 0..d {
                gradient[a] += ck * tg[k][a];
                for b in 0..d {
                    hessian[a][b] += ck * th[k][a][b];
                }
            }
        }
        let h2 = self.width * self.width;
        for (centre, w) in self.centres.iter().zip(&self.coefficients.weights) {
            let u: Vec<f64> = x.iter().zip(centre).map(|(a, b)| a - b).collect();
            let phi = kernel(u.iter().map(|v| v * v).sum(), self.width);
            value += w * phi;
            for a in 0..d {
                gradient[a] -= w * phi * u[a] / h2;
                for b in 0..d {
                    let delta = if a == b { 1.0 } else { 0.0 };
                    hessian[a][b] += w * phi * (u[a] * u[b] / (h2 * h2) - delta / h2);
                }
            }
        }
        (value, gradient, hessian)
    }
}

/// A bank's subject surfaces of one kind, in chart coordinates.
#[derive(Debug, Clone)]
pub struct Surfaces {
    pub kind: SurfaceKind,
    anchor: Vec<f64>,
    /// `L^-1`, lower triangular: whitened `x = L^-1 (z - z_0)`.
    whitening: Vec<Vec<f64>>,
    subjects: Vec<Option<SubjectSurface>>,
    /// Width (radial) or bandwidth (local quadratic), in whitened units.
    pub scale: f64,
    pub ridge: Option<f64>,
}

/// A value, gradient and Hessian of one subject's surface in chart coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceJet {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
}

impl Surfaces {
    pub fn whiten(&self, z: &[f64]) -> Vec<f64> {
        let d = self.anchor.len();
        (0..d)
            .map(|a| {
                (0..=a)
                    .map(|b| self.whitening[a][b] * (z[b] - self.anchor[b]))
                    .sum()
            })
            .collect()
    }

    /// The number of subjects.
    pub fn len(&self) -> usize {
        self.subjects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.subjects.is_empty()
    }

    /// Whether subject `i` has a surface (it has fewer usable rows than the trend otherwise).
    pub fn has(&self, i: usize) -> bool {
        self.subjects[i].is_some()
    }

    /// Subject `i`'s negative log-likelihood surface at chart point `z`, with its chart gradient
    /// and Hessian: `grad_z = M' grad_x`, `H_z = M' H_x M`, `M = L^-1`.
    pub fn jet(&self, i: usize, z: &[f64]) -> Option<SurfaceJet> {
        let surface = self.subjects[i].as_ref()?;
        let x = self.whiten(z);
        let (value, gx, hx) = surface.jet_whitened(&x);
        let d = x.len();
        let m = &self.whitening;
        let gradient = (0..d)
            .map(|b| (0..d).map(|a| m[a][b] * gx[a]).sum())
            .collect();
        Some(SurfaceJet {
            value,
            gradient,
            hessian: self.to_chart(&hx),
        })
    }

    /// A whitened Hessian in chart coordinates, `L^-T H L^-1`.
    fn to_chart(&self, hx: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let d = hx.len();
        let m = &self.whitening;
        (0..d)
            .map(|b| {
                (0..d)
                    .map(|c| {
                        (0..d)
                            .flat_map(|a| (0..d).map(move |e| (a, e)))
                            .map(|(a, e)| m[a][b] * hx[a][e] * m[e][c])
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }

    /// Subject `i`'s quadratic trend's Hessian in chart coordinates: the surface's curvature far
    /// from every design point, where each kernel term has decayed (a constant, the trend being
    /// quadratic).
    pub fn trend_hessian(&self, i: usize) -> Option<Vec<Vec<f64>>> {
        let surface = self.subjects[i].as_ref()?;
        let d = self.anchor.len();
        let (_, th) = trend_derivatives(&vec![0.0; d]);
        let mut hx = vec![vec![0.0; d]; d];
        for (ck, hk) in surface.coefficients.trend.iter().zip(&th) {
            for a in 0..d {
                for b in 0..d {
                    hx[a][b] += ck * hk[a][b];
                }
            }
        }
        Some(self.to_chart(&hx))
    }

    pub fn value(&self, i: usize, z: &[f64]) -> Option<f64> {
        let surface = self.subjects[i].as_ref()?;
        Some(surface.jet_whitened(&self.whiten(z)).0)
    }
}

/// Inverse of a lower-triangular matrix by forward substitution.
fn lower_inverse(lower: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = lower.len();
    let mut inverse = vec![vec![0.0; n]; n];
    for j in 0..n {
        for i in j..n {
            let sum: f64 = (j..i).map(|k| lower[i][k] * inverse[k][j]).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            if lower[i][i] == 0.0 {
                return Err(MantraError::Numerical(
                    "the bank's scaling is singular".into(),
                ));
            }
            inverse[i][j] = (target - sum) / lower[i][i];
        }
    }
    Ok(inverse)
}

/// The training and diagnostic geometry of a bank, whitened.
pub struct Geometry {
    pub anchor: Vec<f64>,
    pub whitening: Vec<Vec<f64>>,
    /// Whitened coordinates of every point, by design id.
    pub points: Vec<Vec<f64>>,
    /// Design ids of the training points (anchor, core and augmentation).
    pub training: Vec<usize>,
    /// Design ids of the diagnostic points.
    pub diagnostic: Vec<usize>,
    /// Training design ids by core scramble, for leave-one-scramble-out.
    pub folds: BTreeMap<usize, Vec<usize>>,
}

impl Geometry {
    pub fn of(bank: &SurfaceBank) -> Result<Self> {
        let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
        let whitening = lower_inverse(&bank.scaling)?;
        let whiten = |z: &[f64]| -> Vec<f64> {
            (0..anchor.len())
                .map(|a| (0..=a).map(|b| whitening[a][b] * (z[b] - anchor[b])).sum())
                .collect()
        };
        let points = bank.points.iter().map(|p| whiten(&p.coordinates)).collect();
        let mut training = Vec::new();
        let mut diagnostic = Vec::new();
        let mut folds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for point in &bank.points {
            match point.role {
                PointRole::Diagnostic => diagnostic.push(point.design_id),
                PointRole::Core => {
                    training.push(point.design_id);
                    folds
                        .entry(point.scramble.expect("a core point has a scramble"))
                        .or_default()
                        .push(point.design_id);
                }
                PointRole::Anchor | PointRole::Augmentation => training.push(point.design_id),
            }
        }
        Ok(Self {
            anchor,
            whitening,
            points,
            training,
            diagnostic,
            folds,
        })
    }
}

/// Whether subject `i`'s row at design id `id` can be fitted: a value whose search converged.
pub fn usable(bank: &SurfaceBank, id: usize, i: usize) -> bool {
    let point = &bank.points[id];
    point.nll[i].is_some() && !point.stopped_short.iter().any(|row| row.subject == i)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    mantra_types::quantile::quantile_sorted(
        &values,
        0.5,
        mantra_types::quantile::QuantileType::Type7,
    )
    .unwrap_or(1.0)
}

/// The training points' median whitened pairwise distance and median radius.
fn scales(geometry: &Geometry) -> (f64, f64) {
    let t = &geometry.training;
    let mut distances = Vec::new();
    for (k, &a) in t.iter().enumerate() {
        for &b in &t[k + 1..] {
            distances.push((squared_distance(&geometry.points[a], &geometry.points[b])).sqrt());
        }
    }
    let radii = t
        .iter()
        .map(|&a| (squared_distance(&geometry.points[a], &vec![0.0; geometry.anchor.len()])).sqrt())
        .filter(|r| *r > 0.0)
        .collect();
    (median(distances), median(radii))
}

/// One tuning candidate's leave-one-scramble-out error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuningRow {
    pub multiple: f64,
    pub scale: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge: Option<f64>,
    /// Pooled root-mean-square error over the left-out scrambles' points and the complete
    /// subjects, in nats; `null` where a fold could not be fitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

fn operator(
    kind: SurfaceKind,
    centres: &[Vec<f64>],
    scale: f64,
    ridge: Option<f64>,
) -> Result<Operator> {
    match kind {
        SurfaceKind::SharedRadial => Operator::radial(centres, scale, ridge.unwrap_or(0.0)),
        SurfaceKind::LocalQuadratic => Operator::local_quadratic(centres, scale),
    }
}

fn predict(operator: &Operator, kind: SurfaceKind, scale: f64, values: &[f64], x: &[f64]) -> f64 {
    let surface = SubjectSurface {
        centres: if kind == SurfaceKind::SharedRadial {
            operator.centres.clone()
        } else {
            Vec::new()
        },
        coefficients: operator.coefficients(values),
        width: scale,
    };
    surface.jet_whitened(x).0
}

/// Subjects whose every training row is usable.
fn complete_subjects(bank: &SurfaceBank, ids: &[usize]) -> Vec<usize> {
    (0..bank.subjects.len())
        .filter(|&i| ids.iter().all(|&id| usable(bank, id, i)))
        .collect()
}

fn tune(
    bank: &SurfaceBank,
    geometry: &Geometry,
    kind: SurfaceKind,
    request: &SurfaceRequest,
    subjects: Option<&[usize]>,
    threads: Option<usize>,
) -> Result<Vec<TuningRow>> {
    let (distance, radius) = scales(geometry);
    let candidates: Vec<(f64, f64, Option<f64>)> = match kind {
        SurfaceKind::SharedRadial => request
            .width_multiples
            .iter()
            .flat_map(|m| {
                request
                    .ridges
                    .iter()
                    .map(move |r| (*m, m * distance, Some(*r)))
            })
            .collect(),
        SurfaceKind::LocalQuadratic => request
            .bandwidth_multiples
            .iter()
            .map(|m| (*m, m * radius, None))
            .collect(),
    };
    // Tuning reads only the declared subjects (a fold's training subjects), complete ones.
    let complete: Vec<usize> = complete_subjects(bank, &geometry.training)
        .into_iter()
        .filter(|i| subjects.is_none_or(|s| s.contains(i)))
        .collect();
    mantra_exec::map_outer(
        mantra_exec::Axis::Candidate,
        threads,
        candidates.len(),
        |k| {
            let (multiple, scale, ridge) = candidates[k];
            let mut row = TuningRow {
                multiple,
                scale,
                ridge,
                rmse: None,
                failure: None,
            };
            if geometry.folds.len() < 2 {
                row.failure = Some("leave-one-scramble-out needs two training scrambles".into());
                return row;
            }
            let mut squared = 0.0;
            let mut count = 0usize;
            for held in geometry.folds.values() {
                let train: Vec<usize> = geometry
                    .training
                    .iter()
                    .copied()
                    .filter(|id| !held.contains(id))
                    .collect();
                let centres: Vec<Vec<f64>> = train
                    .iter()
                    .map(|&id| geometry.points[id].clone())
                    .collect();
                let op = match operator(kind, &centres, scale, ridge) {
                    Ok(op) => op,
                    Err(error) => {
                        row.failure = Some(error.to_string());
                        return row;
                    }
                };
                for &i in &complete {
                    let values: Vec<f64> = train
                        .iter()
                        .map(|&id| bank.points[id].nll[i].unwrap())
                        .collect();
                    for &id in held {
                        let error = predict(&op, kind, scale, &values, &geometry.points[id])
                            - bank.points[id].nll[i].unwrap();
                        squared += error * error;
                        count += 1;
                    }
                }
            }
            row.rmse = (count > 0).then(|| (squared / count as f64).sqrt());
            row
        },
    )
}

/// Fits surfaces of `kind` at a declared scale and ridge.
pub fn realize(
    bank: &SurfaceBank,
    kind: SurfaceKind,
    scale: f64,
    ridge: Option<f64>,
    threads: Option<usize>,
) -> Result<Surfaces> {
    let geometry = Geometry::of(bank)?;
    let centres: Vec<Vec<f64>> = geometry
        .training
        .iter()
        .map(|&id| geometry.points[id].clone())
        .collect();
    let shared = operator(kind, &centres, scale, ridge)?;
    let subjects: Vec<usize> = (0..bank.subjects.len()).collect();
    let realized =
        mantra_exec::map_outer(mantra_exec::Axis::Subject, threads, subjects.len(), |i| {
            let rows: Vec<usize> = geometry
                .training
                .iter()
                .copied()
                .filter(|&id| usable(bank, id, i))
                .collect();
            let values: Vec<f64> = rows
                .iter()
                .map(|&id| bank.points[id].nll[i].unwrap())
                .collect();
            let op = if rows.len() == geometry.training.len() {
                shared.clone()
            } else {
                let own: Vec<Vec<f64>> =
                    rows.iter().map(|&id| geometry.points[id].clone()).collect();
                match operator(kind, &own, scale, ridge) {
                    Ok(op) => op,
                    Err(_) => return None,
                }
            };
            Some(SubjectSurface {
                centres: if kind == SurfaceKind::SharedRadial {
                    op.centres.clone()
                } else {
                    Vec::new()
                },
                coefficients: op.coefficients(&values),
                width: scale,
            })
        })?;
    Ok(Surfaces {
        kind,
        anchor: geometry.anchor,
        whitening: geometry.whitening,
        subjects: realized,
        scale,
        ridge,
    })
}

/// A query's support verdict.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SupportVerdict {
    Qualified,
    AugmentationRequired,
    RefitRequired,
}

/// What the certificate says of one subject at one chart point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportRecord {
    pub verdict: SupportVerdict,
    pub radius: f64,
    pub nearest_distance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
}

/// The support certificate of a bank's surfaces: the design's region, spacing and each subject's
/// held-out error at the diagnostic points.
pub struct Support {
    rule: SupportRule,
    region_radius: Option<f64>,
    box_limits: Option<(Vec<f64>, Vec<f64>)>,
    spacing: f64,
    /// Each training point's distance to its nearest other training point: the design's local
    /// spacing, which an augmented region's sparser points set.
    local_spacing: Vec<f64>,
    /// Whitened training and diagnostic points, by design id.
    points: Vec<Vec<f64>>,
    training: Vec<usize>,
    diagnostic: Vec<usize>,
    /// `errors[i][k]`: subject `i`'s absolute error at diagnostic point `k` (`None` unusable).
    errors: Vec<Vec<Option<f64>>>,
    usable: Vec<Vec<bool>>,
}

impl Support {
    pub fn of(bank: &SurfaceBank, surfaces: &Surfaces, rule: &SupportRule) -> Result<Self> {
        let geometry = Geometry::of(bank)?;
        let zero = vec![0.0; geometry.anchor.len()];
        let mut radii: Vec<f64> = geometry
            .training
            .iter()
            .map(|&id| (squared_distance(&geometry.points[id], &zero)).sqrt())
            .collect();
        radii.sort_by(f64::total_cmp);
        // A box design covers its box and every training point placed past it (an augmentation
        // round's), so a round widens the region it was placed to cover; the covariance design's
        // region is a quantile of the training points' whitened radii.
        let (region_radius, box_limits) = match bank.declared_box() {
            None => (
                mantra_types::quantile::quantile_sorted(
                    &radii,
                    rule.region_quantile,
                    mantra_types::quantile::QuantileType::Type7,
                ),
                None,
            ),
            Some((mut lower, mut upper)) => {
                for &id in &geometry.training {
                    for (a, v) in bank.points[id].coordinates.iter().enumerate() {
                        lower[a] = lower[a].min(*v);
                        upper[a] = upper[a].max(*v);
                    }
                }
                (None, Some((lower, upper)))
            }
        };
        let mut local_spacing = vec![f64::INFINITY; geometry.points.len()];
        let nearest: Vec<f64> = geometry
            .training
            .iter()
            .map(|&a| {
                geometry
                    .training
                    .iter()
                    .filter(|&&b| b != a)
                    .map(|&b| (squared_distance(&geometry.points[a], &geometry.points[b])).sqrt())
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        for (&a, d) in geometry.training.iter().zip(&nearest) {
            local_spacing[a] = *d;
        }
        let spacing = median(nearest.into_iter().filter(|d| d.is_finite()).collect());
        let errors = (0..bank.subjects.len())
            .map(|i| {
                geometry
                    .diagnostic
                    .iter()
                    .map(|&id| {
                        let value = bank.points[id].nll[i]?;
                        if !usable(bank, id, i) {
                            return None;
                        }
                        Some((surfaces.value(i, &bank.points[id].coordinates)? - value).abs())
                    })
                    .collect()
            })
            .collect();
        let usable = (0..bank.subjects.len())
            .map(|i| {
                (0..bank.points.len())
                    .map(|id| usable(bank, id, i))
                    .collect()
            })
            .collect();
        Ok(Self {
            rule: rule.clone(),
            region_radius,
            box_limits,
            spacing,
            local_spacing,
            points: geometry.points,
            training: geometry.training,
            diagnostic: geometry.diagnostic,
            errors,
            usable,
        })
    }

    /// The verdict for subject `i` at chart point `z` (whitened through `surfaces`).
    pub fn certify(&self, surfaces: &Surfaces, i: usize, z: &[f64]) -> SupportRecord {
        let x = surfaces.whiten(z);
        let zero = vec![0.0; x.len()];
        let radius = (squared_distance(&x, &zero)).sqrt();
        let mut reasons = Vec::new();
        let mut verdict = SupportVerdict::Qualified;
        let outside = match (&self.region_radius, &self.box_limits) {
            (Some(r), _) => radius > *r,
            (None, Some((lower, upper))) => z
                .iter()
                .zip(lower.iter().zip(upper))
                .any(|(v, (lo, hi))| v < lo || v > hi),
            _ => false,
        };
        if outside {
            verdict = SupportVerdict::RefitRequired;
            reasons.push("outside the region the design covers".into());
        }
        if !surfaces.has(i) {
            verdict = SupportVerdict::RefitRequired;
            reasons.push("the subject has no surface".into());
        }
        let mut nearest_usable = f64::INFINITY;
        let mut nearest_id = None;
        let mut nearest_unusable = f64::INFINITY;
        for &id in &self.training {
            let d = (squared_distance(&x, &self.points[id])).sqrt();
            if self.usable[i][id] {
                if d < nearest_usable {
                    nearest_usable = d;
                    nearest_id = Some(id);
                }
            } else {
                nearest_unusable = nearest_unusable.min(d);
            }
        }
        // The spacing the nearest point sits in: the design's median, or the local spacing where
        // the design is sparser there (an augmented region).
        let spacing = nearest_id
            .map(|id| self.local_spacing[id])
            .filter(|d| d.is_finite())
            .map_or(self.spacing, |local| local.max(self.spacing));
        if nearest_usable > self.rule.nearest_distance_multiple * spacing {
            verdict = verdict.max(SupportVerdict::AugmentationRequired);
            reasons.push(format!(
                "the nearest usable training point is {nearest_usable:.3} whitened units away, \
                 beyond {} times the design spacing {spacing:.3} there",
                self.rule.nearest_distance_multiple
            ));
        }
        if nearest_unusable < nearest_usable {
            verdict = verdict.max(SupportVerdict::AugmentationRequired);
            reasons.push("a failed or stopped-short row is nearer than any usable one".into());
        }
        let mut near: Vec<(f64, Option<f64>)> = self
            .diagnostic
            .iter()
            .enumerate()
            .map(|(k, &id)| (squared_distance(&x, &self.points[id]), self.errors[i][k]))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let local: Vec<f64> = near
            .iter()
            .take(self.rule.local_points)
            .filter_map(|(_, e)| *e)
            .collect();
        let local_error =
            (!local.is_empty()).then(|| local.iter().sum::<f64>() / local.len() as f64);
        if local_error.is_some_and(|e| e > self.rule.local_error_max) {
            verdict = verdict.max(SupportVerdict::AugmentationRequired);
            reasons.push(format!(
                "the nearest diagnostic points' mean surface error {:.3} exceeds {}",
                local_error.unwrap(),
                self.rule.local_error_max
            ));
        }
        SupportRecord {
            verdict,
            radius,
            nearest_distance: nearest_usable,
            local_error,
            reasons,
        }
    }
}

/// Error summary over a set of absolute errors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ErrorSummary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub max: f64,
}

impl ErrorSummary {
    pub fn of(values: &[f64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let q = |p| {
            mantra_types::quantile::quantile_sorted(
                &sorted,
                p,
                mantra_types::quantile::QuantileType::Type7,
            )
            .unwrap()
        };
        Some(Self {
            count: values.len(),
            mean: values.iter().sum::<f64>() / values.len() as f64,
            median: q(0.5),
            p95: q(0.95),
            max: *sorted.last().unwrap(),
        })
    }
}

/// One surface kind's fidelity block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurfaceFit {
    pub kind: SurfaceKind,
    pub tuning: Vec<TuningRow>,
    /// The chosen row of `tuning` (lowest error; the first in grid order on a tie).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    pub subjects_with_surface: usize,
    /// Subjects with an unusable training row, each fitted on its own usable rows.
    pub subjects_fitted_alone: usize,
    /// Absolute and relative errors at the diagnostic points, every subject's usable rows pooled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_absolute: Option<ErrorSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_relative: Option<ErrorSummary>,
    /// Each subject's mean absolute diagnostic error, summarized over subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_mean_absolute: Option<ErrorSummary>,
    /// `|surface - bank|` at the anchor, over subjects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_reproduction: Option<ErrorSummary>,
    /// The diagnostic points' certificate verdicts, over every subject.
    pub diagnostic_support: BTreeMap<String, usize>,
}

/// `mantra postre surface`'s report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SurfaceReport {
    pub schema_version: String,
    pub maturity: String,
    pub bank_digest: String,
    pub request: SurfaceRequest,
    pub median_pairwise_distance: f64,
    pub median_radius: f64,
    pub primary: SurfaceFit,
    pub comparators: Vec<SurfaceFit>,
}

fn chosen_row(tuning: &[TuningRow]) -> Option<usize> {
    tuning
        .iter()
        .enumerate()
        .filter_map(|(k, row)| row.rmse.map(|rmse| (k, rmse)))
        .fold(None, |best: Option<(usize, f64)>, (k, rmse)| match best {
            Some((_, b)) if b <= rmse => best,
            _ => Some((k, rmse)),
        })
        .map(|(k, _)| k)
}

/// Surfaces of `kind` whose width and ridge are tuned on `subjects` only (a fold's training
/// subjects): every subject's surface still reads only its own bank rows.
pub fn tuned_surfaces(
    bank: &SurfaceBank,
    kind: SurfaceKind,
    request: &SurfaceRequest,
    subjects: Option<&[usize]>,
    threads: Option<usize>,
) -> Result<Surfaces> {
    let geometry = Geometry::of(bank)?;
    let tuning = tune(bank, &geometry, kind, request, subjects, threads)?;
    let k = chosen_row(&tuning).ok_or_else(|| {
        let complete = complete_subjects(bank, &geometry.training)
            .into_iter()
            .filter(|i| subjects.is_none_or(|s| s.contains(i)))
            .count();
        let reasons: BTreeSet<String> = tuning.iter().filter_map(|r| r.failure.clone()).collect();
        MantraError::Numerical(format!(
            "no tuning candidate of the surface could be scored: {complete} subjects have every \
             training row usable (tuning reads only those){}",
            if reasons.is_empty() {
                String::new()
            } else {
                format!("; {reasons:?}")
            }
        ))
    })?;
    realize(bank, kind, tuning[k].scale, tuning[k].ridge, threads)
}

fn fit_kind(
    bank: &SurfaceBank,
    kind: SurfaceKind,
    request: &SurfaceRequest,
    threads: Option<usize>,
) -> Result<(SurfaceFit, Option<Surfaces>)> {
    let geometry = Geometry::of(bank)?;
    let tuning = tune(bank, &geometry, kind, request, None, threads)?;
    let chosen = chosen_row(&tuning);
    let mut fit = SurfaceFit {
        kind,
        tuning: tuning.clone(),
        chosen,
        failure: None,
        subjects_with_surface: 0,
        subjects_fitted_alone: 0,
        diagnostic_absolute: None,
        diagnostic_relative: None,
        subject_mean_absolute: None,
        anchor_reproduction: None,
        diagnostic_support: BTreeMap::new(),
    };
    let Some(k) = chosen else {
        fit.failure = Some("no tuning candidate could be scored".into());
        return Ok((fit, None));
    };
    let surfaces = match realize(bank, kind, tuning[k].scale, tuning[k].ridge, threads) {
        Ok(s) => s,
        Err(error) => {
            fit.failure = Some(error.to_string());
            return Ok((fit, None));
        }
    };
    let n = bank.subjects.len();
    fit.subjects_with_surface = (0..n).filter(|&i| surfaces.has(i)).count();
    fit.subjects_fitted_alone = n - complete_subjects(bank, &geometry.training).len();
    let mut absolute = Vec::new();
    let mut relative = Vec::new();
    let mut per_subject = Vec::new();
    for i in 0..n {
        let mut own = Vec::new();
        for &id in &geometry.diagnostic {
            if !usable(bank, id, i) {
                continue;
            }
            let Some(value) = surfaces.value(i, &bank.points[id].coordinates) else {
                continue;
            };
            let truth = bank.points[id].nll[i].unwrap();
            let error = (value - truth).abs();
            absolute.push(error);
            relative.push(error / truth.abs().max(1.0));
            own.push(error);
        }
        if !own.is_empty() {
            per_subject.push(own.iter().sum::<f64>() / own.len() as f64);
        }
    }
    fit.diagnostic_absolute = ErrorSummary::of(&absolute);
    fit.diagnostic_relative = ErrorSummary::of(&relative);
    fit.subject_mean_absolute = ErrorSummary::of(&per_subject);
    let anchor = &bank.points[0];
    let reproduction: Vec<f64> = (0..n)
        .filter_map(|i| Some((surfaces.value(i, &anchor.coordinates)? - anchor.nll[i]?).abs()))
        .collect();
    fit.anchor_reproduction = ErrorSummary::of(&reproduction);
    let support = Support::of(bank, &surfaces, &request.support)?;
    for i in 0..n {
        for &id in &geometry.diagnostic {
            let record = support.certify(&surfaces, i, &bank.points[id].coordinates);
            let key = serde_json::to_value(record.verdict)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            *fit.diagnostic_support.entry(key).or_insert(0) += 1;
        }
    }
    Ok((fit, Some(surfaces)))
}

/// Fits the request's surfaces to a bank and reports their tuning and fidelity.
pub fn fit_surfaces(
    bank: &SurfaceBank,
    request: &SurfaceRequest,
    threads: Option<usize>,
) -> Result<(SurfaceReport, Option<Surfaces>)> {
    request.validate()?;
    let digest = bank
        .digest
        .clone()
        .ok_or_else(|| MantraError::Validation("the bank has no digest".into()))?;
    if bank.digest.as_deref() != Some(crate::bank::bank_digest(bank)?.as_str()) {
        return Err(MantraError::Validation(
            "the bank's digest does not match its content (`mantra postre check`)".into(),
        ));
    }
    let geometry = Geometry::of(bank)?;
    let (distance, radius) = scales(&geometry);
    let (primary, surfaces) = fit_kind(bank, request.primary, request, threads)?;
    let mut comparators = Vec::new();
    for kind in &request.comparators {
        comparators.push(fit_kind(bank, *kind, request, threads)?.0);
    }
    Ok((
        SurfaceReport {
            schema_version: POSTRE_SURFACE_REPORT_SCHEMA.into(),
            maturity: crate::MATURITY.into(),
            bank_digest: digest,
            request: request.clone(),
            median_pairwise_distance: distance,
            median_radius: radius,
            primary,
            comparators,
        },
        surfaces,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trend_derivatives_are_those_of_the_trend() {
        let x = [0.3, -1.2, 0.7];
        let (g, h) = trend_derivatives(&x);
        let t = trend(&x);
        let step = 1e-6;
        for a in 0..3 {
            let mut up = x;
            up[a] += step;
            let mut down = x;
            down[a] -= step;
            let (tu, td) = (trend(&up), trend(&down));
            for k in 0..t.len() {
                let fd = (tu[k] - td[k]) / (2.0 * step);
                assert!((fd - g[k][a]).abs() < 1e-8);
                let (gu, _) = trend_derivatives(&up);
                let (gd, _) = trend_derivatives(&down);
                for b in 0..3 {
                    let fd2 = (gu[k][b] - gd[k][b]) / (2.0 * step);
                    assert!((fd2 - h[k][a][b]).abs() < 1e-6);
                }
            }
        }
    }
}
