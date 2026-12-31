//! Fisher-radial audit (issue #65, stage 4): where along a ray of unit Fisher norm the declared
//! metric stops describing the actual `LaplaceContinuous` surface.
//!
//! Planning only decides *where* to evaluate (and records a typed failure for a point the curve
//! cannot reach); the objective values come from the same evaluation path as every other design,
//! so failures stay in the denominators and the profile machinery applies unchanged.

use crate::report::*;
use crate::request::*;
use mantra_model::chart_coordinate::{ChartCoordinate, ChartLaw};
use mantra_model::ParameterDomain;
use mantra_types::math;
use nalgebra::{DMatrix, DVector};

pub(crate) type MetricFn<'a> = dyn Fn(&[f64]) -> Result<Vec<Vec<f64>>, String> + Sync + 'a;

pub(crate) struct RayPoint {
    pub tag: RadialTag,
    pub axis_values: Vec<f64>,
    pub failure: Option<String>,
}

pub(crate) struct RadialPlan {
    pub points: Vec<RayPoint>,
    pub labels: Vec<String>,
    pub vectors: Vec<Vec<f64>>,
    pub metric: Vec<Vec<f64>>,
    pub held_block: Option<Vec<Vec<f64>>>,
    pub max_drift: Option<f64>,
}

fn to_rows(m: &DMatrix<f64>) -> Vec<Vec<f64>> {
    (0..m.nrows())
        .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect())
        .collect()
}

fn sub_block(full: &[Vec<f64>], idx: &[usize]) -> Result<DMatrix<f64>, String> {
    let n = full.len();
    if idx.iter().any(|&i| i >= n) || full.iter().any(|r| r.len() != n) {
        return Err(format!(
            "metric is {n}x{n} but an axis index is out of range"
        ));
    }
    Ok(DMatrix::from_fn(idx.len(), idx.len(), |a, b| {
        0.5 * (full[idx[a]][idx[b]] + full[idx[b]][idx[a]])
    }))
}

/// The metric the radii are measured in: the axes' sub-block when the other coordinates are held,
/// and its Schur complement `G_AA - G_AB G_BB^-1 G_BA` when they are profiled (the curvature of the
/// profiled surface at a stationary profile).
fn restricted(
    full: &[Vec<f64>],
    idx: &[usize],
    profiled: bool,
) -> Result<(DMatrix<f64>, DMatrix<f64>), String> {
    let block = sub_block(full, idx)?;
    if !profiled {
        return Ok((block.clone(), block));
    }
    if idx.len() == full.len() {
        return Ok((block.clone(), block));
    }
    let reduced = mantra_information::efficient_information::efficient_information(full, idx)
        .map_err(|_| {
            "the nuisance block of the metric is not positive definite; no Schur complement"
                .to_string()
        })?;
    let k = idx.len();
    let schur = DMatrix::from_fn(k, k, |a, b| reduced.schur[a][b]);
    Ok((schur, block))
}

fn directions(
    kind: RadialDirections,
    g: &DMatrix<f64>,
    coordinates: &[String],
) -> Result<(Vec<String>, Vec<Vec<f64>>), String> {
    let d = g.nrows();
    let mut labels = Vec::new();
    let mut vectors = Vec::new();
    match kind {
        RadialDirections::CoordinateAxes => {
            for i in 0..d {
                if g[(i, i)] <= 0.0 {
                    return Err(format!(
                        "metric diagonal for {:?} is not positive",
                        coordinates[i]
                    ));
                }
                let mut v = vec![0.0; d];
                v[i] = 1.0 / g[(i, i)].sqrt();
                labels.push(coordinates[i].clone());
                vectors.push(v);
            }
        }
        RadialDirections::MetricEigenvectors => {
            // Descending values, `vectors[k]` the unit eigenvector of `values[k]`.
            let eig = mantra_engine::dense::eigen(g).map_err(|e| e.to_string())?;
            for (rank, k) in (0..d).enumerate() {
                let lambda = eig.values[k];
                if lambda <= 0.0 {
                    return Err("the restricted metric is not positive definite".into());
                }
                let u = &eig.vectors[k];
                // Fix the sign so the largest component is positive: a label, not a choice.
                let big = (0..d)
                    .max_by(|&a, &b| u[a].abs().total_cmp(&u[b].abs()))
                    .unwrap_or(0);
                let flip = if u[big] < 0.0 { -1.0 } else { 1.0 };
                labels.push(format!("eigen_{rank}"));
                vectors.push(u.iter().map(|x| flip * x / lambda.sqrt()).collect());
            }
        }
    }
    Ok((labels, vectors))
}

struct Geodesic<'a> {
    metric: &'a MetricFn<'a>,
    anchor: &'a [f64],
    idx: &'a [usize],
    step: f64,
}

impl Geodesic<'_> {
    fn g(&self, x: &[f64]) -> Result<DMatrix<f64>, String> {
        let mut c = self.anchor.to_vec();
        for (k, &i) in self.idx.iter().enumerate() {
            c[i] = x[k];
        }
        sub_block(&(self.metric)(&c)?, self.idx)
    }

    /// `w'' = -g^-1 a`, `a_l = sum_i w_i (d_i g w)_l - 1/2 w^T (d_l g) w`.
    fn acceleration(&self, x: &[f64], w: &[f64]) -> Result<Vec<f64>, String> {
        let d = x.len();
        let g = self.g(x)?;
        let wv = DVector::from_row_slice(w);
        let mut dg = Vec::with_capacity(d);
        for m in 0..d {
            let (mut up, mut dn) = (x.to_vec(), x.to_vec());
            up[m] += self.step;
            dn[m] -= self.step;
            dg.push((self.g(&up)? - self.g(&dn)?) / (2.0 * self.step));
        }
        let mut a = DVector::zeros(d);
        for (l, a_l) in a.iter_mut().enumerate() {
            let mut value = 0.0;
            for i in 0..d {
                value += w[i] * (&dg[i] * &wv)[l];
            }
            *a_l = value - 0.5 * (wv.transpose() * &dg[l] * &wv)[(0, 0)];
        }
        let chol = mantra_engine::dense::Factor::of(&g)
            .ok_or("metric is not positive definite along the geodesic")?;
        Ok(
            (-chol.solve(&DMatrix::from_column_slice(a.len(), 1, a.as_slice())))
                .iter()
                .copied()
                .collect(),
        )
    }

    fn rk4(&self, x: &[f64], w: &[f64], h: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
        let add = |a: &[f64], b: &[f64], s: f64| -> Vec<f64> {
            a.iter().zip(b).map(|(a, b)| a + s * b).collect()
        };
        let k1w = self.acceleration(x, w)?;
        let k1x = w.to_vec();
        let x2 = add(x, &k1x, h / 2.0);
        let w2 = add(w, &k1w, h / 2.0);
        let k2w = self.acceleration(&x2, &w2)?;
        let k2x = w2.clone();
        let x3 = add(x, &k2x, h / 2.0);
        let w3 = add(w, &k2w, h / 2.0);
        let k3w = self.acceleration(&x3, &w3)?;
        let k3x = w3.clone();
        let x4 = add(x, &k3x, h);
        let w4 = add(w, &k3w, h);
        let k4w = self.acceleration(&x4, &w4)?;
        let k4x = w4;
        let xn = (0..x.len())
            .map(|i| x[i] + h / 6.0 * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]))
            .collect();
        let wn = (0..x.len())
            .map(|i| w[i] + h / 6.0 * (k1w[i] + 2.0 * k2w[i] + 2.0 * k3w[i] + k4w[i]))
            .collect();
        Ok((xn, wn))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    radii: &[f64],
    kind: RadialDirections,
    curve: RadialCurve,
    profiled: bool,
    coordinates: &[String],
    idx: &[usize],
    chart: &[ChartCoordinate],
    anchor: &[f64],
    metric: &MetricFn<'_>,
) -> Result<RadialPlan, String> {
    let full = metric(anchor).map_err(|e| format!("metric at the anchor failed: {e}"))?;
    let (g, block) = restricted(&full, idx, profiled)?;
    let (labels, vectors) = directions(kind, &g, coordinates)?;
    let x0: Vec<f64> = idx.iter().map(|&i| anchor[i]).collect();
    let is_log: Vec<bool> = idx
        .iter()
        .map(|&i| chart[i].law == ChartLaw::Domain(ParameterDomain::Positive))
        .collect();
    let mut points = vec![RayPoint {
        tag: RadialTag {
            direction: None,
            sign: 0,
            radius: 0.0,
        },
        axis_values: x0.clone(),
        failure: None,
    }];
    let mut max_drift: Option<f64> = None;
    for (dir, v) in vectors.iter().enumerate() {
        for sign in [1i8, -1] {
            let s = f64::from(sign);
            let mut geo_state = (x0.clone(), v.iter().map(|c| s * c).collect::<Vec<f64>>());
            let mut dead: Option<String> = None;
            let mut previous = 0.0;
            for &r in radii {
                let tag = RadialTag {
                    direction: Some(dir),
                    sign,
                    radius: r,
                };
                let (axis_values, failure) = match curve {
                    RadialCurve::ChartRay => {
                        (x0.iter().zip(v).map(|(x, c)| x + s * r * c).collect(), None)
                    }
                    RadialCurve::NaturalRay => {
                        let mut out = Vec::with_capacity(x0.len());
                        let mut failure = None;
                        for (k, (x, c)) in x0.iter().zip(v).enumerate() {
                            if is_log[k] {
                                let factor = 1.0 + s * r * c;
                                if factor > 0.0 {
                                    out.push(x + math::ln(factor));
                                } else {
                                    out.push(*x);
                                    failure = Some(format!(
                                        "natural-scale ray leaves the positive domain of {:?} (1 + s r v = {factor:.4})",
                                        coordinates[k]
                                    ));
                                }
                            } else {
                                out.push(x + s * r * c);
                            }
                        }
                        (out, failure)
                    }
                    RadialCurve::Geodesic {
                        steps_per_interval,
                        metric_step,
                    } => {
                        if dead.is_none() {
                            let geo = Geodesic {
                                metric,
                                anchor,
                                idx,
                                step: metric_step,
                            };
                            let h = (r - previous) / steps_per_interval as f64;
                            for _ in 0..steps_per_interval {
                                match geo.rk4(&geo_state.0, &geo_state.1, h) {
                                    Ok(next) => geo_state = next,
                                    Err(e) => {
                                        dead = Some(format!(
                                            "geodesic integration failed before radius {r}: {e}"
                                        ));
                                        break;
                                    }
                                }
                            }
                            if dead.is_none() {
                                match geo.g(&geo_state.0) {
                                    Ok(gm) => {
                                        let w = DVector::from_row_slice(&geo_state.1);
                                        let drift = ((w.transpose() * gm * &w)[(0, 0)] - 1.0).abs();
                                        max_drift = Some(max_drift.map_or(drift, |m| m.max(drift)));
                                    }
                                    Err(e) => {
                                        dead = Some(format!("metric failed at radius {r}: {e}"))
                                    }
                                }
                            }
                        }
                        (geo_state.0.clone(), dead.clone())
                    }
                };
                previous = r;
                points.push(RayPoint {
                    tag,
                    axis_values,
                    failure,
                });
            }
        }
    }
    Ok(RadialPlan {
        points,
        labels,
        vectors,
        metric: to_rows(&g),
        held_block: profiled.then(|| to_rows(&block)),
        max_drift,
    })
}

pub(crate) struct AuditInput<'a> {
    pub evaluand: &'a str,
    pub curve_label: String,
    pub metric_description: String,
    pub coordinates: Vec<String>,
    pub radii: &'a [f64],
    pub plan_labels: Vec<String>,
    pub plan_vectors: Vec<Vec<f64>>,
    pub plan_metric: Vec<Vec<f64>>,
    pub plan_block: Option<Vec<Vec<f64>>>,
    pub max_drift: Option<f64>,
}

pub(crate) fn audit(input: AuditInput<'_>, points: &[PointRecord]) -> FisherRadialAuditResult {
    let value = |tag_dir: Option<usize>, sign: i8, k: usize| -> Option<(f64, bool)> {
        points
            .iter()
            .find(|p| {
                p.radial.as_ref().is_some_and(|t| {
                    t.direction == tag_dir
                        && t.sign == sign
                        && (tag_dir.is_none() || t.radius == input.radii[k])
                })
            })
            .map(|p| (p.value.unwrap_or(f64::NAN), p.value.is_some()))
    };
    let center = points
        .iter()
        .find(|p| p.radial.as_ref().is_some_and(|t| t.direction.is_none()));
    let f0 = center.and_then(|p| p.value);
    let at = |dir: usize, sign: i8, k: usize| -> Option<f64> {
        value(Some(dir), sign, k).and_then(|(v, ok)| ok.then_some(v))
    };
    let mut directions = Vec::new();
    for (dir, (label, vector)) in input
        .plan_labels
        .iter()
        .zip(&input.plan_vectors)
        .enumerate()
    {
        let mut entries = Vec::new();
        let (mut fail_plus, mut fail_minus) = (None, None);
        for (k, &r) in input.radii.iter().enumerate() {
            let (fp, fm) = (at(dir, 1, k), at(dir, -1, k));
            if fp.is_none() && fail_plus.is_none() {
                fail_plus = Some(r);
            }
            if fm.is_none() && fail_minus.is_none() {
                fail_minus = Some(r);
            }
            let q = |f: Option<f64>| match (f, f0) {
                (Some(f), Some(f0)) => Some(2.0 * (f - f0) / (r * r)),
                _ => None,
            };
            let even = match (fp, fm, f0) {
                (Some(a), Some(b), Some(f0)) => Some(a + b - 2.0 * f0),
                _ => None,
            };
            entries.push(RadialEntry {
                radius: r,
                f_plus: fp,
                f_minus: fm,
                q_plus: q(fp),
                q_minus: q(fm),
                q_even: even.map(|e| e / (r * r)),
                odd_slope: fp.zip(fm).map(|(a, b)| (a - b) / (2.0 * r)),
                odd_to_even: fp
                    .zip(fm)
                    .zip(even)
                    .and_then(|((a, b), e)| (e > 0.0).then_some((a - b) / e)),
            });
        }
        directions.push(RadialDirectionResult {
            label: label.clone(),
            vector: vector.clone(),
            entries,
            first_failure_radius_plus: fail_plus,
            first_failure_radius_minus: fail_minus,
        });
    }
    FisherRadialAuditResult {
        evaluand: input.evaluand.to_string(),
        metric: input.metric_description,
        curve: input.curve_label,
        coordinates: input.coordinates,
        metric_matrix: input.plan_metric,
        held_block_matrix: input.plan_block,
        center_nll: f0,
        center_failure: center.and_then(|p| p.failure.clone()),
        directions,
        geodesic_max_norm_drift: input.max_drift,
    }
}
