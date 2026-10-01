use crate::minimize::{minimize, MinimizeSettings};
use crate::report::*;
use crate::request::*;
use mantra_data::SegmentedPopulation;
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use sha2::{Digest, Sha256};

pub struct Exploration {
    pub report: ExplorationReport,
    pub points: Vec<PointRecord>,
}

/// Everything the grid engine needs about a surface, independent of what produces it. The
/// population path builds one from a `PopulationMetricField`; analytical fixtures build one from
/// closures, so tests exercise the production grid/profile/summary code against exact answers.
type Scalar<'a> = dyn Fn(&[f64]) -> Result<f64, String> + Sync + 'a;
type Vector<'a> = dyn Fn(&[f64]) -> Result<Vec<f64>, String> + Sync + 'a;

pub struct SurfaceContext<'a> {
    pub anchor_kind: String,
    pub coordinate_labels: Vec<String>,
    pub natural_parameter_names: Vec<String>,
    pub anchor: Vec<f64>,
    pub charts: Vec<String>,
    pub evaluand_description: String,
    pub random_effect_treatment: String,
    pub objective: &'a Scalar<'a>,
    pub natural: &'a Vector<'a>,
}

pub fn run_exploration(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &ExplorationRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
) -> Result<Exploration, String> {
    let field = PopulationMetricField::new(
        plan,
        population,
        policy,
        ExperimentalMetricKind::ExpectedBlockProduct,
        1e-5,
        0.0,
    )
    .map_err(|e| e.to_string())?;
    let labels = field.parameter_names().map_err(|e| e.to_string())?;
    let anchor = field.coordinates().map_err(|e| e.to_string())?;
    let descriptors = field
        .natural_parameter_descriptors()
        .map_err(|e| e.to_string())?;
    let objective = |c: &[f64]| field.laplace_nll_at(c).map_err(|e| e.to_string());
    let natural = |c: &[f64]| {
        field
            .parameter_point_at(c)
            .map(|p| p.natural_values)
            .map_err(|e| e.to_string())
    };
    let charts = labels.iter().map(|l| chart_of_label(l)).collect();
    let context = SurfaceContext {
        anchor_kind: match request.anchor {
            AnchorSpec::Model => "model".into(),
            AnchorSpec::FitReport => "fit_report".into(),
        },
        coordinate_labels: labels,
        natural_parameter_names: descriptors.into_iter().map(|d| d.parameter).collect(),
        anchor,
        charts,
        evaluand_description:
            "observed-data LaplaceContinuous population negative log likelihood; \
             subject conditional modes re-solved for every point under the runtime policy"
                .into(),
        random_effect_treatment: "conditional eta modes solved per subject at each candidate \
             (no reuse of anchor modes); Laplace log-determinant included exactly"
            .into(),
        objective: &objective,
        natural: &natural,
    };
    explore_surface(request, &context, lineage)
}

fn chart_of_label(label: &str) -> String {
    if label.starts_with("log_") {
        "log_positive".into()
    } else if label.starts_with("omega_log_cholesky") {
        "spd_log_cholesky".into()
    } else if label.starts_with("mixture_weight_phi") {
        "simplex_alr".into()
    } else {
        "declared_domain_chart".into()
    }
}

pub fn explore_surface(
    request: &ExplorationRequest,
    ctx: &SurfaceContext<'_>,
    lineage: Lineage,
) -> Result<Exploration, String> {
    request.validate()?;
    let DesignSpec::TensorGrid {
        points_per_axis, ..
    } = request.design;
    let mut axes = Vec::new();
    for spec in &request.axes {
        let index = ctx
            .coordinate_labels
            .iter()
            .position(|l| l == &spec.coordinate)
            .ok_or_else(|| {
                format!(
                    "axis coordinate {:?} is not a model chart coordinate; available: {:?}",
                    spec.coordinate, ctx.coordinate_labels
                )
            })?;
        let anchor_value = ctx.anchor[index];
        let (min, max) = match spec.range {
            AxisRange::ChartOffsetFromAnchor { min, max } => {
                (anchor_value + min, anchor_value + max)
            }
            AxisRange::ChartAbsolute { min, max } => (min, max),
        };
        let values = (0..points_per_axis)
            .map(|k| min + (max - min) * k as f64 / (points_per_axis - 1) as f64)
            .collect();
        axes.push(ResolvedAxis {
            coordinate: spec.coordinate.clone(),
            coordinate_index: index,
            chart: ctx.charts[index].clone(),
            anchor_value,
            min,
            max,
            values,
        });
    }
    if axes.len() == 2 && axes[0].coordinate_index == axes[1].coordinate_index {
        return Err("axes must name distinct coordinates".into());
    }
    let profile = match &request.nuisance_treatment {
        NuisanceTreatment::HeldAtAnchor => None,
        NuisanceTreatment::Profiled { profile } => Some(profile.clone()),
    };

    let total: usize = points_per_axis.pow(axes.len() as u32);
    let mut points: Vec<PointRecord> = Vec::with_capacity(total);
    let mut warm: Option<Vec<f64>> = None;
    for point_id in 0..total {
        // Row-major, last axis fastest: a stable id -> grid index map.
        let mut rem = point_id;
        let mut grid_index = vec![0; axes.len()];
        for a in (0..axes.len()).rev() {
            grid_index[a] = rem % points_per_axis;
            rem /= points_per_axis;
        }
        let axis_values: Vec<f64> = grid_index
            .iter()
            .zip(&axes)
            .map(|(&k, axis)| axis.values[k])
            .collect();
        let mut start = match (&profile, &warm) {
            (Some(p), Some(w)) if p.warm_start => w.clone(),
            _ => ctx.anchor.clone(),
        };
        for (axis, value) in axes.iter().zip(&axis_values) {
            start[axis.coordinate_index] = *value;
        }
        let outcome = match &profile {
            None => (ctx.objective)(&start).map(|value| (start.clone(), value, 0.0, 0, 1, true)),
            Some(p) => {
                let mut free = vec![true; start.len()];
                for axis in &axes {
                    free[axis.coordinate_index] = false;
                }
                minimize(
                    ctx.objective,
                    &start,
                    &free,
                    &MinimizeSettings {
                        max_iterations: p.max_iterations,
                        gradient_tolerance: p.gradient_tolerance,
                        finite_difference_step: p.finite_difference_step,
                    },
                )
                .map(|r| {
                    (
                        r.x,
                        r.value,
                        r.gradient_max_norm,
                        r.iterations,
                        r.evaluations,
                        r.converged,
                    )
                })
            }
        };
        let record = match outcome {
            Ok((x, value, gnorm, iterations, evaluations, converged)) => {
                warm = Some(x.clone());
                PointRecord {
                    point_id,
                    grid_index,
                    axis_values,
                    status: if converged {
                        PointStatus::Evaluated
                    } else {
                        PointStatus::ProfileNotConverged
                    },
                    nll: Some(value),
                    natural_values: (ctx.natural)(&x).ok(),
                    coordinates: Some(x),
                    gradient_max_norm: profile.as_ref().map(|_| gnorm),
                    iterations,
                    evaluations,
                    failure: None,
                }
            }
            Err(failure) => PointRecord {
                point_id,
                grid_index,
                axis_values,
                status: PointStatus::EvaluationFailed,
                nll: None,
                coordinates: None,
                natural_values: None,
                gradient_max_norm: None,
                iterations: 0,
                evaluations: 0,
                failure: Some(failure),
            },
        };
        points.push(record);
    }

    let failed = points
        .iter()
        .filter(|p| p.status == PointStatus::EvaluationFailed)
        .count();
    let denominators = Denominators {
        requested: total,
        attempted: points.len(),
        successful: points.len() - failed,
        failed,
        profile_not_converged: points
            .iter()
            .filter(|p| p.status == PointStatus::ProfileNotConverged)
            .count(),
    };

    let (anchor_nll, anchor_failure) = match (ctx.objective)(&ctx.anchor) {
        Ok(v) => (Some(v), None),
        Err(e) => (None, Some(e)),
    };
    let mut summaries = Vec::new();
    for spec in &request.summaries {
        let SummarySpec::ProfileConfidenceSet { evaluand, level } = spec;
        summaries.push(confidence_set(
            evaluand, *level, &axes, &points, anchor_nll,
        )?);
    }

    let ndjson = point_table_ndjson(&points)?;
    let report = ExplorationReport {
        schema_version: SURFACE_EXPLORATION_REPORT_SCHEMA.into(),
        lineage,
        anchor: AnchorRecord {
            kind: ctx.anchor_kind.clone(),
            coordinates: ctx.anchor.clone(),
            natural_values: (ctx.natural)(&ctx.anchor).unwrap_or_default(),
            nll: anchor_nll,
            failure: anchor_failure,
        },
        coordinate_labels: ctx.coordinate_labels.clone(),
        natural_parameter_names: ctx.natural_parameter_names.clone(),
        axes,
        nuisance_treatment: match &request.nuisance_treatment {
            NuisanceTreatment::HeldAtAnchor => "held_at_anchor".into(),
            NuisanceTreatment::Profiled { .. } => "profiled".into(),
        },
        random_effect_treatment: ctx.random_effect_treatment.clone(),
        evaluands: request
            .evaluands
            .iter()
            .map(|e| EvaluandRecord {
                id: e.id.clone(),
                kind: "laplace_continuous_observed_nll".into(),
                description: ctx.evaluand_description.clone(),
            })
            .collect(),
        design: format!("tensor_grid:{points_per_axis}_per_axis"),
        denominators,
        summaries,
        point_table: PointTableRecord {
            filename: "points.ndjson".into(),
            point_schema: POINT_TABLE_SCHEMA.into(),
            rows: points.len(),
            sha256: format!("{:x}", Sha256::digest(ndjson.as_bytes())),
        },
    };
    Ok(Exploration { report, points })
}

pub fn point_table_ndjson(points: &[PointRecord]) -> Result<String, String> {
    let mut out = String::new();
    for p in points {
        out.push_str(&serde_json::to_string(p).map_err(|e| e.to_string())?);
        out.push('\n');
    }
    Ok(out)
}

fn confidence_set(
    evaluand: &str,
    level: f64,
    axes: &[ResolvedAxis],
    points: &[PointRecord],
    anchor_nll: Option<f64>,
) -> Result<SummaryResult, String> {
    let df = axes.len();
    let threshold = 0.5 * chi_square_quantile(level, df)?;
    let grid_min = points
        .iter()
        .filter_map(|p| p.nll)
        .fold(f64::INFINITY, f64::min);
    if !grid_min.is_finite() {
        return Err("no successful point: the confidence set is undefined".into());
    }
    let (reference_minimum, source) = match anchor_nll {
        Some(a) if a < grid_min => (a, "anchor_objective"),
        _ => (grid_min, "grid_minimum"),
    };
    let evaluated: Vec<&PointRecord> = points.iter().filter(|p| p.nll.is_some()).collect();
    let in_set = |p: &PointRecord| p.nll.is_some_and(|v| v - reference_minimum <= threshold);
    let points_in_set = evaluated.iter().filter(|p| in_set(p)).count();
    let (mut lower, mut upper, mut lo_end, mut hi_end) = (None, None, None, None);
    if df == 1 {
        let xs: Vec<(f64, Option<f64>)> =
            points.iter().map(|p| (p.axis_values[0], p.nll)).collect();
        let argmin = xs
            .iter()
            .enumerate()
            .filter_map(|(i, (_, v))| v.map(|v| (i, v)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .expect("grid min exists");
        let g = |i: usize| xs[i].1.map(|v| v - reference_minimum - threshold);
        let cross = |from: usize, step: isize| -> (Option<f64>, bool) {
            let mut i = from as isize;
            loop {
                let j = i + step;
                if j < 0 || j as usize >= xs.len() {
                    return (None, true);
                }
                let (a, b) = (g(i as usize), g(j as usize));
                if let (Some(a), Some(b)) = (a, b) {
                    if b > 0.0 && a <= 0.0 {
                        let t = a / (a - b);
                        let (xa, xb) = (xs[i as usize].0, xs[j as usize].0);
                        return (Some(xa + t * (xb - xa)), false);
                    }
                }
                i = j;
            }
        };
        let (l, le) = cross(argmin, -1);
        let (u, ue) = cross(argmin, 1);
        lower = l;
        upper = u;
        lo_end = Some(le);
        hi_end = Some(ue);
    }
    Ok(SummaryResult::ProfileConfidenceSet {
        evaluand: evaluand.into(),
        level,
        calibration: "wilks_chi_square".into(),
        degrees_of_freedom: df,
        threshold,
        reference_minimum,
        reference_minimum_source: source.into(),
        points_in_set,
        points_evaluated: evaluated.len(),
        lower_crossing: lower,
        upper_crossing: upper,
        range_ended_before_lower_crossing: lo_end,
        range_ended_before_upper_crossing: hi_end,
    })
}

/// Chi-square quantile for the degrees of freedom stage 1 needs (1 or 2): `df = 2` is exact,
/// `df = 1` is the squared standard-normal quantile.
pub fn chi_square_quantile(level: f64, df: usize) -> Result<f64, String> {
    match df {
        1 => {
            let z = normal_quantile(0.5 + 0.5 * level);
            Ok(z * z)
        }
        2 => Ok(-2.0 * (1.0 - level).ln()),
        _ => Err(format!(
            "chi-square quantile for df = {df} is not implemented"
        )),
    }
}

/// Acklam's rational approximation to the standard-normal quantile (relative error ~1e-9),
/// followed by one Halley step against the exact CDF.
fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let q = p.min(1.0 - p);
    let x = if q < 0.02425 {
        let r = (-2.0 * q.ln()).sqrt();
        let v = (((((C[0] * r + C[1]) * r + C[2]) * r + C[3]) * r + C[4]) * r + C[5])
            / ((((D[0] * r + D[1]) * r + D[2]) * r + D[3]) * r + 1.0);
        if p < 0.5 {
            v
        } else {
            -v
        }
    } else {
        let r = (p - 0.5) * (p - 0.5);
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * (p - 0.5)
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };
    // Halley refinement with erfc-based CDF.
    let e = 0.5 * erfc(-x / std::f64::consts::SQRT_2) - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * (x * x / 2.0).exp();
    x - u / (1.0 + x * u / 2.0)
}

/// erfc via the Numerical-Recipes Chebyshev fit (|relative error| < 1.2e-7); enough for one
/// Halley correction of a 1e-9 starting value.
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}
