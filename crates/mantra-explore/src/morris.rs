//! Morris elementary effects (issue #329, slice 4; docs/surface-exploration.md): the screening
//! design and its summary over the axes' chart box, taken as the unit box.
//!
//! The `trajectory` scheme is Morris's (1991) one-at-a-time path on a `levels`-level grid, in the
//! form of Campolongo, Cariboni and Saltelli (2007): `B* = J x* + (Delta / 2)((2 B G' - J) D* + J)`
//! with a random base point `x*`, directions `D*` and order of the groups `G`, each step moving one
//! group by `Delta = jump / (levels - 1)` from the point before it. The `radial` scheme is
//! Campolongo, Saltelli and Cariboni's (2011): a base point `a` and an auxiliary point `b` that are
//! the two halves of one scrambled Sobol' point, each step moving one axis from `a` to `b`. Each
//! trajectory is drawn on its own keyed stream (the trajectory scheme) or is its own Sobol' index
//! (the radial scheme), so the design does not depend on the threads.

use crate::report::{BootstrapRecord, MorrisFactor, MorrisResult, PointRecord, PointStatus};
use crate::request::{BootstrapSpec, MorrisGroup, MorrisScheme};
use mantra_engine::rng::KeyedRng;
use mantra_engine::sobol::ScrambledSobol;

const TRAJECTORY_PURPOSE: &str = "morris_trajectory";

/// One planned point of a Morris design: its trajectory, its step and its unit-box coordinates.
pub(crate) struct MorrisPoint {
    pub trajectory: usize,
    pub step: usize,
    /// `base`, or `move:<factor>` for the factor the step moves.
    pub role: String,
    pub unit: Vec<f64>,
}

/// The factors: the declared groups, or one per axis, as indices into the axes.
pub(crate) fn factors(axes: &[String], groups: &[MorrisGroup]) -> Vec<(String, Vec<usize>)> {
    if groups.is_empty() {
        return axes
            .iter()
            .enumerate()
            .map(|(i, a)| (a.clone(), vec![i]))
            .collect();
    }
    groups
        .iter()
        .map(|g| {
            (
                g.id.clone(),
                g.axes
                    .iter()
                    .map(|a| axes.iter().position(|b| b == a).expect("validated"))
                    .collect(),
            )
        })
        .collect()
}

/// The design's points, trajectory by trajectory, `factors + 1` each.
pub(crate) fn plan(
    axes: &[String],
    groups: &[MorrisGroup],
    scheme: &MorrisScheme,
    trajectories: usize,
    seed: u64,
) -> Result<Vec<MorrisPoint>, String> {
    let k = axes.len();
    let factors = factors(axes, groups);
    let g = factors.len();
    let mut out = Vec::with_capacity(trajectories * (g + 1));
    match *scheme {
        MorrisScheme::Trajectory { levels, jump } => {
            let delta = jump as f64 / (levels - 1) as f64;
            let base_levels = levels - jump;
            for r in 0..trajectories {
                let mut rng = KeyedRng::new(seed, None, r, "", TRAJECTORY_PURPOSE);
                let base: Vec<f64> = (0..k)
                    .map(|_| {
                        let level = ((rng.sample_uniform() * base_levels as f64) as usize)
                            .min(base_levels - 1);
                        level as f64 / (levels - 1) as f64
                    })
                    .collect();
                let direction: Vec<f64> = (0..k)
                    .map(|_| {
                        if rng.sample_uniform() < 0.5 {
                            -1.0
                        } else {
                            1.0
                        }
                    })
                    .collect();
                // A uniformly random order of the factors (Fisher-Yates).
                let mut order: Vec<usize> = (0..g).collect();
                for i in (1..g).rev() {
                    let j = ((rng.sample_uniform() * (i + 1) as f64) as usize).min(i);
                    order.swap(i, j);
                }
                let mut position = vec![0; g];
                for (p, f) in order.iter().enumerate() {
                    position[*f] = p;
                }
                for step in 0..=g {
                    let mut unit = vec![0.0; k];
                    for (f, (_, members)) in factors.iter().enumerate() {
                        let moved = if position[f] < step { 1.0 } else { 0.0 };
                        for &i in members {
                            unit[i] =
                                base[i] + 0.5 * delta * ((2.0 * moved - 1.0) * direction[i] + 1.0);
                        }
                    }
                    out.push(MorrisPoint {
                        trajectory: r,
                        step,
                        role: match step {
                            0 => "base".into(),
                            s => format!("move:{}", factors[order[s - 1]].0),
                        },
                        unit,
                    });
                }
            }
        }
        MorrisScheme::Radial => {
            let sequence = ScrambledSobol::new(2 * k, seed, 0, true)?;
            for r in 0..trajectories {
                let u = sequence.point(r as u64);
                let (a, b) = u.split_at(k);
                out.push(MorrisPoint {
                    trajectory: r,
                    step: 0,
                    role: "base".into(),
                    unit: a.to_vec(),
                });
                for (f, (id, members)) in factors.iter().enumerate() {
                    let mut unit = a.to_vec();
                    for &i in members {
                        unit[i] = b[i];
                    }
                    out.push(MorrisPoint {
                        trajectory: r,
                        step: f + 1,
                        role: format!("move:{id}"),
                        unit,
                    });
                }
            }
        }
    }
    Ok(out)
}

/// One trajectory's elementary effect of each factor, in unit-box units, or `None` where an end
/// of its step failed.
fn effects(
    factors: &[(String, Vec<usize>)],
    scheme: &MorrisScheme,
    trajectory: &[(&PointRecord, &[f64])],
) -> Vec<Option<f64>> {
    let value = |p: &PointRecord| match p.status {
        PointStatus::EvaluationFailed => None,
        _ => p.value,
    };
    let mut out = vec![None; factors.len()];
    for step in 1..trajectory.len() {
        let (point, unit) = trajectory[step];
        let (before, before_unit) = match scheme {
            MorrisScheme::Trajectory { .. } => trajectory[step - 1],
            MorrisScheme::Radial => trajectory[0],
        };
        let role = point.role.as_deref().unwrap_or_default();
        let Some(f) = factors
            .iter()
            .position(|(id, _)| role.strip_prefix("move:") == Some(id))
        else {
            continue;
        };
        let members = &factors[f].1;
        out[f] = match (value(point), value(before)) {
            (Some(after), Some(start)) => {
                if members.len() == 1 {
                    let i = members[0];
                    Some((after - start) / (unit[i] - before_unit[i]))
                } else {
                    // A group's axes move by the same jump in their own directions: only the
                    // size of its effect is defined.
                    let jump = (unit[members[0]] - before_unit[members[0]]).abs();
                    Some((after - start).abs() / jump)
                }
            }
            _ => None,
        };
    }
    out
}

fn statistics(values: &[f64], signed: bool) -> (Option<f64>, Option<f64>, Option<f64>) {
    if values.is_empty() {
        return (None, None, None);
    }
    let n = values.len() as f64;
    let mu_star = values.iter().map(|v| v.abs()).sum::<f64>() / n;
    if !signed {
        return (None, Some(mu_star), None);
    }
    let mu = values.iter().sum::<f64>() / n;
    let sigma = (values.len() > 1)
        .then(|| (values.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / (n - 1.0)).sqrt());
    (Some(mu), Some(mu_star), sigma)
}

/// The `morris_elementary_effects` summary of `points` (the design's, in its order).
#[allow(clippy::too_many_arguments)]
pub(crate) fn summary(
    evaluand: &str,
    axes: &[String],
    chart_ranges: &[[f64; 2]],
    groups: &[MorrisGroup],
    scheme: &MorrisScheme,
    trajectories: usize,
    points: &[PointRecord],
    units: &[Vec<f64>],
    bootstrap: Option<&BootstrapSpec>,
) -> MorrisResult {
    let factors = factors(axes, groups);
    let width = factors.len() + 1;
    let per_trajectory: Vec<Vec<Option<f64>>> = (0..trajectories)
        .map(|r| {
            let rows: Vec<(&PointRecord, &[f64])> = (0..width)
                .map(|s| (&points[r * width + s], units[r * width + s].as_slice()))
                .collect();
            effects(&factors, scheme, &rows)
        })
        .collect();
    let mut result_factors = Vec::with_capacity(factors.len());
    for (f, (id, members)) in factors.iter().enumerate() {
        let signed = members.len() == 1;
        let values: Vec<f64> = per_trajectory.iter().filter_map(|e| e[f]).collect();
        let (mu, mu_star, sigma) = statistics(&values, signed);
        let mut factor = MorrisFactor {
            id: id.clone(),
            axes: members.iter().map(|&i| axes[i].clone()).collect(),
            chart_ranges: members.iter().map(|&i| chart_ranges[i]).collect(),
            effects_total: trajectories,
            effects_evaluated: values.len(),
            effects_failed: trajectories - values.len(),
            mu,
            mu_star,
            sigma,
            mu_interval: None,
            mu_star_interval: None,
            sigma_interval: None,
        };
        if let Some(spec) = bootstrap {
            let mut draws: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for t in 0..spec.resamples {
                let stream = spec.seed ^ ((t as u64) << 20) ^ (f as u64).wrapping_mul(0x9E37_79B9);
                let picked: Vec<f64> =
                    mantra_data::replication::bootstrap_indices(trajectories, stream, trajectories)
                        .into_iter()
                        .filter_map(|r| per_trajectory[r][f])
                        .collect();
                let (m, s, sd) = statistics(&picked, signed);
                for (draw, value) in draws.iter_mut().zip([m, s, sd]) {
                    if let Some(value) = value {
                        draw.push(value);
                    }
                }
            }
            let [m, s, sd] = draws.map(|v| percentile_interval(v, spec.level));
            factor.mu_interval = m;
            factor.mu_star_interval = s;
            factor.sigma_interval = sd;
        }
        result_factors.push(factor);
    }
    MorrisResult {
        evaluand: evaluand.into(),
        scheme: match scheme {
            MorrisScheme::Trajectory { levels, jump } => {
                format!(
                    "trajectory: levels {levels}, jump {jump} (Delta {jump}/{})",
                    levels - 1
                )
            }
            MorrisScheme::Radial => "radial: base and auxiliary points from one scrambled \
                                     Sobol' point"
                .into(),
        },
        measure: "independent_uniform_on_chart_box".into(),
        effect_scale: "per unit of each axis's chart range (the unit box); divide by the range \
                       for an effect per chart unit"
            .into(),
        trajectories,
        selection_conditioning: "each statistic is over the effects whose two points evaluated; \
                                 a failed point fails the effects that read it, counted in \
                                 effects_failed"
            .into(),
        factors: result_factors,
        bootstrap: bootstrap.map(|b| BootstrapRecord {
            resamples: b.resamples,
            seed: b.seed,
            level: b.level,
            method: "percentile bootstrap: trajectories resampled with replacement".into(),
        }),
    }
}

fn percentile_interval(mut values: Vec<f64>, level: f64) -> Option<[f64; 2]> {
    if values.len() < 2 {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let q = |p: f64| {
        mantra_types::quantile::quantile_sorted(
            &values,
            p,
            mantra_types::quantile::QuantileType::Type7,
        )
        .expect("a non-empty sample and a probability in [0, 1]")
    };
    Some([q(0.5 * (1.0 - level)), q(0.5 * (1.0 + level))])
}
