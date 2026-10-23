//! Exact subject allocation from a relaxed one (issue #49): a named rounding of the relaxed
//! weights, an integer exchange search, an exhaustive comparator where the allocations are few, and
//! the relaxation's optimality certificate. Every candidate is re-checked for feasibility and
//! re-evaluated on the actual criterion; nothing is assumed from the relaxation.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::problem::Problem;
use super::request::{AllocationSpec, RoundingPolicy};
use super::space::{DesignPoint, DesignSpace};

/// `n` integer sizes from relaxed weights `w` (summing to one) with per-group floors.
pub(crate) fn round(
    policy: RoundingPolicy,
    weights: &[f64],
    total: usize,
    floors: &[usize],
) -> Vec<usize> {
    let m = weights.len();
    let n = total as f64;
    let mut sizes: Vec<usize> = match policy {
        RoundingPolicy::EfficientRounding => weights
            .iter()
            .map(|w| ((n - 0.5 * m as f64) * w).ceil().max(0.0) as usize)
            .collect(),
        RoundingPolicy::LargestRemainder => {
            weights.iter().map(|w| (n * w).floor() as usize).collect()
        }
    };
    for (s, f) in sizes.iter_mut().zip(floors) {
        *s = (*s).max(*f);
    }
    loop {
        let sum: usize = sizes.iter().sum();
        if sum == total {
            break;
        }
        if sum < total {
            // Add to the group with the smallest n_g / w_g (efficient rounding) or the largest
            // remainder; ties to the lower index.
            let pick = (0..m)
                .filter(|&g| weights[g] > 0.0)
                .min_by(|&a, &b| {
                    let key = |g: usize| match policy {
                        RoundingPolicy::EfficientRounding => sizes[g] as f64 / weights[g],
                        RoundingPolicy::LargestRemainder => -(n * weights[g] - sizes[g] as f64),
                    };
                    key(a).partial_cmp(&key(b)).unwrap().then(a.cmp(&b))
                })
                .unwrap_or(0);
            sizes[pick] += 1;
        } else {
            let pick = (0..m)
                .filter(|&g| sizes[g] > floors[g])
                .max_by(|&a, &b| {
                    let key = |g: usize| (sizes[g] as f64 - 1.0) / weights[g].max(1e-300);
                    key(a).partial_cmp(&key(b)).unwrap().then(b.cmp(&a))
                })
                .expect("a group above its floor");
            sizes[pick] -= 1;
        }
    }
    sizes
}

/// One integer allocation and its criterion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AllocationCandidate {
    pub sizes: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// What the exact allocation came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AllocationReport {
    pub groups: Vec<String>,
    pub total_subjects: usize,
    pub min_sizes: Vec<usize>,
    pub rounding: RoundingPolicy,
    /// The relaxed optimum's weights and sizes `N w_g`, and its criterion: an upper bound on every
    /// exact allocation's at the same times (the relaxation contains them).
    pub relaxed_weights: Vec<f64>,
    pub relaxed_sizes: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxed_value: Option<f64>,
    /// The derivative of the criterion in each relaxed weight at the relaxed optimum. At an optimum
    /// of the simplex it is equal across the groups above their floors and no larger for a group
    /// at its floor (for D-optimality this is the equivalence theorem's
    /// `tr(M^-1 M_g) <= p`, up to a constant); `kkt_spread` is the largest difference among the
    /// groups above their floors.
    pub relaxed_weight_gradient: Vec<f64>,
    pub kkt_spread: f64,
    pub rounded: AllocationCandidate,
    /// The exchange search's path from the rounded allocation (each accepted move).
    pub exchange_path: Vec<AllocationCandidate>,
    pub selected: AllocationCandidate,
    /// `relaxed_value - selected.value` at the relaxed times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relaxation_gap: Option<f64>,
    /// Every allocation, when there are at most the declared limit; its best, and every allocation
    /// within `1e-9 (1 + |best|)` of it (the ties).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exhaustive: Option<ExhaustiveAllocation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExhaustiveAllocation {
    pub count: usize,
    pub best: AllocationCandidate,
    pub ties: Vec<Vec<usize>>,
    /// Whether the exchange search reached the exhaustive best.
    pub exchange_reached_best: bool,
}

fn with_sizes(point: &DesignPoint, sizes: &[usize]) -> DesignPoint {
    let mut out = point.clone();
    for (g, s) in out.groups.iter_mut().zip(sizes) {
        g.size = *s as f64;
    }
    out
}

fn evaluate(
    problem: &Problem<'_>,
    space: &DesignSpace,
    point: &DesignPoint,
    sizes: &[usize],
) -> AllocationCandidate {
    let candidate = with_sizes(point, sizes);
    if let Err(e) = space.check(&candidate, true) {
        return AllocationCandidate {
            sizes: sizes.to_vec(),
            value: None,
            message: Some(e.to_string()),
        };
    }
    let e = problem.evaluate(&candidate, &[], false);
    AllocationCandidate {
        sizes: sizes.to_vec(),
        value: e.value,
        message: e.message,
    }
}

fn better(a: &AllocationCandidate, b: &AllocationCandidate) -> bool {
    match (a.value, b.value) {
        (Some(x), Some(y)) => x > y + 1e-12 * (1.0 + y.abs()),
        (Some(_), None) => true,
        _ => false,
    }
}

/// Every composition of `total` into `m` parts with the floors.
fn compositions(total: usize, floors: &[usize], limit: usize) -> Option<Vec<Vec<usize>>> {
    let m = floors.len();
    let free = total.checked_sub(floors.iter().sum())?;
    // C(free + m - 1, m - 1)
    let mut count: f64 = 1.0;
    for i in 1..m {
        count *= (free + i) as f64 / i as f64;
    }
    if count > limit as f64 {
        return None;
    }
    let mut out = Vec::new();
    let mut current = vec![0usize; m];
    fn walk(
        g: usize,
        left: usize,
        current: &mut Vec<usize>,
        floors: &[usize],
        out: &mut Vec<Vec<usize>>,
    ) {
        if g + 1 == current.len() {
            current[g] = left;
            out.push(current.iter().zip(floors).map(|(c, f)| c + f).collect());
            return;
        }
        for k in 0..=left {
            current[g] = k;
            walk(g + 1, left - k, current, floors, out);
        }
    }
    walk(0, free, &mut current, floors, &mut out);
    Some(out)
}

/// The exact allocation at the relaxed design's times.
pub(crate) fn exact_allocation(
    problem: &Problem<'_>,
    space: &DesignSpace,
    spec: &AllocationSpec,
    relaxed: &DesignPoint,
) -> AllocationReport {
    let total = spec.total_subjects;
    let floors: Vec<usize> = space.groups.iter().map(|g| g.min_size).collect();
    let sizes_relaxed: Vec<f64> = relaxed.groups.iter().map(|g| g.size).collect();
    let weights: Vec<f64> = sizes_relaxed.iter().map(|s| s / total as f64).collect();
    let relaxed_eval = problem.evaluate(relaxed, &[], true);
    let gradient: Vec<f64> = if relaxed_eval.has_gradient && !relaxed_eval.d_sizes.is_empty() {
        relaxed_eval
            .d_sizes
            .iter()
            .map(|d| d * total as f64)
            .collect()
    } else {
        Vec::new()
    };
    let interior: Vec<f64> = gradient
        .iter()
        .zip(&sizes_relaxed)
        .zip(&floors)
        .filter(|((_, s), f)| **s > **f as f64 + 1e-6)
        .map(|((g, _), _)| *g)
        .collect();
    let kkt_spread = interior.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v))
        - interior.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    let rounded_sizes = round(spec.rounding, &weights, total, &floors);
    let rounded = evaluate(problem, space, relaxed, &rounded_sizes);
    let mut selected = rounded.clone();
    let mut path = Vec::new();
    if spec.integer_search.exchange {
        loop {
            let mut best_move: Option<AllocationCandidate> = None;
            let m = selected.sizes.len();
            for from in 0..m {
                for to in 0..m {
                    if from == to || selected.sizes[from] <= floors[from] {
                        continue;
                    }
                    let mut sizes = selected.sizes.clone();
                    sizes[from] -= 1;
                    sizes[to] += 1;
                    let candidate = evaluate(problem, space, relaxed, &sizes);
                    if better(&candidate, best_move.as_ref().unwrap_or(&selected)) {
                        best_move = Some(candidate);
                    }
                }
            }
            match best_move {
                Some(next) if better(&next, &selected) => {
                    path.push(next.clone());
                    selected = next;
                }
                _ => break,
            }
        }
    }
    let exhaustive =
        compositions(total, &floors, spec.integer_search.exhaustive_limit).map(|all| {
            let evaluated: Vec<AllocationCandidate> = all
                .iter()
                .map(|s| evaluate(problem, space, relaxed, s))
                .collect();
            let best = evaluated
                .iter()
                .filter(|c| c.value.is_some())
                .max_by(|a, b| a.value.partial_cmp(&b.value).unwrap())
                .cloned()
                .unwrap_or_else(|| evaluated[0].clone());
            let ties = best.value.map_or(Vec::new(), |b| {
                evaluated
                    .iter()
                    .filter(|c| {
                        c.value
                            .is_some_and(|v| (v - b).abs() <= 1e-9 * (1.0 + b.abs()))
                    })
                    .map(|c| c.sizes.clone())
                    .collect()
            });
            ExhaustiveAllocation {
                count: evaluated.len(),
                exchange_reached_best: ties.contains(&selected.sizes),
                best,
                ties,
            }
        });
    AllocationReport {
        groups: space.groups.iter().map(|g| g.id.clone()).collect(),
        total_subjects: total,
        min_sizes: floors,
        rounding: spec.rounding,
        relaxed_weights: weights,
        relaxed_sizes: sizes_relaxed,
        relaxed_value: relaxed_eval.value,
        relaxed_weight_gradient: gradient,
        kkt_spread: if kkt_spread.is_finite() {
            kkt_spread
        } else {
            0.0
        },
        relaxation_gap: relaxed_eval.value.zip(selected.value).map(|(r, s)| r - s),
        rounded,
        exchange_path: path,
        selected,
        exhaustive,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efficient_rounding_matches_pukelsheim_rieder() {
        // Pukelsheim and Rieder (1992), Table 1 style: w = (1/3, 1/3, 1/3), n = 7 -> (3, 2, 2)
        // up to the tie order (the lower index first).
        let sizes = round(
            RoundingPolicy::EfficientRounding,
            &[1.0 / 3.0; 3],
            7,
            &[0, 0, 0],
        );
        assert_eq!(sizes.iter().sum::<usize>(), 7);
        assert_eq!(sizes, vec![3, 2, 2]);
        // w = (0.5, 0.3, 0.2), n = 10: ceil(8.5 w) = (5, 3, 2) sums to 10.
        assert_eq!(
            round(
                RoundingPolicy::EfficientRounding,
                &[0.5, 0.3, 0.2],
                10,
                &[0, 0, 0]
            ),
            vec![5, 3, 2]
        );
        assert_eq!(
            round(RoundingPolicy::LargestRemainder, &[0.55, 0.45], 9, &[0, 0]),
            vec![5, 4]
        );
        // Floors hold.
        assert_eq!(
            round(
                RoundingPolicy::EfficientRounding,
                &[0.95, 0.05],
                10,
                &[0, 2]
            ),
            vec![8, 2]
        );
    }

    #[test]
    fn compositions_enumerate_with_floors() {
        let all = compositions(5, &[1, 0, 2], 1000).unwrap();
        assert_eq!(all.len(), 6);
        assert!(all
            .iter()
            .all(|s| s.iter().sum::<usize>() == 5 && s[0] >= 1 && s[2] >= 2));
        assert!(compositions(100, &[0; 6], 10).is_none());
    }
}
