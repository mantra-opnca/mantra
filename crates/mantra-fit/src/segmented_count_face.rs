//! The fitted count law of a segmented fit on a face of its simplex (issue #293).
//!
//! At fixed `theta` the count law only reweights each subject's per-count terms: with `L_S` the
//! occasion Laplace term of segmentation `S` and `N_iK` the subject's admissible cut sets with `K`
//! cuts, `m_iK = ln[(1/N_iK) sum_{|S| = K} exp(-L_S)]`, and the objective's dependence on the law
//! is
//!
//! ```text
//! f(p) = sum_i [ -ln sum_K p_K exp(m_iK) + ln sum_{K in A_i} p_K ],
//! ```
//!
//! `A_i` the counts the subject admits (the second term is `inadmissible_count: renormalize`'s
//! normalizer, zero under `error`, where every count of positive mass is admissible). Under
//! `error` `f` is convex in `p`. Its minimum over the simplex can put zero mass on a count: the
//! additive-log-ratio chart has no point there, and a fit in it creeps toward the face for its
//! whole budget. This module finds the subproblem's exact minimum by its support: for every
//! non-empty subset of the candidate counts, Newton's method in the subset's own chart, kept where
//! it converges in the interior and the KKT condition holds outside it: the derivative of `f` in
//! `p_j` at `p` (moving mass towards count `j`, since `sum_K p_K df/dp_K = 0` on the simplex) is
//! non-negative for every count `j` the subset leaves at zero.

use mantra_information::segmented_mixture_closure::SegmentedPopulationClosure;
use mantra_manifolds::ProbabilitySimplexPoint;
use mantra_types::math::{exp, ln};

/// The most counts whose subsets are enumerated (`2^12 - 1` subsets of at most twelve counts);
/// past it no face is looked for and the fit is reported as it ends.
pub(crate) const MAX_ENUMERATED_COUNTS: usize = 12;

/// The KKT derivative a count left at zero may fall below zero by and still be at its minimum, per
/// subject: rounding of the per-count terms (each the log-sum-exp of Laplace terms searched to the
/// mode tolerance), never a statistical margin.
const KKT_ROUNDING_PER_SUBJECT: f64 = 1e-8;

/// One subject's per-count terms: `m_iK` where the subject admits count `K` and every one of its
/// segmentations was evaluated, `None` where it admits none (`a_iK = 0`) or an admitted count's
/// segmentations were not evaluated (`unevaluated`).
#[derive(Debug, Clone)]
pub(crate) struct SubjectCountTerms {
    pub(crate) log_terms: Vec<Option<f64>>,
    pub(crate) admissible: Vec<bool>,
    pub(crate) unevaluated: Vec<bool>,
}

/// Each subject's per-count terms from a closure's evaluated configurations.
pub(crate) fn count_terms(closure: &SegmentedPopulationClosure) -> Vec<SubjectCountTerms> {
    closure
        .subjects
        .iter()
        .map(|subject| {
            let counts = subject.segmentations.admissible_by_count.len();
            let admissible: Vec<bool> = subject
                .segmentations
                .admissible_by_count
                .iter()
                .map(|&n| n > 0)
                .collect();
            let mut log_terms = vec![None; counts];
            let mut unevaluated = vec![false; counts];
            for count in 0..counts {
                if !admissible[count] {
                    continue;
                }
                let values: Vec<f64> = subject
                    .configurations
                    .iter()
                    .filter(|c| c.count == count)
                    .filter_map(|c| c.laplace_nll.map(|nll| -nll))
                    .collect();
                let expected = subject.segmentations.admissible_by_count[count] as usize;
                if values.len() != expected {
                    unevaluated[count] = true;
                    continue;
                }
                let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum = values.iter().fold(0.0, |sum, v| sum + exp(v - largest));
                log_terms[count] = Some(largest + ln(sum) - ln(expected as f64));
            }
            SubjectCountTerms {
                log_terms,
                admissible,
                unevaluated,
            }
        })
        .collect()
}

/// `f`, its gradient and Hessian in the natural probabilities at `p` (every count), or `None`
/// where a subject has no positive-mass count with a term (`f = +inf`).
#[allow(clippy::type_complexity, clippy::needless_range_loop)]
fn objective(terms: &[SubjectCountTerms], p: &[f64]) -> Option<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let counts = p.len();
    let mut value = 0.0;
    let mut gradient = vec![0.0; counts];
    let mut hessian = vec![vec![0.0; counts]; counts];
    for subject in terms {
        let largest = subject
            .log_terms
            .iter()
            .zip(p)
            .filter(|(term, &pk)| term.is_some() && pk > 0.0)
            .map(|(term, _)| term.unwrap())
            .fold(f64::NEG_INFINITY, f64::max);
        if largest == f64::NEG_INFINITY {
            return None;
        }
        let a: Vec<f64> = subject
            .log_terms
            .iter()
            .map(|term| term.map_or(0.0, |m| exp(m - largest)))
            .collect();
        let mixture = (0..counts).fold(0.0, |sum, k| sum + p[k] * a[k]);
        let total = (0..counts).fold(0.0, |sum, k| {
            sum + if subject.admissible[k] { p[k] } else { 0.0 }
        });
        value += -ln(mixture) - largest + ln(total);
        for k in 0..counts {
            gradient[k] += -a[k] / mixture
                + if subject.admissible[k] {
                    1.0 / total
                } else {
                    0.0
                };
            for l in 0..counts {
                hessian[k][l] += a[k] * a[l] / (mixture * mixture)
                    - if subject.admissible[k] && subject.admissible[l] {
                        1.0 / (total * total)
                    } else {
                        0.0
                    };
            }
        }
    }
    Some((value, gradient, hessian))
}

/// The derivative of `f` in each count's probability at `p`: for a count at zero, the KKT
/// derivative (non-negative at the minimum on that face). `None` for a count some subject admits
/// without a term.
pub(crate) fn kkt_derivatives(terms: &[SubjectCountTerms], p: &[f64]) -> Option<Vec<Option<f64>>> {
    let (_, gradient, _) = objective(terms, p)?;
    Some(
        (0..p.len())
            .map(|k| {
                terms
                    .iter()
                    .all(|s| !s.unevaluated[k])
                    .then_some(gradient[k])
            })
            .collect(),
    )
}

/// The KKT tolerance for `subjects` subjects.
pub(crate) fn kkt_tolerance(subjects: usize) -> f64 {
    KKT_ROUNDING_PER_SUBJECT * subjects.max(1) as f64
}

/// A point of a face's chart: every count's probability, `f`, and `f`'s gradient and Hessian in
/// the face's coordinates.
type ChartPoint = (Vec<f64>, f64, Vec<f64>, Vec<Vec<f64>>);

/// The minimum of `f` on the interior of the face `support`, by damped Newton steps in that
/// face's additive-log-ratio chart from its centre, or `None` where it does not converge there
/// (the minimum lies on a smaller face).
#[allow(clippy::needless_range_loop)]
fn interior_minimum(
    terms: &[SubjectCountTerms],
    support: &[usize],
    counts: usize,
) -> Option<(Vec<f64>, f64)> {
    let full = |local: &[f64]| {
        let mut p = vec![0.0; counts];
        for (&k, &value) in support.iter().zip(local) {
            p[k] = value;
        }
        p
    };
    if support.len() == 1 {
        let p = full(&[1.0]);
        return objective(terms, &p).map(|(value, _, _)| (p, value));
    }
    let s = support.len();
    let mut coordinates = vec![0.0; s - 1];
    let at = |coordinates: &[f64]| -> Option<ChartPoint> {
        let simplex = ProbabilitySimplexPoint::from_coordinates(s, coordinates).ok()?;
        let p = full(&simplex.probabilities);
        let (value, g, h) = objective(terms, &p)?;
        let jacobian = simplex.coordinate_jacobian().ok()?;
        let second = simplex.second_coordinate_derivatives().ok()?;
        let mut gradient = vec![0.0; s - 1];
        let mut hessian = vec![vec![0.0; s - 1]; s - 1];
        for j in 0..s - 1 {
            gradient[j] = (0..s).fold(0.0, |sum, i| sum + g[support[i]] * jacobian[i][j]);
            for l in 0..s - 1 {
                let mut entry = 0.0;
                for i in 0..s {
                    for r in 0..s {
                        entry += jacobian[i][j] * h[support[i]][support[r]] * jacobian[r][l];
                    }
                    entry += g[support[i]] * second[i][j][l];
                }
                hessian[j][l] = entry;
            }
        }
        Some((p, value, gradient, hessian))
    };
    let (mut p, mut value, mut gradient, mut hessian) = at(&coordinates)?;
    for _ in 0..200 {
        if gradient.iter().all(|g| g.abs() < 1e-10) {
            return Some((p, value));
        }
        let mut damping = 0.0;
        let step = mantra_model::cholesky_with_damping_floor(&hessian, &mut damping)
            .ok()
            .and_then(|lower| mantra_engine::solve_cholesky(&lower, &gradient).ok())?;
        let mut length = 1.0;
        loop {
            let trial: Vec<f64> = coordinates
                .iter()
                .zip(&step)
                .map(|(c, d)| c - length * d)
                .collect();
            if let Some(next) = at(&trial) {
                if next.1 <= value {
                    coordinates = trial;
                    (p, value, gradient, hessian) = next;
                    break;
                }
            }
            length /= 2.0;
            if length < 1e-12 {
                return None;
            }
        }
        // A coordinate this far out is a probability below `e^-30` of its reference's: the
        // minimum is on a smaller face, which that face's own search finds.
        if coordinates.iter().any(|c| c.abs() > 30.0) {
            return None;
        }
    }
    None
}

/// The subproblem's minimum over the simplex of `candidates`: the probabilities (every count, zero
/// off the support), its value, and its support.
#[derive(Debug, Clone)]
pub(crate) struct CountLawMinimum {
    pub(crate) probabilities: Vec<f64>,
    pub(crate) support: Vec<usize>,
}

/// The minimum of `f` over the probabilities supported on `candidates`, found by its support (see
/// the module documentation), or `None` past [`MAX_ENUMERATED_COUNTS`] candidates or where no
/// face's interior minimum satisfies the KKT condition.
pub(crate) fn count_law_minimum(
    terms: &[SubjectCountTerms],
    candidates: &[usize],
    counts: usize,
) -> Option<CountLawMinimum> {
    if candidates.is_empty() || candidates.len() > MAX_ENUMERATED_COUNTS {
        return None;
    }
    let tolerance = kkt_tolerance(terms.len());
    let mut best: Option<(f64, CountLawMinimum)> = None;
    for mask in 1..(1usize << candidates.len()) {
        let support: Vec<usize> = (0..candidates.len())
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| candidates[i])
            .collect();
        let Some((p, value)) = interior_minimum(terms, &support, counts) else {
            continue;
        };
        let Some((_, gradient, _)) = objective(terms, &p) else {
            continue;
        };
        let satisfies = candidates
            .iter()
            .filter(|k| !support.contains(k))
            .all(|&k| gradient[k] >= -tolerance);
        if !satisfies {
            continue;
        }
        // The smallest value; between values the objective cannot tell apart, the smaller face.
        let better = match &best {
            None => true,
            Some((best_value, best_minimum)) => {
                value < best_value - tolerance
                    || (value <= best_value + tolerance
                        && support.len() < best_minimum.support.len())
            }
        };
        if better {
            best = Some((
                value,
                CountLawMinimum {
                    probabilities: p,
                    support,
                },
            ));
        }
    }
    best.map(|(_, minimum)| minimum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subject(log_terms: &[f64]) -> SubjectCountTerms {
        SubjectCountTerms {
            log_terms: log_terms.iter().map(|&m| Some(m)).collect(),
            admissible: vec![true; log_terms.len()],
            unevaluated: vec![false; log_terms.len()],
        }
    }

    /// A brute-force minimum over a fine grid of the 3-simplex.
    fn grid_minimum(terms: &[SubjectCountTerms]) -> (f64, Vec<f64>) {
        let n = 400;
        let mut best = (f64::INFINITY, vec![]);
        for i in 0..=n {
            for j in 0..=(n - i) {
                let p = vec![
                    i as f64 / n as f64,
                    j as f64 / n as f64,
                    (n - i - j) as f64 / n as f64,
                ];
                if let Some((value, _, _)) = objective(terms, &p) {
                    if value < best.0 {
                        best = (value, p);
                    }
                }
            }
        }
        best
    }

    #[test]
    fn the_minimum_is_found_on_a_face_with_its_kkt_derivative_non_negative() {
        // Count 2 explains no subject better than counts 0 and 1 do: its mass goes to zero.
        let terms = vec![
            subject(&[0.0, -3.0, -4.0]),
            subject(&[-3.0, 0.0, -4.0]),
            subject(&[-0.5, -0.2, -2.0]),
            subject(&[-0.1, -1.5, -3.0]),
        ];
        let minimum = count_law_minimum(&terms, &[0, 1, 2], 3).unwrap();
        assert_eq!(minimum.support, vec![0, 1]);
        assert_eq!(minimum.probabilities[2], 0.0);
        let derivatives = kkt_derivatives(&terms, &minimum.probabilities).unwrap();
        assert!(derivatives[2].unwrap() > 0.0, "{derivatives:?}");
        let (value, _, _) = objective(&terms, &minimum.probabilities).unwrap();
        let (grid, at) = grid_minimum(&terms);
        assert!(value <= grid + 1e-12, "{value} vs grid {grid} at {at:?}");
    }

    #[test]
    fn an_interior_minimum_keeps_every_count() {
        let terms = vec![
            subject(&[0.0, -3.0, -4.0]),
            subject(&[-3.0, 0.0, -4.0]),
            subject(&[-4.0, -3.0, 0.0]),
        ];
        let minimum = count_law_minimum(&terms, &[0, 1, 2], 3).unwrap();
        assert_eq!(minimum.support, vec![0, 1, 2]);
        let (value, _, _) = objective(&terms, &minimum.probabilities).unwrap();
        assert!(value <= grid_minimum(&terms).0 + 1e-12);
    }

    #[test]
    fn a_vertex_is_found_when_one_count_explains_everyone() {
        let terms = vec![subject(&[0.0, -3.0, -4.0]), subject(&[0.0, -2.0, -5.0])];
        let minimum = count_law_minimum(&terms, &[0, 1, 2], 3).unwrap();
        assert_eq!(minimum.support, vec![0]);
        assert_eq!(minimum.probabilities, vec![1.0, 0.0, 0.0]);
    }
}
