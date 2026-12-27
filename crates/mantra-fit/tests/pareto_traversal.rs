//! The epsilon-constraint traversal (issue #350) on fronts known in closed form, and the archive's
//! dominance against an independently written filter.

use mantra_fit::pareto::{
    dominates, duplicates, nondominated, traverse, Smooth, SolveStatus, Traversal, TraversalConfig,
    VectorEvaluation, VectorObjective,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold};
use mantra_reference::pareto::nondominated_sweep;
use mantra_types::{math, MantraError, Result};

struct Problem<F>(F);

impl<F: Fn(&[f64]) -> Result<VectorEvaluation> + Sync> VectorObjective for Problem<F> {
    fn evaluate(&self, x: &[f64]) -> Result<VectorEvaluation> {
        (self.0)(x)
    }
}

fn plain(objectives: Vec<Smooth>) -> Result<VectorEvaluation> {
    Ok(VectorEvaluation {
        objectives,
        constraints: Vec::new(),
        note: None,
    })
}

fn boxed(bounds: &[(f64, f64)]) -> ProductManifold {
    ProductManifold::new(vec![ManifoldFactor::Bounded {
        bounds: bounds.to_vec(),
    }])
}

/// `(x - c)' M (x - c)` in the plane.
fn quadratic(m: [[f64; 2]; 2], c: [f64; 2], x: &[f64]) -> Smooth {
    let d = [x[0] - c[0], x[1] - c[1]];
    let g = [
        m[0][0] * d[0] + m[0][1] * d[1],
        m[1][0] * d[0] + m[1][1] * d[1],
    ];
    Smooth {
        value: d[0] * g[0] + d[1] * g[1],
        gradient: vec![2.0 * g[0], 2.0 * g[1]],
    }
}

fn all_converged(t: &Traversal) {
    assert_eq!(t.incomplete, None);
    for s in t.all() {
        assert!(s.best.is_some(), "{s:?}");
    }
}

const A: [[f64; 2]; 2] = [[3.0, 1.2], [1.2, 0.8]];
const B: [[f64; 2]; 2] = [[0.5, -0.4], [-0.4, 2.5]];
const CA: [f64; 2] = [0.9, -0.5];
const CB: [f64; 2] = [-0.8, 0.7];

/// The front of two convex quadratics is traced by the minimizers of their weighted sums, each a
/// 2x2 linear solve; the weight at a cap by bisection.
fn quadratic_front(cap: f64) -> f64 {
    let at = |w: f64| {
        let m = |i: usize, j: usize| (1.0 - w) * A[i][j] + w * B[i][j];
        let r = |i: usize| {
            (0..2)
                .map(|j| (1.0 - w) * A[i][j] * CA[j] + w * B[i][j] * CB[j])
                .sum::<f64>()
        };
        let det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
        [
            (r(0) * m(1, 1) - m(0, 1) * r(1)) / det,
            (m(0, 0) * r(1) - m(1, 0) * r(0)) / det,
        ]
    };
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if quadratic(B, CB, &at(middle)).value > cap {
            low = middle;
        } else {
            high = middle;
        }
    }
    quadratic(A, CA, &at(high)).value
}

/// The caps cut the descent direction at an angle here: refusing infeasible trials alone stops up
/// to 2% above this front.
#[test]
fn a_cap_that_cuts_the_descent_direction_is_followed_to_the_front() {
    let problem = Problem(|x: &[f64]| plain(vec![quadratic(A, CA, x), quadratic(B, CB, x)]));
    let config = TraversalConfig::default();
    let run = |threads| {
        traverse(
            &boxed(&[(-2.0, 2.0), (-2.0, 2.0)]),
            &problem,
            2,
            &[vec![0.0, 0.0]],
            &config,
            Some(threads),
        )
        .unwrap()
    };
    let t = run(1);
    all_converged(&t);
    assert_eq!(t.subproblems.len(), 8);
    for s in &t.subproblems {
        let cap = s.caps[1].unwrap();
        let found = s.solution().unwrap();
        let exact = quadratic_front(cap);
        assert!(
            (found.objectives[0] - exact).abs() <= 1e-5 * (t.nadir[0] - t.ideal[0]),
            "cap {cap}: {} against {exact}",
            found.objectives[0]
        );
        assert!(found.objectives[1] <= cap + 1e-5 * (t.nadir[1] - t.ideal[1]));
    }
    // The threads change nothing, to the bit.
    assert_eq!(run(2), t);
    assert_eq!(run(8), t);
}

/// Fonseca and Fleming's problem in two variables, whose front is concave, so no weighted sum
/// reaches its interior: `x1 = x2 = t`, `t` in `[-1/sqrt 2, 1/sqrt 2]`.
#[test]
fn a_nonconvex_front_is_reached_between_its_ends() {
    let r = 0.5f64.sqrt();
    let one = |sign: f64, x: &[f64]| {
        let d = [x[0] - sign * r, x[1] - sign * r];
        let e = math::exp(-(d[0] * d[0] + d[1] * d[1]));
        Smooth {
            value: 1.0 - e,
            gradient: vec![2.0 * d[0] * e, 2.0 * d[1] * e],
        }
    };
    let problem = Problem(|x: &[f64]| plain(vec![one(1.0, x), one(-1.0, x)]));
    let t = traverse(
        &boxed(&[(-2.0, 2.0), (-2.0, 2.0)]),
        &problem,
        2,
        &[vec![0.3, -0.2]],
        &TraversalConfig::default(),
        None,
    )
    .unwrap();
    all_converged(&t);
    for s in &t.subproblems {
        let f = &s.solution().unwrap().objectives;
        // On the diagonal the distances from the two centres sum to 2.
        let (a, b) = (
            (-math::ln(1.0 - f[0])).sqrt(),
            (-math::ln(1.0 - f[1])).sqrt(),
        );
        assert!((a + b - 2.0).abs() < 1e-4, "{f:?}");
    }
}

/// The squared distances from three points: the front is their triangle.
#[test]
fn three_objectives_fill_the_triangle_and_nothing_outside_it() {
    let corners = [[-1.0, -1.0], [1.0, -0.5], [0.0, 1.0]];
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let problem =
        Problem(|x: &[f64]| plain(corners.iter().map(|c| quadratic(identity, *c, x)).collect()));
    let config = TraversalConfig {
        primary: 1,
        caps_per_objective: 4,
        ..TraversalConfig::default()
    };
    let t = traverse(
        &boxed(&[(-2.0, 2.0), (-2.0, 2.0)]),
        &problem,
        3,
        &[vec![0.1, 0.1]],
        &config,
        None,
    )
    .unwrap();
    all_converged_or_infeasible(&t);
    assert_eq!(t.subproblems.len(), 16);
    let mut interior = 0;
    for s in t.all().filter_map(|s| s.solution()) {
        let p = s.point.as_ref().unwrap();
        // Barycentric coordinates by signed areas.
        let area = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
            (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        };
        let (total, q) = (area(corners[0], corners[1], corners[2]), [p[0], p[1]]);
        let shares = [
            area(q, corners[1], corners[2]) / total,
            area(corners[0], q, corners[2]) / total,
            area(corners[0], corners[1], q) / total,
        ];
        assert!(shares.iter().all(|s| *s >= -1e-3), "{p:?} {shares:?}");
        interior += usize::from(shares.iter().all(|s| *s > 0.02));
    }
    assert!(interior >= 3, "{interior}");
}

/// Caps on two objectives at once can leave nothing: such a subproblem is named, never solved.
fn all_converged_or_infeasible(t: &Traversal) {
    assert_eq!(t.incomplete, None);
    for s in t.all() {
        assert!(
            s.best.is_some() || s.solves.iter().all(|s| s.status == SolveStatus::Infeasible),
            "{s:?}"
        );
    }
}

/// `x^2` and `(x - 2)^2` with `x >= 1`: the front is cut at the constraint, which every solution
/// satisfies exactly, not to a tolerance.
#[test]
fn a_constraint_holds_exactly_at_every_solution() {
    let line = |c: f64, x: f64| Smooth {
        value: (x - c) * (x - c),
        gradient: vec![2.0 * (x - c)],
    };
    let problem = Problem(|x: &[f64]| {
        Ok(VectorEvaluation {
            objectives: vec![line(0.0, x[0]), line(2.0, x[0])],
            constraints: vec![Smooth {
                value: 1.0 - x[0],
                gradient: vec![-1.0],
            }],
            note: None,
        })
    });
    let t = traverse(
        &boxed(&[(-5.0, 5.0)]),
        &problem,
        2,
        &[vec![3.0]],
        &TraversalConfig {
            constraint_margin: 1e-5,
            ..TraversalConfig::default()
        },
        None,
    )
    .unwrap();
    all_converged(&t);
    for s in t.all() {
        let s = s.solution().unwrap();
        let x = s.point.as_ref().unwrap()[0];
        assert!((1.0..=2.0 + 1e-6).contains(&x), "{x}");
    }
    // The anchor of `x^2` sits on the constraint: its multiplier is `f'(1)` in the units solved.
    let anchor = t.anchors[0].solution().unwrap();
    assert!((anchor.point.as_ref().unwrap()[0] - 1.0).abs() < 1e-4);
    assert!(
        (anchor.multipliers[2] - 2.0 / 9.0).abs() < 1e-4,
        "{anchor:?}"
    );
}

/// A constraint that decides both objectives leaves nothing to trade: the two anchors differ by
/// their own error alone. Caps placed inside that error, and scaled by it, once spent the whole
/// budget on every subproblem.
#[test]
fn objectives_a_constraint_reconciles_have_no_range_and_get_no_caps() {
    let line = |c: f64, x: f64| Smooth {
        value: (x - c) * (x - c),
        gradient: vec![2.0 * (x - c)],
    };
    let problem = Problem(|x: &[f64]| {
        Ok(VectorEvaluation {
            objectives: vec![line(0.0, x[0]), line(-1.0, x[0])],
            constraints: vec![Smooth {
                value: 1.0 - x[0],
                gradient: vec![-1.0],
            }],
            note: None,
        })
    });
    let t = traverse(
        &boxed(&[(-5.0, 5.0)]),
        &problem,
        2,
        &[vec![3.0]],
        &TraversalConfig::default(),
        None,
    )
    .unwrap();
    all_converged(&t);
    assert_eq!(t.without_range, [0, 1]);
    assert!(t.subproblems.is_empty());
    for s in t.all() {
        let x = s.solution().unwrap().point.as_ref().unwrap()[0];
        assert!((x - 1.0).abs() < 1e-5, "{x}");
    }
}

/// One objective is best on a side of the box, where the logit chart's derivative vanishes. A
/// solve started there would call any point stationary.
#[test]
fn an_optimum_on_a_side_is_certified_and_no_start_is_stranded_there() {
    let problem = Problem(|x: &[f64]| {
        plain(vec![
            Smooth {
                value: (x[0] - 3.0) * (x[0] - 3.0),
                gradient: vec![2.0 * (x[0] - 3.0)],
            },
            Smooth {
                value: x[0],
                gradient: vec![1.0],
            },
        ])
    });
    let t = traverse(
        &boxed(&[(0.0, 10.0)]),
        &problem,
        2,
        &[vec![0.0]],
        &TraversalConfig::default(),
        None,
    )
    .unwrap();
    all_converged(&t);
    let end = t.anchors[1].solution().unwrap();
    assert!(end.point.as_ref().unwrap()[0] < 1e-4);
    for s in &t.subproblems {
        let x = s.solution().unwrap().point.as_ref().unwrap()[0];
        assert!((x - s.caps[1].unwrap()).abs() < 1e-4, "{x} {:?}", s.caps);
    }
}

#[test]
fn a_missing_gradient_and_a_missing_value_are_named_and_stop_the_schedule() {
    let smooth = |v: f64, g: Vec<f64>| Smooth {
        value: v,
        gradient: g,
    };
    let run = |f: &(dyn Fn(f64) -> Result<VectorEvaluation> + Sync)| {
        traverse(
            &boxed(&[(0.0, 4.0)]),
            &Problem(|x: &[f64]| f(x[0])),
            2,
            &[vec![1.0]],
            &TraversalConfig::default(),
            None,
        )
        .unwrap()
    };
    let indicator = run(&|x| {
        Ok(VectorEvaluation {
            objectives: vec![smooth(x, vec![1.0]), smooth(f64::from(x < 2.0), Vec::new())],
            constraints: Vec::new(),
            note: Some("an attained share is a step function".into()),
        })
    });
    let solve = &indicator.anchors[1].solves[0];
    assert_eq!(solve.status, SolveStatus::NotDifferentiable);
    assert!(solve.detail.as_deref().unwrap().contains("step function"));
    assert!(indicator.incomplete.as_deref().unwrap().contains("[1]"));
    assert!(indicator.subproblems.is_empty());

    let failed = run(&|_| Err(MantraError::Numerical("no solution".into())));
    let solve = &failed.anchors[0].solves[0];
    assert_eq!(
        (solve.status, solve.point.is_none()),
        (SolveStatus::Failed, true)
    );
    assert!(solve.detail.as_deref().unwrap().contains("no solution"));
}

#[test]
fn a_request_the_traversal_does_not_cover_is_refused_by_name() {
    let problem = Problem(|x: &[f64]| plain(vec![quadratic(A, CA, x), quadratic(B, CB, x)]));
    let call = |objectives, starts: &[Vec<f64>], config: TraversalConfig| {
        traverse(
            &boxed(&[(-2.0, 2.0), (-2.0, 2.0)]),
            &problem,
            objectives,
            starts,
            &config,
            None,
        )
        .unwrap_err()
        .to_string()
    };
    let start = [vec![0.0, 0.0]];
    let base = TraversalConfig::default;
    assert!(call(1, &start, base()).contains("at least two objectives"));
    assert!(call(2, &[vec![0.0]], base()).contains("a value for every coordinate"));
    let many = TraversalConfig {
        caps_per_objective: 300,
        ..base()
    };
    assert!(call(2, &start, many).contains("`maximum_subproblems` = 256"));
    let none = TraversalConfig {
        starts_per_subproblem: 0,
        ..base()
    };
    assert!(call(2, &start, none).contains("at least one cap"));
    let simplex = ProductManifold::new(vec![ManifoldFactor::ProbabilitySimplex { count: 3 }]);
    let error = traverse(&simplex, &problem, 2, &start, &base(), None).unwrap_err();
    assert!(error.to_string().contains("is not implemented"));
}

/// Values on a coarse lattice, so that ties on one or every objective are common.
fn lattice(n: usize, objectives: usize) -> Vec<Vec<f64>> {
    let mut state = 11u64;
    (0..n)
        .map(|_| {
            (0..objectives)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) % 7) as f64
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_archive_is_the_independent_sweeps_and_a_tolerance_never_empties_it() {
    for objectives in [2, 3, 4] {
        let points = lattice(200, objectives);
        let scales = vec![1.0; objectives];
        let kept = |tolerance: f64| -> Vec<usize> {
            nondominated(&points, &scales, tolerance)
                .iter()
                .enumerate()
                .filter_map(|(i, d)| d.is_none().then_some(i))
                .collect()
        };
        assert_eq!(kept(0.0), nondominated_sweep(&points));
        // Without the sum condition a relation "better by more than the tolerance somewhere"
        // has cycles in three objectives, and a set could lose every member.
        assert!(!kept(1.5).is_empty());
    }
    // A tie on every objective dominates neither way; one step within the tolerance is a tie.
    let unit = [1.0, 1.0];
    assert!(!dominates(&[1.0, 2.0], &[1.0, 2.0], &unit, 0.0));
    assert!(dominates(&[1.0, 2.0], &[1.0, 2.5], &unit, 0.0));
    assert!(!dominates(&[1.0, 2.0], &[1.0, 2.5], &unit, 0.5));
    assert!(dominates(&[1.0, 2.0], &[1.0, 2.5], &[1.0, 0.5], 0.5));
    let by = nondominated(
        &[vec![1.0, 1.0], vec![0.0, 0.0], vec![2.0, 2.0]],
        &unit,
        0.0,
    );
    let worst = by[2].unwrap();
    assert_eq!((worst.count, worst.example), (2, 0));
    // A repeat is named by its first occurrence, measured in the coordinates' widths.
    let points = [
        vec![0.0, 0.0],
        vec![0.05, 0.0],
        vec![0.0, 0.05],
        vec![0.1, 0.0],
    ];
    assert_eq!(duplicates(&points, &[1.0, 0.1], 0.06), [0, 0, 2, 3]);
}
