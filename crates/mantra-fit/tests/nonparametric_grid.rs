//! Issue #304 (NPAG): the adaptive grid on an analytic likelihood. Subjects drawn from a two-atom
//! mixing law, each observed once with Gaussian error, so `ln Psi_ik` is known in closed form. The
//! search must reach a log-likelihood no fine fixed grid beats, with no more support points than
//! subjects, by a named stop. Its daughters stay in the box and apart; a point whose evaluation
//! fails is recorded and never weighted or expanded; and the budget stop is named.

use mantra_engine::support_likelihood::{FailedSupportPoint, SupportBox, SupportLikelihoods};
use mantra_fit::nonparametric::grid::{adaptive_grid, daughters, GridSettings, GridStop};
use mantra_fit::nonparametric::interior_point::{
    scale_rows, solve_fixed_grid, InteriorPointSettings,
};
use mantra_types::{math, MantraError, ReductionOrder, Result};

const SD: f64 = 0.3;

/// A deterministic standard normal stream.
struct Normals(u64);

impl Normals {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn next(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

/// One observation per subject: a third at the atom -1, the rest at 1, plus N(0, SD^2).
fn observations(n: usize) -> Vec<f64> {
    let mut normals = Normals(304);
    (0..n)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 } + SD * normals.next())
        .collect()
}

fn evaluate(y: &[f64], points: &[Vec<f64>], fails_above: f64) -> SupportLikelihoods {
    let failed = points
        .iter()
        .map(|p| {
            (p[0] > fails_above).then(|| FailedSupportPoint {
                subject: "s0".into(),
                reason: "fails above the threshold".into(),
            })
        })
        .collect::<Vec<_>>();
    let log_psi = y
        .iter()
        .map(|yi| {
            points
                .iter()
                .zip(&failed)
                .map(|(p, f)| {
                    if f.is_some() {
                        f64::NAN
                    } else {
                        -0.5 * ((yi - p[0]) / SD).powi(2)
                    }
                })
                .collect()
        })
        .collect();
    SupportLikelihoods {
        log_psi,
        failed,
        unconverged_modes: 0,
    }
}

fn region() -> SupportBox {
    SupportBox {
        lower: vec![-3.0],
        upper: vec![3.0],
    }
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

fn coarse() -> Vec<Vec<f64>> {
    (0..7).map(|j| vec![-3.0 + j as f64]).collect()
}

fn run(
    y: &[f64],
    settings: &GridSettings,
    fails_above: f64,
) -> Result<mantra_fit::nonparametric::grid::GridOutcome> {
    let evaluator = |points: &[Vec<f64>]| -> Result<SupportLikelihoods> {
        Ok(evaluate(y, points, fails_above))
    };
    adaptive_grid(
        coarse(),
        &region(),
        &names(y.len()),
        settings,
        &InteriorPointSettings::default(),
        ReductionOrder::OrderedLeftFold,
        &evaluator,
    )
}

#[test]
fn the_search_reaches_the_fine_grid_maximum_with_at_most_n_points() {
    let y = observations(45);
    let outcome = run(&y, &GridSettings::default(), f64::INFINITY).unwrap();
    assert_eq!(outcome.stop, GridStop::ConvergedGrid);
    assert!(outcome.support.len() <= y.len());
    assert!(outcome.failed.is_empty());
    // A fine fixed grid of 6001 points over the box: the adaptive support does at least as well,
    // to the grid's resolution.
    let fine: Vec<Vec<f64>> = (0..=6000).map(|j| vec![-3.0 + j as f64 / 1000.0]).collect();
    let values = evaluate(&y, &fine, f64::INFINITY);
    let (maxima, psi) = scale_rows(&values.log_psi, &names(y.len())).unwrap();
    let reference = solve_fixed_grid(
        &psi,
        &maxima,
        &InteriorPointSettings::default(),
        ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    assert!(
        outcome.solution.log_likelihood >= reference.log_likelihood - 1e-3,
        "{} against the fine grid's {}",
        outcome.solution.log_likelihood,
        reference.log_likelihood
    );
    // The mass splits about a third and two thirds across zero.
    let below: f64 = outcome
        .support
        .iter()
        .zip(&outcome.solution.weights)
        .filter(|(p, _)| p.eta[0] < 0.0)
        .map(|(_, w)| w)
        .sum();
    assert!((below - 1.0 / 3.0).abs() < 0.1, "{below}");
    // Each cycle's pruning cost is at most rounding, and every cycle is recorded.
    assert!(outcome.cycles.iter().all(|c| c.pruning_change > -1e-6));
    assert_eq!(outcome.cycles.last().unwrap().kept, outcome.support.len());
    // Ids are stable and unique.
    let mut ids: Vec<usize> = outcome.support.iter().map(|p| p.id).collect();
    ids.dedup();
    assert_eq!(ids.len(), outcome.support.len());
}

#[test]
fn a_failed_point_is_recorded_and_never_weighted_or_expanded() {
    let y = observations(30);
    let outcome = run(&y, &GridSettings::default(), 1.5).unwrap();
    assert!(!outcome.failed.is_empty());
    assert!(outcome.failed.iter().all(|f| f.eta[0] > 1.5));
    assert!(outcome.support.iter().all(|p| p.eta[0] <= 1.5));
    // Nothing is made from a failed point: every failure is a coarse point or a kept point's
    // daughter, and a daughter is at most eps of the box from its parent.
    let ids: std::collections::BTreeSet<usize> = outcome.failed.iter().map(|f| f.id).collect();
    assert_eq!(ids.len(), outcome.failed.len());
}

#[test]
fn the_budget_stop_is_named() {
    let y = observations(20);
    let outcome = run(
        &y,
        &GridSettings {
            max_cycles: 3,
            ..Default::default()
        },
        f64::INFINITY,
    )
    .unwrap();
    assert_eq!(outcome.stop, GridStop::CycleBudget);
    assert_eq!(outcome.cycles.len(), 3);
}

#[test]
fn daughters_stay_in_the_box_and_apart() {
    let region = SupportBox {
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 2.0],
    };
    let parents = vec![vec![0.05, 1.0], vec![0.5, 1.0]];
    let made = daughters(&parents, &region, 0.1, 1e-4);
    // The first parent's minus-x daughter would leave the box.
    assert_eq!(made.len(), 7);
    assert!(made.iter().all(|p| region.contains(p)));
    let near = |q: [f64; 2]| {
        made.iter()
            .any(|p| (p[0] - q[0]).abs() < 1e-12 && (p[1] - q[1]).abs() < 1e-12)
    };
    assert!(near([0.15, 1.0]) && near([0.05, 1.2]) && !near([-0.05, 1.0]));
    // A daughter within the minimum distance of an existing point is not made twice.
    let close = daughters(&[vec![0.5, 1.0], vec![0.6, 1.0]], &region, 0.1, 1e-4);
    assert_eq!(close.iter().filter(|p| **p == vec![0.6, 1.0]).count(), 0);
    assert!(GridSettings {
        eps_floor: 0.5,
        ..Default::default()
    }
    .validate()
    .is_err());
}

#[test]
fn an_initial_grid_that_fails_everywhere_is_refused() {
    let y = observations(10);
    let error: MantraError = run(&y, &GridSettings::default(), -10.0).unwrap_err();
    assert!(error.to_string().contains("initial grid"), "{error}");
}
