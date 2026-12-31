//! The M-step over ordinal covariates against the exact likelihood (issue #494).
//!
//! On the linear-Gaussian fixture the effects given a subject's data are a Gaussian times its
//! intervals' probability, so an E-step is a quadrature with no error left to see, and EM must end
//! where the exact likelihood, `mantra-reference`'s, is stationary in every coordinate the step
//! moves. The residual variance is left where it is.

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{ExecutableModelPlan, ScientificModel, SemanticId};
use mantra_types::ReductionOrder;

use super::super::statistics::{LatentPoint, SubjectLatentSet, SufficientStatistics};
use super::super::surrogate::SurrogatePoint;
use super::super::{closed_form_m_step, MuDesign};
use super::{move_thresholds, statistics};

#[path = "../../tests/support/linear_gaussian.rs"]
mod linear_gaussian;
#[path = "../../tests/support/ordinal_frem.rs"]
mod ordinal_frem;
use linear_gaussian::TIMES;
use ordinal_frem::{
    coordinates, data, data_without_levels, exact, gradient, plan, value, Coordinate, Subject,
    THRESHOLDS,
};

const ORDER: ReductionOrder = ReductionOrder::OrderedLeftFold;

#[derive(Clone, Copy, PartialEq)]
enum Step {
    Em,
    /// The effects given the records and the weight, the levels left out.
    LevelsLeftOutOfTheEffects,
    /// The latent coordinates completed as those of covariates never recorded.
    LevelsTakenAsMissing,
}

/// `plan` checked against the population's covariate declarations, as a fit's is.
fn declared(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> ExecutableModelPlan {
    let declarations = &population.declarations;
    mantra_engine::covariates::bind_series_backed_covariates(plan.clone(), declarations).unwrap()
}

fn bound(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    i: usize,
) -> ExecutableModelPlan {
    let subject = &population.subjects[i];
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject).unwrap();
    bound.unwrap_or_else(|| plan.clone())
}

/// The mean and covariance of `w` given a subject's records and weight.
fn gaussian(plan: &ExecutableModelPlan, subject: &Subject) -> ([f64; 2], Vec<Vec<f64>>) {
    let lower = plan.omega_lower().unwrap();
    let variance = value(&plan.model, "SIGMA_ADD").powi(2);
    let term = plan.frem_subject_term().unwrap().unwrap();
    let mut precision = [[1.0, 0.0], [0.0, 1.0]];
    let mut right = [0.0; 2];
    let mut add = |row: [f64; 2], value: f64, scale: f64| {
        for i in 0..2 {
            right[i] += row[i] * value / scale;
            for j in 0..2 {
                precision[i][j] += row[i] * row[j] / scale;
            }
        }
    };
    for (t, y) in TIMES.iter().zip(&subject.y) {
        let row = [lower[0][0] + t * lower[1][0], t * lower[1][1]];
        let fitted = value(&plan.model, "A") + value(&plan.model, "B") * t;
        add(row, y - fitted, variance);
    }
    for (row, b) in term.m.iter().zip(&term.b) {
        add([row[0], row[1]], *b, 1.0);
    }
    let [[a, b], [_, d]] = precision;
    let determinant = a * d - b * b;
    let covariance = vec![
        vec![d / determinant, -b / determinant],
        vec![-b / determinant, a / determinant],
    ];
    let mean = std::array::from_fn(|i| (0..2).map(|j| covariance[i][j] * right[j]).sum());
    (mean, covariance)
}

/// `(mean, covariance)` as `nodes` by `nodes` points.
fn grid(mean: &[f64; 2], covariance: &[Vec<f64>], nodes: usize) -> Vec<LatentPoint> {
    let root = mantra_model::cholesky(covariance).unwrap();
    let (x, w) = mantra_model::gauss_hermite::standard_normal_rule(nodes).unwrap();
    let mut points = Vec::new();
    for (x1, w1) in x.iter().zip(&w) {
        for (x2, w2) in x.iter().zip(&w) {
            points.push(LatentPoint {
                z: vec![
                    mean[0] + root[0][0] * x1,
                    mean[1] + root[1][0] * x1 + root[1][1] * x2,
                ],
                weight: w1 * w2,
                covariance: None,
            });
        }
    }
    points
}

/// The exact E-step: each subject's effects, weighted by its intervals' probability.
fn e_step(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    subjects: &[Subject],
    step: Step,
) -> Vec<SubjectLatentSet> {
    let of = |(i, subject): (usize, &Subject)| {
        let bound = bound(plan, population, i);
        let (mean, covariance) = gaussian(&bound, subject);
        let mut points = grid(&mean, &covariance, 25);
        let term = bound.frem_subject_term().unwrap().unwrap().ordinal;
        if let (Some(term), true) = (term, step != Step::LevelsLeftOutOfTheEffects) {
            for point in &mut points {
                point.weight *= mantra_types::math::exp(-term.at(&point.z).unwrap().value);
            }
            let total: f64 = points.iter().map(|point| point.weight).sum();
            points.iter_mut().for_each(|point| point.weight /= total);
        }
        SubjectLatentSet::Points {
            subject: population.subjects[i].subject.clone(),
            points,
        }
    };
    subjects.iter().enumerate().map(of).collect()
}

fn em_step(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    subjects: &[Subject],
    step: Step,
) -> ExecutableModelPlan {
    let plan = &declared(plan, population);
    let lower = plan.omega_lower().unwrap().to_vec();
    let sets = e_step(plan, population, subjects, step);
    let mut unrecorded = population.clone();
    if step == Step::LevelsTakenAsMissing {
        let (_, without) = data_without_levels(subjects.len());
        unrecorded = without;
    }
    let stats = statistics(plan, &unrecorded, &sets, None, &lower, ORDER).unwrap();
    let design = MuDesign::of_plan(plan, vec![BTreeMap::new(); subjects.len()]).unwrap();
    let mut closed = closed_form_m_step(plan, &stats, &design, ORDER).unwrap();
    let shift = closed.shift.clone();
    let points = || -> Vec<Vec<SurrogatePoint>> {
        let of = |(set, shift): (&SubjectLatentSet, &Vec<f64>)| match set {
            SubjectLatentSet::Failed(_) => Vec::new(),
            SubjectLatentSet::Points { points, .. } => {
                let of = |point: &LatentPoint| {
                    let z = [point.z[0] - shift[0], point.z[1] - shift[1]];
                    SurrogatePoint {
                        eta: vec![lower[0][0] * z[0], lower[1][0] * z[0] + lower[1][1] * z[1]],
                        weight: point.weight,
                        covariance: None,
                        class: None,
                        predictions: None,
                    }
                };
                points.iter().map(of).collect()
            }
        };
        sets.iter().zip(&shift).map(of).collect()
    };
    move_thresholds(&mut closed, population, points, ORDER, 50, 1e-10).unwrap();
    closed.with_covariance(&closed.base).unwrap()
}

/// The exact slopes in what the step moves: every coordinate but the residual's and the `held`.
fn slopes(model: &ScientificModel, subjects: &[Subject], held: &[&str]) -> f64 {
    let mut coordinates = coordinates(model);
    coordinates.retain(|(coordinate, _)| match coordinate {
        Coordinate::Parameter(id) => *id != "SIGMA_ADD" && !held.contains(id),
        Coordinate::Factor(..) => true,
    });
    let slopes = gradient(model, subjects, &coordinates);
    slopes.iter().map(|slope| slope.abs()).fold(0.0, f64::max)
}

/// The first steps from the declared start each lower the exact objective, and take every kind of
/// coordinate with them; held thresholds stay.
#[test]
fn every_step_lowers_the_exact_objective() {
    let (subjects, population) = data(12);
    let free = plan();
    for hold in [false, true] {
        let mut at = if hold { holding(&free) } else { free.clone() };
        let mut before = exact(&at.model, &subjects);
        for step in 0..3 {
            at = em_step(&at, &population, &subjects, Step::Em);
            let next = exact(&at.model, &subjects);
            assert!(next < before - 1e-3, "step {step}: {before} to {next}");
            before = next;
        }
        for id in THRESHOLDS {
            let moved = value(&at.model, id) != value(&free.model, id);
            assert_eq!(moved, !hold, "{id}");
        }
    }
}

/// From the declared start every step lowers the exact objective; EM ends where its derivative is
/// zero, and a step that leaves the levels out of the E-step, or out of the lift, moves off there.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn em_ends_where_the_exact_likelihood_is_stationary() {
    let (subjects, population) = data(50);
    let mut at = plan();
    let mut value = exact(&at.model, &subjects);
    for iteration in 0..400 {
        at = em_step(&at, &population, &subjects, Step::Em);
        let next = exact(&at.model, &subjects);
        assert!(
            next < value + 1e-8,
            "step {iteration} raised it from {value} to {next}"
        );
        value = next;
    }
    let slope = slopes(&at.model, &subjects, &[]);
    eprintln!("the largest slope is {slope}");
    assert!(slope < 2e-3, "{slope}");
    for wrong in [Step::LevelsLeftOutOfTheEffects, Step::LevelsTakenAsMissing] {
        let off = em_step(&at, &population, &subjects, wrong);
        let far = slopes(&off.model, &subjects, &[]);
        let rise = exact(&off.model, &subjects) - value;
        eprintln!("a wrong step: slope {far}, {rise} above");
        assert!(far > 0.1 && rise > 1e-4, "slope {far}, {rise} above");
    }
}

/// `free` with every threshold held at its value.
fn holding(free: &ExecutableModelPlan) -> ExecutableModelPlan {
    let targets = THRESHOLDS.iter().map(|id| HeldTarget::Parameter {
        id: SemanticId((*id).into()),
    });
    let request = HeldParameterRequest::new(targets.collect());
    let held = resolve_held_parameters(&free.model, &request).unwrap();
    free.with_held_parameters(&held).unwrap()
}

/// Held thresholds stay where they are, and EM ends at the optimum of the rest.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn held_thresholds_stay_and_the_rest_is_stationary() {
    let (subjects, population) = data(50);
    let free = plan();
    let mut at = holding(&free);
    for _ in 0..400 {
        at = em_step(&at, &population, &subjects, Step::Em);
    }
    for id in THRESHOLDS {
        assert_eq!(value(&at.model, id), value(&free.model, id), "{id} moved");
    }
    let slope = slopes(&at.model, &subjects, &THRESHOLDS);
    eprintln!("the largest slope is {slope}");
    assert!(slope < 2e-3, "{slope}");
}

/// A Gaussian point's nodes along the latent means give the statistics a dense grid of it does.
#[test]
fn a_gaussian_point_is_averaged_over_its_intervals() {
    let (subjects, population) = data(12);
    let plan = declared(&plan(), &population);
    let lower = plan.omega_lower().unwrap().to_vec();
    let sets = |dense: bool| -> Vec<SubjectLatentSet> {
        let of = |(i, subject): (usize, &Subject)| {
            let (mean, covariance) = gaussian(&bound(&plan, &population, i), subject);
            // Wider than a posterior, so that the average is far from its centre's value.
            let covariance: Vec<Vec<f64>> = covariance
                .iter()
                .map(|row| row.iter().map(|v| 4.0 * v).collect())
                .collect();
            let points = if dense {
                grid(&mean, &covariance, 41)
            } else {
                vec![LatentPoint {
                    z: mean.to_vec(),
                    weight: 1.0,
                    covariance: Some(covariance),
                }]
            };
            SubjectLatentSet::Points {
                subject: population.subjects[i].subject.clone(),
                points,
            }
        };
        subjects.iter().enumerate().map(of).collect()
    };
    let of = |dense: bool| -> SufficientStatistics {
        statistics(&plan, &population, &sets(dense), None, &lower, ORDER).unwrap()
    };
    let (found, expected) = (of(false), of(true));
    let flat = |s: &SufficientStatistics| -> Vec<f64> {
        let second = s.blocks[0].second.iter().flatten();
        s.blocks[0].first.iter().chain(second).copied().collect()
    };
    for (a, b) in flat(&found).iter().zip(flat(&expected)) {
        assert!((a - b).abs() < 1e-6 * b.abs().max(1.0), "{a} {b}");
    }
}
