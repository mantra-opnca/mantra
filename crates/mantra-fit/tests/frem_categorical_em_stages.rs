//! Issue #494: the EM stages on a FREM plan with categorical covariates (`docs/frem.md`).
//!
//! The fixture is linear and Gaussian within a cell: `y = a + b t + e` with `(a, b, z)`, `z` the
//! weight less 70 kg, Gaussian about means that race and sex shift and with one covariance. Each
//! covariate is missing in some subjects. The likelihood is then a finite sum of normal densities
//! over the cells a subject's categories allow, and an EM step has a closed form in the subjects'
//! conditional moments. Both are written out here in the natural units of `(a, b, z)`, with none
//! of the production's whitening, lift or change of variable.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::{
    fit_importance_em, fit_iterative_two_stage, fit_saem, fit_with_optimizer, FitConfig,
    ImportanceEmPolicy, IterativeTwoStagePolicy, OptimizerKind, PopulationObjective, SaemPolicy,
};
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{
    load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel, SemanticId,
};
use mantra_types::math;
use serde_json::{json, Value};

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::{root, Normals, LMM_MODEL, TIMES};

const RACES: [&str; 3] = ["W", "B", "A"];
const SEXES: [&str; 2] = ["F", "M"];
/// The means' parameters: the coordinate of `(a, b, z)` each moves, and the race and sex it does so
/// in (`None` for every one).
const MEANS: [(&str, usize, Option<usize>, Option<usize>); 9] = [
    ("A", 0, None, None),
    ("B", 1, None, None),
    ("MU_WT", 2, None, None),
    ("RACE_B_A", 0, Some(1), None),
    ("RACE_B_WT", 2, Some(1), None),
    ("RACE_A_A", 0, Some(2), None),
    ("RACE_A_B", 1, Some(2), None),
    ("SEX_M_B", 1, None, Some(1)),
    ("SEX_M_WT", 2, None, Some(1)),
];

struct Subject {
    y: Vec<f64>,
    z: Option<f64>,
    race: Option<usize>,
    sex: Option<usize>,
}

fn data(n: usize) -> (Vec<Subject>, SegmentedPopulation) {
    let mut normals = Normals(494_302);
    let (mut records, mut subjects) = (Vec::new(), Vec::new());
    for i in 0..n {
        let (race, sex) = ([0, 1, 0, 2, 1, 0, 2][i % 7], usize::from(i % 3 == 0));
        let (e1, e2, e3) = (normals.next(), normals.next(), normals.next());
        let of = |hit: bool, value: f64| if hit { value } else { 0.0 };
        let a = 10.0 + of(race == 1, 1.5) + of(race == 2, -1.0) + e1;
        let b = 0.5 + of(race == 2, 0.4) + of(sex == 1, 0.3) + 0.05 * e1 + 0.2 * e2;
        let z = 1.0 + of(race == 1, -8.0) + of(sex == 1, 10.0) + 4.0 * e1 + 3.0 * e2 + 8.0 * e3;
        let subject = Subject {
            y: TIMES
                .iter()
                .map(|t| a + b * t + 0.3 * normals.next())
                .collect(),
            z: (i % 4 != 2).then_some(z),
            race: (i % 6 != 3).then_some(race),
            sex: (i % 5 != 1).then_some(sex),
        };
        let id = format!("s{i:03}");
        let mut push = |mut record: Value| {
            record["subject"] = json!(id);
            record["order"] = Value::Null;
            record["source_row"] = json!(records.len());
            records.push(record);
        };
        let mut covariate = |id: &str, value: Option<Value>| {
            let mut record = json!({"time": 0.0, "kind": "covariate_value", "covariate": id});
            match value {
                Some(value) => record["value"] = value,
                None => record["missing"] = json!("not_recorded"),
            }
            push(record);
        };
        covariate("RACE", subject.race.map(|k| json!(RACES[k])));
        covariate("SEX", subject.sex.map(|k| json!(SEXES[k])));
        covariate("WT", subject.z.map(|z| json!(z + 70.0)));
        for (t, y) in TIMES.iter().zip(&subject.y) {
            push(json!({"time": t, "kind": "observation", "value": y}));
        }
        subjects.push(subject);
    }
    let missing = json!({"policy": "explicit_states", "states": ["not_recorded"]});
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "RACE", "value": {"type": "categorical", "levels": RACES}, "missingness": missing},
            {"id": "SEX", "value": {"type": "categorical", "levels": SEXES}, "missingness": missing},
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.0, "upper": 400.0},
             "missingness": missing}],
        "records": records});
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (subjects, compile_event_document(&events.document).unwrap())
}

/// The cells as a request names them, the reference left out.
fn logit(race: usize, sex: usize) -> String {
    format!("LOGIT_{}_{}", RACES[race], SEXES[sex])
}

fn document() -> Value {
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(root().join(LMM_MODEL)).unwrap()).unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    let mut declare = |id: &str, value: f64, unit: &str, role: &str| {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": unit},
            "domain": "real", "role": role}));
    };
    declare("MU_WT", 0.0, "kg", "covariate_mean");
    for (id, coordinate, race, sex) in MEANS {
        if race.is_some() || sex.is_some() {
            let unit = ["1", "1", "kg"][coordinate];
            declare(id, 0.0, unit, "covariate_level_shift");
        }
    }
    let mut logits = Vec::new();
    for c in 1..6 {
        let (race, sex) = (c / 2, c % 2);
        let id = logit(race, sex);
        declare(&id, -0.2, "1", "covariate_cell_logit");
        logits.push(json!({"levels": {"RACE": RACES[race], "SEX": SEXES[sex]}, "parameter": id}));
    }
    model["random_effects"] = json!([{"id": "IIV", "effects": ["ETA_A", "ETA_B", "Z_WT"],
        "covariance": [[1.5, 0.05, 1.0], [0.05, 0.08, 0.1], [1.0, 0.1, 150.0]]}]);
    model["frem"] = json!({
        "covariates": [{"effect": "Z_WT", "covariate": "WT", "unit": {"symbol": "kg"},
            "transform": {"kind": "identity", "reference": 70.0}, "mean": "MU_WT"}],
        "categorical": [
            {"covariate": "RACE", "levels": RACES, "reference": "W",
             "model": {"kind": "general_location", "shifts": [
                {"level": "B", "parameters": {"ETA_A": "RACE_B_A", "Z_WT": "RACE_B_WT"}},
                {"level": "A", "parameters": {"ETA_A": "RACE_A_A", "ETA_B": "RACE_A_B"}}]}},
            {"covariate": "SEX", "levels": SEXES, "reference": "F",
             "model": {"kind": "general_location", "shifts": [
                {"level": "M", "parameters": {"ETA_B": "SEX_M_B", "Z_WT": "SEX_M_WT"}}]}}],
        "cells": {"logits": logits}});
    document
}

fn plan() -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&document()).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn value(model: &ScientificModel, id: &str) -> f64 {
    let mut parameters = model.parameters.iter();
    parameters.find(|p| p.id.0 == id).unwrap().value
}

/// The model's parameters in natural units.
#[derive(Clone)]
struct Point {
    /// In [`MEANS`]' order.
    means: Vec<f64>,
    omega: Vec<Vec<f64>>,
    variance: f64,
    /// By race, then sex.
    cells: Vec<f64>,
}

fn point(model: &ScientificModel) -> Point {
    let mut cells: Vec<f64> = (0..6)
        .map(|c| match c {
            0 => 1.0,
            _ => math::exp(value(model, &logit(c / 2, c % 2))),
        })
        .collect();
    let total: f64 = cells.iter().sum();
    cells.iter_mut().for_each(|p| *p /= total);
    Point {
        means: MEANS.iter().map(|m| value(model, m.0)).collect(),
        omega: model.random_effects[0].covariance.clone(),
        variance: value(model, "SIGMA_ADD").powi(2),
        cells,
    }
}

/// Whether mean parameter `p` applies in cell `c`.
fn applies(p: usize, c: usize) -> bool {
    let (_, _, race, sex) = MEANS[p];
    race.is_none_or(|k| k == c / 2) && sex.is_none_or(|k| k == c % 2)
}

fn cell_mean(point: &Point, c: usize) -> [f64; 3] {
    let mut mean = [0.0; 3];
    for (p, value) in point.means.iter().enumerate() {
        if applies(p, c) {
            mean[MEANS[p].1] += value;
        }
    }
    mean
}

/// `A^-1 B` and `ln |A|` by Gaussian elimination with no pivoting (`A` positive definite).
fn solve(a: &[Vec<f64>], b: &[Vec<f64>]) -> (Vec<Vec<f64>>, f64) {
    let n = a.len();
    let mut rows: Vec<Vec<f64>> = a.iter().zip(b).map(|(a, b)| [&a[..], b].concat()).collect();
    let mut log_determinant = 0.0;
    for i in 0..n {
        let pivot = rows[i][i];
        log_determinant += math::ln(pivot);
        rows[i].iter_mut().for_each(|v| *v /= pivot);
        let above = rows[i].clone();
        for (j, row) in rows.iter_mut().enumerate() {
            if j != i {
                let factor = row[i];
                for (entry, above) in row.iter_mut().zip(&above) {
                    *entry -= factor * above;
                }
            }
        }
    }
    let solution = rows.into_iter().map(|row| row[n..].to_vec()).collect();
    (solution, log_determinant)
}

/// One cell of one subject: its log weight and density, and `(a, b, z)`'s conditional moments.
struct Conditional {
    cell: usize,
    log_density: f64,
    mean: [f64; 3],
    covariance: Vec<Vec<f64>>,
}

fn conditionals(point: &Point, subject: &Subject) -> Vec<Conditional> {
    // The data are `H (a, b, z) + e`, the weight with no error.
    let mut h: Vec<[f64; 3]> = TIMES.iter().map(|t| [1.0, *t, 0.0]).collect();
    let mut observed = subject.y.clone();
    if let Some(z) = subject.z {
        h.push([0.0, 0.0, 1.0]);
        observed.push(z);
    }
    let n = h.len();
    // `Omega H'`, then `S = H Omega H' + R`.
    let cross: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            h.iter()
                .map(|row| (0..3).map(|j| point.omega[i][j] * row[j]).sum())
                .collect()
        })
        .collect();
    let mut s = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            s[i][j] = (0..3).map(|k| h[i][k] * cross[k][j]).sum();
        }
        if i < TIMES.len() {
            s[i][i] += point.variance;
        }
    }
    (0..6)
        .filter(|c| subject.race.is_none_or(|k| k == c / 2))
        .filter(|c| subject.sex.is_none_or(|k| k == c % 2))
        .map(|cell| {
            let prior = cell_mean(point, cell);
            let right: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let fitted: f64 = (0..3).map(|k| h[i][k] * prior[k]).sum();
                    vec![observed[i] - fitted, cross[0][i], cross[1][i], cross[2][i]]
                })
                .collect();
            let (solved, log_determinant) = solve(&s, &right);
            let form: f64 = (0..n).map(|i| right[i][0] * solved[i][0]).sum();
            let constant = n as f64 * math::ln(2.0 * std::f64::consts::PI);
            let gain = |i: usize, column: usize| -> f64 {
                (0..n).map(|k| cross[i][k] * solved[k][column]).sum()
            };
            Conditional {
                cell,
                log_density: math::ln(point.cells[cell])
                    - 0.5 * (constant + log_determinant + form),
                mean: std::array::from_fn(|i| prior[i] + gain(i, 0)),
                covariance: (0..3)
                    .map(|i| (0..3).map(|j| point.omega[i][j] - gain(i, j + 1)).collect())
                    .collect(),
            }
        })
        .collect()
}

fn sum_exp(terms: &[Conditional]) -> f64 {
    let top = terms
        .iter()
        .map(|t| t.log_density)
        .fold(f64::NEG_INFINITY, f64::max);
    top + math::ln(terms.iter().map(|t| math::exp(t.log_density - top)).sum())
}

fn exact(model: &ScientificModel, subjects: &[Subject]) -> f64 {
    let at = point(model);
    -subjects
        .iter()
        .map(|subject| sum_exp(&conditionals(&at, subject)))
        .sum::<f64>()
}

/// What the step is taken by: EM's, or one of two implementations that are plausible and wrong.
#[derive(Clone, Copy, PartialEq)]
enum Step {
    Em,
    /// A missing weight imputed about the reference cell's mean in every cell.
    LiftAtTheReferenceCell,
    /// A subject counted in its most probable cell alone.
    MostProbableCell,
}

/// One EM step from `at`: the means by generalized least squares in the present covariance, the
/// covariance and the residual variance from the conditional second moments, the cells' probabilities.
fn em_step(at: &Point, subjects: &[Subject], step: Step) -> Point {
    let mut weighted: Vec<(f64, Conditional, &Subject)> = Vec::new();
    for subject in subjects {
        let mut found = conditionals(at, subject);
        let total = sum_exp(&found);
        if step == Step::MostProbableCell {
            found.sort_by(|a, b| b.log_density.total_cmp(&a.log_density));
            found.truncate(1);
        }
        let alone = found.len() == 1;
        for mut conditional in found {
            let weight = if alone {
                1.0
            } else {
                math::exp(conditional.log_density - total)
            };
            if step == Step::LiftAtTheReferenceCell && subject.z.is_none() {
                let shifted = cell_mean(at, conditional.cell)[2] - cell_mean(at, 0)[2];
                conditional.mean[2] -= shifted;
            }
            weighted.push((weight, conditional, subject));
        }
    }
    let identity: Vec<Vec<f64>> = (0..3)
        .map(|i| (0..3).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let (precision, _) = solve(&at.omega, &identity);
    let k = MEANS.len();
    let (mut gram, mut right) = (vec![vec![0.0; k]; k], vec![vec![0.0]; k]);
    for (weight, conditional, _) in &weighted {
        for p in (0..k).filter(|p| applies(*p, conditional.cell)) {
            let row = &precision[MEANS[p].1];
            for q in (0..k).filter(|q| applies(*q, conditional.cell)) {
                gram[p][q] += weight * row[MEANS[q].1];
            }
            right[p][0] += weight * (0..3).map(|j| row[j] * conditional.mean[j]).sum::<f64>();
        }
    }
    let means: Vec<f64> = solve(&gram, &right).0.into_iter().map(|r| r[0]).collect();
    let mut next = Point {
        means,
        omega: vec![vec![0.0; 3]; 3],
        variance: 0.0,
        cells: vec![0.0; 6],
    };
    let n = subjects.len() as f64;
    for (weight, conditional, subject) in &weighted {
        let mean = cell_mean(&next, conditional.cell);
        let (m, c) = (&conditional.mean, &conditional.covariance);
        for i in 0..3 {
            for j in 0..3 {
                next.omega[i][j] += weight * (c[i][j] + (m[i] - mean[i]) * (m[j] - mean[j])) / n;
            }
        }
        for (t, y) in TIMES.iter().zip(&subject.y) {
            let residual = y - m[0] - m[1] * t;
            let spread = c[0][0] + 2.0 * t * c[0][1] + t * t * c[1][1];
            next.variance += weight * (residual * residual + spread) / (n * TIMES.len() as f64);
        }
        next.cells[conditional.cell] += weight / n;
    }
    next
}

/// The largest difference between two points, each entry over its own scale.
fn distance(a: &Point, b: &Point) -> f64 {
    let mut largest: f64 = 0.0;
    for (p, (x, y)) in a.means.iter().zip(&b.means).enumerate() {
        let scale = b.omega[MEANS[p].1][MEANS[p].1].sqrt();
        largest = largest.max((x - y).abs() / scale);
    }
    for i in 0..3 {
        for j in 0..3 {
            let scale = (b.omega[i][i] * b.omega[j][j]).sqrt();
            largest = largest.max((a.omega[i][j] - b.omega[i][j]).abs() / scale);
        }
    }
    for (x, y) in a.cells.iter().zip(&b.cells) {
        largest = largest.max((x - y).abs());
    }
    largest.max((a.variance / b.variance - 1.0).abs())
}

fn policy(threads: usize) -> RuntimePolicy {
    RuntimePolicy {
        num_threads: Some(threads),
        ..RuntimePolicy::default()
    }
}

fn two_stage(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::IterativeTwoStageGaussian,
        iterative_two_stage: Some(IterativeTwoStagePolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

fn saem(burn_in: usize, accumulation: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(SaemPolicy {
            chains: 2,
            adaptation_iterations: burn_in / 2,
            burn_in_iterations: burn_in,
            accumulation_iterations: accumulation,
            ..SaemPolicy::default()
        }),
        ..FitConfig::default()
    }
}

fn importance_em(iterations: usize) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy::default()),
        max_iterations: iterations,
        ..FitConfig::default()
    }
}

fn optimum(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> ScientificModel {
    let config = FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-7,
        ..FitConfig::default()
    };
    fit_with_optimizer(OptimizerKind::Rtr, plan, population, &policy(4), &config)
        .unwrap()
        .model
}

/// The two-stage stage's E-step is exact here, so its step is EM's, coordinate by coordinate, and
/// neither wrong implementation's.
#[test]
fn the_two_stage_step_is_the_exact_em_step() {
    let (subjects, population) = data(60);
    let plan = plan();
    // Away from the start's zero shifts, where every cell has one mean and nothing tells them apart.
    let start = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(2)).unwrap();
    let from = point(&start.model);
    let moved = plan.with_model_values(start.model).unwrap();
    let fit = fit_iterative_two_stage(&moved, &population, &policy(4), &two_stage(1)).unwrap();
    let direct = exact(&moved.model, &subjects);
    let reported = fit.iterations[0].laplace_objective;
    assert!(
        (reported - direct).abs() < 1e-8 * direct.abs(),
        "{reported} {direct}"
    );
    let found = point(&fit.model);
    let em = distance(&found, &em_step(&from, &subjects, Step::Em));
    eprintln!("from the exact step {em}");
    assert!(em < 1e-5, "the stage's step is {em} from the exact one");
    for wrong in [Step::LiftAtTheReferenceCell, Step::MostProbableCell] {
        let far = distance(&found, &em_step(&from, &subjects, wrong));
        eprintln!("from a wrong step {far}");
        assert!(far > 1e-3, "a wrong step is only {far} away");
    }
    let named: std::collections::BTreeSet<&str> = fit.iterations[0]
        .population_moves
        .iter()
        .map(|m| m.population.0.as_str())
        .collect();
    assert_eq!(named, MEANS.iter().map(|m| m.0).collect());
}

/// Issue #494: under a prior on cell logits, on a covariate's mean and on the whole joint covariance,
/// the posterior mode `rtr` finds is a fixed point of the step, and is not one of the step without
/// the prior.
#[test]
fn a_prior_on_the_joint_block_and_the_logits_has_the_marginal_fits_mode() {
    let (_, population) = data(60);
    let plan = plan();
    let frem = plan.frem().unwrap();
    let covariates = frem.covariates.iter().map(|c| &c.effect.0);
    let effects: Vec<&String> = (plan.eta_ids.iter().map(|id| &id.0))
        .chain(covariates)
        .collect();
    let q = effects.len();
    let identity: Vec<Vec<f64>> = (0..q)
        .map(|i| (0..q).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let normal = |id: &str, mean: f64, sd: f64| {
        json!({"kind": "scalar", "parameter": id, "measure": "natural",
            "family": {"kind": "normal", "mean": mean, "dispersion": {"sd": sd}}})
    };
    let logits = &frem.categories.as_ref().unwrap().logits;
    let mut factors: Vec<Value> = logits.iter().map(|id| normal(&id.0, 1.0, 0.5)).collect();
    for k in frem.free_means() {
        let covariate = &frem.covariates[k];
        factors.push(normal(&covariate.mean.0, frem.means[k] + 1.0, 0.3));
    }
    factors.push(json!({"kind": "inverse_wishart", "effects": effects,
        "input": {"convention": "mode", "matrix": identity, "df": 20.0}}));
    let under = |config: FitConfig| FitConfig {
        population_prior: Some(Box::new(
            serde_json::from_value(json!({
                "schema_version": "mantra.population-prior/v1alpha1", "factors": factors}))
            .unwrap(),
        )),
        ..config
    };
    let config = under(FitConfig {
        max_iterations: 200,
        gradient_tolerance: 1e-7,
        ..FitConfig::default()
    });
    let map = fit_with_optimizer(OptimizerKind::Rtr, &plan, &population, &policy(4), &config);
    let at = plan.with_model_values(map.unwrap().model).unwrap();
    let change = |config: &FitConfig| {
        let moved = fit_iterative_two_stage(&at, &population, &policy(4), config).unwrap();
        moved.iterations[0].chart_change.expect("an iteration")
    };
    let moved = change(&under(two_stage(1)));
    assert!(moved < 1e-4, "the posterior mode moved by {moved}");
    assert!(change(&two_stage(1)) > 1e-2);
}

/// The marginal optimum `rtr` finds is a fixed point, and the stage reaches it.
#[test]
fn the_two_stage_stage_ends_at_the_exact_optimum() {
    let (subjects, population) = data(60);
    let plan = plan();
    let best = optimum(&plan, &population);
    let direct = exact(&best, &subjects);
    let at = plan.with_model_values(best).unwrap();
    let moved = fit_iterative_two_stage(&at, &population, &policy(4), &two_stage(1)).unwrap();
    let change = moved.iterations[0].chart_change.expect("an iteration");
    assert!(change < 1e-4, "the optimum moved by {change}");
    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(80)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!(
        "two-stage {excess} {:?} after {}",
        fit.stop,
        fit.iterations.len()
    );
    // A mean the regression leaves out still creeps to the optimum by the surrogate: it is 0.004
    // above after the 80 iterations, on its budget.
    assert!((-1e-6..1e-4).contains(&excess), "it ends {excess} above");
    assert!(fit.iterations.len() < 60, "{} steps", fit.iterations.len());
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_reach_the_exact_optimum() {
    let (subjects, population) = data(60);
    let plan = plan();
    let direct = exact(&optimum(&plan, &population), &subjects);
    let fit = fit_saem(&plan, &population, &policy(4), &saem(150, 300)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("SAEM {excess} {:?}", fit.stop);
    assert!((-1e-6..0.2).contains(&excess), "SAEM ends {excess} above");
    let fit = fit_importance_em(&plan, &population, &policy(4), &importance_em(60)).unwrap();
    let excess = exact(&fit.model, &subjects) - direct;
    eprintln!("importance EM {excess} {:?}", fit.stop);
    assert!((-1e-6..0.2).contains(&excess), "it ends {excess} above");
}

/// `stage`'s model as bytes, equal at 1, 2 and 8 threads.
fn is_the_same_at_any_thread_count(stage: impl Fn(&RuntimePolicy) -> ScientificModel) {
    let run = |threads| serde_json::to_string(&stage(&policy(threads))).unwrap();
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

#[test]
fn the_two_stage_stage_is_the_same_at_any_thread_count() {
    let (_, population) = data(12);
    let plan = plan();
    is_the_same_at_any_thread_count(|policy| {
        let fit = fit_iterative_two_stage(&plan, &population, policy, &two_stage(3));
        fit.unwrap().model
    });
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_are_the_same_at_any_thread_count() {
    let (_, population) = data(12);
    let plan = plan();
    is_the_same_at_any_thread_count(|policy| {
        let fit = fit_saem(&plan, &population, policy, &saem(4, 4));
        fit.unwrap().model
    });
    is_the_same_at_any_thread_count(|policy| {
        let fit = fit_importance_em(&plan, &population, policy, &importance_em(2));
        fit.unwrap().model
    });
}

/// A held shift, of an effect or of a covariate, and held logits stay where they are.
#[test]
fn held_shifts_and_logits_do_not_move() {
    let (_, population) = data(30);
    let mut held = vec!["RACE_B_A".to_string(), "SEX_M_WT".to_string()];
    held.extend((1..6).map(|c| logit(c / 2, c % 2)));
    let targets = held.iter().map(|id| HeldTarget::Parameter {
        id: SemanticId(id.clone()),
    });
    let request = HeldParameterRequest::new(targets.collect());
    let plan = plan();
    let resolved = resolve_held_parameters(&plan.model, &request).unwrap();
    let plan = plan.with_held_parameters(&resolved).unwrap();
    let fit = fit_iterative_two_stage(&plan, &population, &policy(4), &two_stage(3)).unwrap();
    for id in &held {
        assert_eq!(value(&fit.model, id), value(&plan.model, id), "{id} moved");
    }
    assert_ne!(value(&fit.model, "RACE_A_A"), 0.0);
    assert_ne!(value(&fit.model, "RACE_B_WT"), 0.0);
}

/// The nonlinear plan of the capability matrix, its typical values on the log chart: the stages
/// take it, and the closed form moves every typical value, mean and shift.
#[test]
fn a_nonlinear_plan_moves_every_mean_in_closed_form() {
    let read = |what: &str| {
        let name = format!("fixtures/frem/one_compartment_oral_frem_categorical.{what}.json");
        std::fs::read(root().join(name)).unwrap()
    };
    let package = load_model_package(&read("model")).unwrap().package;
    let plan = package.compile().unwrap();
    let events = load_event_document(&read("events")).unwrap();
    let population = compile_event_document(&events.document).unwrap();
    // The fixture may hold fewer subjects than the block has free coordinates: this asks whether
    // the stages run, not what they estimate.
    let fewer = |config: FitConfig| FitConfig {
        allow_fewer_subjects_than_omega_coordinates: true,
        ..config
    };
    let policy = policy(4);
    let fit = fit_iterative_two_stage(&plan, &population, &policy, &fewer(two_stage(2))).unwrap();
    let named: std::collections::BTreeSet<&str> = fit.iterations[0]
        .population_moves
        .iter()
        .map(|m| m.population.0.as_str())
        .collect();
    let expected = [
        "CL",
        "D_RACE_A_AGE",
        "D_RACE_A_V",
        "D_RACE_B_CL",
        "D_RACE_B_WT",
        "Ka",
        "MU_AGE",
        "MU_WT",
        "V",
    ];
    assert_eq!(named, expected.into_iter().collect(), "{:?}", fit.stop);
    let models = [
        fit.model,
        fit_saem(&plan, &population, &policy, &fewer(saem(4, 4)))
            .unwrap()
            .model,
        fit_importance_em(&plan, &population, &policy, &fewer(importance_em(2)))
            .unwrap()
            .model,
    ];
    for model in models {
        for id in ["CL", "D_RACE_B_CL", "D_RACE_A_AGE", "LOGIT_RACE_A"] {
            assert_ne!(value(&model, id), value(&plan.model, id), "{id} stayed");
        }
    }
}
