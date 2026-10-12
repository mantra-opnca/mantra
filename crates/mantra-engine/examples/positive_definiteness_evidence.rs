//! Evidence for `mantra_model::cholesky`'s positive-definiteness test (issue #278), for
//! `validation/positive_definiteness/`.
//!
//! The routine tests each pivot as a fraction of its own diagonal entry against
//! `CHOLESKY_RELATIVE_PIVOT_FLOOR`. It used to test the pivot itself against an absolute `1e-14`,
//! which is kept here as the naive control (`absolute_rule`), not shared with production.
//!
//! 1. **Rank-deficient matrices.** Sample covariances of `n` observations from `n` replicates have
//!    rank at most `n - 1` by construction (checked by an independent singular-value
//!    decomposition). How many each rule accepts, with the data in three power-of-two units (the
//!    same matrices, exactly rescaled), and how many any threshold on the pivot fraction would:
//!    a positive-definiteness test is not a rank test.
//! 2. **Full-rank matrices.** The same shapes from `4 n` replicates: every one must factor.
//! 3. **The verdict by scale.** A 2x2 matrix with a known pivot fraction, at scales from `2^-66`
//!    to `2^66` (even powers of two: exact rescalings of the factor too).
//! 4. **What the factor is good for.** `L = [[0.3, 0], [0.05, p]]`: the pivot recovered from
//!    `L L^T` against `p`, beside `eps / fraction`.
//! 5. **The damping floor.** The damping an indefinite matrix gets, as a fraction of the matrix,
//!    by its units; and the attempts a singular matrix of scale `1e12` needs.
//! 6. **A covariance declared by its factor.** `validation/basic`'s model with Omega's factor
//!    given a last pivot from `1e-1` to `1e-12`, declared by that factor (`covariance_cholesky`)
//!    and, as the control, by the matrix `L L^T`: whether the package compiles, the pivot the plan
//!    carries, the population objective, and whether the model written out and read back is the
//!    same one. And the two checked-in fixtures at a pivot of `1e-9`.
//!
//! Run by `just positive-definiteness` (part of `just validation`); writes
//! `validation/positive_definiteness/reports/positive_definiteness.json`.

use mantra_engine::{evaluate_population, KeyedRng};
use mantra_model::{
    cholesky, cholesky_with_damping_floor_in_units, covariance_from_lower, damping_floor,
    diagonal_unit, factor_with_damping_floor, load_model_package, min_relative_pivot,
    RuntimePolicy, ScientificModel, CHOLESKY_RELATIVE_PIVOT_FLOOR, DAMPING_FLOOR_MARGIN,
};
use serde_json::json;

const TRIALS: usize = 2000;
const THRESHOLDS: [f64; 9] = [1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8];

/// The factorization with no verdict of its own: each pivot beside the diagonal entry it is the
/// pivot of, or `None` once a pivot is not positive.
#[allow(clippy::needless_range_loop)]
fn pivots(matrix: &[Vec<f64>]) -> Option<Vec<(f64, f64)>> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    let mut found = Vec::with_capacity(n);
    for i in 0..n {
        for j in 0..=i {
            let correction: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            if i == j {
                let pivot = matrix[i][i] - correction;
                if !(pivot.is_finite() && pivot > 0.0) {
                    return None;
                }
                found.push((pivot, matrix[i][i]));
                lower[i][j] = pivot.sqrt();
            } else {
                lower[i][j] = (matrix[i][j] - correction) / lower[j][j];
            }
        }
    }
    Some(found)
}

/// Every pivot above `threshold` of its own diagonal entry: production's rule at
/// `CHOLESKY_RELATIVE_PIVOT_FLOOR`, and what any other threshold on the fraction would accept.
fn fraction_rule(pivots: &[(f64, f64)], threshold: f64) -> bool {
    pivots
        .iter()
        .all(|&(pivot, diagonal)| pivot > threshold * diagonal)
}

fn smallest_fraction(pivots: &[(f64, f64)]) -> f64 {
    pivots
        .iter()
        .map(|&(pivot, diagonal)| pivot / diagonal)
        .fold(f64::INFINITY, f64::min)
}

/// The rule before issue #278: every pivot above an absolute `1e-14`.
fn absolute_rule(matrix: &[Vec<f64>]) -> bool {
    pivots(matrix).is_some_and(|pivots| pivots.iter().all(|&(pivot, _)| pivot > 1e-14))
}

fn sample_covariance(
    observations: usize,
    replicates: usize,
    data_scale: f64,
    rng: &mut KeyedRng,
) -> Vec<Vec<f64>> {
    let draws: Vec<Vec<f64>> = (0..replicates)
        .map(|_| {
            (0..observations)
                .map(|_| data_scale * rng.sample_standard_normal())
                .collect()
        })
        .collect();
    let mean: Vec<f64> = (0..observations)
        .map(|i| draws.iter().map(|draw| draw[i]).sum::<f64>() / replicates as f64)
        .collect();
    (0..observations)
        .map(|i| {
            (0..observations)
                .map(|j| {
                    draws
                        .iter()
                        .map(|draw| (draw[i] - mean[i]) * (draw[j] - mean[j]))
                        .sum::<f64>()
                        / (replicates as f64 - 1.0)
                })
                .collect()
        })
        .collect()
}

fn singular_value_ratio(matrix: &[Vec<f64>]) -> f64 {
    let n = matrix.len();
    let values = nalgebra::DMatrix::from_fn(n, n, |i, j| matrix[i][j])
        .svd(false, false)
        .singular_values;
    let largest = values.iter().cloned().fold(0.0_f64, f64::max);
    let smallest = values.iter().cloned().fold(f64::INFINITY, f64::min);
    smallest / largest
}

fn quantile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        None
    } else {
        Some(sorted[((sorted.len() - 1) as f64 * p).round() as usize])
    }
}

fn sample_covariances(observations: usize, replicates: usize, kind: &str) -> serde_json::Value {
    let mut by_scale = Vec::new();
    // Powers of two, so the same draws in other units are the same matrix exactly rescaled.
    for (label, data_scale) in [
        ("2^-66", 2f64.powi(-33)),
        ("1", 1.0),
        ("2^20", 2f64.powi(10)),
    ] {
        let (mut production, mut absolute, mut not_positive) = (0usize, 0usize, 0usize);
        let mut by_threshold = [0usize; THRESHOLDS.len()];
        let mut fractions = Vec::new();
        let mut largest_singular_ratio = 0.0_f64;
        let mut smallest_singular_ratio = f64::INFINITY;
        for trial in 0..TRIALS {
            // The same draws at every scale: only the units of the data change.
            let mut rng = KeyedRng::new(
                278,
                None,
                trial,
                &format!("{kind}-{observations}"),
                "sample-covariance",
            );
            let matrix = sample_covariance(observations, replicates, data_scale, &mut rng);
            let ratio = singular_value_ratio(&matrix);
            largest_singular_ratio = largest_singular_ratio.max(ratio);
            smallest_singular_ratio = smallest_singular_ratio.min(ratio);
            let accepted = cholesky(&matrix).is_ok();
            production += accepted as usize;
            absolute += absolute_rule(&matrix) as usize;
            match pivots(&matrix) {
                None => {
                    not_positive += 1;
                    assert!(!accepted, "production accepted a non-positive pivot");
                }
                Some(pivots) => {
                    assert_eq!(
                        accepted,
                        fraction_rule(&pivots, CHOLESKY_RELATIVE_PIVOT_FLOOR),
                        "production's verdict is the pivot fraction against its floor"
                    );
                    fractions.push(smallest_fraction(&pivots));
                    for (count, threshold) in by_threshold.iter_mut().zip(THRESHOLDS) {
                        *count += fraction_rule(&pivots, threshold) as usize;
                    }
                }
            }
        }
        fractions.sort_by(f64::total_cmp);
        by_scale.push(json!({
            "matrix_scale": label,
            "matrix_scale_value": data_scale * data_scale,
            "data_scale": data_scale,
            "trials": TRIALS,
            "non_positive_pivot": not_positive,
            "accepted_by_production": production,
            "accepted_by_absolute_rule": absolute,
            "accepted_by_fraction_threshold": THRESHOLDS
                .iter()
                .zip(by_threshold)
                .map(|(threshold, count)| json!({ "threshold": threshold, "accepted": count }))
                .collect::<Vec<_>>(),
            "positive_pivot_fraction": {
                "median": quantile(&fractions, 0.5),
                "p99": quantile(&fractions, 0.99),
                "largest": fractions.last(),
                "smallest": fractions.first(),
            },
            "singular_value_ratio": {
                "smallest": smallest_singular_ratio,
                "largest": largest_singular_ratio,
            },
        }));
    }
    json!({
        "observations": observations,
        "replicates": replicates,
        "rank_at_most": observations.min(replicates - 1),
        "by_scale": by_scale,
    })
}

fn verdict_grid() -> serde_json::Value {
    // Even powers of two: the square of a power-of-two unit, an exact congruence.
    let exponents = [-66, -32, 0, 32, 66];
    let mut rows = Vec::new();
    for k in (2..=18).step_by(2) {
        let fraction = 10f64.powi(-k);
        // `[[1, r], [r, 1]]` with `1 - r^2 = fraction`, as stored.
        let r = (1.0 - fraction).sqrt();
        let unit_matrix = vec![vec![1.0, r], vec![r, 1.0]];
        let unit_pivots = pivots(&unit_matrix);
        let stored_fraction = unit_pivots.as_deref().map(smallest_fraction);
        let above_floor = unit_pivots
            .as_deref()
            .is_some_and(|pivots| fraction_rule(pivots, CHOLESKY_RELATIVE_PIVOT_FLOOR));
        let cells: Vec<serde_json::Value> = exponents
            .iter()
            .map(|&exponent| {
                let scale = 2f64.powi(exponent);
                let matrix: Vec<Vec<f64>> = unit_matrix
                    .iter()
                    .map(|row| row.iter().map(|value| value * scale).collect())
                    .collect();
                json!({
                    "scale_exponent_of_two": exponent,
                    "scale": scale,
                    "production": cholesky(&matrix).is_ok(),
                    "absolute_rule": absolute_rule(&matrix),
                })
            })
            .collect();
        rows.push(json!({
            "intended_fraction": fraction,
            "stored_fraction": stored_fraction,
            "stored_fraction_above_floor": above_floor,
            "cells": cells,
        }));
    }
    json!({ "scale_exponents_of_two": exponents, "rows": rows })
}

fn recovered_pivot() -> serde_json::Value {
    // The fixtures of the #280 conditioning tests (`mantra-fit`'s in-crate one) and study
    // (`validation/omega_conditioning`): the last pivot of the factor is `p`.
    let fixtures: [(&str, Vec<Vec<f64>>); 2] = [
        (
            "[[0.3, 0], [0.05, p]]",
            vec![vec![0.3, 0.0], vec![0.05, f64::NAN]],
        ),
        (
            "[[0.23, 0, 0], [0.02, 0.17, 0], [0.03, 0.01, p]]",
            vec![
                vec![0.23, 0.0, 0.0],
                vec![0.02, 0.17, 0.0],
                vec![0.03, 0.01, f64::NAN],
            ],
        ),
    ];
    let fixtures: Vec<serde_json::Value> = fixtures
        .into_iter()
        .map(|(label, template)| {
            let n = template.len();
            let rows: Vec<serde_json::Value> = (1..=10)
                .map(|exponent| {
                    let pivot = 10f64.powi(-exponent);
                    let mut lower = template.clone();
                    lower[n - 1][n - 1] = pivot;
                    let matrix: Vec<Vec<f64>> = (0..n)
                        .map(|i| {
                            (0..n)
                                .map(|j| (0..n).map(|k| lower[i][k] * lower[j][k]).sum())
                                .collect()
                        })
                        .collect();
                    let off_pivot: f64 = lower[n - 1][..n - 1].iter().map(|v| v * v).sum();
                    let exact_fraction = pivot * pivot / (off_pivot + pivot * pivot);
                    let factored = cholesky(&matrix).ok();
                    json!({
                        "pivot": pivot,
                        "exact_fraction": exact_fraction,
                        "accepted_by_production": factored.is_some(),
                        "accepted_by_absolute_rule": absolute_rule(&matrix),
                        "fraction_of_factor":
                            factored.as_ref().map(|l| min_relative_pivot(l, &matrix)),
                        "relative_error_of_recovered_pivot": factored
                            .as_ref()
                            .map(|l| (l[n - 1][n - 1] - pivot).abs() / pivot),
                        "eps_over_fraction": f64::EPSILON / exact_fraction,
                    })
                })
                .collect();
            json!({ "lower": label, "rows": rows })
        })
        .collect();
    json!({ "fixtures": fixtures })
}

fn damping() -> serde_json::Value {
    let indefinite = [[1.0, 2.0], [2.0, 1.0]];
    let rows: Vec<serde_json::Value> = [-70, -35, 0, 20, 40]
        .iter()
        .map(|&exponent| {
            let scale = 2f64.powi(exponent);
            let matrix: Vec<Vec<f64>> = indefinite
                .iter()
                .map(|row| row.iter().map(|value| value * scale).collect())
                .collect();
            let unit = diagonal_unit(&matrix);
            let mut in_units = 0.0;
            let factored = cholesky_with_damping_floor_in_units(&matrix, &mut in_units, unit);
            // The schedule before issue #278: the same shift plus an absolute `1e-8`.
            let absolute = scale + 1e-8;
            json!({
                "scale_exponent_of_two": exponent,
                "scale": scale,
                "unit": unit,
                "damping": in_units,
                "damping_over_scale": in_units / scale,
                "factored": factored.is_ok(),
                "absolute_margin_damping_over_scale": absolute / scale,
            })
        })
        .collect();

    let singular = vec![vec![1e12, 1e12], vec![1e12, 1e12]];
    let attempts_with = |margin_only: bool| {
        let mut attempts = 0usize;
        let mut damping = 0.0;
        let attempt = |damping: f64, attempts: &mut usize| {
            *attempts += 1;
            let mut regularized = singular.clone();
            for (i, row) in regularized.iter_mut().enumerate() {
                row[i] += damping;
            }
            cholesky(&regularized).ok()
        };
        let factored = if margin_only {
            // Gershgorin shift (zero here) plus the absolute margin, then tens.
            let mut found = attempt(damping, &mut attempts);
            if found.is_none() {
                damping = DAMPING_FLOOR_MARGIN;
                for _ in 0..16 {
                    found = attempt(damping, &mut attempts);
                    if found.is_some() {
                        break;
                    }
                    damping *= 10.0;
                }
            }
            found.is_some()
        } else {
            factor_with_damping_floor(&singular, &mut damping, 1.0, |damping| {
                Ok(attempt(damping, &mut attempts))
            })
            .expect("no error")
            .is_some()
        };
        json!({ "attempts": attempts, "damping": damping, "factored": factored })
    };
    json!({
        "indefinite": "[[1, 2], [2, 1]] in units of 2^k",
        "rows": rows,
        "singular_at_1e12": {
            "matrix": "[[1e12, 1e12], [1e12, 1e12]]",
            "floor": damping_floor(&singular, 1.0),
            "production": attempts_with(false),
            "absolute_margin": attempts_with(true),
        },
    })
}

/// What a model package does when it is loaded, compiled and evaluated on `people`: the last
/// pivot of the factor its plan carries, the population objective, and whether the plan's model
/// written out and read back compiles to the same factor and the same objective, bit for bit.
fn package_outcome(
    package: &serde_json::Value,
    people: &mantra_data::SegmentedPopulation,
) -> serde_json::Value {
    let attempt = || -> Result<serde_json::Value, String> {
        let bytes = serde_json::to_vec(package).map_err(|error| error.to_string())?;
        let plan = load_model_package(&bytes)
            .map_err(|error| error.to_string())?
            .package
            .compile()
            .map_err(|error| error.to_string())?;
        let lower = plan
            .omega_lower()
            .map_err(|error| error.to_string())?
            .to_vec();
        let policy = RuntimePolicy::default();
        let objective = evaluate_population(&plan, people, &policy)
            .map_err(|error| error.to_string())?
            .objective
            .ok_or_else(|| "a subject failed".to_string())?;
        let written = serde_json::to_string(&plan.model).map_err(|error| error.to_string())?;
        let reread: ScientificModel =
            serde_json::from_str(&written).map_err(|error| error.to_string())?;
        let again = reread.compile().map_err(|error| error.to_string())?;
        let round_trip = again.omega_lower().map_err(|error| error.to_string())?
            == lower.as_slice()
            && evaluate_population(&again, people, &policy)
                .ok()
                .and_then(|evaluation| evaluation.objective)
                .is_some_and(|value| value.to_bits() == objective.to_bits());
        Ok(json!({
            "compiled": true,
            "carried_pivot": lower[lower.len() - 1][lower.len() - 1],
            "objective": objective,
            "round_trip_exact": round_trip,
            "failure": serde_json::Value::Null,
        }))
    };
    attempt().unwrap_or_else(|failure| {
        json!({
            "compiled": false,
            "carried_pivot": serde_json::Value::Null,
            "objective": serde_json::Value::Null,
            "round_trip_exact": serde_json::Value::Null,
            "failure": failure,
        })
    })
}

/// Issue #278, stage 2: one covariance declared by its factor and by its matrix.
fn factor_form() -> serde_json::Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read =
        |path: &str| std::fs::read(root.join(path)).unwrap_or_else(|_| panic!("read {path}"));
    let base: serde_json::Value =
        serde_json::from_slice(&read("validation/basic/fixtures/simple_initial.model.json"))
            .unwrap();
    let people = mantra_data::compile_event_document(
        &mantra_data::load_event_document(&read(
            "validation/basic/fixtures/simple_population.events.json",
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    let rows: Vec<serde_json::Value> = (1..=12)
        .map(|exponent| {
            let pivot = 10f64.powi(-exponent);
            let lower = vec![
                vec![0.23, 0.0, 0.0],
                vec![0.02, 0.17, 0.0],
                vec![0.03, 0.01, pivot],
            ];
            let variance: f64 = lower[2].iter().map(|value| value * value).sum();
            let mut by_factor = base.clone();
            let block = &mut by_factor["scientific_model"]["random_effects"][0];
            block.as_object_mut().unwrap().remove("covariance");
            block["covariance_cholesky"] = json!(lower);
            let mut by_matrix = base.clone();
            by_matrix["scientific_model"]["random_effects"][0]["covariance"] =
                json!(covariance_from_lower(&lower));
            json!({
                "pivot": pivot,
                "pivot_share_of_its_variance": pivot * pivot / variance,
                "by_factor": package_outcome(&by_factor, &people),
                "by_matrix": package_outcome(&by_matrix, &people),
            })
        })
        .collect();
    let fixture = |name: &str| {
        let path = format!("validation/positive_definiteness/fixtures/{name}");
        let package: serde_json::Value = serde_json::from_slice(&read(&path)).unwrap();
        json!({ "fixture": path, "outcome": package_outcome(&package, &people) })
    };
    json!({
        "model": "validation/basic/fixtures/simple_initial.model.json with Omega's factor given the rows (0.23), (0.02, 0.17), (0.03, 0.01, pivot)",
        "subjects": people.subjects.len(),
        "rows": rows,
        "fixtures": [
            fixture("near_singular_omega.factor.model.json"),
            fixture("near_singular_omega.matrix.model.json"),
        ],
    })
}

fn main() {
    let output = std::env::args().nth(1).unwrap_or_else(|| {
        "validation/positive_definiteness/reports/positive_definiteness.json".to_string()
    });
    let shapes = [4usize, 12, 30];
    let report = json!({
        "issue": 278,
        "relative_pivot_floor": CHOLESKY_RELATIVE_PIVOT_FLOOR,
        "damping_floor_margin": DAMPING_FLOOR_MARGIN,
        "thresholds": THRESHOLDS,
        "rank_deficient": shapes
            .iter()
            .map(|&n| sample_covariances(n, n, "rank-deficient"))
            .collect::<Vec<_>>(),
        "full_rank": shapes
            .iter()
            .map(|&n| sample_covariances(n, 4 * n, "full-rank"))
            .collect::<Vec<_>>(),
        "verdict_grid": verdict_grid(),
        "recovered_pivot": recovered_pivot(),
        "damping": damping(),
        "factor_form": factor_form(),
    });
    if let Some(parent) = std::path::Path::new(&output).parent() {
        std::fs::create_dir_all(parent).expect("create the report directory");
    }
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).expect("serialize the report") + "\n",
    )
    .expect("write the report");
    println!("wrote {output}");
}
