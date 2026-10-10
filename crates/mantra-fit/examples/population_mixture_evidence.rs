//! Quantitative evidence for `population_mixture`/`gauss_hermite_cohort` (issue #175).
//!
//! Writes `validation/population_mixture/reports/evidence.json` (`--mode full`) or
//! `evidence_smoke.json` beside it (`--mode smoke`, the default):
//!
//! - **two_class_recovery** — the primary evidence (mirrors `tests/population_mixture_recovery.rs`,
//!   which is the every-commit gate; this section restates the same numbers for the README table):
//!   `Rtr` and `Lbfgs` separating two class-typical clearances from a shared/near-shared starting
//!   guess, `MixtureWeights::Fit` recovering an unbalanced split, and a naive single-class fit on
//!   the same data failing to separate anything. Each of those fits also reports how it ended
//!   (`fit_summary`: the fitter's `converged`, the stopping test, the objective, the rejected
//!   steps, the smallest Omega eigenvalue and the boundary diagnostics), so a fit that stops short
//!   of an optimum, or at one where Omega is nearly singular, is in the table (issue #272).
//! - **study1** — a scaled-down reproduction of Krzyzanski (2026, JPKPD, `refs/Krzyzanski-2026-Mixture.pdf`)
//!   Study I: `gauss_hermite_cohort` N-cohort mixtures (`N = 2, 3`) and the paper's own "1-cohort =
//!   naive pooled" baseline, fit to dense, mixed (issue #175: half the subjects dense, half
//!   one-observation-per-subject, within a single population), and (`--mode full` only) all-sparse
//!   one-observation-per-subject synthetic data, compared against MANTRA's own default
//!   continuous-Omega `Rtr` fit. **MANTRA has no NONMEM and does not reproduce the paper's
//!   FOCE/IMP/SAEM methods** — see `validation/population_mixture/README.md` for the exact
//!   substitution this makes and why; this is a qualitative echo of the paper's comparison, not a
//!   literal parity claim.
//!
//! `--mode smoke` (default, what `just validation` runs): 2 replicate seeds, dense and mixed data.
//! `--mode full` (`just validation-population-mixture-full`): 10 replicate seeds, dense, sparse,
//! and mixed.
//! `validation/scripts/plot_population_mixture.py` renders the figures and README tables from this
//! file; nothing in the README's evidence block is typed by hand. The generator and model builders
//! are shared with `tests/population_mixture_recovery.rs` via `tests/support/population_mixture.rs`.

#[path = "../tests/support/population_mixture.rs"]
mod support;

use mantra_fit::OptimizerKind;
use serde_json::{json, Value};
use support::{
    balanced_truth_population, fit, fit_summary, fixed_value, generate_study1_replicate,
    naive_one_class_model, study1_cohort_estimate, study1_cohort_model, study1_continuous_estimate,
    study1_continuous_model, study1_naive_pooled_estimate, study1_naive_pooled_model,
    two_class_mixture_model, Study1Estimate, CL_FAST, CL_SLOW, NAIVE_CL_TOLERANCE,
    NAIVE_EXPECTED_CL, NAIVE_EXPECTED_OMEGA_CL, NAIVE_OMEGA_CL_RELATIVE_TOLERANCE, STUDY1_TRUE_CL,
    STUDY1_TRUE_CV, STUDY1_TRUE_OMEGA_CL, STUDY1_TRUE_OMEGA_V, STUDY1_TRUE_V,
};

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

/// The iteration budget of every two-class fit.
const TWO_CLASS_ITERATIONS: usize = 60;

fn two_class_recovery_evidence() -> Value {
    let midpoint = 0.5 * (CL_SLOW + CL_FAST);

    let rtr_model = two_class_mixture_model(
        midpoint,
        midpoint,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let rtr_result = fit(
        &rtr_model,
        &balanced_truth_population(),
        OptimizerKind::Rtr,
        TWO_CLASS_ITERATIONS,
    );
    let (rtr_slow, rtr_fast) = (
        fixed_value(&rtr_result, "CL_SLOW"),
        fixed_value(&rtr_result, "CL_FAST"),
    );

    let (slow_start, fast_start) = (midpoint - 0.2, midpoint + 0.2);
    let lbfgs_model = two_class_mixture_model(
        slow_start,
        fast_start,
        json!({"kind": "fixed", "values": [0.5, 0.5]}),
    );
    let lbfgs_result = fit(
        &lbfgs_model,
        &balanced_truth_population(),
        OptimizerKind::Lbfgs,
        TWO_CLASS_ITERATIONS,
    );
    let (lbfgs_slow, lbfgs_fast) = (
        fixed_value(&lbfgs_result, "CL_SLOW"),
        fixed_value(&lbfgs_result, "CL_FAST"),
    );

    let naive_result = fit(
        &naive_one_class_model(midpoint),
        &balanced_truth_population(),
        OptimizerKind::Rtr,
        TWO_CLASS_ITERATIONS,
    );
    let naive_cl = fixed_value(&naive_result, "CL");

    let weights_model = two_class_mixture_model(
        CL_SLOW,
        CL_FAST,
        json!({"kind": "fit", "initial": [0.5, 0.5]}),
    );
    let weights_result = fit(
        &weights_model,
        &support::truth_population(3),
        OptimizerKind::Rtr,
        TWO_CLASS_ITERATIONS,
    );
    let fitted_mixture = weights_result
        .model
        .population_mixture
        .as_ref()
        .expect("fitted model keeps its population_mixture");
    let weights = fitted_mixture.weights.values();

    let summary = |result| fit_summary(result, TWO_CLASS_ITERATIONS);
    json!({
        "truth": {"cl_slow": CL_SLOW, "cl_fast": CL_FAST},
        "rtr": {
            "cl_slow": rtr_slow,
            "cl_fast": rtr_fast,
            "converged": rtr_result.converged,
            "fit": summary(&rtr_result),
        },
        "lbfgs": {
            "cl_slow": lbfgs_slow,
            "cl_fast": lbfgs_fast,
            "converged": lbfgs_result.converged,
            "fit": summary(&lbfgs_result),
        },
        "naive_control": {
            "cl": naive_cl,
            "converged": naive_result.converged,
            "fit": summary(&naive_result),
            "start_cl": midpoint,
            "expected_cl": NAIVE_EXPECTED_CL,
            "expected_omega_cl": NAIVE_EXPECTED_OMEGA_CL,
            "cl_tolerance": NAIVE_CL_TOLERANCE,
            "omega_cl_relative_tolerance": NAIVE_OMEGA_CL_RELATIVE_TOLERANCE,
        },
        "weights_rtr": {
            "w_slow": weights[0],
            "w_fast": weights[1],
            "true_w_slow": 0.3,
            "fit": summary(&weights_result),
        },
    })
}

struct Cell {
    config: &'static str,
    design: &'static str,
    estimates: Vec<Study1Estimate>,
}

impl Cell {
    fn to_json(&self) -> Value {
        let cl = median(self.estimates.iter().map(|e| e.cl).collect());
        let v = median(self.estimates.iter().map(|e| e.v).collect());
        let omega_cl = median(self.estimates.iter().map(|e| e.omega_cl).collect());
        let omega_v = median(self.estimates.iter().map(|e| e.omega_v).collect());
        let cv = median(self.estimates.iter().map(|e| e.cv).collect());
        let converged = self.estimates.iter().filter(|e| e.converged).count();
        let pct_diff = |estimate: f64, truth: f64| 100.0 * (estimate - truth) / truth;
        json!({
            "config": self.config,
            "design": self.design,
            "replicates": self.estimates.len(),
            "converged": converged,
            "median_cl": cl,
            "median_v": v,
            "median_omega_cl": omega_cl,
            "median_omega_v": omega_v,
            "median_cv": cv,
            "pct_diff_cl": pct_diff(cl, STUDY1_TRUE_CL),
            "pct_diff_v": pct_diff(v, STUDY1_TRUE_V),
            "pct_diff_omega_cl": pct_diff(omega_cl, STUDY1_TRUE_OMEGA_CL),
            "pct_diff_omega_v": pct_diff(omega_v, STUDY1_TRUE_OMEGA_V),
            "pct_diff_cv": pct_diff(cv, STUDY1_TRUE_CV),
        })
    }
}

fn study1_evidence(seeds: &[u64], designs: &[&'static str]) -> Value {
    let replicates: Vec<_> = seeds
        .iter()
        .map(|&seed| generate_study1_replicate(seed))
        .collect();

    let mut cells = Vec::new();
    for &design in designs {
        let population_of = |index: usize| -> &mantra_data::SegmentedPopulation {
            match design {
                "dense" => &replicates[index].dense,
                "sparse" => &replicates[index].sparse,
                "mixed" => &replicates[index].mixed,
                other => panic!("study1_evidence: unknown design '{other}'"),
            }
        };

        let naive_estimates: Vec<_> = (0..replicates.len())
            .map(|i| {
                let result = fit(
                    &study1_naive_pooled_model(),
                    population_of(i),
                    OptimizerKind::Rtr,
                    150,
                );
                study1_naive_pooled_estimate(&result)
            })
            .collect();
        cells.push(Cell {
            config: "naive_pooled",
            design,
            estimates: naive_estimates,
        });

        for n in [2usize, 3] {
            let estimates: Vec<_> = (0..replicates.len())
                .map(|i| {
                    let result = fit(
                        &study1_cohort_model(n),
                        population_of(i),
                        OptimizerKind::Rtr,
                        150,
                    );
                    study1_cohort_estimate(&result)
                })
                .collect();
            cells.push(Cell {
                config: if n == 2 { "cohort_2x2" } else { "cohort_3x3" },
                design,
                estimates,
            });
        }

        let continuous_estimates: Vec<_> = (0..replicates.len())
            .map(|i| {
                let result = fit(
                    &study1_continuous_model(),
                    population_of(i),
                    OptimizerKind::Rtr,
                    150,
                );
                study1_continuous_estimate(&result)
            })
            .collect();
        cells.push(Cell {
            config: "continuous_reference",
            design,
            estimates: continuous_estimates,
        });
    }

    json!({
        "truth": {
            "cl": STUDY1_TRUE_CL,
            "v": STUDY1_TRUE_V,
            "omega_cl": STUDY1_TRUE_OMEGA_CL,
            "omega_v": STUDY1_TRUE_OMEGA_V,
            "cv": STUDY1_TRUE_CV,
        },
        "seeds": seeds,
        "cells": cells.iter().map(Cell::to_json).collect::<Vec<_>>(),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "smoke";
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = match args[i + 1].as_str() {
                    "smoke" => "smoke",
                    "full" => "full",
                    other => panic!("--mode expects smoke|full, got '{other}'"),
                };
                i += 2;
            }
            _ => i += 1,
        }
    }

    let (seeds, designs): (Vec<u64>, &[&str]) = if mode == "full" {
        ((1..=10).collect(), &["dense", "sparse", "mixed"])
    } else {
        (vec![1, 2], &["dense", "mixed"])
    };

    let evidence = json!({
        "mode": mode,
        "two_class_recovery": two_class_recovery_evidence(),
        "study1": study1_evidence(&seeds, designs),
    });

    // A smoke run writes only the smoke-marked report, never the full study's (issue #273).
    let file = if mode == "smoke" {
        "evidence_smoke.json"
    } else {
        "evidence.json"
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../validation/population_mixture/reports")
        .join(file);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&evidence).unwrap() + "\n",
    )
    .unwrap();

    println!("wrote {} (mode={mode})", path.display());
    for cell in evidence["study1"]["cells"].as_array().unwrap() {
        println!(
            "  {:<20} {:<7} CL {:+.1}% V {:+.1}% omega_CL {:+.1}% omega_V {:+.1}% CV {:+.1}% ({}/{} converged)",
            cell["config"].as_str().unwrap(),
            cell["design"].as_str().unwrap(),
            cell["pct_diff_cl"].as_f64().unwrap(),
            cell["pct_diff_v"].as_f64().unwrap(),
            cell["pct_diff_omega_cl"].as_f64().unwrap(),
            cell["pct_diff_omega_v"].as_f64().unwrap(),
            cell["pct_diff_cv"].as_f64().unwrap(),
            cell["converged"].as_u64().unwrap(),
            cell["replicates"].as_u64().unwrap(),
        );
    }
}
