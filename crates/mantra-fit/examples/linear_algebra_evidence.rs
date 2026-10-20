//! Issue #68: the recovery evidence for the `linear_algebra` expression node.
//!
//! Writes `validation/linear_algebra/reports/evidence_{smoke,full}.json` (`--mode smoke` or
//! `--mode full`): parameter recovery of the mean clearance `CLC` through the default `Rtr` for a
//! model whose conditional-variance correction is a `solve` over `omega` cells, against the marginal
//! control. `tests/linear_algebra_recovery.rs` asserts the same claim under `just check-heavy` on the
//! identical `support/linear_algebra.rs` code.
//!
//! Run: `cargo run -p mantra-fit --release --example linear_algebra_evidence -- --mode smoke`

use mantra_types::math;
#[path = "../tests/support/linear_algebra.rs"]
mod scenario;
#[path = "../tests/support/omega_sigma.rs"]
mod support;

use scenario::{
    cohort, conditional_variance, document, five_cohort, five_covariance, five_document,
    five_explained_variance, five_held_request, five_records, five_slope_value, five_start_plan,
    records, start_plan, PATH_A, PATH_C, PATH_D, SEEDS, TRUE_CLC, TRUE_OMEGA, TRUE_V,
};
use serde_json::json;
use support::{fit, median};

fn main() {
    let raw: Vec<String> = std::env::args().collect();
    let full = raw.windows(2).any(|w| w[0] == "--mode" && w[1] == "full");
    let seeds: Vec<u64> = if full {
        (1..=24).collect()
    } else {
        SEEDS.to_vec()
    };
    let dir = std::path::Path::new("validation/linear_algebra/fixtures");
    std::fs::create_dir_all(dir).unwrap();
    for (name, conditional) in [("solve", true), ("marginal", false)] {
        let text = serde_json::to_string_pretty(&document(conditional)).unwrap() + "\n";
        std::fs::write(dir.join(format!("{name}_initial.model.json")), text).unwrap();
    }
    let events = serde_json::to_string_pretty(&records(1)).unwrap() + "\n";
    std::fs::write(dir.join("population_seed1.events.json"), events).unwrap();
    for (name, conditional) in [("solve", true), ("marginal", false)] {
        let text = serde_json::to_string_pretty(&five_document(conditional)).unwrap() + "\n";
        std::fs::write(
            dir.join(format!("five_by_five_{name}_initial.model.json")),
            text,
        )
        .unwrap();
    }
    std::fs::write(
        dir.join("five_by_five.events.json"),
        serde_json::to_string_pretty(&five_records(1)).unwrap() + "\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("five_by_five.held-request.json"),
        serde_json::to_string_pretty(&five_held_request()).unwrap() + "\n",
    )
    .unwrap();
    // Each 5x5 fit costs several seconds (every free fit carries a 4x4 solve per slope), so the
    // quick tier uses two seeds; the full mode and the heavy test use all six.
    let five_seeds: Vec<u64> = if full { SEEDS.to_vec() } else { vec![1] };
    let five_estimates = |conditional: bool| -> Vec<f64> {
        five_seeds
            .iter()
            .map(|&seed| {
                let fitted = fit(&five_start_plan(conditional), &five_cohort(seed));
                assert!(
                    fitted.converged,
                    "5x5 seed {seed} conditional={conditional}"
                );
                fitted.fixed["CLC"]
            })
            .collect()
    };
    let estimates = |conditional: bool| -> Vec<f64> {
        seeds
            .iter()
            .map(|&seed| {
                let fitted = fit(&start_plan(conditional), &cohort(seed));
                assert!(fitted.converged, "seed {seed} conditional={conditional}");
                fitted.fixed["CLC"]
            })
            .collect()
    };
    let summarize = |name: &str, values: Vec<f64>| {
        let bias = 100.0 * (median(values.clone()) / TRUE_CLC - 1.0);
        json!({"model": name, "truth": TRUE_CLC, "estimates": values, "median_bias_pct": bias})
    };
    // The conditional slopes the model reads back from the covariance through its own solves, next to
    // the path coefficients the covariance was built from (the construction, not a solver).
    let mut path_coefficients = Vec::new();
    let mut row = |name: String, construction: f64, n: usize, target: usize, index: usize| {
        path_coefficients.push(json!({
            "name": name, "construction": construction,
            "mantra": five_slope_value(n, target, index)}));
    };
    for (j, a) in PATH_A.iter().enumerate() {
        row(format!("PROG on BM{}", j + 1), *a, 3, 3, j);
    }
    row("SEV on PROG".into(), PATH_C, 4, 4, 3);
    for (j, d) in PATH_D.iter().enumerate() {
        row(format!("SEV on BM{} (direct)", j + 1), *d, 4, 4, j);
    }
    for (j, (d, a)) in PATH_D.iter().zip(&PATH_A).enumerate() {
        row(
            format!("SEV on BM{} (total)", j + 1),
            d + a * PATH_C,
            3,
            4,
            j,
        );
    }
    let s2 = conditional_variance(&TRUE_OMEGA);
    let report = json!({
        "mode": if full { "full" } else { "smoke" },
        "seeds": seeds,
        "truth": {"CLC": TRUE_CLC, "V": TRUE_V, "omega": TRUE_OMEGA, "conditional_variance": s2,
                  "marginal_bias_factor": math::exp(0.5 * (TRUE_OMEGA[0][0] - s2))},
        "recovery": [summarize("solve", estimates(true)), summarize("marginal", estimates(false))],
        "five_by_five": {
            "seeds": five_seeds,
            "covariance": five_covariance(),
            "path_coefficients": path_coefficients,
            "explained_variance": five_explained_variance(),
            "marginal_bias_factor": math::exp(0.5 * five_explained_variance()),
            "recovery": [summarize("solve", five_estimates(true)),
                         summarize("marginal", five_estimates(false))],
        },
    });
    let path = format!(
        "validation/linear_algebra/reports/evidence_{}.json",
        if full { "full" } else { "smoke" }
    );
    std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
