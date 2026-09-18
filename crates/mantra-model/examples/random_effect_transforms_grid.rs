//! Validation runner for issue #110's five `random_effect_transforms` forward maps.
//!
//! Dumps the production `evaluate_random_effect_transform_value` output across a grid of
//! (transform kind, shape-parameter setting, z) to
//! `validation/random_effect_transforms/reports/random_effect_transforms_report.json`, for an
//! independent Python re-derivation (`validation/scripts/verify_random_effect_transforms_oracle.py`)
//! to cross-check. `z` deliberately includes points very close to `0` (`heavy_tail`'s floor
//! boundary) and `lambda`/`nu`/`g`/`h` deliberately include points very close to `0`
//! (`box_cox`'s stable-switch boundary) — the exact regions this project's own "exact, not
//! approximate" convention needed a documented, deliberate exception for.
//!
//! Also emits `shape_admissibility`: every shape parameter's admissible lower bound exactly as
//! `compile()` enforces it (`RandomEffectTransform::shape_parameters`, issue #190), so the Python
//! oracle can independently check that each bound is where the transform stops being monotone.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use mantra_model::{evaluate_random_effect_transform_value, RandomEffectTransform, SemanticId};
use serde::Serialize;

const Z_GRID: &[f64] = &[
    -3.0, -2.0, -1.0, -0.5, -0.1, -1e-4, 0.0, 1e-4, 0.1, 0.5, 1.0, 2.0, 3.0,
];

#[derive(Serialize)]
struct GridRow {
    transform: String,
    parameters: BTreeMap<String, f64>,
    z: f64,
    transformed_value: f64,
}

fn fixed(id: &str, value: f64) -> (SemanticId, f64) {
    (SemanticId(id.to_string()), value)
}

fn evaluate_grid(
    label: &str,
    transform: &RandomEffectTransform,
    fixed_values: &[(SemanticId, f64)],
    rows: &mut Vec<GridRow>,
) {
    let fixed: BTreeMap<SemanticId, f64> = fixed_values.iter().cloned().collect();
    let parameters: BTreeMap<String, f64> = fixed_values
        .iter()
        .map(|(id, value)| (id.0.clone(), *value))
        .collect();
    for &z in Z_GRID {
        let transformed_value = evaluate_random_effect_transform_value(transform, &fixed, z)
            .unwrap_or_else(|error| {
                panic!("{label} at z={z}, params={parameters:?} failed: {error}")
            });
        rows.push(GridRow {
            transform: label.to_string(),
            parameters: parameters.clone(),
            z,
            transformed_value,
        });
    }
}

fn main() {
    println!("=== MANTRA Random-Effect Transforms (issue #110) Grid Validation ===");
    let mut rows = Vec::new();

    // shash: (epsilon=0, delta=1) is the identity check -- sinh(asinh(z)) == z exactly.
    for &(epsilon, delta) in &[(0.0, 1.0), (0.5, 1.2), (-0.5, 0.8)] {
        evaluate_grid(
            "shash",
            &RandomEffectTransform::Shash {
                epsilon: SemanticId("epsilon".into()),
                delta: SemanticId("delta".into()),
                mu: None,
                sigma: None,
            },
            &[fixed("epsilon", epsilon), fixed("delta", delta)],
            &mut rows,
        );
    }

    // box_cox: lambda near zero exercises the stable-switch boundary (BOX_COX_SWITCH = 1e-2).
    for &lambda in &[-0.5, -1e-4, 0.0, 1e-4, 0.5, 1.0] {
        evaluate_grid(
            "box_cox",
            &RandomEffectTransform::BoxCox {
                lambda: SemanticId("lambda".into()),
            },
            &[fixed("lambda", lambda)],
            &mut rows,
        );
    }

    // heavy_tail: nu spans both sides of 0; z grid already includes the +-1e-4 floor boundary.
    for &nu in &[-0.5, 0.0, 0.5, 1.0] {
        evaluate_grid(
            "heavy_tail",
            &RandomEffectTransform::HeavyTail {
                nu: SemanticId("nu".into()),
            },
            &[fixed("nu", nu)],
            &mut rows,
        );
    }

    // heavy_tail_t_dist: df spans Pharmpy's practical [3, 100] range plus a stress point below it.
    for &df in &[5.0, 20.0, 80.0] {
        evaluate_grid(
            "heavy_tail_t_dist",
            &RandomEffectTransform::HeavyTailTDist {
                df: SemanticId("df".into()),
            },
            &[fixed("df", df)],
            &mut rows,
        );
    }

    // tukey_gh: g/h span skew-only, kurtosis-only, and both-shape regimes.
    for &(g, h) in &[(0.3, 0.0), (0.0, 0.3), (0.3, 0.2), (-0.3, 0.2)] {
        evaluate_grid(
            "tukey_gh",
            &RandomEffectTransform::TukeyGH {
                g: SemanticId("g".into()),
                h: SemanticId("h".into()),
                s: Some(SemanticId("s".into())),
            },
            &[fixed("g", g), fixed("h", h), fixed("s", 1.0)],
            &mut rows,
        );
    }

    println!(
        "Evaluated {} grid rows across 5 transform kinds.",
        rows.len()
    );

    let id = |name: &str| SemanticId(name.into());
    let every_shape = [
        (
            "shash",
            RandomEffectTransform::Shash {
                epsilon: id("epsilon"),
                delta: id("delta"),
                mu: Some(id("mu")),
                sigma: Some(id("sigma")),
            },
        ),
        (
            "box_cox",
            RandomEffectTransform::BoxCox {
                lambda: id("lambda"),
            },
        ),
        (
            "heavy_tail",
            RandomEffectTransform::HeavyTail { nu: id("nu") },
        ),
        (
            "heavy_tail_t_dist",
            RandomEffectTransform::HeavyTailTDist { df: id("df") },
        ),
        (
            "tukey_gh",
            RandomEffectTransform::TukeyGH {
                g: id("g"),
                h: id("h"),
                s: Some(id("s")),
            },
        ),
    ];
    let shape_admissibility: Vec<serde_json::Value> = every_shape
        .iter()
        .flat_map(|(label, transform)| {
            transform
                .shape_parameters()
                .into_iter()
                .map(move |shape| {
                    serde_json::json!({
                        "transform": label,
                        "shape": shape.name,
                        "lower_bound": shape.admissible_lower_bound,
                        "lower_bound_inclusive": shape.admissible_lower_inclusive,
                        "reason": shape.admissibility_reason,
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let report = serde_json::json!({
        "rows": rows,
        "shape_admissibility": shape_admissibility,
    });
    let output_dir = Path::new("validation/random_effect_transforms/reports");
    fs::create_dir_all(output_dir).expect("create reports dir");
    let output_path = output_dir.join("random_effect_transforms_report.json");
    fs::write(
        &output_path,
        serde_json::to_string_pretty(&report).expect("serialize report"),
    )
    .expect("write report");
    println!("Wrote {}", output_path.display());
}
