//! `with_free_population_values` (issue #304) and the three chart setters it stands for (issue
//! #462), chained as a fitter chains them, against the compiler: on every fixture and validation
//! package that compiles, at several points around its values, each plan written is the plan its own
//! model compiles to, field by field, and the two are equal or both refused.
//!
//! Fails under: a value the fast path leaves stale in a compiled field (the plan's two copies of a
//! value diverging), a check of values compilation makes and the fast path skips, or a plan the
//! fast path takes whose values reach a field it does not write.

use mantra_model::{load_model_package, ExecutableModelPlan};

fn packages() -> Vec<std::path::PathBuf> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    // The repository's fixtures and every validation layer's: relations, held cells, FREM,
    // mixtures and occasions take the recompile, the rest the fast path.
    let layers = std::fs::read_dir(root.join("validation"))
        .unwrap()
        .map(|entry| entry.unwrap().path().join("fixtures"));
    // One folder per feature below `fixtures/` (`frem/`, among others).
    let features = std::fs::read_dir(root.join("fixtures"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir());
    let mut paths: Vec<_> = std::iter::once(root.join("fixtures"))
        .chain(features)
        .chain(layers)
        .flat_map(|dir| std::fs::read_dir(dir).into_iter().flatten())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(".model.json"))
        .collect();
    paths.sort();
    paths
}

/// The free factor at `scale` times each entry, its diagonal kept positive.
fn scaled_lower(plan: &ExecutableModelPlan, scale: f64) -> Option<Vec<Vec<f64>>> {
    let lower = plan.free_omega_lower().ok()?;
    if lower.is_empty() {
        return None;
    }
    Some(
        lower
            .iter()
            .map(|row| row.iter().map(|v| v * scale).collect())
            .collect(),
    )
}

fn chained(
    plan: &ExecutableModelPlan,
    fixed: &[f64],
    residual: &[f64],
    lower: Option<&[Vec<f64>]>,
) -> mantra_types::Result<ExecutableModelPlan> {
    let plan = plan.with_free_fixed_coordinates(fixed)?;
    let plan = plan.with_free_residual_log_coordinates(residual)?;
    match lower {
        Some(lower) => plan.with_free_omega_factor(lower),
        None => Ok(plan),
    }
}

#[test]
fn the_fast_path_is_the_recompiled_plan_on_every_fixture() {
    let (mut compared, mut fast, mut refused) = (0, 0, 0);
    for path in packages() {
        let Ok(loaded) = load_model_package(&std::fs::read(&path).unwrap()) else {
            continue;
        };
        let Ok(plan) = loaded.package.compile() else {
            continue;
        };
        fast += usize::from(plan.values_reach_three_fields());
        let fixed0 = plan.free_fixed_coordinates();
        let residual0 = plan.free_residual_log_coordinates();
        // Moves of each size, and one far enough to leave a positive parameter's domain (exp of
        // -800 is zero), which both must refuse.
        for (k, step) in [0.03, -0.2, 0.7, -800.0].into_iter().enumerate() {
            let move_by = |values: &[f64]| -> Vec<f64> {
                values
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v + step * mantra_types::math::sin(1.3 * i as f64 + k as f64))
                    .collect()
            };
            let (fixed, residual) = (move_by(&fixed0), move_by(&residual0));
            let lower = scaled_lower(&plan, 1.0 + 0.1 * k as f64);
            let full = chained(&plan, &fixed, &residual, lower.as_deref());
            let quick = plan.with_free_population_values(&fixed, &residual, lower.as_deref());
            match (&full, &quick) {
                (Ok(a), Ok(b)) => {
                    assert!(a == b, "{}: step {step}", path.display());
                    // The setters write values too, so equality with them alone would not see a
                    // field both leave stale: the compiler's own plan is the oracle.
                    let compiled = plan.with_model_values(b.model.clone()).unwrap_or_else(|e| {
                        panic!("{}: step {step}: compiler refused {e}", path.display())
                    });
                    assert!(
                        b == &compiled,
                        "{}: step {step}: recompiled",
                        path.display()
                    );
                }
                (Err(_), Err(_)) => refused += 1,
                _ => panic!(
                    "{}: step {step}: one block at a time {:?}, at once {:?}",
                    path.display(),
                    full.as_ref().err(),
                    quick.as_ref().err()
                ),
            }
            compared += 1;
        }
    }
    eprintln!(
        "{compared} points compared, {fast} plans on the fast path, {refused} refused by both"
    );
    assert!(
        compared > 400 && fast > 40 && refused > 10,
        "{compared} {fast} {refused}"
    );
}
