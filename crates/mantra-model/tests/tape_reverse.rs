//! The reverse sweep of a `generic_ode` tape against the forward walk's own derivatives, over every
//! committed model that has one: networks, `select` arms, `linear_algebra`, clocks and reactions.

use mantra_model::{load_model_package, DualNumber, ExecutableModelPlan, ForwardValue, TapeSweep};
use mantra_types::SemanticId;

fn plans() -> Vec<(String, ExecutableModelPlan)> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let mut names: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.to_string_lossy().ends_with(".model.json"))
        .collect();
    names.sort();
    names
        .into_iter()
        .filter_map(|path| {
            let package = load_model_package(&std::fs::read(&path).unwrap()).ok()?;
            let plan = package.package.scientific_model.compile().ok()?;
            plan.ode_tape_leaf_ids()?;
            Some((path.file_name()?.to_string_lossy().into_owned(), plan))
        })
        .collect()
}

#[test]
fn the_reverse_sweep_is_the_forward_walk_s_transpose_on_every_fixture() {
    let (mut compared, mut informed) = (0, 0);
    for (name, plan) in plans() {
        let (fixed, random, state) = plan.ode_tape_leaf_ids().unwrap();
        let width = fixed.len() + random.len() + state.len();
        // A declared parameter at its value; every other leaf (a covariate, a clock, a state) at a
        // number of its own.
        let value = |id: &SemanticId, at: usize| {
            let declared = plan.model.parameters.iter().find(|p| p.id == *id);
            declared.map_or(0.6 + 0.37 * at as f64, |p| p.value)
        };
        let leaves = |ids: &[SemanticId], offset: usize, tangents: bool| -> Vec<ForwardValue> {
            ids.iter()
                .enumerate()
                .map(|(i, id)| {
                    let at = offset + i;
                    let mut leaf =
                        ForwardValue::constant(value(id, at), if tangents { width } else { 0 });
                    if tangents {
                        leaf.derivatives[at] = 1.0;
                    }
                    leaf
                })
                .collect()
        };
        let (r, s) = (fixed.len(), fixed.len() + random.len());
        let mut scratch = Vec::new();
        let walked = plan.ode_tape_forward_indexed_at(
            &leaves(fixed, 0, true),
            &leaves(random, r, true),
            &leaves(state, s, true),
            width,
            &mut scratch,
        );
        let mut sweep = TapeSweep::default();
        let rows = (0..)
            .take_while(|&row| {
                !scratch.is_empty() && plan.ode_tape_compartment(&scratch, row).is_ok()
            })
            .count();
        let cotangent: Vec<f64> = (0..rows).map(|row| 1.0 - 0.4 * row as f64).collect();
        let swept = plan.ode_tape_transpose(
            &leaves(fixed, 0, false),
            &leaves(random, r, false),
            &leaves(state, s, false),
            &cotangent,
            &mut sweep,
        );
        assert_eq!(
            walked.is_ok(),
            swept.is_ok(),
            "{name}: {walked:?} {swept:?}"
        );
        if walked.is_err() {
            continue;
        }
        compared += 1;
        let got = sweep
            .fixed()
            .iter()
            .chain(sweep.random())
            .chain(sweep.state());
        for (at, got) in got.enumerate() {
            let terms: Vec<f64> = (0..rows)
                .map(|row| {
                    let out = plan.ode_tape_compartment(&scratch, row).unwrap();
                    cotangent[row] * out.derivatives.get(at).copied().unwrap_or(0.0)
                })
                .collect();
            let want: f64 = terms.iter().sum();
            let size = terms.iter().fold(1.0_f64, |m, t| m.max(t.abs()));
            assert!(
                (got - want).abs() <= 1e-11 * size,
                "{name} leaf {at}: {got} vs {want}"
            );
            informed += usize::from(want != 0.0);
        }
    }
    eprintln!("{compared} models, {informed} nonzero products");
    assert!(compared >= 10 && informed >= 60, "{compared} {informed}");
}
