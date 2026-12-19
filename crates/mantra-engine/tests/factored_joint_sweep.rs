//! The factored joint pass (`--joint-pass factored`, issue #434) against the direct pass on every
//! closed-form package of `fixtures/` and the example library that the factored pass admits, at
//! third and fourth order: the same value to the bit and every entry within `1e-9` of its own
//! size plus a tenth of the largest entry. The packages span many counts of individual values and
//! residual parameters, so many of the pass's fixed-width carriers run (`factored_joint`'s
//! `outer_term`); `factored_joint`'s own tests hold the tolerance tighter on a chosen few.

use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_model::{CompiledComponent, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy};
use mantra_types::JointPassRealization;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn plan(path: &Path) -> Option<ExecutableModelPlan> {
    mantra_model::load_model_package(&std::fs::read(path).ok()?)
        .ok()?
        .package
        .compile()
        .ok()
}

fn subjects(path: &Path) -> Option<Vec<SubjectEvents>> {
    let document = load_event_document(&std::fs::read(path).ok()?).ok()?;
    Some(compile_event_document(&document.document).ok()?.subjects)
}

/// (name, model, events) for every fixture with an events file of its own and every example.
fn packages() -> Vec<(String, PathBuf, PathBuf)> {
    let mut out = Vec::new();
    let fixtures = root().join("fixtures");
    let mut names: Vec<_> = std::fs::read_dir(&fixtures)
        .unwrap()
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            name.strip_suffix(".model.json").map(str::to_string)
        })
        .collect();
    names.sort();
    for name in names {
        let events = fixtures.join(format!("{name}.events.json"));
        if events.exists() {
            out.push((
                name.clone(),
                fixtures.join(format!("{name}.model.json")),
                events,
            ));
        }
    }
    let examples = root().join("examples/models");
    let mut names: Vec<_> = std::fs::read_dir(&examples)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("model.json").exists() && path.join("events.json").exists())
        .collect();
    names.sort();
    for path in names {
        out.push((
            path.file_name().unwrap().to_string_lossy().into_owned(),
            path.join("model.json"),
            path.join("events.json"),
        ));
    }
    out
}

fn flat(dual: &mantra_model::HigherOrderDual) -> Vec<f64> {
    let mut entries = Vec::new();
    dual.push_entries(&mut entries);
    entries
}

#[test]
fn the_factored_pass_is_the_direct_pass_on_every_admitted_closed_form_package() {
    let solver = GenericOdeSolverPolicy::default();
    let mut shapes = std::collections::BTreeSet::new();
    let mut compared = 0;
    for (name, model_path, events_path) in packages() {
        let (Some(plan), Some(subjects)) = (plan(&model_path), subjects(&events_path)) else {
            continue;
        };
        // Closed-form kernels only: an integrated solve is slow in a debug build and takes the
        // dynamic carrier whatever its widths.
        if matches!(plan.kernel, CompiledComponent::GenericOde(_))
            || mantra_engine::factored_joint::refusal(&plan, solver).is_some()
        {
            continue;
        }
        let Some(subject) = subjects.first() else {
            continue;
        };
        let bound = match mantra_engine::covariates::bind_subject_covariates(&plan, subject) {
            Ok(bound) => bound,
            Err(_) => continue,
        };
        let model = bound.as_ref().unwrap_or(&plan);
        let q = model.eta_dimension();
        let eta: Vec<f64> = (0..q)
            .map(|k| 0.12 * if k % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + 0.1 * k as f64))
            .collect();
        for (order, grading) in [(3, GradingPolicy::Gradient), (4, GradingPolicy::Hessian)] {
            let run = |realization| {
                mantra_engine::conditional_nll_joint_derivatives_realized(
                    model,
                    subject,
                    &eta,
                    order,
                    grading,
                    solver,
                    realization,
                )
            };
            let case = format!("{name}, order {order}");
            match (
                run(JointPassRealization::Direct),
                run(JointPassRealization::Factored),
            ) {
                (Ok(direct), Ok(factored)) => {
                    assert_eq!(direct.value.to_bits(), factored.value.to_bits(), "{case}");
                    let (a, b) = (flat(&direct), flat(&factored));
                    assert_eq!(a.len(), b.len(), "{case}: slots");
                    let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                    for (slot, (x, y)) in a.iter().zip(&b).enumerate() {
                        assert!(
                            (x - y).abs() <= 1e-9 * (0.1 * scale + x.abs()),
                            "{case}: slot {slot}: {x} against {y}"
                        );
                    }
                    compared += 1;
                    shapes.insert((
                        model.residual_parameter_count(),
                        model.fixed_parameter_ids.len(),
                        order,
                    ));
                }
                // Refused by both, for the same reason; each names its own entry point.
                (Err(direct), Err(factored)) => {
                    let reason = |error: mantra_types::MantraError| {
                        let text = error.to_string();
                        text.split_once("does not support")
                            .map(|(_, reason)| reason.to_string())
                            .unwrap_or(text)
                    };
                    assert_eq!(reason(direct), reason(factored), "{case}");
                }
                (direct, factored) => {
                    panic!("{case}: {:?} against {:?}", direct.err(), factored.err())
                }
            }
        }
    }
    assert!(compared >= 20, "{compared} passes compared");
    assert!(shapes.len() >= 8, "{shapes:?}");
}

/// Every package of the repository that compiles is admitted by the factored pass or refused for
/// a named reason, and a refused plan's realized factored pass is refused in the same words: the
/// reasons met span several of the pass's refusals (`factored_joint::refusal`).
#[test]
fn every_package_the_factored_pass_refuses_is_refused_for_a_named_reason() {
    let solver = GenericOdeSolverPolicy::default();
    let mut paths = Vec::new();
    let mut directories = vec![root().join("fixtures")];
    for entry in std::fs::read_dir(root().join("validation"))
        .unwrap()
        .flatten()
    {
        directories.push(entry.path().join("fixtures"));
    }
    for directory in directories {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        let mut found: Vec<_> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.to_string_lossy().ends_with(".model.json"))
            .collect();
        found.sort();
        paths.extend(found);
    }
    paths.extend(packages().into_iter().map(|(_, model, _)| model));
    let mut reasons = std::collections::BTreeMap::<String, usize>::new();
    for path in paths {
        let Some(plan) = plan(&path) else { continue };
        let Some(reason) = mantra_engine::factored_joint::refusal(&plan, solver) else {
            continue;
        };
        assert!(!reason.is_empty(), "{}", path.display());
        *reasons.entry(reason).or_default() += 1;
    }
    assert!(reasons.len() >= 4, "{reasons:#?}");
    for reason in reasons.keys() {
        let error = mantra_engine::factored_joint::refused(reason).to_string();
        assert!(
            error.contains("--joint-pass factored") && error.contains(reason.as_str()),
            "{error}"
        );
    }
}
