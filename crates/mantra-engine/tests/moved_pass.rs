//! The observation term over a few joint coordinates against the joint pass's own entries, bit
//! for bit (issue #480), on every package of the fixtures and the example library.

use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SubjectEvents};
use mantra_engine::moved_pass::{moved_fixed, observation_nll_over};
use mantra_engine::observation_nll_joint_gradient_hessian;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, RuntimePolicy,
};

fn collect(directory: &Path, suffix: &str, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect(&path, suffix, found);
        } else if path.to_string_lossy().ends_with(suffix) {
            found.push(path);
        }
    }
    found.sort();
}

fn plan(path: &Path) -> Option<ExecutableModelPlan> {
    let package = load_model_package(&std::fs::read(path).unwrap()).ok()?;
    package.package.compile().ok()
}

fn first_subject(path: &Path) -> Option<SubjectEvents> {
    let document = load_event_document(&std::fs::read(path).unwrap()).ok()?;
    let events = compile_event_document(&document.document).ok()?;
    events.subjects.into_iter().next()
}

fn solver(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        second_order: method,
        ..RuntimePolicy::default().generic_ode_solver
    }
}

/// The coordinate sets compared: every fixed effect, each one alone, every set with one left out,
/// every second one, and each of these beside the residual parameters.
fn selections(plan: &ExecutableModelPlan) -> Vec<Vec<usize>> {
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let residual: Vec<usize> = (p..p + r).collect();
    if p + plan.eta_ids.len() > 24 {
        let few: Vec<usize> = (0..p).step_by(p.div_ceil(4)).collect();
        return vec![[few.clone(), residual].concat(), few];
    }
    let mut sets = vec![(0..p).collect::<Vec<_>>(), (0..p).step_by(2).collect()];
    // In reverse: the answer is in the order asked for, and its bits are not of that order.
    sets.push((0..p).rev().collect());
    sets.extend((0..p).map(|one| vec![one]));
    sets.extend((0..p).map(|out| (0..p).filter(|&c| c != out).collect()));
    let mut all = sets.clone();
    all.extend(sets.into_iter().map(|mut set| {
        set.extend(&residual);
        set
    }));
    all.retain(|set| !set.is_empty());
    all
}

/// Compares one subject at one point over every selection: the entries compared and every one
/// that differs.
fn compare(
    name: &str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
    differing: &mut Vec<String>,
) -> usize {
    let joint = observation_nll_joint_gradient_hessian(plan, subject, eta, solver);
    let mut entries = 0;
    for set in selections(plan) {
        if moved_fixed(plan, solver, &set).is_none() {
            continue;
        }
        let narrow = observation_nll_over(plan, subject, eta, solver, &set);
        let (value, gradient, hessian) = match (&joint, &narrow) {
            (Ok(joint), Ok(_)) => joint,
            (Err(joint), Err(narrow)) if joint.to_string() == narrow.to_string() => continue,
            _ => {
                let (joint, narrow) = (joint.is_ok(), narrow.is_ok());
                differing.push(format!(
                    "{name} {set:?}: joint ok {joint}, narrow ok {narrow}"
                ));
                continue;
            }
        };
        let (narrow_value, narrow_gradient, narrow_hessian) = narrow.unwrap();
        let mut check = |what: String, joint: f64, narrow: f64| {
            entries += 1;
            if joint.to_bits() != narrow.to_bits() {
                differing.push(format!("{name} {set:?} {what}: {joint:e} is {narrow:e}"));
            }
        };
        check("value".into(), *value, narrow_value);
        for (i, &a) in set.iter().enumerate() {
            check(format!("gradient {a}"), gradient[a], narrow_gradient[i]);
            for (j, &b) in set.iter().enumerate() {
                let found = narrow_hessian[i][j];
                check(format!("hessian {a} {b}"), hessian[a][b], found);
            }
        }
    }
    entries
}

/// What the sweep found of one package.
#[derive(Default)]
struct Found {
    entries: [usize; 5],
    differing: Vec<String>,
}

const METHODS: [GenericOdeSolverMethod; 3] = [
    GenericOdeSolverMethod::Tsit45Jet,
    GenericOdeSolverMethod::Vern7Jet,
    GenericOdeSolverMethod::Rodas4Jet,
];

/// The packages over more than 24 fixed and random effects that have events beside them. The
/// third, `validation/model_events/fixtures/platelet.model.json`, has none it accepts: its data
/// are fetched on demand, so nothing is shown of it here.
const WIDE: [&str; 2] = [
    "validation/saem_time/splits/split_00.model.json",
    "validation/saem_time/splits/split_17.model.json",
];

/// One package against the first subject beside it that it evaluates, its records past the
/// fourteenth event left out. A package of [`WIDE`] takes the same narrower pass in production;
/// it is held over few selections and on `tsit45_jet` alone, for its joint pass's cost.
fn sweep(root: &Path, path: &Path) -> Found {
    let mut found = Found::default();
    let Some(plan) = plan(path) else {
        return found;
    };
    let q = plan.eta_ids.len();
    let name = path.strip_prefix(root).unwrap().display().to_string();
    let wide = plan.fixed_parameter_ids.len() + q > 24;
    let mut events = Vec::new();
    collect(path.parent().unwrap(), "events.json", &mut events);
    let default = RuntimePolicy::default().generic_ode_solver;
    let paired = events.iter().take(12).find_map(|events| {
        let mut subject = first_subject(events)?;
        subject.events.truncate(if wide { 5 } else { 14 });
        let bound = mantra_engine::covariates::bind_subject_covariates(&plan, &subject)
            .ok()?
            .unwrap_or_else(|| plan.clone());
        mantra_engine::observation_nll_at_eta(&bound, &subject, &vec![0.0; q], default)
            .ok()
            .map(|_| (bound, subject))
    });
    let Some((plan, subject)) = paired else {
        return found;
    };
    assert_eq!(wide, WIDE.contains(&name.as_str()), "{name}");
    let eta: Vec<f64> = (0..q)
        .map(|k| 0.17 * (1.0 + 0.37 * k as f64) * if k % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let is_ode = plan.ode_tape_leaf_ids().is_some();
    // The closed forms, and an affine `generic_ode` on the matrix exponential.
    found.entries[if is_ode { 4 } else { 3 }] =
        compare(&name, &plan, &subject, &eta, default, &mut found.differing);
    if is_ode {
        let methods = if wide { &METHODS[..1] } else { &METHODS[..] };
        for (m, &method) in methods.iter().enumerate() {
            let mut solver = solver(method);
            solver.backend = GenericOdeBackendChoice::Integrator;
            let label = format!("{name} {method:?}");
            found.entries[m] = compare(&label, &plan, &subject, &eta, solver, &mut found.differing);
        }
    }
    found
}

/// Every package under `directories`, and no entry that differs.
fn hold_to_the_joint_pass(directories: &[&str], least_plans: usize, wide_packages: usize) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut models = Vec::new();
    for directory in directories {
        collect(&root.join(directory), "model.json", &mut models);
    }
    let swept = mantra_exec::map(mantra_exec::Axis::Subject, &models, |path| {
        let start = std::time::Instant::now();
        let found = sweep(&root, path);
        if start.elapsed().as_secs() >= 5 {
            println!("{:.0?} {}", start.elapsed(), path.display());
        }
        found
    });
    let mut entries = [0usize; 5];
    let mut plans = [0usize; 5];
    let mut differing = Vec::new();
    let mut wide = Vec::new();
    for (path, found) in models.iter().zip(swept) {
        let name = path.strip_prefix(&root).unwrap().display().to_string();
        if WIDE.contains(&name.as_str()) {
            wide.push((name, found.entries));
        }
        for (at, &count) in found.entries.iter().enumerate() {
            entries[at] += count;
            plans[at] += usize::from(count > 0);
        }
        differing.extend(found.differing);
    }
    println!("tsit45_jet, vern7_jet, rodas4_jet, closed form, exponential");
    println!("entries {entries:?}, plans {plans:?}, wide {wide:?}");
    assert!(
        differing.is_empty(),
        "{} differ:\n{}",
        differing.len(),
        differing
            .into_iter()
            .take(60)
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(plans.iter().all(|&count| count >= least_plans), "{plans:?}");
    assert_eq!(wide.len(), wide_packages, "{wide:?}");
    assert!(
        wide.iter()
            .all(|(_, entries)| entries.iter().sum::<usize>() > 0),
        "{wide:?}"
    );
}

#[test]
fn every_entry_asked_for_is_the_joint_passes_own() {
    hold_to_the_joint_pass(
        &[
            "fixtures",
            "validation/basic",
            "validation/generic_ode_affine",
        ],
        3,
        0,
    );
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn every_entry_is_the_joint_passes_own_on_every_package() {
    hold_to_the_joint_pass(
        &["fixtures", "examples/models", "validation"],
        40,
        WIDE.len(),
    );
}

/// `rodas4_jet` computes a mixed derivative for its earlier direction first and copies it, so a
/// pass seeded in the caller's order has other last bits than the joint pass.
#[test]
fn the_order_asked_for_moves_no_bit_on_rodas4_jet() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let directory = root.join("examples/models/friberg-myelosuppression");
    let plan = plan(&directory.join("model.json")).unwrap();
    let mut subject = first_subject(&directory.join("events.json")).unwrap();
    subject.events.truncate(14);
    let solver = solver(GenericOdeSolverMethod::Rodas4Jet);
    let eta = vec![0.17; plan.eta_ids.len()];
    let reversed: Vec<usize> = (0..plan.fixed_parameter_ids.len()).rev().collect();
    assert!(moved_fixed(&plan, solver, &reversed).is_some());
    let (_, gradient, hessian) =
        observation_nll_joint_gradient_hessian(&plan, &subject, &eta, solver).unwrap();
    let (_, narrow_gradient, narrow_hessian) =
        observation_nll_over(&plan, &subject, &eta, solver, &reversed).unwrap();
    for (i, &a) in reversed.iter().enumerate() {
        assert_eq!(gradient[a].to_bits(), narrow_gradient[i].to_bits());
        for (j, &b) in reversed.iter().enumerate() {
            let (joint, narrow) = (hessian[a][b], narrow_hessian[i][j]);
            assert_eq!(joint.to_bits(), narrow.to_bits(), "{a} {b}");
        }
    }
}

#[test]
fn a_stepper_whose_steps_read_the_derivatives_keeps_the_joint_pass() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("examples/models/friberg-myelosuppression/model.json");
    let plan = plan(&path).unwrap();
    for method in [
        GenericOdeSolverMethod::Bdf,
        GenericOdeSolverMethod::Auto,
        GenericOdeSolverMethod::Tsit45,
        GenericOdeSolverMethod::Esdirk34,
        GenericOdeSolverMethod::Rodas4,
    ] {
        assert_eq!(moved_fixed(&plan, solver(method), &[0, 1]), None);
    }
    let residual = plan.fixed_parameter_ids.len();
    let tsit45 = solver(GenericOdeSolverMethod::Tsit45Jet);
    assert_eq!(moved_fixed(&plan, tsit45, &[residual]), None);
    assert_eq!(
        moved_fixed(&plan, tsit45, &[1, residual, 0]),
        Some(vec![0, 1])
    );
}
