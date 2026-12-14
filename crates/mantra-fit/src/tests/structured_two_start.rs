//! The structured fitters' two-start closing evaluation and resumption (issue #400).
//!
//! Each fixture's individual parameters read their random effects through `exp(A^2 - 2A)` in
//! place of `exp(A)`: a block's data then hold its latent sum near 0 or near 2, two conditional
//! modes whose prior terms differ by many nats. The fit is made to reach its closing comparison
//! from warm starts at the far one (the `stale_warm_start` seam), as a fit that had followed that
//! branch would. Each test fails under a closing evaluation that keeps the warm modes: nothing
//! would be named, nothing resumed, and the fit would report the higher objective as converged.

use crate::conditional_hessian_audit::ModeStart;
use crate::structured_two_start::stale_warm_start;
use crate::FitConfig;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

/// `exp(A)` replaced by `exp(exponent(A))` throughout `expression`.
fn replace_exponents(expression: &mut Value, exponent: &dyn Fn(Value) -> Value) {
    if expression["op"] == "exp" {
        expression["arg"] = exponent(expression["arg"].clone());
        return;
    }
    if let Some(args) = expression.get_mut("args").and_then(Value::as_array_mut) {
        args.iter_mut()
            .for_each(|arg| replace_exponents(arg, exponent));
    }
    if let Some(arg) = expression.get_mut("arg") {
        replace_exponents(arg, exponent);
    }
}

/// The fixture with its individual parameters' branches `2 a` apart: `exp(A * A / a - 2 A)` in
/// place of `exp(A)`, so the data hold `A` near 0 or near `2 a`, each read with twice the slope
/// `exp(A)` has at 0.
pub(super) fn bimodal_plan(
    bytes: &[u8],
    a: f64,
    edit: impl FnOnce(&mut Value),
) -> ExecutableModelPlan {
    branched_plan(
        bytes,
        "two-start",
        &|arg| {
            json!({"op": "add", "args": [
                {"op": "multiply", "args": [{"op": "constant", "value": 1.0 / a}, arg.clone(), arg.clone()]},
                {"op": "multiply", "args": [{"op": "constant", "value": -2.0}, arg]}
            ]})
        },
        edit,
    )
}

/// The fixture with `exp(exponent(A))` in place of `exp(A)`, its model's id under `prefix`.
pub(super) fn branched_plan(
    bytes: &[u8],
    prefix: &str,
    exponent: &dyn Fn(Value) -> Value,
    edit: impl FnOnce(&mut Value),
) -> ExecutableModelPlan {
    let mut document: Value = serde_json::from_slice(bytes).unwrap();
    for parameter in document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
    {
        replace_exponents(&mut parameter["expression"], exponent);
    }
    edit(&mut document);
    // An id of its own: the seam is keyed by it.
    let id = format!(
        "{prefix}-{}",
        document["scientific_model"]["id"].as_str().unwrap()
    );
    document["scientific_model"]["id"] = json!(id);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub(super) fn population(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

fn budget(max_iterations: usize) -> FitConfig {
    FitConfig {
        max_iterations,
        ..FitConfig::default()
    }
}

/// What a fit result says about its closing comparison.
struct Closing {
    converged: bool,
    modes: Vec<(String, ModeStart)>,
    diagnostics: Vec<String>,
}

fn closing<R: serde::Serialize>(result: &R) -> Closing {
    let value = serde_json::to_value(result).unwrap();
    let modes = value["conditional_hessian_audit"]["start_dependent_modes"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|mode| {
            (
                mode["block"].as_str().unwrap().to_string(),
                serde_json::from_value(mode["kept"].clone()).unwrap(),
            )
        })
        .collect();
    Closing {
        converged: value["converged"].as_bool().unwrap(),
        modes,
        diagnostics: value["boundary_diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .map(|line| line.as_str().unwrap().to_string())
            .collect(),
    }
}

/// The two cases every fitter is held to: with no iteration left after the closing comparison the
/// point is reported at the lower modes, not converged, the blocks named; with budget left the fit
/// resumes from them.
/// `far` is the warm start put in every latent coordinate: where the blocks' latent sums are on
/// the far branch.
fn check<R: serde::Serialize>(
    noun: &str,
    plan: &ExecutableModelPlan,
    far: f64,
    fit: impl Fn(FitConfig) -> R,
) {
    let id = plan.model.id.0.as_str();
    stale_warm_start::arm(id, far);
    let spent = closing(&fit(budget(1)));
    assert!(!spent.modes.is_empty(), "{noun}: nothing named");
    assert!(
        spent
            .modes
            .iter()
            .all(|(_, kept)| *kept == ModeStart::PriorMean),
        "{noun}: {:?}",
        spent.modes
    );
    assert!(!spent.converged, "{noun}");
    let line = spent
        .diagnostics
        .iter()
        .find(|line| line.starts_with("not converged: at the fitted point"))
        .unwrap_or_else(|| panic!("{noun}: {:?}", spent.diagnostics));
    assert!(
        line.contains(&format!("{noun} {}", spent.modes[0].0)),
        "{line}"
    );

    stale_warm_start::arm(id, far);
    let resumed = closing(&fit(budget(200)));
    let line = resumed
        .diagnostics
        .iter()
        .find(|line| line.starts_with("lower_mode_resume"))
        .unwrap_or_else(|| panic!("{noun}: {:?}", resumed.diagnostics));
    assert!(line.contains(&format!("{noun} ")), "{line}");
    assert!(
        !resumed
            .diagnostics
            .iter()
            .any(|line| line.starts_with("not converged: at the fitted point")),
        "{noun}: {:?}",
        resumed.diagnostics
    );
    assert_eq!(stale_warm_start::take(id), None);
}

#[test]
fn the_occasion_fitter_compares_each_subjects_two_starts() {
    use crate::occasion_fit::{
        fit_trust_region_occasion, OccasionFitConfig, OccasionInnerTreatment,
    };
    let plan = bimodal_plan(
        include_bytes!(
            "../../../../validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
        ),
        0.3,
        |_| {},
    );
    let population = population(include_bytes!(
        "../../../../validation/iov_lumped_eta/fixtures/population.events.json"
    ));
    check("subject", &plan, 0.6, |fit| {
        fit_trust_region_occasion(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &OccasionFitConfig {
                fit,
                inner: OccasionInnerTreatment::WarmStart,
                logdet_gradient:
                    mantra_information::LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                        step: 1e-4,
                    },
                metric_density: Default::default(),
            },
        )
        .unwrap()
    });
}

pub(super) const GROUP_CHAIN_MODEL: &[u8] =
    include_bytes!("../../../../validation/r_cli_parity/fixtures/group_chain.model.json");
pub(super) const GROUP_CHAIN_EVENTS: &[u8] =
    include_bytes!("../../../../validation/r_cli_parity/fixtures/group_chain.events.json");

/// The chain's lower tier alone: sites with no parent, under its own `id` (the seam is keyed by
/// it).
pub(super) fn group_only(document: &mut Value, id: &str) {
    let model = &mut document["scientific_model"];
    model["id"] = json!(id);
    let effects = model["random_effects"].as_array_mut().unwrap();
    effects.retain(|block| block["id"] != "IOG_STUDY");
    for block in effects.iter_mut() {
        if let Some(group) = block.pointer_mut("/level/group") {
            group.as_object_mut().unwrap().remove("parent");
        }
    }
    let study = json!({"op": "random_effect", "id": "KAPPA_STUDY"});
    fn drop_study(expression: &mut Value, study: &Value) {
        if let Some(args) = expression.get_mut("args").and_then(Value::as_array_mut) {
            args.retain(|arg| arg != study);
            args.iter_mut().for_each(|arg| drop_study(arg, study));
        }
        if let Some(arg) = expression.get_mut("arg") {
            drop_study(arg, study);
        }
    }
    for parameter in model["individual_parameters"].as_array_mut().unwrap() {
        drop_study(&mut parameter["expression"], &study);
    }
    assert!(!model.to_string().contains("KAPPA_STUDY"));
}

#[test]
fn the_group_fitter_compares_each_groups_two_starts() {
    use crate::group_fit::{fit_trust_region_group, GroupFitConfig};
    let plan = bimodal_plan(GROUP_CHAIN_MODEL, 0.4, |document| {
        group_only(document, "group-only")
    });
    let population = population(GROUP_CHAIN_EVENTS);
    check("group", &plan, 0.4, |fit| {
        fit_trust_region_group(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &GroupFitConfig {
                fit,
                logdet_step: 1e-4,
            },
        )
        .unwrap()
    });
}

#[test]
fn the_group_chain_fitter_compares_each_units_two_starts() {
    use crate::group_chain_fit::{fit_trust_region_group_chain, GroupChainFitConfig};
    let plan = bimodal_plan(GROUP_CHAIN_MODEL, 0.6, |_| {});
    let population = population(GROUP_CHAIN_EVENTS);
    check("group-chain unit", &plan, 0.4, |fit| {
        fit_trust_region_group_chain(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &GroupChainFitConfig {
                fit,
                logdet_step: 1e-4,
            },
        )
        .unwrap()
    });
}

#[test]
fn the_segmented_fitter_compares_each_segmentations_two_starts() {
    use crate::segmented_fit::{fit_segmented, SegmentedFitConfig};
    let plan = bimodal_plan(
        include_bytes!("../../../../validation/segmented_iov/fixtures/iv.model.json"),
        0.75,
        |_| {},
    );
    let population = population(include_bytes!(
        "../../../../validation/segmented_iov/fixtures/iv.events.json"
    ));
    let request: mantra_engine::segmentation::SegmentationRequest =
        serde_json::from_slice(include_bytes!(
            "../../../../validation/segmented_iov/fixtures/iv.segmentation-request.json"
        ))
        .unwrap();
    check("subject-segmentation term", &plan, 0.75, |fit| {
        fit_segmented(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &SegmentedFitConfig {
                fit,
                request: request.clone(),
            },
        )
        .unwrap()
    });
}

#[path = "../../tests/support/group_occasion_recovery_fixture.rs"]
pub(super) mod group_occasion_fixture;

#[test]
fn the_group_occasion_fitter_compares_each_groups_two_starts() {
    use crate::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
    let truth = group_occasion_fixture::group_occasion_model(
        3.0,
        group_occasion_fixture::TRUE_V,
        0.6,
        0.16,
        0.12,
        0.25,
    );
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": serde_json::to_value(&truth.model).unwrap(),
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan = bimodal_plan(&serde_json::to_vec(&document).unwrap(), 0.6, |_| {});
    let population = group_occasion_fixture::generate_population(0x81_0C0D_E081_0C0D, 4, 3);
    check("group", &plan, 0.4, |fit| {
        fit_trust_region_group_occasion(
            &plan,
            &population,
            &RuntimePolicy::default(),
            &GroupOccasionFitConfig {
                fit,
                logdet_step: 1e-4,
            },
        )
        .unwrap()
    });
}

/// A structured fit's comparison and resumption are the same on one thread and on four.
#[test]
fn a_structured_resumption_is_thread_invariant() {
    use crate::group_fit::{fit_trust_region_group, GroupFitConfig};
    let plan = bimodal_plan(GROUP_CHAIN_MODEL, 0.4, |document| {
        group_only(document, "group-only-threads")
    });
    let population = population(GROUP_CHAIN_EVENTS);
    let id = plan.model.id.0.clone();
    let run = |threads: usize| {
        stale_warm_start::arm(&id, 0.4);
        let result = fit_trust_region_group(
            &plan,
            &population,
            &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
            &GroupFitConfig {
                fit: budget(200),
                logdet_step: 1e-4,
            },
        )
        .unwrap();
        let value = serde_json::to_value(&result).unwrap();
        (
            value["model"].clone(),
            value["objective"].clone(),
            value["boundary_diagnostics"].clone(),
            value["iterations"].as_array().unwrap().len(),
        )
    };
    let one = run(1);
    assert!(one.2.to_string().contains("lower_mode_resume"), "{}", one.2);
    assert_eq!(one, run(4));
}
