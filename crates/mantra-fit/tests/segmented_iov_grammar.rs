//! Issue #293, milestone M2: the `inferred_occasion` random-effect level. It compiles to the plan's
//! occasion block with inferred boundaries; its process is validated; it is refused beside what
//! the segmented objective does not carry; the plan is classified as segmented; and every path
//! that would build schedules from an observed rule refuses it by name.

use mantra_engine::LatentStructure;
use mantra_fit::{AnyFitConfig, FitConfig, LatentStructureSettings, OptimizerKind};
use mantra_model::{
    load_model_package, ExecutableModelPlan, OccasionBoundaries, RuntimePolicy, ScientificModel,
};
use serde_json::{json, Value};

const FIXTURE: &[u8] =
    include_bytes!("../../../fixtures/one_compartment_oral_segmented_iov.model.json");

fn package() -> Value {
    serde_json::from_slice(FIXTURE).unwrap()
}

fn compile(package: &Value) -> mantra_types::Result<ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(package).unwrap())?
        .package
        .compile()
}

fn with_level(level: Value) -> Value {
    let mut package = package();
    let blocks = package["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap();
    let iov = blocks.iter_mut().find(|b| b["id"] == "IOV").unwrap();
    iov["level"] = level;
    package
}

fn error_of(package: &Value) -> String {
    compile(package).unwrap_err().to_string()
}

#[test]
fn an_inferred_occasion_block_compiles_with_inferred_boundaries() {
    let plan = compile(&package()).unwrap();
    let block = plan.occasion_block.as_ref().unwrap();
    let process = block.inferred().expect("inferred boundaries");
    assert_eq!(process.max_breakpoints, 2);
    assert_eq!(process.count_law.probabilities(), &[0.6, 0.3, 0.1]);
    assert!(matches!(block.boundaries, OccasionBoundaries::Inferred(_)));
    assert_eq!(plan.kappa_dimension(), 1);
    let refusal = block
        .observed_rule("a rule reader")
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("a rule reader") && refusal.contains("issue #293"),
        "{refusal}"
    );
    assert_eq!(
        mantra_engine::latent_structure(&plan, "test").unwrap(),
        LatentStructure::SegmentedOccasion
    );
}

#[test]
fn an_inferred_occasion_process_is_validated() {
    let level = |max: u32, law: Value| {
        with_level(json!({"inferred_occasion": {
            "max_breakpoints": max,
            "count_law": law,
            "location_law": {"kind": "uniform_over_admissible_cut_sets"},
            "inadmissible_count": "error"
        }}))
    };
    let fixed = |p: Value| json!({"kind": "fixed", "probabilities": p});
    for (package, expected) in [
        (
            level(0, fixed(json!([1.0]))),
            "max_breakpoints of at least 1",
        ),
        (
            level(2, fixed(json!([0.5, 0.5]))),
            "needs 3 count probabilities",
        ),
        (level(1, fixed(json!([0.5, 0.6]))), "sum to"),
        (level(1, fixed(json!([1.2, -0.2]))), "non-negative"),
        (
            level(
                1,
                json!({"kind": "truncated_categorical", "initial": [1.2, -0.2]}),
            ),
            "non-negative",
        ),
    ] {
        let error = error_of(&package);
        assert!(error.contains(expected), "{expected}: {error}");
    }
    // A law may put zero mass on a count, a fitted one too (its estimate on a face of the
    // simplex); the location law and the inadmissible-count rule are required.
    compile(&level(1, fixed(json!([1.0, 0.0])))).unwrap();
    compile(&level(
        1,
        json!({"kind": "truncated_categorical", "initial": [1.0, 0.0]}),
    ))
    .unwrap();
    let mut missing = package();
    let blocks = missing["scientific_model"]["random_effects"]
        .as_array_mut()
        .unwrap();
    let iov = blocks.iter_mut().find(|b| b["id"] == "IOV").unwrap();
    iov["level"]["inferred_occasion"]
        .as_object_mut()
        .unwrap()
        .remove("inadmissible_count");
    assert!(load_model_package(&serde_json::to_vec(&missing).unwrap()).is_err());
}

#[test]
fn an_inferred_occasion_block_is_refused_beside_what_it_does_not_carry() {
    let plan = compile(&package()).unwrap();
    let base: ScientificModel = plan.model.clone();
    // A period-level block.
    let mut period = serde_json::to_value(&base).unwrap();
    period["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
            "level": {"period": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                                 "before_first_boundary": "own_occasion"}}
        }));
    let error = serde_json::from_value::<ScientificModel>(period)
        .unwrap()
        .compile()
        .unwrap_err()
        .to_string();
    assert!(error.contains("beside a period-level block"), "{error}");
    // A second occasion-tier block.
    let mut second = serde_json::to_value(&base).unwrap();
    second["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "IOV2", "effects": ["KAPPA_V"], "covariance": [[0.05]],
            "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                                   "before_first_boundary": "own_occasion"}}
        }));
    let error = serde_json::from_value::<ScientificModel>(second)
        .unwrap()
        .compile()
        .unwrap_err()
        .to_string();
    assert!(error.contains("observed or inferred"), "{error}");
}

#[test]
fn every_rule_reader_refuses_an_inferred_block_by_name() {
    let plan = compile(&package()).unwrap();
    let events = mantra_data::compile_event_document(
        &mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap();
    // The fit routes it to the segmented objective, which needs a segmentation request.
    let error = AnyFitConfig::resolve(
        OptimizerKind::Rtr,
        &plan,
        &RuntimePolicy::default(),
        &FitConfig::default(),
        &LatentStructureSettings::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("--segmentation-request"), "{error}");
    // The occasion schedule report: a segmented plan's schedules are inspect-segmentation's.
    let error = mantra_engine::occasions::build_occasion_schedule_report(&plan.model, &events)
        .unwrap_err()
        .to_string();
    assert!(error.contains("inspect-segmentation"), "{error}");
    // The ordinary occasion-aware evaluation.
    let error = mantra_engine::occasion_population::evaluate_population_occasion_aware(
        &plan,
        &events,
        &mantra_fit::occasion_fit::settings_for(&RuntimePolicy::default()),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("issue #293"), "{error}");
}
