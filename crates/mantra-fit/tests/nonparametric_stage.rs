//! Issue #304 (NPAG): the `npag` stage on the calibration study's IV bolus (`validation/
//! posterior_sbc`, proportional error), with every subject's clearance drawn from a two-atom law.
//! The stage must stop by its own tests, put the mass on the two atoms in the right shares, move
//! the residual scale (a shared parameter) and hold the mu-referenced CL and V as the support's
//! reference, and refuse what it is not defined for by name.

#[path = "support/linear_gaussian.rs"]
mod linear_gaussian;
use linear_gaussian::Normals;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::support_likelihood::SupportBox;
use mantra_fit::nonparametric::result::SharedStop;
use mantra_fit::{
    FitConfig, OptimizerKind, PopulationObjective, SupportDistributionPolicy,
    SupportDistributionResult,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use serde_json::json;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../validation/posterior_sbc/fixtures/iv_bolus.model.json"
);
const TIMES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];
/// The atoms of `ETA_CL`, and the share of subjects at the first.
const ATOMS: [f64; 2] = [-0.5, 0.4];

fn plan() -> ExecutableModelPlan {
    load_model_package(&std::fs::read(MODEL).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `n` subjects, a third at the first atom; `ETA_V` 0; proportional error of 0.1.
fn population(n: usize) -> SegmentedPopulation {
    let mut normals = Normals(2304);
    let mut records = Vec::new();
    let mut row = 0;
    for i in 0..n {
        let subject = format!("s{i:03}");
        records.push(
            json!({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
            "kind": "dose", "administration": "iv", "amount": 100.0}),
        );
        row += 1;
        let eta = if i % 3 == 0 { ATOMS[0] } else { ATOMS[1] };
        let k = 4.0 * math::exp(eta) / 20.0;
        for t in TIMES {
            let c = 5.0 * math::exp(-k * t);
            records.push(
                json!({"subject": subject, "time": t, "order": null, "source_row": row,
                "kind": "observation", "value": c * (1.0 + 0.1 * normals.next())}),
            );
            row += 1;
        }
    }
    let document = json!({"schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records});
    let loaded = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    compile_event_document(&loaded.document).unwrap()
}

fn rules() -> SupportDistributionPolicy {
    serde_json::from_value(json!({
        "box": {"lower": [-1.5, -1.0], "upper": [1.5, 1.0]},
        "initial_points": 256,
    }))
    .unwrap()
}

fn config(rules: SupportDistributionPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: Some(rules),
        ..FitConfig::default()
    }
}

fn run(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> mantra_types::Result<SupportDistributionResult> {
    mantra_fit::stage::fit_stage(
        "npag",
        OptimizerKind::Npag,
        plan,
        population,
        &RuntimePolicy::default(),
        config,
    )
    .map(|stage| stage.support_distribution().unwrap().clone())
}

#[test]
fn the_stage_recovers_the_atoms_and_moves_the_residual_scale() {
    let plan = plan();
    let population = population(30);
    let fit = run(&plan, &population, &config(rules())).unwrap();
    assert!(fit.completed(), "{:?} {:?}", fit.grid_stop, fit.shared_stop);
    assert_eq!(fit.shared_stop, SharedStop::Settled);
    assert!(fit.support.len() <= 30);
    assert_eq!(
        fit.held_as_reference,
        vec!["CL".to_string(), "V".to_string()]
    );
    assert_eq!(fit.shared_parameters, vec!["SIGMA_PROP".to_string()]);
    // The mass by side of the midpoint between the atoms, and where each side's mass sits.
    let midpoint = 0.5 * (ATOMS[0] + ATOMS[1]);
    let (low, high): (Vec<_>, Vec<_>) = fit.support.iter().partition(|p| p.eta[0] < midpoint);
    let mass = |side: &[&mantra_fit::nonparametric::result::WeightedSupportPoint]| {
        side.iter().map(|p| p.weight).sum::<f64>()
    };
    let centre = |side: &[&mantra_fit::nonparametric::result::WeightedSupportPoint]| {
        side.iter().map(|p| p.weight * p.eta[0]).sum::<f64>() / mass(side)
    };
    assert!((mass(&low) - 1.0 / 3.0).abs() < 0.05, "{}", mass(&low));
    assert!((centre(&low) - ATOMS[0]).abs() < 0.1, "{}", centre(&low));
    assert!((centre(&high) - ATOMS[1]).abs() < 0.1, "{}", centre(&high));
    // The residual scale moved from its package value toward the truth's 0.1.
    let sigma = fit
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA_PROP")
        .unwrap()
        .value;
    assert!((sigma - 0.1).abs() < 0.03, "{sigma}");
    // The certificate on the support, and every subject's posterior weights summing to one.
    assert!(fit.certificate.largest_directional_derivative < 1e-4);
    for subject in &fit.subjects {
        assert!((subject.weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    // Omega is the package's.
    assert_eq!(
        fit.model.random_effects[0].covariance,
        plan.model.random_effects[0].covariance
    );
}

#[test]
fn what_the_stage_is_not_defined_for_is_refused_by_name() {
    let plan = plan();
    let population = population(6);
    let refused = |config: &FitConfig| run(&plan, &population, config).unwrap_err().to_string();
    let without = FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        ..FitConfig::default()
    };
    assert!(refused(&without).contains("box"), "{}", refused(&without));
    let mut narrow = rules();
    narrow.region = SupportBox {
        lower: vec![-1.0],
        upper: vec![1.0],
    };
    assert!(refused(&config(narrow)).contains("support box"));
    let mut few = rules();
    few.max_subjects = 4;
    assert!(refused(&config(few)).contains("declared limit"));
    let undeclared = FitConfig {
        support_distribution: Some(rules()),
        ..FitConfig::default()
    };
    let error = mantra_fit::stage::fit_stage(
        "npag",
        OptimizerKind::Npag,
        &plan,
        &population,
        &RuntimePolicy::default(),
        &undeclared,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("discrete-mixing-continuous"), "{error}");
}
