//! The subject-surface bank of a fit with occasion effects (issue #367, `docs/postre.md` section 5).
//! The population is generated here from the closed form of two intravenous doses, each its own
//! occasion with its own clearance, and the weight effect `(WT / 70)^0.75` in both. Each banked term
//! is the subject's Laplace term over its own effects and both occasions', an axis moves clearance
//! on every occasion alike, and selection and the exact refit recover the weight effect and leave
//! age out.

use std::sync::OnceLock;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::occasion_population::evaluate_population_occasion_aware;
use mantra_fit::any_fit::{
    fit_any, record_uncertainty_for, AnyUncertaintyRequest, LatentStructureSettings,
};
use mantra_fit::occasion_fit::{settings_for, OccasionFitResult};
use mantra_fit::{FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_postre::refit::{refit, RefitInputs};
use mantra_postre::select::run_selection;
use mantra_postre::{build_bank, check_bank, BankInputs, PostreRequest, SurfaceBank};
use mantra_types::math;
use serde_json::json;

const SUBJECTS: usize = 40;
const BETA_WT: f64 = 0.75;
const SECOND_DOSE: f64 = 24.0;

/// Stratified standard normals: one of each stratum, in an order set by the odd `step`.
fn normal(i: usize, step: usize, shift: usize) -> f64 {
    let rank = (i * step + shift) % SUBJECTS;
    mantra_engine::diagnostics::refined_standard_normal_quantile(
        (rank as f64 + 0.5) / SUBJECTS as f64,
    )
}

fn covariates(i: usize) -> (f64, f64) {
    (
        70.0 * math::exp(0.22 * normal(i, 7, 3)),
        45.0 + 12.0 * normal(i, 11, 17),
    )
}

fn package() -> ModelPackage {
    let effect = |id: &str| json!({"op": "random_effect", "id": id});
    let scaled = |id: &str, exponent: serde_json::Value| {
        json!({"op": "multiply", "args": [{"op": "fixed", "id": id},
                                          {"op": "exp", "arg": exponent}]})
    };
    let clearance = json!({"op": "add", "args": [effect("ETA_CL"), effect("KAPPA_CL")]});
    let parameter = |id: &str, value: f64, unit: &str, domain: &str, role: &str| json!({"id": id, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role});
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "occasion-bank",
            "parameters": [parameter("CL", 4.5, "L/h", "positive", "structural"),
                           parameter("V", 44.0, "L", "positive", "structural"),
                           parameter("SIGMA_ADD", 0.08, "mg/L", "nonnegative", "residual")],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                 "covariance": [[0.08, 0.0], [0.0, 0.05]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.03]],
                 "level": {"occasion": {"trigger": {"kind": "dose"},
                                        "sharing": {"mode": "independent"},
                                        "before_first_boundary": "own_occasion"}}}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": scaled("CL", clearance)},
                {"id": "V_i", "unit": {"symbol": "L"},
                 "expression": scaled("V", effect("ETA_V"))}],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                            "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

fn population() -> SegmentedPopulation {
    let mut records = Vec::new();
    let mut row = 0;
    let mut push = |mut record: serde_json::Value| {
        record["source_row"] = json!(row);
        row += 1;
        records.push(record);
    };
    for i in 0..SUBJECTS {
        let subject = format!("occ-{i:02}");
        let (weight, age) = covariates(i);
        let own = 4.0 * math::powf(weight / 70.0, BETA_WT) * math::exp(0.25 * normal(i, 13, 5));
        let clearance = [
            own * math::exp(0.15 * normal(i, 29, 11)),
            own * math::exp(0.15 * normal(i, 31, 2)),
        ];
        let v = 40.0 * math::exp(0.2 * normal(i, 17, 9));
        for (id, value) in [("WT", weight), ("AGE", age)] {
            push(json!({"subject": subject, "time": 0.0, "order": null,
                        "kind": "covariate_value", "covariate": id, "value": value}));
        }
        let mut left = 0.0;
        for (occasion, cl) in clearance.into_iter().enumerate() {
            let start = SECOND_DOSE * occasion as f64;
            push(
                json!({"subject": subject, "time": start, "order": 0, "kind": "dose",
                        "administration": "iv", "amount": 100.0}),
            );
            let amount = left + 100.0;
            for (j, after) in [0.5, 2.0, 5.0, 10.0, 20.0].into_iter().enumerate() {
                let mean = amount / v * math::exp(-cl / v * after);
                let noise = normal((i * 3 + j * 7 + occasion) % SUBJECTS, 23, 2 * j + 1);
                push(
                    json!({"subject": subject, "time": start + after, "order": null,
                            "kind": "observation", "value": mean + 0.05 * noise}),
                );
            }
            left = amount * math::exp(-cl / v * SECOND_DOSE);
        }
    }
    let document = json!({
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 20.0, "upper": 200.0},
             "missingness": {"policy": "forbidden"}},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a", "lower": 1.0, "upper": 100.0},
             "missingness": {"policy": "forbidden"}}
        ],
        "records": records,
    });
    let document = load_event_document(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .document;
    compile_event_document(&document).unwrap()
}

struct Base {
    package: ModelPackage,
    population: SegmentedPopulation,
    fit: OccasionFitResult,
}

fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let (package, population) = (package(), population());
        let policy = RuntimePolicy::default();
        let mut fit = fit_any(
            OptimizerKind::Rtr,
            &package.compile().unwrap(),
            &population,
            &policy,
            &FitConfig::default(),
            &LatentStructureSettings::default(),
        )
        .unwrap();
        assert!(fit.converged(), "{:?}", fit.boundary_diagnostics());
        let request = AnyUncertaintyRequest::Occasion(Default::default());
        let failed = record_uncertainty_for(&package, &mut fit, &population, &policy, &request);
        assert!(failed.is_none(), "{failed:?}");
        Base {
            fit: fit.occasion().unwrap().clone(),
            package,
            population,
        }
    })
}

fn request(axes: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": axes, "design": {"kind": "sobol_mode_box", "points_per_scramble": 32,
                 "scrambles": 3, "diagnostic_scrambles": 1, "margin": 0.3},
                 "seed": 368, "cold_start_control_points": 3},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "CL_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 45.0}]}
        ]},
        "reference": {"arm": {"kind": "gaussian_map", "scale": 2.0, "starts": 2}, "seed": 5,
                      "draws": 200},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                      "cv_tolerance": 1.0, "fold_prior_scale": 2.0}
    }))
    .unwrap()
}

fn build(request: &PostreRequest, threads: usize) -> mantra_types::Result<SurfaceBank> {
    let base = base();
    build_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            },
            parent: None,
        },
        request,
    )
}

fn bank() -> &'static SurfaceBank {
    static BANK: OnceLock<SurfaceBank> = OnceLock::new();
    BANK.get_or_init(|| build(&request(json!(["CL", "V"])), 8).unwrap())
}

#[test]
fn a_term_reads_every_occasion_and_an_axis_moves_them_alike() {
    let (base, bank) = (base(), bank());
    assert!(bank.checks.passed, "{:?}", bank.checks.problems);
    let policy = RuntimePolicy::default();
    assert!(check_bank(bank, None, &policy).unwrap().passed);
    assert_eq!(bank.axes[0].individual_parameter, "CL_i");
    assert_eq!(bank.axes[0].effect.as_deref(), Some("ETA_CL"));
    assert_eq!(bank.record_states["observed"], 10 * SUBJECTS);
    assert!(bank.limitations.iter().any(|l| l.contains("occasion")));
    // The point is the fitted model with its two locations moved, evaluated here cold.
    let point = &bank.points[5];
    let mut package = base.package.clone();
    package.scientific_model = base.fit.model.clone();
    for (axis, id) in ["CL", "V"].into_iter().enumerate() {
        let parameter = package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|p| p.id.0 == id)
            .unwrap();
        parameter.value *= math::exp(point.coordinates[axis] - bank.axes[axis].base);
    }
    let settings = settings_for(&policy);
    let cold = evaluate_population_occasion_aware(
        &package.compile().unwrap(),
        &base.population,
        &settings,
    )
    .unwrap();
    let banked = point.population_objective.unwrap();
    assert!((cold.objective.unwrap() - banked).abs() < 1e-5);
}

#[test]
fn an_occasion_bank_is_the_same_at_every_thread_count() {
    let digest = bank().digest.clone();
    for threads in [1, 2] {
        let again = build(&request(json!(["CL", "V"])), threads).unwrap();
        assert_eq!(again.digest, digest, "{threads} threads");
    }
}

#[test]
fn selection_and_the_exact_refit_recover_the_weight_effect_and_leave_age_out() {
    let (base, bank) = (base(), bank());
    let request = request(json!(["CL", "V"]));
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let selection = run_selection(
        bank,
        &base.fit.model,
        &base.population,
        &request,
        order,
        Some(4),
    )
    .unwrap();
    let chosen = selection
        .selection
        .selected
        .expect("a structure is adequate");
    let chosen = &selection.selection.structures[chosen];
    assert_eq!(chosen.label, "CL_i~WT:linear");
    let report = refit(&RefitInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &RuntimePolicy::default(),
        bank,
        selection: &selection,
        surface: request.surface.as_ref().unwrap(),
        refit: &Default::default(),
        threads: Some(4),
    })
    .unwrap();
    let selected = report
        .structures
        .iter()
        .find(|s| s.roles.iter().any(|r| r == "selected"))
        .unwrap();
    assert!(selected.frozen_fit.failure.is_none(), "{selected:#?}");
    assert!(selected.authoritative, "{selected:#?}");
    let beta = selected.refit.coefficients[0];
    assert!((beta - BETA_WT).abs() < 0.3, "{beta}");
    // The recycled objective against the exact one at the same coefficients: the surfaces' error.
    let (recycled, exact) = (
        selected.recycled_objective.unwrap(),
        selected.frozen_objective_at_start.unwrap(),
    );
    assert!((recycled - exact).abs() < 0.5, "{recycled} against {exact}");
    // The frozen fit is constrained: it starts at that point and ends above the refit.
    let frozen = selected.frozen_fit.objective.unwrap();
    assert!(frozen <= exact + 1e-6 && selected.refit.objective.unwrap() <= frozen + 1e-6);
    assert!(!report.selection_reversed);
}

#[test]
fn what_an_occasion_bank_cannot_read_is_refused_by_name() {
    let base = base();
    let mut shared = request(json!(["CL"]));
    shared.bank.shared =
        Some(serde_json::from_value(json!({"coordinates": {"kind": "all"}})).unwrap());
    let shared = build(&shared, 4).unwrap_err().to_string();
    assert!(shared.contains("has no shared axes"), "{shared}");
    let draws: PostreRequest = serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"],
                 "design": {"kind": "importance_draws", "draws": 64}, "seed": 1}
    }))
    .unwrap();
    let drawn = mantra_postre::individual::build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &RuntimePolicy::default(),
            parent: None,
        },
        &draws,
    )
    .unwrap_err()
    .to_string();
    assert!(
        drawn.contains("a draw bank reads a single-level fit"),
        "{drawn}"
    );
}
