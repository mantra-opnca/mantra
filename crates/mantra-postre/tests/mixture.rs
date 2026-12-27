//! The subject-surface bank of a population mixture (issue #367, `docs/postre.md` section 5). The
//! population is generated here from the closed form of the one-compartment oral model, with a
//! clearance of 2 or 8 L/h by class and the weight effect `(WT / 70)^0.75` in both. Each banked
//! term is the class terms marginalized at the mixing weights, an axis moves clearance in both
//! classes, and selection and the exact refit recover the weight effect and leave age out.

use std::sync::OnceLock;

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_postre::refit::{refit, RefitInputs};
use mantra_postre::select::run_selection;
use mantra_postre::{bank_digest, build_bank, check_bank, BankInputs, PostreRequest, SurfaceBank};
use mantra_types::math;
use serde_json::json;

const SUBJECTS: usize = 40;
const BETA_WT: f64 = 0.75;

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

fn slow(i: usize) -> bool {
    i.is_multiple_of(2)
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
        let subject = format!("mix-{i:02}");
        let (weight, age) = covariates(i);
        let typical = if slow(i) { 2.0 } else { 8.0 };
        let cl = typical * math::powf(weight / 70.0, BETA_WT) * math::exp(0.2 * normal(i, 13, 5));
        let v = 20.0 * math::exp(0.2 * normal(i, 17, 9));
        let ka = 1.2 * math::exp(0.25 * normal(i, 19, 21));
        for (id, value) in [("WT", weight), ("AGE", age)] {
            push(json!({"subject": subject, "time": 0.0, "order": null,
                        "kind": "covariate_value", "covariate": id, "value": value}));
        }
        push(
            json!({"subject": subject, "time": 0.0, "order": 0, "kind": "dose",
                    "administration": "extravascular", "amount": 100.0}),
        );
        let k = cl / v;
        for (j, time) in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
            .into_iter()
            .enumerate()
        {
            let mean = 100.0 * ka / (v * (ka - k)) * (math::exp(-k * time) - math::exp(-ka * time));
            let noise = normal((i * 3 + j * 7) % SUBJECTS, 23, 2 * j + 1);
            let sd = (0.05_f64 * 0.05 + 0.01 * mean * mean).sqrt();
            push(json!({"subject": subject, "time": time, "order": null,
                        "kind": "observation", "value": mean + sd * noise}));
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
    fit: FitResult,
}

fn base() -> &'static Base {
    static BASE: OnceLock<Base> = OnceLock::new();
    BASE.get_or_init(|| {
        let package = load_model_package(include_bytes!(
            "../../../validation/population_mixture/fixtures/two_class_recovery_fit_weights.model.json"
        ))
        .unwrap()
        .package;
        let population = population();
        let policy = RuntimePolicy::default();
        let mut fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &package.compile().unwrap(),
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
        assert!(record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .is_none());
        Base {
            package,
            population,
            fit,
        }
    })
}

fn request(axes: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": axes, "design": {"kind": "sobol_mode_box", "points_per_scramble": 32,
                 "scrambles": 3, "diagnostic_scrambles": 1, "margin": 0.3},
                 "seed": 367, "cold_start_control_points": 3},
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
    BANK.get_or_init(|| build(&request(json!(["CL_SLOW", "V"])), 8).unwrap())
}

#[test]
fn a_term_is_its_class_terms_marginalized_and_an_axis_moves_every_class() {
    let (base, bank) = (base(), bank());
    assert!(bank.checks.passed, "{:?}", bank.checks.problems);
    let policy = RuntimePolicy::default();
    assert!(check_bank(bank, None, &policy).unwrap().passed);
    assert_eq!(bank.axes[0].individual_parameter, "CL_i");
    assert_eq!(bank.axes[0].moves_with, ["CL_FAST"]);
    assert!(bank.axes[1].moves_with.is_empty());
    let weights = &bank.mixture.as_ref().unwrap().weights;
    let point = &bank.points[5];
    for i in 0..SUBJECTS {
        // By hand, with no shared log-sum: the smaller term taken out.
        let (a, b) = (
            point.class_nll[0][i].unwrap(),
            point.class_nll[1][i].unwrap(),
        );
        let least = a.min(b);
        let sum = weights[0] * math::exp(least - a) + weights[1] * math::exp(least - b);
        let term = point.nll[i].unwrap();
        assert!((term - (least - math::ln(sum))).abs() < 1e-9 * term.abs().max(1.0));
    }
    // The point is the fitted model with both classes' clearances moved by one factor, and is not
    // the one with only the named class moved.
    let step = |axis: usize| math::exp(point.coordinates[axis] - bank.axes[axis].base);
    let objective = |clearances: &[&str]| {
        let mut package = base.package.clone();
        package.scientific_model = base.fit.model.clone();
        for parameter in &mut package.scientific_model.parameters {
            if clearances.contains(&parameter.id.0.as_str()) {
                parameter.value *= step(0);
            } else if parameter.id.0 == "V" {
                parameter.value *= step(1);
            }
        }
        let plan = package.compile().unwrap();
        mantra_engine::evaluate_population(&plan, &base.population, &policy)
            .unwrap()
            .objective
            .unwrap()
    };
    let banked = point.population_objective.unwrap();
    assert!((objective(&["CL_SLOW", "CL_FAST"]) - banked).abs() < 1e-5);
    assert!((objective(&["CL_SLOW"]) - banked).abs() > 1e-2);
}

#[test]
fn a_mixture_bank_is_the_same_at_every_thread_count() {
    let digest = bank().digest.clone();
    for threads in [1, 2] {
        let again = build(&request(json!(["CL_SLOW", "V"])), threads).unwrap();
        assert_eq!(again.digest, digest, "{threads} threads");
    }
}

#[test]
fn selection_and_the_exact_refit_recover_the_weight_effect_and_leave_age_out() {
    let (base, bank) = (base(), bank());
    let request = request(json!(["CL_SLOW", "V"]));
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
fn what_a_mixture_bank_cannot_read_is_refused_by_name() {
    let error = |request: &PostreRequest| build(request, 4).unwrap_err().to_string();
    let twice = error(&request(json!(["CL_SLOW", "CL_FAST"])));
    assert!(twice.contains("axis_moves_another"), "{twice}");
    let mut shared = request(json!(["CL_SLOW"]));
    shared.bank.shared =
        Some(serde_json::from_value(json!({"coordinates": {"kind": "all"}})).unwrap());
    let shared = error(&shared);
    assert!(shared.contains("has no shared axes"), "{shared}");
    let base = base();
    let draws: PostreRequest = serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL_SLOW", "V", "Ka"],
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
        drawn.contains("a draw bank does not read a population mixture"),
        "{drawn}"
    );
}

#[test]
fn a_tampered_class_term_fails_the_check() {
    let mut bank = bank().clone();
    let term = bank.points[2].class_nll[usize::from(!slow(4))][4]
        .as_mut()
        .unwrap();
    *term += 0.1;
    bank.digest = Some(bank_digest(&bank).unwrap());
    let report = check_bank(&bank, None, &RuntimePolicy::default()).unwrap();
    assert!(!report.passed);
    assert_eq!(report.structure_problems.len(), 1, "{report:#?}");
    assert!(report.structure_problems[0].contains("point 2, subject 4"));
}
