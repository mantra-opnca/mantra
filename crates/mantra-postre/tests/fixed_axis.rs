//! Bank axes on a parameter with no random effect, and designs with no limit on the number of
//! axes (issue #318, owner decisions 2026-11-29; `docs/postre.md` sections 3 and 5).
//!
//! The simple model with `Ka_i = Ka` (its random effect removed) is fitted; `Ka` is then proved a
//! fixed location on the log chart and banked beside the mu-referenced `CL`, its mode-box side
//! the declared half-width about the base. A Latin hypercube puts exactly one point in each
//! stratum of each axis; a Sobol' design past its table and a design with fewer training points
//! than the surfaces' quadratic trend are refused by name.

mod support;

use std::sync::OnceLock;

use mantra_fit::uncertainty::{record_parameter_uncertainty, ParameterUncertaintyRequest};
use mantra_fit::{fit_with_optimizer, FitConfig, FitResult, OptimizerKind};
use mantra_model::mu_reference::{fixed_location, MuChart};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy, SemanticId};
use mantra_postre::request::PointSequence;
use mantra_postre::{build_bank, check_bank, unit_points, BankInputs, PostreRequest};
use serde_json::json;
use support::population_with_covariates;

const MODEL: &str = include_str!("../../../validation/basic/fixtures/simple_initial.model.json");

struct FixedKa {
    package: ModelPackage,
    population: mantra_data::SegmentedPopulation,
    fit: FitResult,
}

/// The simple model with `Ka_i = Ka`, fitted once.
fn fixed_ka() -> &'static FixedKa {
    static BASE: OnceLock<FixedKa> = OnceLock::new();
    BASE.get_or_init(|| {
        let mut document: serde_json::Value = serde_json::from_str(MODEL).unwrap();
        let model = &mut document["scientific_model"];
        for parameter in model["individual_parameters"].as_array_mut().unwrap() {
            if parameter["id"] == "Ka_i" {
                parameter["expression"] = json!({"op": "fixed", "id": "Ka"});
            }
        }
        model["random_effects"][0]["effects"] = json!(["ETA_CL", "ETA_V"]);
        model["random_effects"][0]["covariance"] = json!([[0.055, 0.0], [0.0, 0.028]]);
        let package = load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package;
        let population = population_with_covariates();
        let plan = package.compile().unwrap();
        let policy = RuntimePolicy::default();
        let mut fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &plan,
            &population,
            &policy,
            &FitConfig::default(),
        )
        .unwrap();
        assert!(fit.converged);
        assert!(record_parameter_uncertainty(
            &package,
            &mut fit,
            &population,
            &policy,
            &ParameterUncertaintyRequest::default(),
        )
        .is_none());
        FixedKa {
            package,
            population,
            fit,
        }
    })
}

fn request(design: serde_json::Value, axes: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": axes, "seed": 7, "design": design},
    }))
    .unwrap()
}

#[test]
fn a_parameter_with_no_random_effect_is_proved_a_fixed_location() {
    let base = fixed_ka();
    let plan = base.package.compile().unwrap();
    let ka = fixed_location(&plan.model, &SemanticId("Ka_i".into()), &Default::default()).unwrap();
    assert_eq!(ka.population.0, "Ka");
    assert_eq!(ka.chart, MuChart::Log);
    // A parameter that reads a random effect is the mu-reference's, never a fixed location.
    let error =
        fixed_location(&plan.model, &SemanticId("CL_i".into()), &Default::default()).unwrap_err();
    assert!(error.contains("reads a random effect"), "{error}");
}

#[test]
fn a_fixed_location_is_banked_on_its_declared_half_width() {
    let base = fixed_ka();
    let policy = RuntimePolicy::default();
    let inputs = BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        parent: None,
    };
    let design = json!({"kind": "sobol_mode_box", "points_per_scramble": 16, "scrambles": 2,
                        "diagnostic_scrambles": 1, "margin": 0.25,
                        "fixed_axis_half_widths": {"Ka": 0.5}});
    let bank = build_bank(&inputs, &request(design, json!(["CL", "Ka"]))).unwrap();
    let ka = &bank.axes[1];
    assert_eq!(ka.effect, None);
    assert_eq!(ka.individual_parameter, "Ka_i");
    assert_eq!(ka.chart, "log");
    assert!(bank.axes[0].effect.is_some());
    for point in &bank.points {
        let v = point.coordinates[1];
        assert!((v - ka.base).abs() <= 0.5 + 1e-12, "{v} vs {}", ka.base);
    }
    let check = check_bank(&bank, None, &policy).unwrap();
    assert!(check.passed, "{check:?}");
    // Without a declared half-width the mode box has nothing to span on that axis.
    let design = json!({"kind": "sobol_mode_box", "points_per_scramble": 16, "scrambles": 2,
                        "diagnostic_scrambles": 1, "margin": 0.25});
    let error = build_bank(&inputs, &request(design, json!(["CL", "Ka"])))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("fixed_axis_half_widths") && error.contains("Ka"),
        "{error}"
    );
}

#[test]
fn a_latin_hypercube_has_one_point_per_stratum_and_no_axis_limit() {
    for dims in [1, 3, 25] {
        let points = unit_points(PointSequence::LatinHypercube, dims, 11, 2, 40).unwrap();
        assert_eq!(points.len(), 40);
        for a in 0..dims {
            let mut strata: Vec<usize> = points.iter().map(|p| (p[a] * 40.0) as usize).collect();
            strata.sort_unstable();
            assert_eq!(strata, (0..40).collect::<Vec<_>>(), "axis {a} of {dims}");
            assert!(points.iter().all(|p| p[a] > 0.0 && p[a] < 1.0));
        }
        // Keyed: the same key gives the same points, another scramble others.
        assert_eq!(
            points,
            unit_points(PointSequence::LatinHypercube, dims, 11, 2, 40).unwrap()
        );
        assert_ne!(
            points,
            unit_points(PointSequence::LatinHypercube, dims, 11, 3, 40).unwrap()
        );
    }
    // Sobol' past its table, and too few training points for the quadratic trend, are refused
    // by name; the request has no other limit on the number of axes.
    let axes: Vec<String> = (0..21).map(|k| format!("P{k}")).collect();
    let sobol = request(
        json!({"kind": "sobol_box", "points_per_scramble": 200, "scrambles": 2,
               "diagnostic_scrambles": 0, "lower": vec![0.0; 21], "upper": vec![1.0; 21]}),
        json!(axes),
    );
    let error = sobol.validate().unwrap_err().to_string();
    assert!(error.contains("latin_hypercube"), "{error}");
    let lhs = request(
        json!({"kind": "sobol_box", "points_per_scramble": 200, "scrambles": 2,
               "diagnostic_scrambles": 0, "lower": vec![0.0; 21], "upper": vec![1.0; 21],
               "sequence": "latin_hypercube"}),
        json!(axes),
    );
    lhs.validate().unwrap();
    let sparse = request(
        json!({"kind": "sobol_box", "points_per_scramble": 50, "scrambles": 2,
               "diagnostic_scrambles": 0, "lower": vec![0.0; 21], "upper": vec![1.0; 21],
               "sequence": "latin_hypercube"}),
        json!(axes),
    );
    sparse.validate().unwrap();
    lhs.bank.check_trend().unwrap();
    let error = sparse.bank.check_trend().unwrap_err().to_string();
    assert!(
        error.contains("253 terms") && error.contains("101"),
        "{error}"
    );
}

#[test]
fn a_latin_hypercube_bank_is_built_and_checked() {
    let base = support::base();
    let policy = RuntimePolicy::default();
    let design = json!({"kind": "sobol_covariance", "points_per_scramble": 16, "scrambles": 2,
                        "diagnostic_scrambles": 1, "inflation": 3.0,
                        "sequence": "latin_hypercube"});
    let bank = build_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &policy,
            parent: None,
        },
        &request(design, json!(["CL", "V"])),
    )
    .unwrap();
    assert_eq!(bank.points.len(), 1 + 3 * 16);
    assert!(check_bank(&bank, None, &policy).unwrap().passed);
}

/// A covariate on the parameter with no random effect is a candidate like any other: the recycled
/// objective at its coefficient is the exact frozen-nuisance one (the candidate package with Omega
/// and Sigma held) up to the surfaces' error, which holds only because a fixed location's map is
/// exactly that subject's term.
#[test]
fn a_covariate_on_a_fixed_location_recycles_its_exact_objective() {
    let base = fixed_ka();
    let policy = RuntimePolicy::default();
    let inputs = BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        parent: None,
    };
    let design = json!({"kind": "sobol_mode_box", "points_per_scramble": 32, "scrambles": 3,
                        "diagnostic_scrambles": 1, "margin": 0.25,
                        "fixed_axis_half_widths": {"Ka": 0.5}});
    let mut request = request(design, json!(["CL", "Ka"]));
    let bank = build_bank(&inputs, &request).unwrap();
    request.candidates = Some(
        serde_json::from_value(json!({"groups": [
            {"individual_parameter": "Ka_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]}
        ]}))
        .unwrap(),
    );
    let prepared = mantra_postre::methods::prepare(
        &bank,
        &base.fit.model,
        &base.population,
        &request,
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
        Some(1),
    )
    .unwrap();
    assert_eq!(
        prepared.dictionary.groups.len(),
        1,
        "{:?}",
        prepared.dictionary.refused
    );
    let structure = prepared.dictionary.full();
    let recycled = mantra_postre::objective::Recycled::new(
        &prepared.dictionary,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &structure,
        prepared.order,
    );
    for beta in [0.0, 0.004, -0.006] {
        let surface = recycled.evaluate(&[beta]).unwrap().value;
        let (exact, _) = mantra_postre::objective::frozen_nuisance(
            &base.package,
            &base.fit,
            &base.population,
            &policy,
            &prepared.dictionary,
            &structure,
            &[beta],
        )
        .unwrap();
        let exact = exact.unwrap();
        assert!(
            (surface - exact).abs() < 0.05,
            "beta {beta}: recycled {surface} vs exact {exact}"
        );
    }
}
