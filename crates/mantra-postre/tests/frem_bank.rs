//! FREM on the draw bank (`docs/postre.md` section 7b): the joint Gaussian of the individual
//! parameters and the covariate coordinates fitted on the bank's draws. Its gradient and Hessian
//! are the derivatives of its value, with and without missing covariates; a subject with no
//! covariate contributes the draw objective's own term; and on complete data its conditional
//! coefficients given every covariate are the full fixed-effects model's on the same bank.

mod support;

use mantra_model::RuntimePolicy;
use mantra_postre::frem_bank::{
    fit_frem, frem_data, frem_report, FremBankRequest, FremData, FremObjective,
};
use mantra_postre::individual::{build_individual_bank, IndividualBank, IndividualObjective};
use mantra_postre::methods::{fit_structure, prepare_individual};
use mantra_postre::request::PostreRequest;
use mantra_postre::BankInputs;
use serde_json::json;
use support::base;

fn request() -> PostreRequest {
    let group = |parameter: &str| {
        json!({"individual_parameter": parameter, "covariate": "WT", "entry": "multiplicative",
               "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]})
    };
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 2000},
                 "seed": 318},
        "candidates": {"groups": [group("CL_i"), group("V_i"), group("Ka_i")]},
        "frem": {"covariates": [
            {"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}},
            {"covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0}}
        ]}
    }))
    .unwrap()
}

fn bank() -> IndividualBank {
    let base = base();
    build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population: &base.population,
            policy: &RuntimePolicy::default(),
            parent: None,
        },
        &request(),
    )
    .unwrap()
}

fn data(bank: &IndividualBank, settings: &FremBankRequest) -> FremData {
    frem_data(bank, &base().population, settings).unwrap()
}

/// A point away from the start on every coordinate, with some association.
fn perturbed(objective: &FremObjective<'_>) -> Vec<f64> {
    let mut x = objective.start();
    for (k, value) in x.iter_mut().enumerate() {
        *value += 0.03 * ((k % 5) as f64 - 2.0) + 0.01;
    }
    x
}

fn check_derivatives(objective: &FremObjective<'_>, x: &[f64]) {
    let at = objective.evaluate(x).unwrap();
    let h = 1e-5;
    for j in 0..x.len() {
        let (mut plus, mut minus) = (x.to_vec(), x.to_vec());
        plus[j] += h;
        minus[j] -= h;
        let (a, b) = (
            objective.evaluate(&plus).unwrap(),
            objective.evaluate(&minus).unwrap(),
        );
        let slope = (a.value - b.value) / (2.0 * h);
        assert!(
            (at.gradient[j] - slope).abs() < 2e-6 * (1.0 + slope.abs()),
            "gradient {j}: {} against {slope}",
            at.gradient[j]
        );
        for k in 0..x.len() {
            let curve = (a.gradient[k] - b.gradient[k]) / (2.0 * h);
            assert!(
                (at.hessian[k][j] - curve).abs() < 2e-5 * (1.0 + curve.abs()),
                "hessian ({k}, {j}): {} against {curve}",
                at.hessian[k][j]
            );
        }
    }
}

#[test]
fn the_joint_objectives_gradient_and_hessian_are_the_derivatives_of_its_value() {
    let bank = bank();
    let settings = request().frem.unwrap();
    let complete = data(&bank, &settings);
    let objective = FremObjective::new(&bank, &complete);
    // Three locations, two means and the fifteen coordinates of a five-by-five factor.
    assert_eq!(objective.dimension(), 20);
    check_derivatives(&objective, &perturbed(&objective));
    // Three missingness patterns: both covariates, one, none.
    let mut missing = data(&bank, &settings);
    missing.z[1][0] = None;
    missing.z[4][1] = None;
    missing.z[6] = vec![None, None];
    let objective = FremObjective::new(&bank, &missing);
    check_derivatives(&objective, &perturbed(&objective));
}

/// With no covariate on any subject the joint objective is the draw objective of the base
/// structure: the same locations and the response block's factor, the covariate rows unread.
#[test]
fn a_subject_with_no_covariate_contributes_the_draw_objectives_term() {
    let bank = bank();
    let settings = request().frem.unwrap();
    let mut none = data(&bank, &settings);
    for row in &mut none.z {
        *row = vec![None, None];
    }
    let objective = FremObjective::new(&bank, &none);
    let x = perturbed(&objective);
    let base = base();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "x",
        order,
    )
    .unwrap();
    let plain = IndividualObjective::new(&bank, &prepared.dictionary, &[0, 0, 0], order);
    // The draw objective's argument: locations, then Omega's coordinates (the joint factor's
    // leading block, which is the response covariance's own factor).
    let mut y: Vec<f64> = x[..3].to_vec();
    let joint_offset = 5;
    for (e, (a, b)) in (0..5usize)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .enumerate()
    {
        if a < 3 {
            assert_eq!(bank.omega.entries[y.len() - 3], (a, b));
            y.push(x[joint_offset + e]);
        }
    }
    let expected = plain.evaluate(&y).unwrap().value;
    let value = objective.evaluate(&x).unwrap().value;
    assert!(
        (value - expected).abs() < 1e-10 * expected.abs().max(1.0),
        "{value} {expected}"
    );
}

/// On complete data the joint model is the full fixed-effects model plus the covariate's own
/// density: the coefficients given the covariate are that model's on the same bank, the remaining
/// covariance its Omega, and the covariate's mean and variance its sample moments.
#[test]
fn on_complete_data_the_conditional_coefficients_are_the_full_fixed_effects_models() {
    let bank = bank();
    let base = base();
    let settings: FremBankRequest = serde_json::from_value(json!({
        "covariates": [{"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}}]
    }))
    .unwrap();
    let complete = data(&bank, &settings);
    let objective = FremObjective::new(&bank, &complete);
    let (x, at, stop) = fit_frem(&objective, &objective.start(), 500).expect("the joint fit");
    let report = frem_report(&objective, &settings, &x, &at, stop).unwrap();
    // The full fixed-effects model: weight on every parameter.
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &base.population,
        &request(),
        "x",
        order,
    )
    .unwrap();
    let full = vec![1, 1, 1];
    let start = prepared.start(&full, None, &full);
    let ffem = fit_structure(
        prepared.objective(&full).as_ref(),
        &start,
        500,
        Some(&prepared),
    )
    .unwrap();
    let all = report
        .subsets
        .iter()
        .find(|s| s.kind == "marginal")
        .unwrap();
    for (r, effect) in all.effects.iter().enumerate() {
        let b = effect.coefficients[0].estimate;
        eprintln!("effect {r}: FREM {b:.6}, FFEM {:.6}", ffem.coefficients[r]);
        assert!(
            (b - ffem.coefficients[r]).abs() < 2e-4,
            "{b} against {}",
            ffem.coefficients[r]
        );
        assert!(effect.coefficients[0].standard_error.unwrap() > 0.0);
        let fraction = effect.fraction_explained.estimate;
        assert!((0.0..1.0).contains(&fraction), "{fraction}");
    }
    // The covariate's mean and variance: the sample's (divisor n), as the density's maximum.
    let z: Vec<f64> = complete.z.iter().map(|row| row[0].unwrap()).collect();
    let n = z.len() as f64;
    let mean = z.iter().sum::<f64>() / n;
    let variance = z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    assert!((report.covariates[0].mean.estimate - mean).abs() < 1e-6);
    assert!((report.joint_covariance[3][3] - variance).abs() < 1e-6 * variance.max(1.0));
    // The joint value is the two parts' sum.
    let density: f64 =
        0.5 * n * (1.0 + mantra_types::math::ln(2.0 * std::f64::consts::PI * variance));
    assert!(
        (report.value - (ffem.value + density)).abs() < 1e-5,
        "{}",
        report.value - ffem.value - density
    );
    assert_eq!(report.objective, "ImportanceRecycledFremJointContinuous");
    assert_eq!(report.patterns, vec![(vec!["WT".to_string()], 8)]);
}

/// Against the native model: the same covariates modelled by `mantra frem construct`, fitted
/// under `LaplaceContinuous`, give the same conditional coefficients within the distance between
/// the importance estimate of the marginal and its Laplace approximation, each within a fraction
/// of its standard error.
#[test]
fn the_banks_coefficients_are_the_native_frem_models_within_the_estimands_distance() {
    use mantra_postre::frem_bank::{native_frem, run_frem};
    let bank = bank();
    let base = base();
    let policy = RuntimePolicy::default();
    let inputs = BankInputs {
        package: &base.package,
        fit: (&base.fit).into(),
        population: &base.population,
        policy: &policy,
        parent: None,
    };
    // One covariate: eight subjects do not carry both on three parameters.
    let settings: FremBankRequest = serde_json::from_value(json!({
        "covariates": [{"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}}]
    }))
    .unwrap();
    let on_bank = run_frem(&inputs, &bank, &settings, 8).unwrap();
    let native = native_frem(&inputs, &settings).unwrap();
    assert_eq!(on_bank.subsets.len(), native.subsets.len());
    for (ours, theirs) in on_bank.subsets.iter().zip(&native.subsets) {
        assert_eq!(ours.subset, theirs.subset);
        assert_eq!(ours.kind, theirs.kind);
        for (a, b) in ours.effects.iter().zip(&theirs.effects) {
            for (x, y) in a.coefficients.iter().zip(&b.coefficients) {
                let se = y
                    .standard_error
                    .unwrap_or(f64::NAN)
                    .max(x.standard_error.unwrap());
                eprintln!(
                    "{:?} {}: bank {:.5} (se {:.5}), native {:.5} (se {:?})",
                    ours.subset,
                    a.effect,
                    x.estimate,
                    x.standard_error.unwrap(),
                    y.estimate,
                    y.standard_error
                );
                assert!(
                    (x.estimate - y.estimate).abs() < 0.05 * se,
                    "{} {}",
                    x.estimate,
                    y.estimate
                );
                // The two standard errors are of different objectives' Hessians, and agree.
                let ratio = x.standard_error.unwrap() / y.standard_error.unwrap();
                assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
            }
        }
    }
}

fn sex_of(i: usize) -> Option<&'static str> {
    Some(["F", "M", "M", "F", "M", "F", "F", "M"][i % 8])
}

fn categorical_request() -> PostreRequest {
    let group = |parameter: &str, covariate: &str, form: serde_json::Value| {
        let mut spec = json!({"individual_parameter": parameter, "covariate": covariate,
                              "entry": "multiplicative", "forms": [form]});
        if covariate == "WT" {
            spec["chart"] = json!({"kind": "log"});
        }
        spec
    };
    let linear = json!({"kind": "linear", "reference": 70.0});
    let contrasts = json!({"kind": "treatment_contrasts", "reference_level": "F"});
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V", "Ka"],
                 "design": {"kind": "importance_draws", "draws": 2000},
                 "seed": 318},
        "candidates": {"groups": [
            group("CL_i", "WT", linear.clone()), group("V_i", "WT", linear.clone()),
            group("Ka_i", "WT", linear),
            group("CL_i", "SEX", contrasts.clone()), group("V_i", "SEX", contrasts.clone()),
            group("Ka_i", "SEX", contrasts)
        ]},
        "frem": {"covariates": [{"covariate": "WT", "transform": {"kind": "log", "reference": 70.0}}],
                 "categorical": [{"covariate": "SEX", "reference": "F"}],
                 "minimum_cell_subjects": 2}
    }))
    .unwrap()
}

fn categorical_bank(population: &mantra_data::SegmentedPopulation) -> IndividualBank {
    let base = base();
    build_individual_bank(
        &BankInputs {
            package: &base.package,
            fit: (&base.fit).into(),
            population,
            policy: &RuntimePolicy::default(),
            parent: None,
        },
        &categorical_request(),
    )
    .unwrap()
}

/// Categorical covariates under the general location model: the joint objective's derivatives
/// are its value's, and at any point it is the full fixed-effects model's draw objective (the
/// numeric coefficient `B`, each cell's contrast `delta_phi - B delta_z`, Omega the remaining
/// covariance) plus the covariates' own density and the cells' multinomial term.
#[test]
fn categorical_covariates_shift_each_cells_means_under_a_shared_covariance() {
    let population = support::population_with_sex(&sex_of);
    let bank = categorical_bank(&population);
    let settings = categorical_request().frem.unwrap();
    let data = frem_data(&bank, &population, &settings).unwrap();
    assert_eq!(
        data.cells,
        vec![vec!["F".to_string()], vec!["M".to_string()]]
    );
    let objective = FremObjective::new(&bank, &data);
    // Locations (3), the mean (1), a four-by-four factor (10), one cell's shifts (3 + 1), a logit.
    assert_eq!(objective.dimension(), 19);
    let x = perturbed(&objective);
    check_derivatives(&objective, &x);
    // With a numeric value missing on two subjects as well.
    let mut missing = frem_data(&bank, &population, &settings).unwrap();
    missing.z[2][0] = None;
    missing.z[5][0] = None;
    let with_missing = FremObjective::new(&bank, &missing);
    check_derivatives(&with_missing, &perturbed(&with_missing));
    // The identity with the full fixed-effects model at this point.
    let sigma = objective.covariance(&x).unwrap();
    let b: Vec<f64> = (0..3).map(|a| sigma[a][3] / sigma[3][3]).collect();
    let remaining: Vec<Vec<f64>> = (0..3)
        .map(|a| (0..3).map(|c| sigma[a][c] - b[a] * sigma[3][c]).collect())
        .collect();
    let factor = mantra_model::cholesky(&remaining).unwrap();
    let (mean, shift_z, logit) = (x[3], x[17], x[18]);
    let base = base();
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let prepared = prepare_individual(
        &bank,
        &base.fit.model,
        &population,
        &categorical_request(),
        "x",
        order,
    )
    .unwrap();
    assert_eq!(
        prepared.dictionary.groups.len(),
        6,
        "{:?}",
        prepared.dictionary.refused
    );
    let full = vec![1; 6];
    let ffem = IndividualObjective::new(&bank, &prepared.dictionary, &full, order);
    // [WT on CL, V, Ka; SEX on CL, V, Ka; locations; Omega's coordinates].
    let mut y: Vec<f64> = b.clone();
    y.extend((0..3).map(|a| x[14 + a] - b[a] * shift_z));
    y.extend((0..3).map(|a| x[a] - b[a] * mean));
    for &(a, c) in &bank.omega.entries {
        y.push(if a == c {
            mantra_types::math::ln(factor[a][a])
        } else {
            factor[a][c]
        });
    }
    let draws = ffem.evaluate(&y).unwrap().value;
    let variance = sigma[3][3];
    let mut density = 0.0;
    let mut counts = [0.0_f64; 2];
    for (i, row) in data.z.iter().enumerate() {
        let cell = data.cell_of[i];
        counts[cell] += 1.0;
        let d = row[0].unwrap() - mean - if cell > 0 { shift_z } else { 0.0 };
        density += 0.5 * mantra_types::math::ln(2.0 * std::f64::consts::PI * variance)
            + d * d / (2.0 * variance);
    }
    let normalizer = mantra_types::math::ln(1.0 + mantra_types::math::exp(logit));
    let multinomial = -(counts[1] * logit - (counts[0] + counts[1]) * normalizer);
    let value = objective.evaluate(&x).unwrap().value;
    assert!(
        (value - (draws + density + multinomial)).abs() < 1e-9 * value.abs().max(1.0),
        "{value} against {}",
        draws + density + multinomial
    );
    // What is refused, by name.
    let refused = |population: &mantra_data::SegmentedPopulation, request: serde_json::Value| {
        let request: FremBankRequest = serde_json::from_value(request).unwrap();
        frem_data(&bank, population, &request)
            .err()
            .unwrap()
            .to_string()
    };
    let cat = |reference: &str, minimum: usize| {
        json!({"covariates": [], "categorical": [{"covariate": "SEX", "reference": reference}],
               "minimum_cell_subjects": minimum})
    };
    assert!(refused(&population, cat("F", 5)).contains("fewer than `minimum_cell_subjects`"));
    assert!(refused(&population, cat("X", 2)).contains("reference cell"));
    let lacking = support::population_with_sex(&|i| if i == 3 { None } else { sex_of(i) });
    assert!(refused(&lacking, cat("F", 2)).contains("has no value of the categorical covariate"));
}
