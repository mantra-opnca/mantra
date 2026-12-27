//! Missing covariate values (issue #318, `docs/postre.md` section 7): the `refuse`, `reference`
//! and `marginalize` rules on the simple population with the weights of its two most extreme
//! subjects missing at random given their ages. The marginal term and its derivatives are what an
//! independent recomputation, finite differences and a fine quadrature of the conditional
//! distribution say; the marginalizing rule recovers the weight effect where dropping or imputing
//! those subjects does not; the exact frozen-nuisance objective, evaluated per node, agrees with
//! the recycled one; and the reports are the same at one and eight threads.

mod support;

use mantra_data::{EventKind, MissingnessDeclaration, SegmentedPopulation, SeriesValue};
use mantra_model::RuntimePolicy;
use mantra_postre::methods::{fit_structure, prepare, stepwise, Prepared};
use mantra_postre::objective::Recycled;
use mantra_postre::refit::{refit, RefitInputs};
use mantra_postre::request::PostreRequest;
use mantra_postre::select::run_selection;
use mantra_postre::SurfaceBank;
use mantra_types::math;
use serde_json::json;
use support::{base, two_axis_bank};

/// Ages and log weights: the weight follows the age closely on the log scale.
fn ages() -> [f64; 8] {
    [20.0, 28.0, 35.0, 42.0, 50.0, 58.0, 66.0, 75.0]
}

fn weight(i: usize) -> f64 {
    let jitter = [0.010, -0.008, 0.004, -0.006, 0.007, -0.003, 0.005, -0.009];
    70.0 * math::exp(0.012 * (ages()[i] - 45.0) + jitter[i])
}

/// The subjects whose weight is missing: the two most extreme, missing given their ages.
const MISSING: [usize; 2] = [0, 7];

fn population(missing: &[usize]) -> SegmentedPopulation {
    let mut population = base().population.clone();
    let bank = two_axis_bank();
    for subject in &mut population.subjects {
        let i = bank
            .subjects
            .iter()
            .position(|s| *s == subject.subject.0)
            .unwrap();
        for record in &mut subject.events {
            if let EventKind::CovariateValue {
                covariate,
                value,
                missing: state,
            } = &mut record.event
            {
                match covariate.as_str() {
                    "AGE" => *value = Some(SeriesValue::Number(ages()[i])),
                    "WT" if missing.contains(&i) => {
                        *value = None;
                        *state = Some("unknown".into());
                    }
                    "WT" => *value = Some(SeriesValue::Number(weight(i))),
                    _ => {}
                }
            }
        }
    }
    for declaration in &mut population.declarations.covariates {
        if declaration.id == "WT" && !missing.is_empty() {
            declaration.missingness = MissingnessDeclaration::ExplicitStates {
                states: vec!["unknown".into()],
            };
        }
    }
    population
}

/// Subject `i`'s term `1/2 sum_a h_a (z_a - m_ia)^2`, `m_i,CL` the weight effect plus noise.
fn signal(bank: &SurfaceBank) -> SurfaceBank {
    let noise = [0.03, -0.02, 0.01, -0.03, 0.02, -0.01, 0.03, -0.02];
    let anchor: Vec<f64> = bank.axes.iter().map(|axis| axis.base).collect();
    let mut bank = bank.clone();
    for point in &mut bank.points {
        point.failures.clear();
        point.stopped_short.clear();
        let z = point.coordinates.clone();
        for (i, value) in point.nll.iter_mut().enumerate() {
            let m = [
                anchor[0] + support::BETA_WT * math::ln(weight(i) / 70.0) + noise[i],
                anchor[1],
            ];
            *value = Some(0.5 * (400.0 * (z[0] - m[0]).powi(2) + 40.0 * (z[1] - m[1]).powi(2)));
        }
    }
    bank.digest = Some(mantra_postre::bank_digest(&bank).unwrap());
    bank
}

fn request(missing: serde_json::Value) -> PostreRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "design": {"kind": "sobol_box", "points_per_scramble": 1,
                 "scrambles": 1, "diagnostic_scrambles": 0, "lower": [0, 0], "upper": [1, 1]},
                 "seed": 1},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": [
            {"individual_parameter": "CL_i", "covariate": "WT", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 70.0}]},
            {"individual_parameter": "V_i", "covariate": "AGE", "entry": "multiplicative",
             "chart": {"kind": "log"}, "forms": [{"kind": "linear", "reference": 40.0}]}
        ], "missing": missing},
        "reference": {"arm": {"kind": "gaussian_map", "scale": 2.0, "starts": 2}, "seed": 5,
                      "draws": 100},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "folds": 4, "fold_seed": 9,
                      "cv_tolerance": 1.0, "fold_prior_scale": 2.0},
        "stepwise": {}
    }))
    .unwrap()
}

fn prepared(bank: &SurfaceBank, rule: serde_json::Value, missing: &[usize]) -> Prepared {
    prepare(
        bank,
        &base().fit.model,
        &population(missing),
        &request(rule),
        "stepwise",
        mantra_types::ReductionOrder::OrderedLeftFold,
        Some(1),
    )
    .unwrap()
}

fn marginalize() -> serde_json::Value {
    json!({"rule": "marginalize", "transforms": {"WT": "log"}})
}

/// The weight group alone.
const WT_ONLY: [usize; 2] = [1, 0];

#[test]
fn the_refusing_rule_refuses_the_lacking_covariate_by_name() {
    let bank = signal(&two_axis_bank());
    let prepared = prepared(&bank, json!({"rule": "refuse"}), &MISSING);
    let refusal = prepared
        .dictionary
        .refused
        .iter()
        .find(|r| r.group == "CL_i~WT")
        .expect("the weight group is refused");
    // A declaration that admits a missing state is refused by the screen's own rule; an
    // undeclared gap (no record) by `covariate_missing`. Either is the default rule's refusal.
    assert_eq!(refusal.code, "covariate_admits_missing", "{refusal:?}");
    assert_eq!(prepared.dictionary.groups.len(), 1);
    assert!(prepared.dictionary.missing.is_none());
}

#[test]
fn the_marginal_term_and_its_derivatives_are_exact() {
    let bank = signal(&two_axis_bank());
    let prepared = prepared(&bank, marginalize(), &MISSING);
    let d = &prepared.dictionary;
    assert_eq!(d.nodes.len(), 2);
    assert_eq!(d.groups[0].missing, MISSING.to_vec());
    let model = d.missing.as_ref().unwrap().model.as_ref().unwrap();
    assert_eq!(model.continuous, vec!["AGE".to_string(), "WT".to_string()]);
    assert!(model.em_converged);
    let recycled = Recycled::new(
        d,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &WT_ONLY,
        prepared.order,
    );
    let beta = [0.6];
    let at = recycled.evaluate(&beta).unwrap();
    // An independent recomputation from the nodes' covariate values, not their columns.
    let anchor = &prepared.anchor;
    let mut expected = 0.0;
    for i in 0..bank.subjects.len() {
        if let Some(nodes) = d.nodes.get(&i) {
            let terms: Vec<f64> = nodes
                .iter()
                .map(|node| {
                    let SeriesValue::Number(w) = node.values["WT"] else {
                        unreachable!()
                    };
                    let z = [anchor[0] + beta[0] * math::ln(w / 70.0), anchor[1]];
                    math::ln(node.weight)
                        - prepared.surfaces.as_ref().unwrap().value(i, &z).unwrap()
                })
                .collect();
            expected -= math::log_sum_exp(&terms);
        } else {
            let z = [anchor[0] + beta[0] * math::ln(weight(i) / 70.0), anchor[1]];
            expected += prepared.surfaces.as_ref().unwrap().value(i, &z).unwrap();
        }
    }
    assert!(
        (at.value - expected).abs() < 1e-9 * expected.abs().max(1.0),
        "{} vs {expected}",
        at.value
    );
    // Central differences of the value and of the gradient.
    let h = 1e-5;
    let plus = recycled.evaluate(&[beta[0] + h]).unwrap();
    let minus = recycled.evaluate(&[beta[0] - h]).unwrap();
    let gradient = (plus.value - minus.value) / (2.0 * h);
    let hessian = (plus.gradient[0] - minus.gradient[0]) / (2.0 * h);
    assert!(
        (at.gradient[0] - gradient).abs() < 1e-5 * gradient.abs().max(1.0),
        "{} vs {gradient}",
        at.gradient[0]
    );
    assert!(
        (at.hessian[0][0] - hessian).abs() < 1e-5 * hessian.abs().max(1.0),
        "{} vs {hessian}",
        at.hessian[0][0]
    );
}

/// The quadrature over the nodes against a fine trapezoid quadrature of the conditional normal
/// of the subject's log weight given its age, from the fitted covariate model: the nodes sit
/// where the conditional distribution puts them.
#[test]
fn the_nodes_integrate_the_conditional_distribution() {
    let bank = signal(&two_axis_bank());
    let prepared = prepared(
        &bank,
        json!({"rule": "marginalize", "transforms": {"WT": "log"}, "nodes_per_dimension": 20,
               "max_nodes": 20}),
        &MISSING,
    );
    let d = &prepared.dictionary;
    let model = d.missing.as_ref().unwrap().model.as_ref().unwrap();
    let (m, s) = (&model.mean, &model.covariance);
    let recycled = Recycled::new(
        d,
        prepared.surfaces.as_ref().unwrap(),
        prepared.support.as_ref().unwrap(),
        &prepared.anchor,
        &WT_ONLY,
        prepared.order,
    );
    let beta = [0.6];
    let anchor = &prepared.anchor;
    for &i in &MISSING {
        let nodes = recycled.dictionary.nodes_for(&recycled.columns, i);
        let term = recycled.marginal_term(&beta, i, &nodes).unwrap();
        let mean = m[1] + s[1][0] / s[0][0] * (ages()[i] - m[0]);
        let sd = (s[1][1] - s[1][0] * s[0][1] / s[0][0]).sqrt();
        let steps = 20_000;
        let (lo, hi) = (mean - 10.0 * sd, mean + 10.0 * sd);
        let dy = (hi - lo) / steps as f64;
        let mut integral = 0.0;
        for k in 0..=steps {
            let y = lo + k as f64 * dy;
            let density = math::exp(-0.5 * ((y - mean) / sd).powi(2))
                / (sd * (2.0 * std::f64::consts::PI).sqrt());
            let z = [anchor[0] + beta[0] * (y - math::ln(70.0)), anchor[1]];
            let f = density * math::exp(-prepared.surfaces.as_ref().unwrap().value(i, &z).unwrap());
            integral += if k == 0 || k == steps { 0.5 * f } else { f };
        }
        let expected = -math::ln(integral * dy);
        assert!(
            (term.value - expected).abs() < 1e-8 * expected.abs().max(1.0),
            "subject {i}: {} vs {expected}",
            term.value
        );
    }
}

#[test]
fn marginalizing_recovers_the_weight_effect_that_dropping_or_imputing_loses() {
    let bank = signal(&two_axis_bank());
    let fit = |prepared: &Prepared, subjects: Option<Vec<usize>>| {
        let mut recycled = Recycled::new(
            &prepared.dictionary,
            prepared.surfaces.as_ref().unwrap(),
            prepared.support.as_ref().unwrap(),
            &prepared.anchor,
            &WT_ONLY,
            prepared.order,
        );
        if let Some(subjects) = subjects {
            recycled = recycled.over(subjects);
        }
        fit_structure(&recycled, &[0.0], 200, None)
            .unwrap()
            .coefficients[0]
    };
    let complete = fit(&prepared(&bank, json!({"rule": "refuse"}), &[]), None);
    let observed: Vec<usize> = (0..8).filter(|i| !MISSING.contains(i)).collect();
    let complete_case = fit(
        &prepared(&bank, json!({"rule": "refuse"}), &[]),
        Some(observed),
    );
    let marginal = fit(&prepared(&bank, marginalize(), &MISSING), None);
    let imputed = fit(
        &prepared(&bank, json!({"rule": "reference"}), &MISSING),
        None,
    );
    // An imputed subject's weight column is zero, so its term does not depend on the
    // coefficient: imputation at the reference is the complete-case fit.
    assert!(
        (imputed - complete_case).abs() < 1e-6,
        "{imputed} vs {complete_case}"
    );
    assert!(
        (marginal - complete).abs() < 0.25 * (complete_case - complete).abs(),
        "complete {complete}, marginal {marginal}, complete case {complete_case}"
    );
    assert!(
        (complete_case - complete).abs() > 0.05,
        "the design must make the missing subjects informative: {complete_case} vs {complete}"
    );
    let reference = prepared(&bank, json!({"rule": "reference"}), &MISSING);
    let record = reference.dictionary.missing.as_ref().unwrap();
    assert_eq!(record.rule, "reference");
    assert_eq!(record.imputed[0].covariate, "WT");
    assert_eq!(record.imputed[0].value, SeriesValue::Number(70.0));
    assert_eq!(record.imputed[0].subjects, 2);
}

#[test]
fn reports_with_marginalized_subjects_are_the_same_at_one_and_eight_threads() {
    let bank = signal(&two_axis_bank());
    let population = population(&MISSING);
    let request = request(marginalize());
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let selection = |threads| {
        serde_json::to_string(
            &run_selection(
                &bank,
                &base().fit.model,
                &population,
                &request,
                order,
                Some(threads),
            )
            .unwrap(),
        )
        .unwrap()
    };
    assert_eq!(selection(1), selection(8));
    let steps = |threads| {
        let prepared = prepare(
            &bank,
            &base().fit.model,
            &population,
            &request,
            "stepwise",
            order,
            Some(threads),
        )
        .unwrap();
        serde_json::to_string(
            &stepwise(&prepared, request.stepwise.as_ref().unwrap(), Some(threads)).unwrap(),
        )
        .unwrap()
    };
    assert_eq!(steps(1), steps(8));
}

/// On the real bank, the exact frozen-nuisance objective of a structure reading the weight,
/// evaluated per node, agrees with the recycled marginal; its refit is FREM's, named so and kept
/// out of the ranking.
#[test]
fn the_exact_marginal_agrees_with_the_recycled_one_and_the_refit_is_frem() {
    let bank = two_axis_bank();
    let population = population(&MISSING);
    let request = request(marginalize());
    let order = mantra_types::ReductionOrder::OrderedLeftFold;
    let selection = run_selection(
        &bank,
        &base().fit.model,
        &population,
        &request,
        order,
        Some(1),
    )
    .unwrap();
    let report = refit(&RefitInputs {
        package: &base().package,
        fit: (&base().fit).into(),
        population: &population,
        policy: &RuntimePolicy::default(),
        bank: &bank,
        selection: &selection,
        surface: request.surface.as_ref().unwrap(),
        refit: &Default::default(),
        threads: Some(1),
    })
    .unwrap();
    assert_eq!(report.missing.as_ref().unwrap().rule, "marginalize");
    let full = report
        .structures
        .iter()
        .find(|s| s.roles.iter().any(|r| r == "full_reference"))
        .unwrap();
    assert_eq!(full.marginalized_subjects, Some(2));
    let (recycled, exact) = (
        full.recycled_objective.unwrap(),
        full.frozen_objective_at_start.unwrap(),
    );
    assert!(
        (recycled - exact).abs() < 1e-3,
        "recycled {recycled} vs exact {exact}"
    );
    assert_eq!(
        full.refit.objective_name,
        mantra_postre::FREM_JOINT_OBJECTIVE
    );
    assert!(full
        .frozen_fit
        .failure
        .as_deref()
        .unwrap()
        .starts_with("marginalized_frozen_fit_unavailable"));
    assert!(!report.refit_ranking.contains(&full.label));
}
