//! Issue #252: the a-priori Laplace-adequacy diagnostic against what it predicts.
//!
//! - On an exactly Gaussian posterior (a `generic_ode` ramp linear in the random effect with
//!   additive-normal residuals) every third and fourth derivative of `Q` vanishes, so the predicted
//!   gain is zero and so is the measured adaptive-grid gain.
//! - On a skewed one-compartment posterior the prediction has the sign and, for the moderate
//!   cases, the size of the measured `ln(L_n / L_1)`; the report carries both so the diagnostic is
//!   always checked against the thing it predicts.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_geometry::laplace_adequacy::{analyze_laplace_adequacy, CORRECTED_LAPLACE_NAME};
use mantra_geometry::laplace_information::{
    analyze_laplace_information, LaplaceInformationComparison, LaplaceInformationOutcome,
};
use mantra_model::{load_model_package, AgqSpec, ExecutableModelPlan, GridFactor, RuntimePolicy};
use mantra_reference::frem_geometry::{jet_normal_loglik, Jet2};
use mantra_reference::marginal_information::reference_quadrature_marginal;
use mantra_types::{math, SemanticId, SubjectId};
use serde_json::{json, Value};

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(subject: &str, row: usize, time: f64, event: EventKind, endpoint: bool) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.then(|| SemanticId("DV".into())),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

type Observations<'a> = &'a [(f64, f64)];

fn population(data: &[(&str, Observations)], dose: f64) -> SegmentedPopulation {
    let mut records = Vec::new();
    for (name, observations) in data {
        records.push(record(
            name,
            0,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(dose),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
            false,
        ));
        for (row, (time, value)) in observations.iter().enumerate() {
            records.push(record(
                name,
                row + 1,
                *time,
                EventKind::Observation { value: *value },
                true,
            ));
        }
    }
    compile_events(&records).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn gaussian_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "adequacy-gaussian",
            "parameters": [
                {"id": "R", "value": 0.8, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG", "value": 1.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.4]]}],
            "individual_parameters": [
                {"id": "r_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R"}, {"op": "random_effect", "id": "ETA"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "individual", "id": "r_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn skewed_plan(omega: f64, sigma: f64) -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "adequacy-skewed",
            "parameters": [
                {"id": "KE", "value": 0.25, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[omega]]}],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                "eliminations": [{"compartment": "Central", "rate": "ke"}],
                "dose_compartment": "Central"
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

#[test]
fn an_exactly_gaussian_posterior_has_zero_predicted_and_measured_gain() {
    let plan = gaussian_plan();
    let people = population(
        &[
            ("a", &[(1.0, 10.9), (3.0, 12.4)]),
            ("b", &[(2.0, 11.8), (5.0, 14.9)]),
            ("c", &[(1.5, 10.1), (4.0, 13.6)]),
        ],
        10.0,
    );
    let report = analyze_laplace_adequacy(&plan, &people, &policy(), Some(7)).unwrap();
    for subject in &report.subjects {
        assert!(subject.kurtosis_trace.abs() < 1e-8, "{subject:?}");
        assert!(subject.skewness_full.abs() < 1e-8, "{subject:?}");
        assert!(
            subject.predicted_log_marginal_gain.abs() < 1e-8,
            "{subject:?}"
        );
        assert!(
            subject.measured_log_marginal_gain.unwrap().abs() < 1e-7,
            "{subject:?}"
        );
    }
    assert_eq!(report.totals.evaluated_subjects, 3);
    assert_eq!(report.corrected_objective_name, CORRECTED_LAPLACE_NAME);
    // Issue #271: the prediction is `Central = D + (R + eta) t` with unit residual variance, so
    // the data's information on `eta` is the sum of `t^2` and the prior-whitened Hessian is
    // `1 + omega sum t^2`, with `omega = 0.4`. The Hessian itself is `2.5 + sum t^2`.
    for (subject, sum_of_squared_times) in report.subjects.iter().zip([10.0, 29.0, 18.25]) {
        let eigenvalue = subject.smallest_prior_whitened_eigenvalue.unwrap();
        assert!(
            (eigenvalue - (1.0 + 0.4 * sum_of_squared_times)).abs() < 1e-8,
            "{}: {eigenvalue}",
            subject.subject.0
        );
    }
}

/// Totals over the four subjects at each prior spread. The relative error of the predicted total
/// against the measured adaptive-grid gain is small where the posterior is near Gaussian and grows
/// with its non-Gaussianity (the expansion is first order): this pins that behaviour, including
/// that the prediction is *not* trustworthy at the widest spread, rather than a threshold chosen to
/// hide it.
#[test]
fn the_predicted_total_gain_tracks_the_grid_and_degrades_as_the_posterior_departs_from_gaussian() {
    let people = population(
        &[
            ("a", &[(2.0, 55.0), (9.0, 22.0)]),
            ("b", &[(3.0, 38.0), (12.0, 3.0)]),
            ("c", &[(1.5, 70.0), (6.0, 24.0)]),
            ("d", &[(2.5, 48.0), (8.0, 30.0)]),
        ],
        100.0,
    );
    // (prior variance, residual SD, largest allowed relative error of the predicted total)
    let regimes = [
        (0.15, 6.0, 0.06),
        (0.3, 10.0, 0.06),
        (0.6, 18.0, 0.15),
        (1.0, 25.0, 0.30),
    ];
    let mut errors = Vec::new();
    for (omega, sigma, allowed) in regimes {
        let plan = skewed_plan(omega, sigma);
        let report = analyze_laplace_adequacy(&plan, &people, &policy(), Some(21)).unwrap();
        let measured = report.totals.measured.as_ref().unwrap();
        let predicted = report.totals.predicted_log_marginal_gain;
        let relative = (predicted - measured.measured_log_marginal_gain).abs()
            / measured.measured_log_marginal_gain.abs();
        errors.push(relative);
        assert!(
            relative < allowed,
            "omega={omega}: predicted total {predicted:+.4e} vs measured {:+.4e} (relative error {relative:.3})",
            measured.measured_log_marginal_gain
        );
        // A subject whose measured gain is materially nonzero and whose predicted gain has the
        // other sign: only the widest spread may produce one.
        let sign_failures = report
            .subjects
            .iter()
            .filter(|s| {
                let measured = s.measured_log_marginal_gain.unwrap();
                measured.abs() > 1e-3 && measured.signum() != s.predicted_log_marginal_gain.signum()
            })
            .count();
        if omega <= 0.6 {
            assert_eq!(sign_failures, 0, "omega={omega}");
        }
        // The grid is the reference; the correction brings the Laplace objective toward it.
        let grid_objective = measured.agq_objective;
        let laplace = report.totals.laplace_objective;
        let corrected = report.totals.corrected_objective;
        assert!(
            (corrected - grid_objective).abs() < (laplace - grid_objective).abs(),
            "omega={omega}: corrected {corrected} must be closer to the grid {grid_objective} than Laplace {laplace}"
        );
    }
    // Non-Gaussianity is what the expansion cannot absorb: the error grows with it.
    assert!(
        errors.windows(2).all(|pair| pair[1] > pair[0] * 0.9),
        "the relative error should not shrink as the posterior departs from Gaussian: {errors:?}"
    );
}

fn refusal(plan: &ExecutableModelPlan, people: &SegmentedPopulation) -> String {
    analyze_laplace_adequacy(plan, people, &policy(), None::<usize>)
        .expect_err("the request is refused")
        .to_string()
}

#[test]
fn a_population_without_subjects_a_mixture_and_a_held_zero_variance_are_refused_by_name() {
    let plan = skewed_plan(0.3, 10.0);
    let people = population(&[("a", &[(2.0, 55.0), (9.0, 22.0)])], 100.0);
    assert!(analyze_laplace_adequacy(&plan, &people, &policy(), None::<usize>).is_ok());

    let empty = SegmentedPopulation {
        subjects: Vec::new(),
        total_records: 0,
        ..people.clone()
    };
    assert!(
        refusal(&plan, &empty).contains("population contains zero subjects"),
        "{}",
        refusal(&plan, &empty)
    );

    let held = mantra_model::held::HeldParameters {
        omega: vec![mantra_model::held::CompiledHeldGroup {
            indices: vec![0],
            zero: true,
        }],
        ..Default::default()
    };
    let held_plan = skewed_plan(0.0, 10.0).with_held_parameters(&held).unwrap();
    let message = refusal(&held_plan, &people);
    assert!(
        message.contains(
            "analyze_laplace_adequacy does not support held-zero random-effect variances"
        ),
        "{message}"
    );

    let mixture = load_model_package(
        &std::fs::read(format!(
            "{}/../../validation/population_mixture/fixtures/two_class_recovery.model.json",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    let message = refusal(&mixture, &people);
    assert!(
        message.contains("analyze_laplace_adequacy does not support population_mixture"),
        "{message}"
    );
}

fn information(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes: usize,
) -> LaplaceInformationComparison {
    let spec = AgqSpec::new(nodes, GridFactor::default());
    analyze_laplace_information(plan, people, policy, spec).unwrap()
}

/// With a linear Gaussian subject model the Laplace term is the marginal, so its information is
/// the reference's in every direction.
#[test]
fn an_exactly_gaussian_posterior_keeps_its_information() {
    let people = population(
        &[
            ("a", &[(1.0, 10.9), (3.0, 12.4)]),
            ("b", &[(2.0, 11.8), (5.0, 14.9)]),
            ("c", &[(1.5, 12.9), (4.0, 10.6)]),
            ("d", &[(1.0, 9.1), (6.0, 17.9)]),
        ],
        10.0,
    );
    let found = information(&gaussian_plan(), &people, &policy(), 5);
    assert_eq!(
        found.outcome,
        LaplaceInformationOutcome::Compared,
        "{found:?}"
    );
    for ratio in found.relative_eigenvalues.as_ref().unwrap() {
        assert!((ratio - 1.0).abs() < 1e-6, "{found:?}");
    }
    for error in found.standard_errors.as_ref().unwrap() {
        assert!((error.ratio - 1.0).abs() < 1e-6, "{error:?}");
    }
    assert!(found.weakest_direction_angle.unwrap() < 1e-3);
    assert!(found.reference_resolution.unwrap() < 1e-6);
}

const SKEWED: [(&str, Observations); 5] = [
    ("a", &[(2.0, 55.0), (9.0, 22.0)]),
    ("b", &[(1.0, 88.0), (6.0, 60.0)]),
    ("c", &[(3.0, 31.0), (12.0, 9.0)]),
    ("d", &[(2.5, 48.0), (8.0, 30.0)]),
    ("e", &[(4.0, 12.0), (7.0, 16.0)]),
];

/// The grid's observed Hessian is the one the independent oracle takes of the integral itself, in
/// the report's own coordinates, and Laplace's is not.
#[test]
fn the_reference_information_is_the_oracles_and_laplaces_is_not() {
    let (ke, sigma, omega) = (0.25_f64, 10.0_f64, 0.3_f64);
    let plan = skewed_plan(omega, sigma);
    let people = population(&SKEWED, 100.0);
    let found = information(&plan, &people, &policy(), 15);
    assert_eq!(
        found.outcome,
        LaplaceInformationOutcome::Compared,
        "{found:?}"
    );

    // ln KE, ln SIGMA and the log of Omega's factor.
    let mut oracle = vec![vec![0.0; 3]; 3];
    for (_, observations) in SKEWED {
        let complete = |x: &[f64]| {
            let coordinate = |i: usize, v: f64| Jet2::variable(3, i, v);
            let rate = coordinate(0, math::ln(ke)).add_constant(x[0]).exp();
            let sd = coordinate(1, math::ln(sigma)).exp();
            let prior = coordinate(2, 0.5 * math::ln(omega)).scale(2.0).exp();
            let mut total = jet_normal_loglik(x[0], &Jet2::constant(3, 0.0), &prior);
            for (time, value) in observations {
                let mean = rate.scale(-time).exp().scale(100.0);
                total = total.add(&jet_normal_loglik(*value, &mean, &sd.mul(&sd)));
            }
            total
        };
        let subject = reference_quadrature_marginal(&complete, 1, 60).unwrap();
        for (sum, row) in oracle.iter_mut().zip(&subject.observed_information) {
            for (cell, value) in sum.iter_mut().zip(row) {
                *cell += value;
            }
        }
    }
    let scale = oracle.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = |matrix: &Option<Vec<Vec<f64>>>| {
        let matrix = matrix.as_ref().unwrap();
        (0..9)
            .map(|k| (matrix[k / 3][k % 3] - oracle[k / 3][k % 3]).abs() / scale)
            .fold(0.0_f64, f64::max)
    };
    // The grid's own error is all that is between them: it goes with the nodes.
    let errors: Vec<f64> = [8, 15, 30, 50]
        .iter()
        .map(|nodes| worst(&information(&plan, &people, &policy(), *nodes).reference_information))
        .collect();
    assert!(errors[1] < 0.1 * errors[0], "{errors:?}");
    assert!(errors[2] < 1e-5 && errors[3] < 1e-8, "{errors:?}");
    assert!(worst(&found.laplace_information) > 1e-3);
    let furthest = found.most_different_direction.as_ref().unwrap();
    assert!((furthest.information_ratio - 1.0).abs() > 1e-2);

    for threads in [2, 8] {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        assert_eq!(found, information(&plan, &people, &policy, 15), "{threads}");
    }
}

/// A grid too coarse to be a reference, and a population one of whose subjects has no Laplace
/// term, give no ratio at all.
#[test]
fn an_unresolved_reference_and_a_failed_subject_are_outcomes_not_numbers() {
    let people = population(&SKEWED, 100.0);
    let coarse = information(&skewed_plan(1.0, 25.0), &people, &policy(), 2);
    assert_eq!(
        coarse.outcome,
        LaplaceInformationOutcome::ReferenceUnresolved,
        "{coarse:?}"
    );
    assert!(coarse.reference_resolution.unwrap() > coarse.reference_resolution_limit);
    assert_eq!(coarse.relative_eigenvalues, None);
    assert_eq!(coarse.standard_errors, None);

    let mut data = SKEWED;
    data[1].1 = &[(1.0, 1e200), (6.0, 60.0)];
    let broken = population(&data, 100.0);
    let captured = RuntimePolicy {
        capture_subject_failures: true,
        ..policy()
    };
    let partial = information(&skewed_plan(0.3, 10.0), &broken, &captured, 5);
    assert_eq!(partial.outcome, LaplaceInformationOutcome::Incomplete);
    let named: Vec<&SubjectId> = partial
        .failed_subjects
        .iter()
        .chain(&partial.unconverged_subjects)
        .collect();
    assert!(
        !named.is_empty() && named.iter().all(|s| s.0 == "b"),
        "{named:?}"
    );
    assert_eq!(partial.laplace_information, None);
    assert_eq!(partial.reference_resolution, None);
}

#[test]
fn an_information_comparison_needs_a_grid_it_can_double() {
    for (nodes, words) in [(1, "at least 2 nodes"), (51, "at most 50 nodes")] {
        let error = analyze_laplace_information(
            &skewed_plan(0.3, 10.0),
            &population(&SKEWED, 100.0),
            &policy(),
            AgqSpec::new(nodes, GridFactor::default()),
        )
        .unwrap_err();
        assert!(error.to_string().contains(words), "{error}");
    }
}
