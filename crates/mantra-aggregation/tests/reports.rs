//! What `mantra aggregate` reports: the natural estimates, the integration-error audits of the
//! moments and of the objective, the gradient a method without an exact one is given, and the
//! fit's own bookkeeping. The wrong implementations these tell apart: an audit that compares a
//! rule with itself, a scramble spread read as the spread of a mean, a law estimate read from
//! the description and not from the point, a held coordinate that moves, and a differenced
//! gradient reported as exact.

#![allow(clippy::needless_range_loop)]

mod common;

use common::*;
use mantra_aggregation::fit::{fit, gradient};
use mantra_aggregation::objective::{Centres, RootCentres};
use mantra_aggregation::report::{
    evaluation_report, moments_report, natural_estimates, GradientKind, EVALUATION_REPORT_SCHEMA,
    FIT_REPORT_SCHEMA, MOMENTS_REPORT_SCHEMA,
};
use mantra_aggregation::OBJECTIVE_NAME;
use mantra_types::math;
use serde_json::{json, Value};

fn weight_setup(request: &Value) -> Setup {
    Setup::new(
        &compile(&weight_package()),
        &document(arm_records()),
        &description(vec![arm_description("A", normal_law())]),
        request,
    )
}

fn audited(method: Value, audit: Value) -> Setup {
    let mut request = request(method);
    request["audit"] = audit;
    weight_setup(&request)
}

#[test]
fn natural_estimates_are_read_from_the_point() {
    let mut arm = arm_description("A", normal_law());
    arm["provenance"] = json!({"kind": "estimated", "from": "the arm's baseline table"});
    let mut request = request(gauss_hermite(3));
    request["estimated_law"] = json!("coordinates");
    let setup = Setup::new(
        &compile(&weight_package()),
        &document(arm_records()),
        &description(vec![arm]),
        &request,
    );
    let problem = setup.problem();
    let mut phi = problem.start().unwrap();
    let at =
        |phi: &[f64]| natural_estimates(&problem, &problem.layout.at(&setup.plan, phi).unwrap());
    let start = at(&phi);
    assert!((start.parameters["V"] - 19.0).abs() < 1e-12);
    assert!((start.parameters["SIGMA_PROP"] - 0.045).abs() < 1e-14);
    assert_eq!(start.parameters.len(), 5);
    assert!(start.groups.is_empty());
    for (a, variance) in [0.055, 0.028, 0.075].iter().enumerate() {
        assert!((start.omega[a][a] - variance).abs() < 1e-15);
    }
    assert_eq!(start.laws.len(), 1);
    assert_eq!(start.laws[0].arm, "A");
    assert_eq!(start.laws[0].covariates, ["WT"]);
    assert_eq!(start.laws[0].mean, [MEAN_LOG_WT]);
    assert!((start.laws[0].covariance[0][0] - SD_LOG_WT * SD_LOG_WT).abs() < 1e-15);

    let dimension = phi.len();
    phi[dimension - 2] = 4.5;
    phi[dimension - 1] = math::ln(0.3);
    let moved = at(&phi);
    assert_eq!(moved.laws[0].mean, [4.5]);
    assert!((moved.laws[0].covariance[0][0] - 0.09).abs() < 1e-15);
    assert_eq!(moved.omega, start.omega);
}

#[test]
fn a_doubled_order_audit_is_the_difference_from_the_rule_of_twice_the_order() {
    let setup = audited(gauss_hermite(3), json!({"doubled_order": true}));
    let problem = setup.problem();
    let start = problem.start().unwrap();
    let report = moments_report(&problem, &start).unwrap();
    let own = &setup.moments()[0];
    let doubled = &setup.variant(0, 2).moments(&start).unwrap()[0];
    assert_eq!(doubled.particles, 6 * 6 * 6 * 6);

    assert_eq!(report.schema_version, MOMENTS_REPORT_SCHEMA);
    assert_eq!(report.method, "gauss_hermite");
    assert!(!report.conditional_on_shared_effects_at_zero);
    assert_eq!(
        report.audit.as_deref(),
        Some("the absolute difference from the rule of twice the order")
    );
    let arm = &report.arms[0];
    assert_eq!((arm.subject.as_str(), arm.n, arm.particles), ("A", N, 81));
    assert_eq!(arm.variance_ratio, None);
    assert_eq!(arm.covariance, own.covariance);
    let mean_error = arm.mean_integration_error.as_ref().unwrap();
    let variance_error = arm.variance_integration_error.as_ref().unwrap();
    for t in 0..2 {
        let record = &arm.records[t];
        assert_eq!(record.source_row, t + 1);
        assert_eq!(record.time, TIMES[t]);
        assert_eq!(record.endpoint, "DV");
        assert_eq!(record.reported_mean, REPORTED[t]);
        assert_eq!(record.mean, own.mean[t]);
        assert_eq!(record.individual_variance, own.covariance[t][t]);
        assert!(
            (record.standard_error_of_mean - math::powf(own.covariance[t][t] / N, 0.5)).abs()
                < 1e-15
        );
        assert_eq!(mean_error[t], (doubled.mean[t] - own.mean[t]).abs());
        assert_eq!(
            variance_error[t],
            (doubled.covariance[t][t] - own.covariance[t][t]).abs()
        );
        // Three nodes are close and not exact: an audit against the same rule would be zero.
        assert!(mean_error[t] > 1e-9 && mean_error[t] < 1e-2 * own.mean[t]);
        assert!(variance_error[t] > 1e-9);
    }

    // The same request's evaluation: the value and each gradient entry against the doubled rule.
    let evaluation = evaluation_report(&problem, &start).unwrap();
    let (base, _) = problem.refresh(&start).unwrap();
    let (fine, _) = setup.variant(0, 2).refresh(&start).unwrap();
    assert_eq!(evaluation.schema_version, EVALUATION_REPORT_SCHEMA);
    assert_eq!(evaluation.objective, OBJECTIVE_NAME);
    assert_eq!(evaluation.gradient_kind, GradientKind::Exact);
    assert_eq!(evaluation.value, base.value);
    assert_eq!(evaluation.gradient, base.gradient);
    assert_eq!(evaluation.coordinates, problem.layout.names);
    assert_eq!(
        (
            evaluation.arms,
            evaluation.individuals,
            evaluation.particles
        ),
        (1, 0, 81)
    );
    assert_eq!(evaluation.audit, report.audit);
    assert_eq!(
        evaluation.value_integration_error,
        Some((fine.value - base.value).abs())
    );
    let gradient_error = evaluation.gradient_integration_error.unwrap();
    assert_eq!(gradient_error.len(), base.gradient.len());
    for d in 0..gradient_error.len() {
        assert_eq!(
            gradient_error[d],
            (fine.gradient[d] - base.gradient[d]).abs()
        );
    }
    assert!(evaluation.value_integration_error.unwrap() > 1e-9);
}

#[test]
fn an_audit_the_method_has_no_reading_of_reports_nothing() {
    // Replicates say nothing of a deterministic rule, and no audit was asked of the second.
    for setup in [
        audited(gauss_hermite(3), json!({"replicates": 4})),
        weight_setup(&request(gauss_hermite(3))),
    ] {
        let problem = setup.problem();
        let start = problem.start().unwrap();
        let moments = moments_report(&problem, &start).unwrap();
        assert_eq!(moments.audit, None);
        assert_eq!(moments.arms[0].mean_integration_error, None);
        assert_eq!(moments.arms[0].variance_integration_error, None);
        let evaluation = evaluation_report(&problem, &start).unwrap();
        assert_eq!(evaluation.audit, None);
        assert_eq!(evaluation.value_integration_error, None);
        assert_eq!(evaluation.gradient_integration_error, None);
    }
}

fn sample_sd(values: &[f64]) -> f64 {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (count - 1.0);
    math::powf(variance, 0.5)
}

#[test]
fn a_scramble_audit_is_the_spread_of_one_scramble() {
    let setup = audited(
        json!({"kind": "rqmc", "points": 32}),
        json!({"replicates": 4}),
    );
    let problem = setup.problem();
    let start = problem.start().unwrap();
    let report = moments_report(&problem, &start).unwrap();
    assert_eq!(report.method, "rqmc");
    assert!(report
        .audit
        .as_deref()
        .unwrap()
        .starts_with("the standard deviation over 4 independent scrambles"));
    let runs: Vec<_> = (0..4)
        .map(|replicate| setup.variant(replicate, 1).moments(&start).unwrap()[0].clone())
        .collect();
    // The reported value is the first scramble's.
    assert_eq!(report.arms[0].records[0].mean, runs[0].mean[0]);
    assert_eq!(report.arms[0].particles, 32);
    let mean_error = report.arms[0].mean_integration_error.as_ref().unwrap();
    let variance_error = report.arms[0].variance_integration_error.as_ref().unwrap();
    for t in 0..2 {
        let means: Vec<f64> = runs.iter().map(|run| run.mean[t]).collect();
        let variances: Vec<f64> = runs.iter().map(|run| run.covariance[t][t]).collect();
        assert!(close(mean_error[t], sample_sd(&means), 1e-12));
        assert!(close(variance_error[t], sample_sd(&variances), 1e-12));
        // Not the standard error of the four scrambles' mean, which is half of it.
        assert!(mean_error[t] > 1e-6);
    }

    let evaluation = evaluation_report(&problem, &start).unwrap();
    let values: Vec<f64> = (0..4)
        .map(|replicate| setup.variant(replicate, 1).refresh(&start).unwrap().0.value)
        .collect();
    assert_eq!(evaluation.value, values[0]);
    assert!(close(
        evaluation.value_integration_error.unwrap(),
        sample_sd(&values),
        1e-12
    ));
    let columns: Vec<Vec<f64>> = (0..4)
        .map(|replicate| {
            setup
                .variant(replicate, 1)
                .refresh(&start)
                .unwrap()
                .0
                .gradient
        })
        .collect();
    let gradient_error = evaluation.gradient_integration_error.unwrap();
    for d in 0..start.len() {
        let column: Vec<f64> = columns.iter().map(|gradient| gradient[d]).collect();
        assert!(close(gradient_error[d], sample_sd(&column), 1e-12));
    }
}

/// The Taylor baselines and the control variate have no exact gradient: the evaluation carries
/// none, the report differences the value and says so.
#[test]
fn a_method_with_no_exact_gradient_reports_central_differences() {
    for (method, name, particles) in [
        (json!({"kind": "taylor_first"}), "taylor_first", 1),
        (json!({"kind": "taylor_second"}), "taylor_second", 1),
        (
            json!({"kind": "control_variate", "points": 16}),
            "control_variate",
            17,
        ),
    ] {
        let setup = weight_setup(&request(method));
        let problem = setup.problem();
        let start = problem.start().unwrap();
        assert!(!problem.has_exact_gradient());
        let (evaluation, _) = problem.refresh(&start).unwrap();
        assert!(evaluation.gradient.is_empty());
        let report = evaluation_report(&problem, &start).unwrap();
        assert_eq!(report.method, name);
        assert_eq!(report.gradient_kind, GradientKind::CentralDifferences);
        assert_eq!(report.particles, particles);
        assert_eq!(report.value, evaluation.value);
        assert_eq!(report.gradient.len(), start.len());
        assert_eq!(report.gradient, gradient(&problem, &start).unwrap());
        for d in [1, 3, 6] {
            let step = 1e-3;
            let mut up = start.clone();
            up[d] += step;
            let mut down = start.clone();
            down[d] -= step;
            let difference = (problem.refresh(&up).unwrap().0.value
                - problem.refresh(&down).unwrap().0.value)
                / (2.0 * step);
            assert!(
                close(report.gradient[d], difference, 1e-4),
                "{name} {}: {} against {difference}",
                problem.layout.names[d],
                report.gradient[d]
            );
            assert!(report.gradient[d].abs() > 1e-6);
        }
        let moments = moments_report(&problem, &start).unwrap();
        assert_eq!(moments.method, name);
        assert_eq!(
            moments.arms[0].variance_ratio.is_some(),
            name == "control_variate"
        );
    }
}

/// The control variate's audit over two scrambles: the spread of two values is their
/// difference over the square root of two.
#[test]
fn a_control_variate_is_audited_over_its_scrambles() {
    let setup = audited(
        json!({"kind": "control_variate", "points": 16}),
        json!({"replicates": 2}),
    );
    let problem = setup.problem();
    let start = problem.start().unwrap();
    let report = evaluation_report(&problem, &start).unwrap();
    let first = problem.refresh(&start).unwrap().0.value;
    let second = setup.variant(1, 1).refresh(&start).unwrap().0.value;
    assert_ne!(first, second);
    assert!(close(
        report.value_integration_error.unwrap(),
        (first - second).abs() / math::powf(2.0, 0.5),
        1e-10
    ));
    assert_eq!(
        report.gradient_integration_error.unwrap().len(),
        start.len()
    );
}

fn group_setup(method: Value) -> Setup {
    let (plan, events) = group_chain();
    let mut request = request(method);
    request["shared_rule"] = json!({"kind": "centred", "order": 7});
    Setup::new(
        &plan,
        &events,
        &description(vec![arm_description("A", json!({"kind": "none"}))]),
        &request,
    )
}

/// Under a group tier a method with no exact gradient still centres its shared rules, on
/// differences in the shared effects: the second-order Taylor value is the integrated one to
/// the fourth order of the subject effect's spread, where the plug-in is off at the second.
#[test]
fn a_taylor_method_under_a_group_tier_centres_its_rules_by_differences() {
    let value = |method: Value| {
        let setup = group_setup(method);
        let problem = setup.problem();
        let (evaluation, centres) = problem.refresh(&problem.start().unwrap()).unwrap();
        (evaluation, centres)
    };
    let (integrated, centres) = value(gauss_hermite(9));
    let (second, second_centres) = value(json!({"kind": "taylor_second"}));
    let (plug_in, _) = value(json!({"kind": "plug_in"}));
    assert!(second.gradient.is_empty() && !integrated.gradient.is_empty());
    // Conditional on the shared effects, an arm has no moments of its own to report.
    assert!(second.arms[0].moments.is_none());
    let taylor_error = (second.value - integrated.value).abs();
    let plug_in_error = (plug_in.value - integrated.value).abs();
    assert!(
        taylor_error < 0.1 * plug_in_error,
        "{taylor_error} {plug_in_error}"
    );
    // One root, the study: its own centre, and the site's under the study's search and under
    // each of the study rule's seven nodes. The differenced searches end where the exact ones do.
    assert_eq!(centres.roots.len(), 1);
    assert_eq!(centres.roots[0].len(), 1 + 1 + 7);
    for (key, centre) in &centres.roots[0] {
        let other = &second_centres.roots[0][key];
        assert!(
            (centre.centre[0] - other.centre[0]).abs() < 2e-2,
            "{key}: {centre:?} {other:?}"
        );
        assert!(centre.centre[0].abs() > 1e-3);
    }

    let setup = group_setup(gauss_hermite(3));
    let problem = setup.problem();
    let start = problem.start().unwrap();
    let report = moments_report(&problem, &start).unwrap();
    assert!(report.conditional_on_shared_effects_at_zero);
    let empty = Centres {
        roots: vec![RootCentres::new()],
    };
    let refused = problem.evaluate(&start, &empty).unwrap_err().to_string();
    assert!(refused.contains("its rule has no centre"), "{refused}");
}

/// Arm means generated at a volume of 23 L by the typical individual, with a sample size at
/// which the quadratic term decides the estimate.
fn recovery(method: Value, held: &[&str]) -> Setup {
    let mut truth = plain_package();
    truth["scientific_model"]["parameters"][1]["value"] = json!(23.0);
    let times = [1.0, 4.0, 12.0];
    let mut records = vec![dose("A", 0, 0.0)];
    for (index, time) in times.iter().enumerate() {
        records.push(mean("A", index + 1, *time, 1.0, 1e6));
    }
    let mut events = document(records.clone());
    events.as_object_mut().unwrap().remove("covariates");
    let mut arm = arm_description("A", json!({"kind": "none"}));
    let plug_in = request(json!({"kind": "plug_in"}));
    let generating = Setup::new(
        &compile(&truth),
        &events,
        &description(vec![arm.clone()]),
        &plug_in,
    );
    let typical = &generating.moments()[0].mean;
    for (index, value) in typical.iter().enumerate() {
        records[index + 1]["value"] = json!(value);
    }
    events["records"] = json!(records);
    arm["repeated"] = json!("same_cohort");
    let mut request = request(method);
    request["fit"] = json!({"held": held});
    Setup::new(
        &compile(&plain_package()),
        &events,
        &description(vec![arm]),
        &request,
    )
}

const ALL_BUT_V: [&str; 10] = [
    "CL",
    "Ka",
    "SIGMA_ADD",
    "SIGMA_PROP",
    "ln_factor(ETA_CL)",
    "factor(ETA_V,ETA_CL)",
    "ln_factor(ETA_V)",
    "factor(ETA_KA,ETA_CL)",
    "factor(ETA_KA,ETA_V)",
    "ln_factor(ETA_KA)",
];

#[test]
fn a_fit_recovers_the_volume_behind_the_means_and_moves_nothing_it_holds() {
    for (method, kind) in [
        (json!({"kind": "plug_in"}), GradientKind::Exact),
        (
            json!({"kind": "taylor_first"}),
            GradientKind::CentralDifferences,
        ),
    ] {
        let setup = recovery(method, &ALL_BUT_V);
        let problem = setup.problem();
        let start = problem.start().unwrap();
        assert_eq!(problem.layout.names.len(), 11, "{:?}", problem.layout.names);
        let outcome = fit(&problem, &start).unwrap();
        let report = &outcome.report;
        assert_eq!(report.schema_version, FIT_REPORT_SCHEMA);
        assert_eq!(report.gradient, kind);
        assert!(
            report.converged,
            "{} {:?}",
            report.stop, report.newton_decrement
        );
        assert!(report.value < report.start_value - 100.0);
        // No rule over shared or individual effects: nothing for the gradient to be held at.
        assert_eq!(report.gradient_consistency, None);
        let volume = report.estimates.parameters["V"];
        assert!((volume - 23.0).abs() < 0.02, "{volume}");
        assert!((report.estimates.parameters["CL"] - 4.2).abs() < 1e-12);
        for (index, coordinate) in report.coordinates.iter().enumerate() {
            let free = coordinate.name == "V";
            assert_eq!(coordinate.held, !free, "{}", coordinate.name);
            assert_eq!(coordinate.standard_error.is_some(), free);
            if !free {
                assert_eq!(coordinate.estimate.to_bits(), start[index].to_bits());
                assert_eq!(outcome.phi[index].to_bits(), start[index].to_bits());
            }
        }
        let covariance = report.covariance.as_ref().unwrap();
        assert_eq!((covariance.len(), covariance[0].len()), (1, 1));
        let error = report.coordinates[1].standard_error.unwrap();
        assert!((error * error - covariance[0][0]).abs() < 1e-18);
        // A million individuals an arm: the volume's logarithm is known to well under a percent.
        assert!(error > 0.0 && error < 1e-2, "{error}");
    }
}

#[test]
fn a_fit_that_holds_every_coordinate_is_refused_by_name() {
    let mut held: Vec<&str> = ALL_BUT_V.to_vec();
    held.push("V");
    let setup = recovery(json!({"kind": "plug_in"}), &held);
    let problem = setup.problem();
    let refused = fit(&problem, &problem.start().unwrap())
        .err()
        .expect("nothing is free")
        .to_string();
    assert!(
        refused.contains("fit.held holds every coordinate; that is `mantra aggregate evaluate`"),
        "{refused}"
    );
}
