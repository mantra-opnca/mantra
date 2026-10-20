//! Evidence for issue #260: geometry semantics on `population_mixture` plans.
//!
//! Writes `validation/mixture_geometry/reports/evidence.json`; `validation/scripts/
//! plot_mixture_geometry.py` renders the README tables and figures from it.
//!
//! Every section answers one of the issue's questions on the freestanding two-class oral model
//! (`CL_SLOW = 2`, `CL_FAST = 8`, the 5 + 5 balanced truth population shared with
//! `validation/population_mixture`):
//!
//! - **q1_prediction_semantics** — per-class eta = 0 predictions against the closed-form oral
//!   formula; the prior-weighted population-marginal prediction; and the posterior-weighted
//!   per-subject prediction, whose derivative along a probe splits (product rule) into a
//!   *prediction* term and a *class-reassignment* term.
//! - **q2_omega_overrides** — what the theta chart's Omega segment means when a class declares its
//!   own covariance: the analytic gradient's Omega rows against a finite difference of the true
//!   objective, each class's own response to an Omega probe (the naive control is probing the base
//!   Omega and expecting an overridden class to move), and the information operator's Omega block.
//! - **q3_fitted_weights** — the weight-augmented operator against a finite difference of the
//!   objective along the additive-log-ratio coordinate, and what including it does to the spectrum.
//! - **q4_class_attribution** — the per-class shares of the theta block.
//! - **q5_curvature** — curvature/geodesics stay rejected on this kind.
use mantra_types::math;

#[path = "../tests/support/population_mixture.rs"]
mod support;

use mantra_engine::{
    bind_mixture_class, evaluate_population, evaluate_subject_seeded, simulate_subject_predictions,
};
use mantra_geometry::{analyze_geometry, curvature::CurvatureRequest, GeometryRequest};
use mantra_information::{
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached, InformationKind,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};
use support::{balanced_truth_population, CL_FAST, CL_SLOW, TRUE_KA, TRUE_V};

const DOSE: f64 = 100.0;
const OVERRIDE: [[f64; 3]; 3] = [[0.25, 0.02, 0.0], [0.02, 0.20, 0.0], [0.0, 0.0, 0.30]];

fn package(cl_slow: f64, cl_fast: f64, weights: Value, overridden: &[&str]) -> ModelPackage {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
    ))
    .unwrap();
    document["scientific_model"]["parameters"][0]["value"] = json!(cl_slow);
    document["scientific_model"]["parameters"][1]["value"] = json!(cl_fast);
    document["scientific_model"]["population_mixture"]["weights"] = weights;
    for class in document["scientific_model"]["population_mixture"]["classes"]
        .as_array_mut()
        .unwrap()
    {
        if overridden.contains(&class["id"].as_str().unwrap()) {
            class["random_effect_covariance_overrides"] = json!({ "IIV": OVERRIDE });
        }
    }
    load_model_package(serde_json::to_vec(&document).unwrap().as_slice())
        .unwrap()
        .package
}

fn fixed_weights() -> Value {
    json!({"kind": "fixed", "values": [0.5, 0.5]})
}

fn compile(package: &ModelPackage) -> ExecutableModelPlan {
    package.compile().unwrap()
}

/// Closed-form one-compartment oral concentration at eta = 0.
fn oral(cl: f64, time: f64) -> f64 {
    let k = cl / TRUE_V;
    DOSE * TRUE_KA / (TRUE_V * (TRUE_KA - k)) * (math::exp(-k * time) - math::exp(-TRUE_KA * time))
}

fn central(plus: f64, minus: f64, h: f64) -> f64 {
    (plus - minus) / (2.0 * h)
}

/// Per-class eta = 0 predictions for every record of the population (engine, not closed form).
fn engine_class_predictions(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
) -> Vec<Vec<f64>> {
    let policy = RuntimePolicy::default();
    plan.population_mixture
        .as_ref()
        .unwrap()
        .classes
        .iter()
        .map(|class| {
            let bound = bind_mixture_class(plan, class).unwrap();
            population
                .subjects
                .iter()
                .flat_map(|subject| {
                    simulate_subject_predictions(
                        &bound,
                        subject,
                        &[0.0; 3],
                        policy.generic_ode_solver,
                    )
                    .unwrap()
                })
                .map(|prediction| prediction.prediction)
                .collect()
        })
        .collect()
}

/// `(predictions at eta=0 of subject 0 at t=4 per class, posterior P_ik for `subject`)`.
fn posterior(plan: &ExecutableModelPlan, subject: usize) -> Vec<f64> {
    let population = balanced_truth_population();
    evaluate_subject_seeded(
        plan,
        &population.subjects[subject],
        &RuntimePolicy::default(),
        None,
    )
    .unwrap()
    .mixture
    .unwrap()
    .classes
    .iter()
    .map(|class| class.posterior_probability)
    .collect()
}

fn q1() -> Value {
    let population = balanced_truth_population();
    let times = [1.0, 2.0, 4.0, 8.0, 12.0];
    let mut configs = Vec::new();
    for (label, cl_slow, cl_fast) in [("separated", CL_SLOW, CL_FAST), ("overlapping", 4.5, 5.5)] {
        let at = |delta: f64| {
            compile(&package(
                cl_slow * math::exp(delta),
                cl_fast,
                fixed_weights(),
                &[],
            ))
        };
        let base = at(0.0);

        // Per-class engine predictions against the closed form, over every record.
        let engine = engine_class_predictions(&base, &population);
        let mut worst = 0.0_f64;
        for (class_index, cl) in [cl_slow, cl_fast].into_iter().enumerate() {
            for (record, value) in engine[class_index].iter().enumerate() {
                worst = worst.max((value - oral(cl, times[record % times.len()])).abs());
            }
        }

        // One slow-generated and one fast-generated subject; record index of t = 4 within it.
        let t4 = 2usize;
        let mut subjects = Vec::new();
        for subject in [0usize, 9usize] {
            let row = subject * times.len() + t4;
            let y = |delta: f64| -> Vec<f64> {
                let plan = at(delta);
                let predictions = engine_class_predictions(&plan, &population);
                predictions.iter().map(|class| class[row]).collect()
            };
            let h = 1e-4;
            let (y_plus, y_minus, y0) = (y(h), y(-h), y(0.0));
            let (p_plus, p_minus, p0) = (
                posterior(&at(h), subject),
                posterior(&at(-h), subject),
                posterior(&base, subject),
            );
            let dy: Vec<f64> = (0..2).map(|k| central(y_plus[k], y_minus[k], h)).collect();
            let dp: Vec<f64> = (0..2).map(|k| central(p_plus[k], p_minus[k], h)).collect();
            let weighted = |p: &[f64], y: &[f64]| p[0] * y[0] + p[1] * y[1];
            let total = central(weighted(&p_plus, &y_plus), weighted(&p_minus, &y_minus), h);
            let prediction_term: f64 = (0..2).map(|k| p0[k] * dy[k]).sum();
            let reassignment_term: f64 = (0..2).map(|k| y0[k] * dp[k]).sum();
            subjects.push(json!({
                "subject": subject,
                "generated_under": if subject < 5 { "SLOW" } else { "FAST" },
                "posterior": p0,
                "per_class_prediction": y0,
                "per_class_derivative": dy,
                "posterior_weighted_prediction": weighted(&p0, &y0),
                "posterior_weighted_derivative": total,
                "prediction_term": prediction_term,
                "reassignment_term": reassignment_term,
                "product_rule_residual": total - prediction_term - reassignment_term,
            }));
        }
        let prior_weighted: f64 = 0.5 * oral(cl_slow, 4.0) + 0.5 * oral(cl_fast, 4.0);
        configs.push(json!({
            "label": label,
            "cl_slow": cl_slow,
            "cl_fast": cl_fast,
            "max_abs_error_vs_closed_form": worst,
            "prior_weighted_prediction_t4": prior_weighted,
            "prior_weighted_derivative": central(
                0.5 * oral(cl_slow * math::exp(1e-4_f64), 4.0) + 0.5 * oral(cl_fast, 4.0),
                0.5 * oral(cl_slow * math::exp(-1e-4_f64), 4.0) + 0.5 * oral(cl_fast, 4.0),
                1e-4,
            ),
            "subjects": subjects,
        }));
    }
    json!({"time": 4.0, "probe": "log CL_SLOW", "configs": configs})
}

fn base_omega_coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    plan.free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap()
}

fn with_omega_coordinates(plan: &ExecutableModelPlan, coordinates: &[f64]) -> ExecutableModelPlan {
    let free = SpdPoint::from_coordinates(plan.omega_free_dimension(), coordinates)
        .unwrap()
        .into_matrix();
    plan.with_omega(&plan.expand_omega_like(&free)).unwrap()
}

fn marginal_objective(plan: &ExecutableModelPlan) -> f64 {
    evaluate_population(
        plan,
        &balanced_truth_population(),
        &RuntimePolicy::default(),
    )
    .unwrap()
    .objective_value()
    .unwrap()
}

fn class_nll_sums(plan: &ExecutableModelPlan) -> Vec<f64> {
    let population = balanced_truth_population();
    let policy = RuntimePolicy::default();
    let mut sums = vec![0.0; plan.population_mixture.as_ref().unwrap().classes.len()];
    for subject in &population.subjects {
        let evaluation = evaluate_subject_seeded(plan, subject, &policy, None).unwrap();
        for (sum, class) in sums.iter_mut().zip(&evaluation.mixture.unwrap().classes) {
            *sum += class.evaluation.laplace_nll;
        }
    }
    sums
}

fn geometry(package: &ModelPackage, curvature: bool) -> mantra_geometry::GeometryReport {
    analyze_geometry(
        package,
        &balanced_truth_population(),
        &RuntimePolicy::default(),
        &GeometryRequest {
            information_kind: InformationKind::PopulationMixtureLaplaceNllObservedHessian,
            curvature: curvature.then(CurvatureRequest::default),
            ..GeometryRequest::default()
        },
    )
    .unwrap()
}

fn codes(report: &mantra_geometry::GeometryReport) -> Vec<String> {
    report.diagnostics.iter().map(|d| d.code.clone()).collect()
}

fn q2() -> Value {
    let mut configs = Vec::new();
    for (label, overridden) in [
        ("no override", vec![]),
        ("FAST overrides Omega", vec!["FAST"]),
        ("every class overrides Omega", vec!["SLOW", "FAST"]),
    ] {
        let package = package(CL_SLOW, CL_FAST, fixed_weights(), &overridden);
        let plan = compile(&package);
        let closure = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
            &plan,
            &balanced_truth_population(),
            &RuntimePolicy::default(),
            None,
        )
        .unwrap();
        let theta_dim = closure.gradient.gradient.values.len();
        let omega_start = theta_dim - plan.omega_coordinate_dimension();
        let coordinates = base_omega_coordinates(&plan);
        let h = 1e-4;
        let mut rows = Vec::new();
        for (index, coordinate) in coordinates.iter().enumerate() {
            let shifted = |delta: f64| {
                let mut moved = coordinates.clone();
                moved[index] = coordinate + delta;
                marginal_objective(&with_omega_coordinates(&plan, &moved))
            };
            rows.push(json!({
                "coordinate": closure.gradient.gradient.parameters[omega_start + index],
                "analytic": closure.gradient.gradient.values[omega_start + index],
                "finite_difference": central(shifted(h), shifted(-h), h),
            }));
        }
        // Each class's own response to a +0.3 probe of every base-Omega coordinate.
        let moved: Vec<f64> = coordinates.iter().map(|c| c + 0.3).collect();
        let before = class_nll_sums(&plan);
        let after = class_nll_sums(&with_omega_coordinates(&plan, &moved));

        let report = geometry(&package, false);
        let omega_block_max = (omega_start..report.information.values.len())
            .flat_map(|row| report.information.values[row].iter().map(|v| v.abs()))
            .fold(0.0_f64, f64::max);
        configs.push(json!({
            "label": label,
            "gradient_omega_rows": rows,
            "class_nll_change_under_base_omega_probe": {
                "SLOW": after[0] - before[0],
                "FAST": after[1] - before[1],
            },
            "omega_block_max_abs": omega_block_max,
            "geometry_status": format!("{:?}", report.status),
            "diagnostic_codes": codes(&report),
        }));
    }
    json!({"override_matrix": OVERRIDE, "base_omega_diagonal": [0.09, 0.09, 0.16], "configs": configs})
}

fn q3() -> Value {
    let weights = json!({"kind": "fit", "initial": [0.5, 0.5]});
    let fixed_package = package(CL_SLOW, CL_FAST, fixed_weights(), &[]);
    let fit_package = package(CL_SLOW, CL_FAST, weights, &[]);
    let fixed = geometry(&fixed_package, false);
    let fitted = geometry(&fit_package, false);

    // Finite difference of the objective along the additive-log-ratio coordinate phi = ln(w1/w2).
    let plan = compile(&fit_package);
    let objective_at = |phi: f64| {
        let w = 1.0 / (1.0 + math::exp(-phi));
        marginal_objective(&plan.with_mixture_weights(vec![w, 1.0 - w]).unwrap())
    };
    let h = 1e-3;
    let n = fitted.information.values.len();
    let fd_second = (objective_at(h) - 2.0 * objective_at(0.0) + objective_at(-h)) / (h * h);
    let weakest = fitted.spectrum.directions.last();
    json!({
        "fixed_weights": {
            "dimension": fixed.information.values.len(),
            "eigenvalues": fixed.spectrum.eigenvalues,
            "status": format!("{:?}", fixed.status),
            "diagnostic_codes": codes(&fixed),
        },
        "fitted_weights": {
            "weight_slow": plan.population_mixture.as_ref().unwrap().weights.values()[0],
            "dimension": n,
            "coordinate": fitted.information.parameters.last(),
            "eigenvalues": fitted.spectrum.eigenvalues,
            "status": format!("{:?}", fitted.status),
            "diagnostic_codes": codes(&fitted),
            "weight_information": fitted.information.values[n - 1][n - 1],
            "weight_information_finite_difference": fd_second,
            "weakest_direction_loadings": weakest.map(|d| d.loadings.iter()
                .map(|l| json!({"parameter": l.parameter, "squared_loading": l.squared_loading}))
                .collect::<Vec<_>>()),
        },
    })
}

fn q4() -> Value {
    let report = geometry(&package(CL_SLOW, CL_FAST, fixed_weights(), &[]), false);
    let n = report.information.values.len();
    let mut worst = 0.0_f64;
    for a in 0..n {
        for b in 0..n {
            let total: f64 = report
                .mixture_class_contributions
                .iter()
                .map(|class| class.values[a][b])
                .sum();
            worst = worst.max((total - report.information.values[a][b]).abs());
        }
    }
    json!({
        "parameters": report.information.parameters,
        "max_abs_sum_error": worst,
        "classes": report.mixture_class_contributions.iter().map(|class| json!({
            "class": class.class,
            "expected_subjects": class.expected_subjects,
            "trace": class.trace,
            "trace_fraction": class.trace_fraction,
            "weak_direction_projections": class.weak_direction_projections.iter().map(|p| json!({
                "direction_index": p.direction_index,
                "eigenvalue": p.eigenvalue,
                "projected_information": p.projected_information,
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "diagonal": report.mixture_class_contributions.iter().map(|class|
            (0..n).map(|i| class.values[i][i]).collect::<Vec<_>>()).collect::<Vec<_>>(),
    })
}

fn q5() -> Value {
    let report = geometry(&package(CL_SLOW, CL_FAST, fixed_weights(), &[]), true);
    json!({
        "status": format!("{:?}", report.status),
        "curvature_reported": report.curvature.is_some(),
        "diagnostic_codes": codes(&report),
    })
}

fn main() {
    let evidence = json!({
        "issue": 260,
        "q1_prediction_semantics": q1(),
        "q2_omega_overrides": q2(),
        "q3_fitted_weights": q3(),
        "q4_class_attribution": q4(),
        "q5_curvature": q5(),
    });
    let path = "validation/mixture_geometry/reports/evidence.json";
    std::fs::write(
        path,
        serde_json::to_string_pretty(&evidence).unwrap() + "\n",
    )
    .unwrap();
    println!("wrote {path}");
}
