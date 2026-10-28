//! Issue #49: the first-order Fisher-Rao information is the Fisher information of each subject's
//! FO Gaussian law `N(mu, V)`. Checked here against a reference that differentiates the law
//! itself by central differences of its mean and covariance over the plan's own coordinate
//! setters (a different algorithm from the operator's forward-mode jets), on every coordinate block
//! and for both variants; `validation/design_information` holds the independent numpy/sympy oracle.

use mantra_data::{compile_events, load_event_document, SegmentedPopulation};
use mantra_information::{
    first_order_fisher_rao_information, first_order_marginal_law, FirstOrderInformationVariant,
};
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{
    cholesky, load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};

fn load(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(model)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events = load_event_document(events).unwrap();
    (plan, compile_events(&events.document.records).unwrap())
}

fn oral(error: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = match error {
        "combined" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_combined.model.json"
        )
        .as_slice(),
        "proportional" => include_bytes!(
            "../../../validation/design_information/fixtures/oral_proportional.model.json"
        )
        .as_slice(),
        _ => include_bytes!(
            "../../../validation/design_information/fixtures/oral_lognormal.model.json"
        )
        .as_slice(),
    };
    load(
        model,
        include_bytes!("../../../validation/design_information/fixtures/oral.events.json"),
    )
}

fn lmm() -> (ExecutableModelPlan, SegmentedPopulation) {
    load(
        include_bytes!("../../../validation/design_information/fixtures/lmm.model.json"),
        include_bytes!("../../../validation/design_information/fixtures/lmm.events.json"),
    )
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap()
}

/// `V^-1 b` through a plain dense solve.
fn solve(v: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let l = cholesky(v).unwrap();
    let n = b.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (y[i] - (i + 1..n).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    x
}

/// The reference: Fisher information of the FO law with its derivatives by central differences.
fn reference(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    variant: FirstOrderInformationVariant,
) -> Vec<Vec<f64>> {
    let x = coordinates(plan);
    let d = x.len();
    let p = plan.free_fixed_coordinates().len();
    let h = 1e-5;
    let mut total = vec![vec![0.0; d]; d];
    for subject in &population.subjects {
        let law = |plan: &ExecutableModelPlan| {
            first_order_marginal_law(plan, subject, GenericOdeSolverPolicy::default()).unwrap()
        };
        let base = law(plan);
        let n = base.mean.len();
        let mut dmu = Vec::new();
        let mut dv = Vec::new();
        for a in 0..d {
            let mut up = x.clone();
            up[a] += h;
            let mut down = x.clone();
            down[a] -= h;
            let (lu, ld) = (law(&at(plan, &up)), law(&at(plan, &down)));
            dmu.push(
                (0..n)
                    .map(|i| (lu.mean[i] - ld.mean[i]) / (2.0 * h))
                    .collect::<Vec<_>>(),
            );
            dv.push(
                (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|k| (lu.covariance[i][k] - ld.covariance[i][k]) / (2.0 * h))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let scored: Vec<Vec<Vec<f64>>> = dv
            .iter()
            .map(|m| {
                let cols: Vec<Vec<f64>> = (0..n)
                    .map(|c| {
                        solve(
                            &base.covariance,
                            &(0..n).map(|r| m[r][c]).collect::<Vec<_>>(),
                        )
                    })
                    .collect();
                (0..n)
                    .map(|r| (0..n).map(|c| cols[c][r]).collect())
                    .collect()
            })
            .collect();
        for a in 0..d {
            for b in 0..d {
                let fixed = |i: usize| i < p;
                if variant == FirstOrderInformationVariant::BlockDiagonal && fixed(a) != fixed(b) {
                    continue;
                }
                let mean: f64 = dmu[a]
                    .iter()
                    .zip(solve(&base.covariance, &dmu[b]))
                    .map(|(u, v)| u * v)
                    .sum();
                let trace: f64 = if variant == FirstOrderInformationVariant::BlockDiagonal
                    && fixed(a)
                    && fixed(b)
                {
                    0.0
                } else {
                    (0..n)
                        .flat_map(|i| (0..n).map(move |k| (i, k)))
                        .map(|(i, k)| scored[a][i][k] * scored[b][k][i])
                        .sum()
                };
                total[a][b] += mean + 0.5 * trace;
            }
        }
    }
    total
}

fn assert_agrees(case: &str, plan: &ExecutableModelPlan, population: &SegmentedPopulation) {
    for variant in [
        FirstOrderInformationVariant::Full,
        FirstOrderInformationVariant::BlockDiagonal,
    ] {
        let operator = first_order_fisher_rao_information(
            plan,
            population,
            variant,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let reference = reference(plan, population, variant);
        let values = &operator.information.values;
        let scale = values.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, row) in values.iter().enumerate() {
            for (b, value) in row.iter().enumerate() {
                let diff = (value - reference[a][b]).abs();
                assert!(
                    diff <= 1e-6 * scale,
                    "{case} {variant:?} [{a}][{b}] ({} x {}): operator {value} reference {} \
                     (scale {scale})",
                    operator.information.parameters[a],
                    operator.information.parameters[b],
                    reference[a][b]
                );
            }
        }
    }
}

#[test]
fn the_operator_is_the_fisher_information_of_the_first_order_law() {
    for error in ["combined", "proportional", "lognormal"] {
        let (plan, population) = oral(error);
        assert_agrees(error, &plan, &population);
    }
    let (plan, population) = lmm();
    assert_agrees("lmm", &plan, &population);
}

/// The two variants differ where the covariance depends on the fixed effects, and coincide on the
/// linear mixed model, where it does not.
#[test]
fn the_block_diagonal_variant_is_a_different_quantity_except_where_v_ignores_theta() {
    let policy = RuntimePolicy::default();
    let info = |plan: &ExecutableModelPlan, population: &SegmentedPopulation, v| {
        first_order_fisher_rao_information(plan, population, v, &policy)
            .unwrap()
            .information
            .values
    };
    let (plan, population) = oral("combined");
    let full = info(&plan, &population, FirstOrderInformationVariant::Full);
    let block = info(
        &plan,
        &population,
        FirstOrderInformationVariant::BlockDiagonal,
    );
    assert!((full[0][0] - block[0][0]).abs() > 1e-3 * full[0][0].abs());
    assert!(full[0][4].abs() > 0.0 && block[0][4] == 0.0);
    let (plan, population) = lmm();
    let full = info(&plan, &population, FirstOrderInformationVariant::Full);
    let block = info(
        &plan,
        &population,
        FirstOrderInformationVariant::BlockDiagonal,
    );
    for (a, row) in full.iter().enumerate() {
        for (b, v) in row.iter().enumerate() {
            assert!(
                (v - block[a][b]).abs() <= 1e-12 * (1.0 + v.abs()),
                "[{a}][{b}]"
            );
        }
    }
}

/// The labels are the population closures' own layout.
#[test]
fn the_parameters_are_the_population_closure_layout() {
    let (plan, population) = oral("combined");
    let information = first_order_fisher_rao_information(
        &plan,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(
        information.information.parameters,
        vec![
            "log_CL",
            "log_V",
            "log_Ka",
            "log_SIGMA_ADD",
            "log_SIGMA_PROP",
            "omega_log_cholesky_0_0",
            "omega_log_cholesky_1_0",
            "omega_log_cholesky_1_1",
            "omega_log_cholesky_2_0",
            "omega_log_cholesky_2_1",
            "omega_log_cholesky_2_2",
        ]
    );
}

/// The FO and Laplace operators are sums over independent subjects: a plan whose subjects share a
/// group-level random effect is refused by name, never treated as though they did not.
#[test]
fn a_plan_with_coupled_subjects_is_refused() {
    let plan = load_model_package(include_bytes!(
        "../../../fixtures/one_compartment_iv_bolus_group_only.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let (_, population) = lmm();
    let error = first_order_fisher_rao_information(
        &plan,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("group"), "{error}");
    let draws = mantra_information::LaplaceDraws {
        virtual_subjects: 2,
        seed: 1,
        run_id: None,
    };
    let error = mantra_information::laplace_expected_information(
        &plan,
        &population,
        &draws,
        0.3,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("group"), "{error}");
}

/// `oral_combined` with its endpoint's likelihood replaced, and any extra residual parameters it
/// names added.
fn oral_with_likelihood(
    likelihood: serde_json::Value,
    extra: &[(&str, f64, &str)],
) -> (ExecutableModelPlan, SegmentedPopulation) {
    let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../validation/design_information/fixtures/oral_combined.model.json"
    ))
    .unwrap();
    for (id, v, domain) in extra {
        value["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": id, "value": v, "unit": {"symbol": "1"}, "domain": domain, "role": "residual"
            }));
    }
    value["scientific_model"]["endpoints"][0]["likelihood"] = likelihood;
    load(
        &serde_json::to_vec(&value).unwrap(),
        include_bytes!("../../../validation/design_information/fixtures/oral.events.json"),
    )
}

/// The power and SD-additive combined members of the normal family (issue #188) have their own
/// variance and its derivatives in the operator's forward-mode law: both agree with the central
/// difference reference on every block, `POWER` (a real-domain residual coordinate) included.
#[test]
fn the_power_and_sd_combined_residuals_are_the_fisher_information_of_their_law() {
    let (plan, population) = oral_with_likelihood(
        serde_json::json!({"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"}),
        &[("POWER", 1.3, "real")],
    );
    assert_agrees("power_normal", &plan, &population);
    let (plan, population) = oral_with_likelihood(
        serde_json::json!({
            "kind": "combined_sd_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"
        }),
        &[],
    );
    assert_agrees("combined_sd_normal", &plan, &population);
}

/// At `power = 1` the power law is the proportional one: the two operators agree on every block
/// the two models share (the fixed effects, `SIGMA_PROP` and Omega), so the power law's own
/// variance formula is checked against a different residual kind, not only against itself.
#[test]
fn the_power_law_at_power_one_is_the_proportional_law() {
    let (power, population) = oral_with_likelihood(
        serde_json::json!({"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"}),
        &[("POWER", 1.0, "real")],
    );
    let (proportional, _) = oral_with_likelihood(
        serde_json::json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}),
        &[],
    );
    let policy = RuntimePolicy::default();
    let info = |plan: &ExecutableModelPlan| {
        first_order_fisher_rao_information(
            plan,
            &population,
            FirstOrderInformationVariant::Full,
            &policy,
        )
        .unwrap()
        .information
    };
    let (a, b) = (info(&power), info(&proportional));
    // Shared labels, mapped by name (the power operator carries one more residual coordinate).
    for (i, name_i) in b.parameters.iter().enumerate() {
        let pi = a.parameters.iter().position(|n| n == name_i).unwrap();
        for (j, name_j) in b.parameters.iter().enumerate() {
            let pj = a.parameters.iter().position(|n| n == name_j).unwrap();
            let (x, y) = (a.values[pi][pj], b.values[i][j]);
            assert!(
                (x - y).abs() <= 1e-9 * (1.0 + y.abs()),
                "{name_i} x {name_j}: power {x} proportional {y}"
            );
        }
    }
    assert_eq!(a.parameters.len(), b.parameters.len() + 1);
}

/// The information dispatcher's first-order kind is the operator itself, with one record entry for
/// each record of the subjects that contributed.
#[test]
fn the_dispatcher_returns_the_first_order_operator_with_its_records() {
    let (plan, population) = oral("proportional");
    let policy = RuntimePolicy::default();
    for variant in [
        FirstOrderInformationVariant::Full,
        FirstOrderInformationVariant::BlockDiagonal,
    ] {
        let direct =
            first_order_fisher_rao_information(&plan, &population, variant, &policy).unwrap();
        let dispatched = mantra_information::information_decomposition(
            mantra_information::InformationKind::FirstOrderFisherRao {
                variant,
                linearization: Default::default(),
            },
            &plan,
            &population,
            &policy,
            1e-4,
        )
        .unwrap();
        assert_eq!(dispatched.information.values, direct.information.values);
        assert_eq!(dispatched.subjects.len(), population.subjects.len());
        // One entry per record of every contributing subject, doses included.
        let records: usize = population.subjects.iter().map(|s| s.events.len()).sum();
        assert_eq!(dispatched.records.len(), records);
        assert_eq!(
            dispatched.records[0].subject,
            population.subjects[0].subject
        );
    }
}

/// A censored record has no Gaussian law: the law leaves it out and counts it, and the
/// information refuses the subject that holds it by row.
#[test]
fn a_censored_record_is_counted_by_the_law_and_refused_by_the_information() {
    let (plan, population) = load(
        include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
    );
    let subject = population
        .subjects
        .iter()
        .find(|s| {
            s.events
                .iter()
                .any(|e| matches!(e.event, mantra_data::EventKind::CensoredObservation { .. }))
        })
        .unwrap();
    let law = first_order_marginal_law(&plan, subject, GenericOdeSolverPolicy::default()).unwrap();
    assert_eq!(law.skipped.censored, 1);
    let censored_row = subject
        .events
        .iter()
        .find(|e| matches!(e.event, mantra_data::EventKind::CensoredObservation { .. }))
        .unwrap()
        .source_row;
    assert!(law.keys.iter().all(|(row, _)| *row != censored_row));
    let observed = subject
        .events
        .iter()
        .filter(|e| matches!(e.event, mantra_data::EventKind::Observation { .. }))
        .count();
    assert_eq!(law.mean.len(), observed);
    assert_eq!(law.covariance.len(), observed);
    let error = first_order_fisher_rao_information(
        &plan,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("is censored") && error.contains("no censored-record treatment"),
        "{error}"
    );
}

/// A custom likelihood's variance is not a Gaussian one: the law names the record, and the
/// information refuses the endpoint by name.
#[test]
fn a_custom_likelihood_has_no_first_order_law() {
    let residual = serde_json::json!({
        "op": "divide",
        "numerator": {"op": "subtract", "left": {"op": "observation"}, "right": {"op": "prediction"}},
        "denominator": {"op": "fixed", "id": "SIGMA_ADD"}
    });
    let (plan, population) = oral_with_likelihood(
        serde_json::json!({
            "kind": "custom",
            "parameters": ["SIGMA_ADD"],
            "observed_nll": {"op": "multiply", "args": [
                {"op": "constant", "value": 0.5}, residual.clone(), residual
            ]}
        }),
        &[],
    );
    let error = first_order_marginal_law(
        &plan,
        &population.subjects[0],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err();
    let text = error.to_string();
    assert!(
        text.starts_with("subject_simulation_failed:")
            && text.contains("has a custom likelihood, which has no first-order Gaussian law"),
        "{text}"
    );
    let error = first_order_fisher_rao_information(
        &plan,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("endpoint DV has a custom likelihood"),
        "{error}"
    );
}

/// A FREM plan's covariate density is not a term of the first-order law and its covariate
/// coordinates are not rows of its layout, so the information refuses it by name rather than
/// return a matrix whose labels outnumber its rows (issue #305).
#[test]
fn a_frem_plan_is_refused_by_name() {
    let plan = load_model_package(include_bytes!(
        "../../../fixtures/frem/one_compartment_oral_frem.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let events = load_event_document(include_bytes!(
        "../../../fixtures/frem/one_compartment_oral_frem.events.json"
    ))
    .unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    assert!(plan.frem().is_some());
    let error = first_order_fisher_rao_information(
        &plan,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("does not support FREM covariates"),
        "{error}"
    );
}
