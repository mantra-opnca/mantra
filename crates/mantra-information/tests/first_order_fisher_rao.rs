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
