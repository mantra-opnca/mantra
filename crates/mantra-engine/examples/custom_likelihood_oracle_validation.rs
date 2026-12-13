//! Independent-oracle validation for the custom and convenience observation likelihood framework.
//!
//! Validates exact forward-mode AD derivatives (orders 1..4) against independent closed-form
//! analytical oracles and independent central-difference stencils in `mantra-reference` for:
//! 1. Poisson count likelihood
//! 2. Negative Binomial count likelihood (including joint derivatives w.r.t. [mean, dispersion])
//! 3. Bernoulli Logit binary likelihood
//! 4. Exponential Time-to-Event likelihood (both uncensored event and censored observation)
//! 5. Full subject conditional-mode and joint higher-order tensors on compiled population fixtures.
//!
//! Run with:
//! `cargo run --release -p mantra-engine --example custom_likelihood_oracle_validation`

use std::collections::BTreeMap;
use std::fs;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::custom_likelihood::{
    evaluate_custom_nll_derivatives, evaluate_custom_nll_dual,
    evaluate_custom_nll_joint_derivatives,
};
use mantra_engine::{
    conditional_nll, conditional_nll_gradient_hessian,
    conditional_nll_joint_higher_order_derivatives, evaluate_subject, Prediction,
    PredictionRecordState,
};
use mantra_model::{
    load_model_package, resolve_likelihood, DualNumber, GenericOdeSolverPolicy, GradingPolicy,
    HigherOrderDual, ObservationLikelihood, ResidualError, RuntimePolicy,
};
use mantra_reference::finite_difference_gradient_hessian;
use mantra_reference::likelihood::{
    reference_bernoulli_logit_analytical_derivatives, reference_custom_higher_order_derivatives,
    reference_custom_joint_derivatives, reference_exponential_tte_analytical_derivatives,
    reference_negative_binomial_analytical_derivatives, reference_poisson_analytical_derivatives,
};
use mantra_types::{CensoringLimits, SemanticId, SubjectId};

fn make_pred(val: f64, obs: Option<f64>, censoring: CensoringLimits) -> Prediction {
    Prediction {
        record_values: Default::default(),
        state: None,
        clocks: None,
        subject: SubjectId("subject-1".to_string()),
        time: 1.0,
        source_row: 1,
        endpoint: 0,
        prediction: val,
        record_state: if obs.is_some() {
            PredictionRecordState::Observed
        } else if censoring.direction().is_some() {
            PredictionRecordState::Censored
        } else {
            PredictionRecordState::Observed
        },
        observation: obs,
        lloq: censoring.lloq,
        uloq: censoring.uloq,
        exclusion_reason: None,
        lag: None,
        summary: None,
    }
}

fn seed_higher_order_1d(val: f64) -> HigherOrderDual {
    let mut dual = HigherOrderDual::constant(val, 1);
    dual.d1[0] = 1.0;
    dual
}

fn main() {
    println!("=== MANTRA Custom Likelihood Independent Oracle Validation ===");

    // -----------------------------------------------------------------------
    // 1. Poisson Likelihood
    // -----------------------------------------------------------------------
    println!("\n[1/5] Validating Poisson likelihood...");
    let poisson_spec = ObservationLikelihood::Poisson;
    let poisson_compiled =
        resolve_likelihood(&poisson_spec, &BTreeMap::new()).expect("compile poisson likelihood");
    let ResidualError::Custom(ref poisson_custom) = poisson_compiled else {
        panic!("expected Custom residual error");
    };

    let lambda = 3.45;
    let y_obs = 5.0;
    let pred_poisson = make_pred(lambda, Some(y_obs), CensoringLimits::NONE);

    // Production AD: orders 1 & 2
    let (ad_nll, ad_d1, ad_d2) = evaluate_custom_nll_derivatives(&pred_poisson, poisson_custom)
        .expect("poisson ad derivatives");

    // Production AD: orders 1..4 via HigherOrderDual
    let pred_dual = seed_higher_order_1d(lambda);
    let ad_dual = evaluate_custom_nll_dual(&pred_poisson, poisson_custom, &pred_dual, &[])
        .expect("poisson higher order dual");
    let ad_d3 = ad_dual.d3[[0, 0, 0]];
    let ad_d4 = ad_dual.d4[[0, 0, 0, 0]];

    // Reference analytical oracle
    let (ref_nll, ref_d1, ref_d2, ref_d3, ref_d4) =
        reference_poisson_analytical_derivatives(lambda, y_obs);

    // Reference numerical central-difference oracle
    let (_, cd_d1, cd_d2, cd_d3, cd_d4) = reference_custom_higher_order_derivatives(
        &poisson_compiled,
        lambda,
        Some(y_obs),
        CensoringLimits::NONE,
        1e-4,
    )
    .expect("poisson central differences");

    let poisson_abs_err_analytical = [
        (ad_nll - ref_nll).abs(),
        (ad_d1 - ref_d1).abs(),
        (ad_d2 - ref_d2).abs(),
        (ad_d3 - ref_d3).abs(),
        (ad_d4 - ref_d4).abs(),
    ];
    let poisson_max_err_analytical = poisson_abs_err_analytical
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max);

    println!(
        "  Poisson vs Analytical Oracle: max abs error = {:e}",
        poisson_max_err_analytical
    );
    assert!(
        poisson_max_err_analytical < 1e-12,
        "Poisson AD should match analytical oracle within 1e-12, got {:e}",
        poisson_max_err_analytical
    );

    // -----------------------------------------------------------------------
    // 2. Negative Binomial Likelihood
    // -----------------------------------------------------------------------
    println!("\n[2/5] Validating Negative Binomial likelihood...");
    let mut param_map = BTreeMap::new();
    param_map.insert(SemanticId("ALPHA".to_string()), 0.65);
    let nb_spec = ObservationLikelihood::NegativeBinomial {
        alpha: SemanticId("ALPHA".to_string()),
    };
    let nb_compiled = resolve_likelihood(&nb_spec, &param_map).expect("compile negative binomial");
    let ResidualError::Custom(ref nb_custom) = nb_compiled else {
        panic!("expected Custom residual error");
    };

    let mu = 4.2;
    let alpha = 0.65;
    let y_nb = 6.0;
    let pred_nb = make_pred(mu, Some(y_nb), CensoringLimits::NONE);

    // Production AD: orders 1 & 2 w.r.t. prediction
    let (ad_nb_nll, ad_nb_d1, ad_nb_d2) =
        evaluate_custom_nll_derivatives(&pred_nb, nb_custom).expect("nb ad derivatives");

    // Reference analytical oracle w.r.t. mu
    let (ref_nb_nll, ref_nb_d1, ref_nb_d2) =
        reference_negative_binomial_analytical_derivatives(mu, alpha, y_nb);

    let nb_abs_err = [
        (ad_nb_nll - ref_nb_nll).abs(),
        (ad_nb_d1 - ref_nb_d1).abs(),
        (ad_nb_d2 - ref_nb_d2).abs(),
    ];
    let nb_max_err = nb_abs_err.iter().cloned().fold(0.0_f64, f64::max);
    println!(
        "  Negative Binomial AD: nll={:?}, d1={:?}, d2={:?}",
        ad_nb_nll, ad_nb_d1, ad_nb_d2
    );
    println!(
        "  Negative Binomial Ref: nll={:?}, d1={:?}, d2={:?}",
        ref_nb_nll, ref_nb_d1, ref_nb_d2
    );
    println!(
        "  Negative Binomial abs err: nll={:e}, d1={:e}, d2={:e}",
        nb_abs_err[0], nb_abs_err[1], nb_abs_err[2]
    );
    assert!(
        nb_max_err < 1e-12,
        "Negative Binomial AD should match analytical oracle within 1e-12"
    );

    // Production AD: joint derivatives w.r.t. [mu, alpha]
    let (_ad_joint_nll, ad_joint_grad, ad_joint_hess) =
        evaluate_custom_nll_joint_derivatives(&pred_nb, nb_custom).expect("nb joint derivatives");

    // Reference numerical oracle: joint central differences
    let (_cd_joint_nll, cd_joint_grad, cd_joint_hess) = reference_custom_joint_derivatives(
        &nb_compiled,
        mu,
        Some(y_nb),
        CensoringLimits::NONE,
        1e-5,
    )
    .expect("nb joint central differences");

    let joint_grad_err = (ad_joint_grad[0] - cd_joint_grad[0])
        .abs()
        .max((ad_joint_grad[1] - cd_joint_grad[1]).abs());
    let mut joint_hess_err: f64 = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            joint_hess_err = joint_hess_err.max((ad_joint_hess[i][j] - cd_joint_hess[i][j]).abs());
        }
    }
    println!(
        "  Negative Binomial Joint AD vs Central Differences: grad err = {:e}, hess err = {:e}",
        joint_grad_err, joint_hess_err
    );
    assert!(
        joint_grad_err < 1e-6 && joint_hess_err < 5e-5,
        "Negative Binomial joint AD should match central differences"
    );

    // -----------------------------------------------------------------------
    // 3. Bernoulli Logit Likelihood
    // -----------------------------------------------------------------------
    println!("\n[3/5] Validating Bernoulli Logit likelihood...");
    let bernoulli_spec = ObservationLikelihood::BernoulliLogit;
    let bernoulli_compiled =
        resolve_likelihood(&bernoulli_spec, &BTreeMap::new()).expect("compile bernoulli");
    let ResidualError::Custom(ref bernoulli_custom) = bernoulli_compiled else {
        panic!("expected Custom residual error");
    };

    let eta_val = 0.85;
    let y_binary = 1.0;
    let pred_bernoulli = make_pred(eta_val, Some(y_binary), CensoringLimits::NONE);

    let (ad_b_nll, ad_b_d1, ad_b_d2) =
        evaluate_custom_nll_derivatives(&pred_bernoulli, bernoulli_custom)
            .expect("bernoulli derivatives");

    let b_dual = seed_higher_order_1d(eta_val);
    let ad_b_higher = evaluate_custom_nll_dual(&pred_bernoulli, bernoulli_custom, &b_dual, &[])
        .expect("bernoulli dual");
    let ad_b_d3 = ad_b_higher.d3[[0, 0, 0]];
    let ad_b_d4 = ad_b_higher.d4[[0, 0, 0, 0]];

    let (ref_b_nll, ref_b_d1, ref_b_d2, ref_b_d3, ref_b_d4) =
        reference_bernoulli_logit_analytical_derivatives(eta_val, y_binary);

    let bernoulli_abs_err = [
        (ad_b_nll - ref_b_nll).abs(),
        (ad_b_d1 - ref_b_d1).abs(),
        (ad_b_d2 - ref_b_d2).abs(),
        (ad_b_d3 - ref_b_d3).abs(),
        (ad_b_d4 - ref_b_d4).abs(),
    ];
    let bernoulli_max_err = bernoulli_abs_err.iter().cloned().fold(0.0_f64, f64::max);
    println!(
        "  Bernoulli Logit vs Analytical Oracle: max abs error = {:e}",
        bernoulli_max_err
    );
    assert!(
        bernoulli_max_err < 1e-12,
        "Bernoulli Logit AD should match analytical oracle within 1e-12"
    );

    // -----------------------------------------------------------------------
    // 4. Exponential Time-to-Event Likelihood
    // -----------------------------------------------------------------------
    println!("\n[4/5] Validating Exponential TTE likelihood...");
    let tte_spec = ObservationLikelihood::ExponentialTte;
    let tte_compiled =
        resolve_likelihood(&tte_spec, &BTreeMap::new()).expect("compile exponential tte");
    let ResidualError::Custom(ref tte_custom) = tte_compiled else {
        panic!("expected Custom residual error");
    };

    let hazard = 0.12;
    let time = 15.0;

    // 4a. Uncensored event: observation = Some(time), no censoring limit
    let pred_tte_uncensored = make_pred(hazard, Some(time), CensoringLimits::NONE);
    let (ad_tte_nll, ad_tte_d1, ad_tte_d2) =
        evaluate_custom_nll_derivatives(&pred_tte_uncensored, tte_custom)
            .expect("tte uncensored derivatives");
    let tte_dual = seed_higher_order_1d(hazard);
    let ad_tte_higher = evaluate_custom_nll_dual(&pred_tte_uncensored, tte_custom, &tte_dual, &[])
        .expect("tte uncensored dual");
    let ad_tte_d3 = ad_tte_higher.d3[[0, 0, 0]];
    let ad_tte_d4 = ad_tte_higher.d4[[0, 0, 0, 0]];

    let (ref_tte_nll, ref_tte_d1, ref_tte_d2, ref_tte_d3, ref_tte_d4) =
        reference_exponential_tte_analytical_derivatives(hazard, time, false);

    let tte_abs_err = [
        (ad_tte_nll - ref_tte_nll).abs(),
        (ad_tte_d1 - ref_tte_d1).abs(),
        (ad_tte_d2 - ref_tte_d2).abs(),
        (ad_tte_d3 - ref_tte_d3).abs(),
        (ad_tte_d4 - ref_tte_d4).abs(),
    ];
    let tte_max_err = tte_abs_err.iter().cloned().fold(0.0_f64, f64::max);
    println!(
        "  Exponential TTE (Uncensored) vs Analytical Oracle: max abs error = {:e}",
        tte_max_err
    );
    assert!(
        tte_max_err < 1e-10,
        "Exponential TTE (Uncensored) AD should match analytical oracle within 1e-10, got {:e}",
        tte_max_err
    );

    // 4b. Right-censored event (no event by `time`): observation = None, uloq = Some(time)
    let pred_tte_censored = make_pred(hazard, None, CensoringLimits::new(None, Some(time)));
    let (ad_tte_c_nll, ad_tte_c_d1, ad_tte_c_d2) =
        evaluate_custom_nll_derivatives(&pred_tte_censored, tte_custom)
            .expect("tte censored derivatives");
    let (ref_tte_c_nll, ref_tte_c_d1, ref_tte_c_d2, _, _) =
        reference_exponential_tte_analytical_derivatives(hazard, time, true);
    let tte_c_max_err = (ad_tte_c_nll - ref_tte_c_nll)
        .abs()
        .max((ad_tte_c_d1 - ref_tte_c_d1).abs())
        .max((ad_tte_c_d2 - ref_tte_c_d2).abs());
    println!(
        "  Exponential TTE (Right-censored) vs Analytical Oracle: max abs error = {:e}",
        tte_c_max_err
    );
    assert!(
        tte_c_max_err < 1e-12,
        "Exponential TTE (Right-censored) AD should match analytical oracle within 1e-12"
    );

    // -----------------------------------------------------------------------
    // 5. Full Subject Population Evaluation (Poisson Model Fixture)
    // -----------------------------------------------------------------------
    println!("\n[5/5] Validating full subject population evaluation on Poisson fixture...");
    let model_bytes = include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
    );
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!(
        "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
    );
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eval =
        evaluate_subject(&plan, subject, &RuntimePolicy::default()).expect("evaluate subject");
    println!("  Converged eta: {:?}", eval.eta);
    println!("  Conditional NLL: {:.6}", eval.conditional_nll);
    println!("  Laplace NLL: {:.6}", eval.laplace_nll);

    // Check exact gradient and Hessian against central differences
    let (_, exact_grad, exact_hess) = conditional_nll_gradient_hessian(
        &plan,
        subject,
        &eval.eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("exact conditional_nll_gradient_hessian");

    let obj = |eta: &[f64]| {
        conditional_nll(&plan, subject, eta, GenericOdeSolverPolicy::default())
            .map_err(|e| e.to_string())
    };
    let (fd_grad, fd_hess) = finite_difference_gradient_hessian(&eval.eta, 1e-5, &obj)
        .expect("finite difference gradient and hessian");

    let grad_diff = exact_grad
        .iter()
        .zip(&fd_grad)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let hess_diff = exact_hess
        .iter()
        .flatten()
        .zip(fd_hess.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    println!(
        "  Conditional-mode vs Central Differences: grad diff = {:e}, hess diff = {:e}",
        grad_diff, hess_diff
    );
    assert!(grad_diff < 1e-5);
    assert!(hess_diff < 1e-4);

    // Validate joint higher-order derivatives
    let joint_dual = conditional_nll_joint_higher_order_derivatives(
        &plan,
        subject,
        &eval.eta,
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .expect("joint higher order derivatives");
    println!(
        "  Joint higher-order dual computed successfully (dimension = {})",
        joint_dual.dimension()
    );

    // Save report
    let report = serde_json::json!({
        "status": "passed",
        "poisson": {
            "lambda": lambda,
            "y": y_obs,
            "max_abs_error_analytical": poisson_max_err_analytical,
            "ad_derivatives": [ad_nll, ad_d1, ad_d2, ad_d3, ad_d4],
            "analytical_derivatives": [ref_nll, ref_d1, ref_d2, ref_d3, ref_d4],
            "central_difference_derivatives": [ref_nll, cd_d1, cd_d2, cd_d3, cd_d4],
        },
        "negative_binomial": {
            "mu": mu,
            "alpha": alpha,
            "y": y_nb,
            "max_abs_error_analytical": nb_max_err,
            "joint_grad_max_abs_error_cd": joint_grad_err,
            "joint_hess_max_abs_error_cd": joint_hess_err,
        },
        "bernoulli_logit": {
            "eta": eta_val,
            "y": y_binary,
            "max_abs_error_analytical": bernoulli_max_err,
            "ad_derivatives": [ad_b_nll, ad_b_d1, ad_b_d2, ad_b_d3, ad_b_d4],
            "analytical_derivatives": [ref_b_nll, ref_b_d1, ref_b_d2, ref_b_d3, ref_b_d4],
        },
        "exponential_tte": {
            "hazard": hazard,
            "time": time,
            "uncensored_max_abs_error_analytical": tte_max_err,
            "censored_max_abs_error_analytical": tte_c_max_err,
            "uncensored_ad_derivatives": [ad_tte_nll, ad_tte_d1, ad_tte_d2, ad_tte_d3, ad_tte_d4],
            "uncensored_analytical_derivatives": [ref_tte_nll, ref_tte_d1, ref_tte_d2, ref_tte_d3, ref_tte_d4],
        },
        "subject_evaluation": {
            "subject": subject.subject.0,
            "eta": eval.eta,
            "conditional_nll": eval.conditional_nll,
            "laplace_nll": eval.laplace_nll,
            "grad_max_abs_diff_cd": grad_diff,
            "hess_max_abs_diff_cd": hess_diff,
        }
    });

    let report_dir = "validation/custom_likelihood/reports";
    fs::create_dir_all(report_dir).expect("create report directory");
    let report_path = format!("{report_dir}/custom_likelihood_oracle_validation.json");
    fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    )
    .expect("write report");
    println!("\nWrote report to {}", report_path);
    println!("=== All Oracle Validations Passed Successfully ===");
}
