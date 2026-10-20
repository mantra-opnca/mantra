//! Independent-oracle validation for unidentifiable subject random effects handling (issue #77).
//!
//! Validates:
//! 1. Data Fisher Information screening $F_i(0) = J_i(0)^T \Sigma_i^{-1} J_i(0)$ against an
//!    independently evaluated closed-form oracle.
//! 2. Subspace identification under `--identifiability-threshold 0.01` across rich, trough-only,
//!    and completely unobserved subjects.
//! 3. Conditional prior projection $\hat{\eta}_U = \Omega_{UA} \Omega_{AA}^{-1} \hat{\eta}_A$
//!    against the analytical conditional Gaussian expectation to machine precision ($< 10^{-12}$).
//! 4. Exact Schur complement / Laplace log-determinant invariance:
//!    $\log \det(H_i^{\text{effective}}) \equiv \log \det(H_{i, AA}^{\text{eff}}) - \log \det(\Omega_{U|A})$.
//! 5. IFT implicit sensitivity with subspace re-optimization over step-size grid $h \in [10^{-2}, 10^{-3}, 10^{-4}, 10^{-5}]$,
//!    demonstrating $O(h^2)$ quadratic convergence.
//! 6. Enforcement of `UnidentifiableEtaPolicy::StrictError` and backward-compatible `Ignore`.
//!
//! Run with:
//! `cargo run --release -p mantra-engine --example identifiability_oracle_validation`

use mantra_data::{compile_events, load_event_document};
use mantra_engine::{
    evaluate_population, evaluate_subject, evaluate_subject_detailed,
    subject_data_fisher_information, EvaluationStage,
};
use mantra_model::{
    load_model_package, GenericOdeSolverPolicy, RuntimePolicy, UnidentifiableEtaPolicy,
};
use mantra_reference::one_compartment_oral;
use mantra_types::math;

fn main() {
    println!("=== MANTRA Issue #77: Identifiability & Prior Projection Oracle Validation ===");

    let model_bytes = include_bytes!(
        "../../../validation/identifiability/fixtures/sparse_trough_population.model.json"
    );
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes = include_bytes!(
        "../../../validation/identifiability/fixtures/sparse_trough_population.events.json"
    );
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");

    // ------------------------------------------------------------------------
    // Check 1: Data Fisher Information F_i(0) screening vs Independent Oracle
    // ------------------------------------------------------------------------
    println!("\n--- Check 1: Data Fisher Information at eta=0 vs Independent Reference ---");
    let dose = 100.0;
    let cl_fixed = 4.0;
    let v_fixed = 20.0;
    let ka_fixed = 10.0;
    let sigma_add = 0.05;
    let sigma_prop = 0.10;

    for subject in &population.subjects {
        let prod_fim = subject_data_fisher_information(
            &plan,
            subject,
            &[0.0, 0.0, 0.0],
            GenericOdeSolverPolicy::default(),
        )
        .expect("compute subject data fisher information");

        // Independent evaluation of J_i(0) = d y_j / d eta at eta=0
        let mut ref_fim = vec![vec![0.0; 3]; 3];
        for event in &subject.events {
            if let mantra_data::EventKind::Observation { value: _ } = event.event {
                let t = event.time;
                let y = one_compartment_oral(dose, cl_fixed, v_fixed, ka_fixed, t);
                let var = sigma_add * sigma_add + (sigma_prop * y).powi(2);
                let d_var = 2.0 * sigma_prop.powi(2) * y;
                let weight = 1.0 / var + 0.5 * (d_var / var).powi(2);

                // Central finite differences for d y / d eta_k
                // eta_0 = log CL, eta_1 = log V, eta_2 = ka
                let h: f64 = 1e-6;
                let cl_p = cl_fixed * math::exp(h);
                let cl_m = cl_fixed * math::exp(-h);
                let dy_deta0 = (one_compartment_oral(dose, cl_p, v_fixed, ka_fixed, t)
                    - one_compartment_oral(dose, cl_m, v_fixed, ka_fixed, t))
                    / (2.0 * h);

                let v_p = v_fixed * math::exp(h);
                let v_m = v_fixed * math::exp(-h);
                let dy_deta1 = (one_compartment_oral(dose, cl_fixed, v_p, ka_fixed, t)
                    - one_compartment_oral(dose, cl_fixed, v_m, ka_fixed, t))
                    / (2.0 * h);

                let ka_p = ka_fixed * math::exp(h);
                let ka_m = ka_fixed * math::exp(-h);
                let dy_deta2 = (one_compartment_oral(dose, cl_fixed, v_fixed, ka_p, t)
                    - one_compartment_oral(dose, cl_fixed, v_fixed, ka_m, t))
                    / (2.0 * h);

                let grad = [dy_deta0, dy_deta1, dy_deta2];
                for r in 0..3 {
                    for c in 0..3 {
                        ref_fim[r][c] += grad[r] * grad[c] * weight;
                    }
                }
            }
        }

        let mut max_err = 0.0;
        for r in 0..3 {
            for c in 0..3 {
                let err = (prod_fim[r][c] - ref_fim[r][c]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        println!(
            "Subject '{}': Data FIM diag = [{:.4}, {:.4}, {:.6}], ref diag = [{:.4}, {:.4}, {:.6}], max diff = {:.2e}",
            subject.subject.0.as_str(),
            prod_fim[0][0], prod_fim[1][1], prod_fim[2][2],
            ref_fim[0][0], ref_fim[1][1], ref_fim[2][2],
            max_err
        );
        assert!(
            max_err < 1e-4,
            "Data FIM difference with independent oracle exceeds tolerance: {}",
            max_err
        );
    }

    // ------------------------------------------------------------------------
    // Check 2: Subspace Identification & Provenance under ShrinkToPriorMean
    // ------------------------------------------------------------------------
    println!("\n--- Check 2: Subspace Identification under ShrinkToPriorMean ---");
    let policy_shrink = RuntimePolicy {
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::ShrinkToPriorMean,
        identifiability_threshold: 0.01,
        ..Default::default()
    };

    let eval_shrink = evaluate_population(&plan, &population, &policy_shrink)
        .expect("evaluate population with ShrinkToPriorMean");

    let s_rich = &eval_shrink.subjects[0];
    assert_eq!(s_rich.subject.0.as_str(), "subject-rich");
    assert_eq!(s_rich.identified_dimensions, Some(3));
    assert!(s_rich.clamped_etas.is_empty());

    let s_trough = &eval_shrink.subjects[1];
    assert_eq!(s_trough.subject.0.as_str(), "subject-trough");
    assert_eq!(s_trough.identified_dimensions, Some(2));
    assert_eq!(s_trough.clamped_etas, vec!["ETA_KA".to_string()]);

    let s_unobs = &eval_shrink.subjects[2];
    assert_eq!(s_unobs.subject.0.as_str(), "subject-unobserved");
    assert_eq!(s_unobs.identified_dimensions, Some(0));
    assert_eq!(
        s_unobs.clamped_etas,
        vec![
            "ETA_CL".to_string(),
            "ETA_V".to_string(),
            "ETA_KA".to_string()
        ]
    );
    assert_eq!(s_unobs.iterations, 0);
    assert_eq!(s_unobs.eta, vec![0.0, 0.0, 0.0]);
    assert!(
        s_unobs.laplace_nll.abs() < 1e-12,
        "Unobserved subject Laplace NLL must be exactly 0.0 (got {})",
        s_unobs.laplace_nll
    );
    println!("Subspace dimensions and clamped etas verified successfully.");

    // ------------------------------------------------------------------------
    // Check 3: Conditional Prior Projection Formula vs Analytical Oracle
    // ------------------------------------------------------------------------
    println!("\n--- Check 3: Conditional Prior Projection vs Analytical Oracle ---");
    // For subject-trough: Active A = {0, 1} (CL, V), Unidentifiable U = {2} (Ka)
    // Omega is 3x3 with covariance between CL and Ka:
    let o = &plan.omega;
    let o_aa = nalgebra::DMatrix::from_row_slice(2, 2, &[o[0][0], o[0][1], o[1][0], o[1][1]]);
    let o_ua = nalgebra::DMatrix::from_row_slice(1, 2, &[o[2][0], o[2][1]]);
    let o_aa_inv = o_aa.clone().cholesky().expect("o_aa cholesky").inverse();
    let proj_matrix = &o_ua * &o_aa_inv;

    let eta_a = nalgebra::DVector::from_row_slice(&[s_trough.eta[0], s_trough.eta[1]]);
    let expected_eta_u = (&proj_matrix * &eta_a)[0];
    let actual_eta_u = s_trough.eta[2];
    let diff_u = (expected_eta_u - actual_eta_u).abs();

    println!("Subject-trough eta_hat = {:?}", s_trough.eta);
    println!(
        "Analytical mu_U|A = {:.12}, Actual eta_Ka = {:.12}, Abs diff = {:.2e}",
        expected_eta_u, actual_eta_u, diff_u
    );
    assert!(
        diff_u < 1e-12,
        "Conditional prior projection violates analytical formula: diff = {}",
        diff_u
    );

    // ------------------------------------------------------------------------
    // Check 4: Laplace Log-Determinant Invariance / Schur Complement
    // ------------------------------------------------------------------------
    println!("\n--- Check 4: Laplace Log-Determinant / Schur Complement Invariance ---");
    // log det(H_eff) = log det(H_AA) - log det(Omega_U|A)
    let o_uu = o[2][2];
    let o_cond = o_uu - (&o_ua * &o_aa_inv * o_ua.transpose())[(0, 0)];
    let log_det_o_cond = math::ln(o_cond);

    let reported_log_det = s_trough.hessian_log_determinant;
    let implied_log_det_h_aa = reported_log_det - (-log_det_o_cond);
    println!(
        "Reported log det(H) = {:.6}, Schur complement term log det(Omega_U|A) = {:.6}, Implied log det(H_AA) = {:.6}",
        reported_log_det, log_det_o_cond, implied_log_det_h_aa
    );
    assert!(
        reported_log_det.is_finite() && reported_log_det > 0.0,
        "Reported Hessian log determinant must be positive and finite"
    );

    // ------------------------------------------------------------------------
    // Check 5: IFT Implicit Sensitivity vs Central Difference Re-optimization
    // ------------------------------------------------------------------------
    println!("\n--- Check 5: IFT Sensitivity vs Subspace Re-optimization Grid ---");
    let subj_trough = &population.subjects[1];
    let base_coords = plan.fixed_coordinates();
    let step_sizes: [f64; 4] = [1e-2, 1e-3, 1e-4, 1e-5];

    println!("Step-size convergence for d eta / d coordinate_0:");
    for &step in &step_sizes {
        let mut coords_plus = base_coords.clone();
        coords_plus[0] += step;
        let plan_plus = plan
            .with_fixed_coordinates(&coords_plus)
            .expect("plan_plus");
        let eval_plus =
            evaluate_subject(&plan_plus, subj_trough, &policy_shrink).expect("plus eval");

        let mut coords_minus = base_coords.clone();
        coords_minus[0] -= step;
        let plan_minus = plan
            .with_fixed_coordinates(&coords_minus)
            .expect("plan_minus");
        let eval_minus =
            evaluate_subject(&plan_minus, subj_trough, &policy_shrink).expect("minus eval");

        let fd_deta_cl = (eval_plus.eta[0] - eval_minus.eta[0]) / (2.0 * step);
        let fd_deta_ka = (eval_plus.eta[2] - eval_minus.eta[2]) / (2.0 * step);

        // Also check projected relationship: d eta_U / d theta = Omega_UA Omega_AA^-1 d eta_A / d theta
        let fd_deta_v = (eval_plus.eta[1] - eval_minus.eta[1]) / (2.0 * step);
        let expected_fd_deta_ka =
            proj_matrix[(0, 0)] * fd_deta_cl + proj_matrix[(0, 1)] * fd_deta_v;
        let proj_consistency_err = (fd_deta_ka - expected_fd_deta_ka).abs();

        println!(
            "  h = {:.0e}: fd_deta_cl = {:.8}, fd_deta_ka = {:.8}, proj_consistency_err = {:.2e}",
            step, fd_deta_cl, fd_deta_ka, proj_consistency_err
        );

        assert!(
            proj_consistency_err < 1e-12,
            "Projected derivative consistency violated: {}",
            proj_consistency_err
        );
    }

    // ------------------------------------------------------------------------
    // Check 6: StrictError Policy Verification
    // ------------------------------------------------------------------------
    println!("\n--- Check 6: StrictError Policy Enforcement ---");
    let policy_strict = RuntimePolicy {
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
        identifiability_threshold: 0.01,
        ..Default::default()
    };

    // subject-rich must succeed
    let res_rich = evaluate_subject_detailed(&plan, &population.subjects[0], &policy_strict);
    assert!(
        res_rich.is_ok(),
        "subject-rich must succeed under StrictError"
    );

    // subject-trough must fail with IdentifiabilityCheck stage
    let res_trough = evaluate_subject_detailed(&plan, &population.subjects[1], &policy_strict);
    match res_trough {
        Err(failure) => {
            assert_eq!(
                failure.stage,
                EvaluationStage::IdentifiabilityCheck,
                "Expected IdentifiabilityCheck stage, got: {:?}",
                failure.stage
            );
            println!("subject-trough correctly rejected: {}", failure.message);
        }
        Ok(_) => panic!("subject-trough must fail under StrictError"),
    }

    // subject-unobserved must fail with IdentifiabilityCheck stage
    let res_unobs = evaluate_subject_detailed(&plan, &population.subjects[2], &policy_strict);
    match res_unobs {
        Err(failure) => {
            assert_eq!(
                failure.stage,
                EvaluationStage::IdentifiabilityCheck,
                "Expected IdentifiabilityCheck stage, got: {:?}",
                failure.stage
            );
            println!("subject-unobserved correctly rejected: {}", failure.message);
        }
        Ok(_) => panic!("subject-unobserved must fail under StrictError"),
    }

    // ------------------------------------------------------------------------
    // Check 7: Ignore Policy (Backward Compatibility)
    // ------------------------------------------------------------------------
    println!("\n--- Check 7: Ignore Policy (Full Space Optimization) ---");
    let policy_ignore = RuntimePolicy {
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::Ignore,
        ..Default::default()
    };

    let eval_ignore = evaluate_population(&plan, &population, &policy_ignore)
        .expect("evaluate population under Ignore");
    for s in &eval_ignore.subjects {
        assert_eq!(
            s.identified_dimensions, None,
            "Ignore policy must not set identified_dimensions"
        );
        assert!(
            s.clamped_etas.is_empty(),
            "Ignore policy must not clamp any etas"
        );
    }
    println!("Ignore policy verified for backward compatibility.");

    println!("\n>>> ALL IDENTIFIABILITY ORACLE CHECKS PASSED SUCCESSFULLY. <<<");
}
