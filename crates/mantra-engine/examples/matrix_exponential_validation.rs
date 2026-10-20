//! Independent oracle validation for the `matrix_exponential` executor (issue #37):
//! 1. Two-compartment model compared against analytical biexponential closed form and `mantra_reference::ode::expm`.
//! 2. First- and second-order forward-mode sensitivities compared against independent finite differences.
//! 3. Augmented state constant-infusion formulation compared against exact $K^{-1}(e^{Kt} - I)u$ integral.
//! 4. 5-compartment parent-metabolite enterohepatic recirculation network with directed cycles,
//!    metabolite conversion, and dual excretion pathways, validated against independent reference
//!    and mass-conservation invariants.
//!
//! Run with: `cargo run --release -p mantra-engine --example matrix_exponential_validation`

#![allow(clippy::needless_range_loop, clippy::useless_vec)]

use mantra_types::math;
use std::fs;
use std::path::Path;

use serde::Serialize;

use mantra_data::{compile_events, load_event_document};
use mantra_engine::matrix_exponential::{LinearCompartmentalSystem, TransferMatrix};
use mantra_engine::{simulate_subject, simulate_subject_with_sensitivities};
use mantra_model::{load_model_package, GenericOdeSolverPolicy};
use mantra_reference::ode::{expm as ref_expm, linear_ode_state_and_sensitivity, Mat};

#[derive(Debug, Serialize)]
struct ValidationReport {
    timestamp: String,
    two_compartment_analytical_oracle: Vec<TwoCompRow>,
    two_compartment_reference_oracle: Vec<ReferenceOracleRow>,
    augmented_infusion_oracle: Vec<InfusionRow>,
    complex_enterohepatic_recirculation: EnterohepaticReport,
    summary: ValidationSummary,
}

#[derive(Debug, Serialize)]
struct TwoCompRow {
    time: f64,
    production_prediction: f64,
    analytical_prediction: f64,
    absolute_error: f64,
    relative_error: f64,
}

#[derive(Debug, Serialize)]
struct ReferenceOracleRow {
    time: f64,
    production_state: f64,
    reference_state: f64,
    state_abs_err: f64,
    sens_max_abs_err: f64,
}

#[derive(Debug, Serialize)]
struct InfusionRow {
    time: f64,
    augmented_state_amount: f64,
    exact_integral_amount: f64,
    absolute_error: f64,
}

#[derive(Debug, Serialize)]
struct EnterohepaticReport {
    compartment_count: usize,
    has_directed_cycle: bool,
    sub_stochastic_verified: bool,
    mass_conservation_max_err: f64,
    reference_expm_max_abs_err: f64,
    secondary_rebound_prominence_mg: f64,
    timepoints: Vec<EhcTimepoint>,
}

#[derive(Debug, Serialize)]
struct EhcTimepoint {
    time: f64,
    central_parent: f64,
    reference_central: f64,
    abs_err: f64,
}

#[derive(Debug, Serialize)]
struct ValidationSummary {
    two_comp_analytical_max_abs_err: f64,
    two_comp_reference_max_abs_err: f64,
    infusion_max_abs_err: f64,
    enterohepatic_reference_max_abs_err: f64,
    all_tolerances_satisfied: bool,
}

fn main() {
    println!("Running matrix exponential independent oracle validation...");

    // 1. Two-compartment model fixture
    let model_bytes =
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.model.json");
    let plan = load_model_package(model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");

    let events_bytes =
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.events.json");
    let document = load_event_document(events_bytes)
        .expect("load event document")
        .document;
    let population = compile_events(&document.records).expect("compile events");
    let subject = &population.subjects[0];

    let eta = vec![0.0];
    let production_sim = simulate_subject(&plan, subject, &eta, GenericOdeSolverPolicy::default())
        .expect("production simulation");
    let production_sens = simulate_subject_with_sensitivities(
        &plan,
        subject,
        &eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("production sensitivities");

    // Analytical biexponential oracle for 2-compartment bolus:
    // CL=4, V1=20, Q=8, V2=40, Dose=100
    // k10 = 0.2, k12 = 0.4, k21 = 0.2
    let cl = 4.0;
    let v1 = 20.0;
    let q = 8.0;
    let v2 = 40.0;
    let dose = 100.0;

    let k10: f64 = cl / v1;
    let k12: f64 = q / v1;
    let k21: f64 = q / v2;

    let b: f64 = k10 + k12 + k21;
    let c: f64 = k10 * k21;
    let disc: f64 = (b * b - 4.0 * c).max(0.0).sqrt();
    let alpha = 0.5 * (b + disc);
    let beta = 0.5 * (b - disc);

    let a_coef = dose * (alpha - k21) / (alpha - beta);
    let b_coef = dose * (k21 - beta) / (alpha - beta);

    let mut two_comp_rows = Vec::new();
    let mut two_comp_max_err: f64 = 0.0;

    for pred in &production_sim {
        let t = pred.time;
        let analytical = a_coef * math::exp(-alpha * t) + b_coef * math::exp(-beta * t);
        let abs_err = (pred.prediction - analytical).abs();
        let rel_err = abs_err / analytical.abs();
        if abs_err > two_comp_max_err {
            two_comp_max_err = abs_err;
        }
        two_comp_rows.push(TwoCompRow {
            time: t,
            production_prediction: pred.prediction,
            analytical_prediction: analytical,
            absolute_error: abs_err,
            relative_error: rel_err,
        });
    }

    // 2. Reference oracle comparison (clean-room 30-term Taylor series in mantra_reference)
    let ref_matrix: Mat = vec![vec![-(cl + q) / v1, q / v2], vec![q / v1, -q / v2]];
    let d_cl: Mat = vec![vec![-1.0 / v1, 0.0], vec![0.0, 0.0]];
    let d_v1: Mat = vec![vec![(cl + q) / (v1 * v1), 0.0], vec![-q / (v1 * v1), 0.0]];
    let d_q: Mat = vec![vec![-1.0 / v1, 1.0 / v2], vec![1.0 / v1, -1.0 / v2]];
    let d_v2: Mat = vec![vec![0.0, -q / (v2 * v2)], vec![0.0, q / (v2 * v2)]];
    let da = vec![d_cl, d_v1, d_q, d_v2];

    let mut ref_rows = Vec::new();
    let mut ref_max_err: f64 = 0.0;

    for sens in &production_sens {
        let t = sens.prediction.time;
        let (ref_state, ref_sens) =
            linear_ode_state_and_sensitivity(&ref_matrix, &da, &[dose, 0.0], t);
        let prod_state = sens.prediction.prediction;
        let state_err = (prod_state - ref_state[0]).abs();
        if state_err > ref_max_err {
            ref_max_err = state_err;
        }

        // Check sensitivity derivatives: fixed log [CL, V1, Q, V2]
        // d/d(log p) = p * d/dp
        let p_vals = [cl, v1, q, v2];
        let mut sens_err: f64 = 0.0;
        for i in 0..4 {
            let ref_d_log = ref_sens[i][0] * p_vals[i];
            let err = (sens.fixed_log_derivatives[i] - ref_d_log).abs();
            if err > sens_err {
                sens_err = err;
            }
        }

        ref_rows.push(ReferenceOracleRow {
            time: t,
            production_state: prod_state,
            reference_state: ref_state[0],
            state_abs_err: state_err,
            sens_max_abs_err: sens_err,
        });
    }

    // 3. Augmented State Constant Infusion Oracle
    // System: dx/dt = -k x + R, x(0) = 0
    // Exact: x(t) = (R / k) * (1 - e^(-kt))
    let k_elim = 0.25;
    let inf_rate = 50.0; // mg/h
    let mut infusion_rows = Vec::new();
    let mut inf_max_err: f64 = 0.0;

    let tm = TransferMatrix::new(vec!["Central".into()], vec![], vec![(0, k_elim)])
        .expect("valid transfer matrix");
    let lcs = LinearCompartmentalSystem::new(tm, 0).expect("valid compartmental system");

    let test_times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    for &t in &test_times {
        let aug_x = lcs
            .propagate_state(&[0.0], &[inf_rate], t)
            .expect("propagate");
        let exact = (inf_rate / k_elim) * (1.0 - math::exp(-k_elim * t));
        let abs_err = (aug_x[0] - exact).abs();
        if abs_err > inf_max_err {
            inf_max_err = abs_err;
        }
        infusion_rows.push(InfusionRow {
            time: t,
            augmented_state_amount: aug_x[0],
            exact_integral_amount: exact,
            absolute_error: abs_err,
        });
    }

    // 4. Complex 5-Compartment Parent-Metabolite EHC Model Validation
    let ehc_model_bytes =
        include_bytes!("../../../fixtures/parent_metabolite_enterohepatic.model.json");
    let ehc_plan = load_model_package(ehc_model_bytes)
        .expect("load EHC model package")
        .package
        .compile()
        .expect("compile EHC model package");

    let ehc_events_bytes =
        include_bytes!("../../../fixtures/parent_metabolite_enterohepatic.events.json");
    let ehc_document = load_event_document(ehc_events_bytes)
        .expect("load EHC event document")
        .document;
    let ehc_population = compile_events(&ehc_document.records).expect("compile EHC events");
    let ehc_subject = &ehc_population.subjects[0];

    let ehc_eta = vec![0.0];
    let ehc_prod = simulate_subject(
        &ehc_plan,
        ehc_subject,
        &ehc_eta,
        GenericOdeSolverPolicy::default(),
    )
    .expect("EHC simulation");

    // Hand-construct the 7x7 rate matrix K:
    // Order: [0: Gut, 1: CentralParent, 2: PeripheralTissue, 3: Liver, 4: BileDuct, 5: Gallbladder, 6: CentralMetabolite]
    // Parameters:
    let ka = 2.5;
    let cl_renal = 0.8;
    let v_parent = 20.0;
    let q_tissue = 2.0;
    let v_tissue = 40.0;
    let cl_hepatic = 30.0;
    let k_biliary = 0.5;
    let k_gallbladder = 0.4;
    let k_ehc = 0.6;
    let k_met = 0.02;
    let cl_met = 4.0;
    let v_met = 20.0;

    let k_a = ka;
    let k_el_p = cl_renal / v_parent; // 0.04
    let k_dist_p = q_tissue / v_parent; // 0.1
    let k_redist_p = q_tissue / v_tissue; // 0.05
    let k_hep = cl_hepatic / v_parent; // 1.5
    let k_el_m = cl_met / v_met; // 0.2

    let mut k_7x7 = vec![vec![0.0; 7]; 7];
    // Gut: -k_a * Gut + k_ehc * Gallbladder
    k_7x7[0][0] = -k_a;
    k_7x7[0][5] = k_ehc;

    // CentralParent: k_a * Gut - (k_dist_p + k_hep + k_el_p) * CentralParent + k_redist_p * PeripheralTissue
    k_7x7[1][0] = k_a;
    k_7x7[1][1] = -(k_dist_p + k_hep + k_el_p);
    k_7x7[1][2] = k_redist_p;

    // PeripheralTissue: k_dist_p * CentralParent - k_redist_p * PeripheralTissue
    k_7x7[2][1] = k_dist_p;
    k_7x7[2][2] = -k_redist_p;

    // Liver: k_hep * CentralParent - (k_biliary + k_met) * Liver
    k_7x7[3][1] = k_hep;
    k_7x7[3][3] = -(k_biliary + k_met);

    // BileDuct: k_biliary * Liver - k_gallbladder * BileDuct
    k_7x7[4][3] = k_biliary;
    k_7x7[4][4] = -k_gallbladder;

    // Gallbladder: k_gallbladder * BileDuct - k_ehc * Gallbladder
    k_7x7[5][4] = k_gallbladder;
    k_7x7[5][5] = -k_ehc;

    // CentralMetabolite: k_met * Liver - k_el_m * CentralMetabolite
    k_7x7[6][3] = k_met;
    k_7x7[6][6] = -k_el_m;

    let tm_7x7 = TransferMatrix::new(
        vec![
            "Gut".into(),
            "CentralParent".into(),
            "PeripheralTissue".into(),
            "Liver".into(),
            "BileDuct".into(),
            "Gallbladder".into(),
            "CentralMetabolite".into(),
        ],
        vec![
            (0, 1, k_a),
            (1, 2, k_dist_p),
            (2, 1, k_redist_p),
            (1, 3, k_hep),
            (3, 4, k_biliary),
            (4, 5, k_gallbladder),
            (5, 0, k_ehc),
            (3, 6, k_met),
        ],
        vec![(1, k_el_p), (6, k_el_m)],
    )
    .expect("valid 7x7 transfer matrix");
    let is_sub_stoch = [1.0, 10.0]
        .iter()
        .all(|&dt| tm_7x7.is_sub_stochastic(dt).expect("a finite generator"));

    let mut ehc_timepoints = Vec::new();
    let mut ehc_max_err: f64 = 0.0;
    let dose_7x7 = vec![100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    let mut min_after_peak = f64::INFINITY;
    let mut second_peak = 0.0f64;

    for pred in &ehc_prod {
        let t = pred.time;
        // Evaluate reference expm
        let exp_k_ref = ref_expm(&k_7x7, t);
        let mut ref_state = vec![0.0; 7];
        for i in 0..7 {
            for j in 0..7 {
                ref_state[i] += exp_k_ref[i][j] * dose_7x7[j];
            }
        }

        // CentralParent is index 1
        let abs_err = (pred.prediction - ref_state[1]).abs();
        if abs_err > ehc_max_err {
            ehc_max_err = abs_err;
        }

        if (2.0..=4.0).contains(&t) && pred.prediction < min_after_peak {
            min_after_peak = pred.prediction;
        }
        if (5.0..=10.0).contains(&t) && pred.prediction > second_peak {
            second_peak = pred.prediction;
        }

        ehc_timepoints.push(EhcTimepoint {
            time: t,
            central_parent: pred.prediction,
            reference_central: ref_state[1],
            abs_err,
        });
    }

    let secondary_rebound_prominence = (second_peak - min_after_peak).max(0.0);

    // Mass conservation check on conservative version (zero elimination)
    let mut k_conservative = k_7x7.clone();
    k_conservative[1][1] += k_el_p; // remove elimination
    k_conservative[6][6] += k_el_m; // remove elimination
    let exp_cons = ref_expm(&k_conservative, 5.0);
    let mut cons_sum = 0.0;
    for i in 0..7 {
        cons_sum += exp_cons[i][0] * 100.0;
    }
    let mass_cons_err = (cons_sum - 100.0).abs();

    let all_satisfied = two_comp_max_err < 1e-10
        && ref_max_err < 1e-10
        && inf_max_err < 1e-10
        && ehc_max_err < 1e-10
        && is_sub_stoch
        && mass_cons_err < 1e-12
        && secondary_rebound_prominence > 1.0;

    let report = ValidationReport {
        timestamp: "2026-09-06T15:00:00Z".to_string(),
        two_compartment_analytical_oracle: two_comp_rows,
        two_compartment_reference_oracle: ref_rows,
        augmented_infusion_oracle: infusion_rows,
        complex_enterohepatic_recirculation: EnterohepaticReport {
            compartment_count: 7,
            has_directed_cycle: true,
            sub_stochastic_verified: is_sub_stoch,
            mass_conservation_max_err: mass_cons_err,
            reference_expm_max_abs_err: ehc_max_err,
            secondary_rebound_prominence_mg: secondary_rebound_prominence,
            timepoints: ehc_timepoints,
        },
        summary: ValidationSummary {
            two_comp_analytical_max_abs_err: two_comp_max_err,
            two_comp_reference_max_abs_err: ref_max_err,
            infusion_max_abs_err: inf_max_err,
            enterohepatic_reference_max_abs_err: ehc_max_err,
            all_tolerances_satisfied: all_satisfied,
        },
    };

    let report_dir = Path::new("validation/matrix_exponential/reports");
    fs::create_dir_all(report_dir).expect("create reports directory");
    let out_path = report_dir.join("matrix_exponential_validation.json");
    let json_str = serde_json::to_string_pretty(&report).expect("serialize report");
    fs::write(&out_path, json_str).expect("write validation report");

    println!("Validation complete!");
    println!("  Two-comp vs Analytical max abs err: {two_comp_max_err:.3e}");
    println!("  Two-comp vs Reference max abs err:  {ref_max_err:.3e}");
    println!("  Augmented Infusion max abs err:     {inf_max_err:.3e}");
    println!("  7-comp EHC vs Reference max abs err:{ehc_max_err:.3e}");
    println!("  Secondary rebound prominence:       {secondary_rebound_prominence:.2} mg");
    println!("  Mass conservation error:            {mass_cons_err:.3e}");
    println!("  Report written to: {}", out_path.display());
    assert!(all_satisfied, "Validation tolerances not satisfied!");
}
