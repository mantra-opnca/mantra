//! Benchmark and equivalence verification for Issue #83:
//! Optimizing IFT Laplace log-determinant Hessian tensor contractions for high-dimensional random effects.
//!
//! Compares:
//! 1. Legacy 4-index and 6-index tensor contraction formulation (O(dim(Omega)^2 * q^2))
//! 2. Optimized algebraic matrix calculus formulation with hoisted Omega precomputation
//!
//! Measures wall-clock execution time, speedup factors, and machine-precision numerical equivalence
//! across random effect dimensions q in [1, 2, 3, 4, 5, 6, 8].
//!
//! Emits machine-readable report:
//! `validation/derivatives/reports/ift_tensor_contraction_benchmark.json`

use mantra_manifolds::CovarianceChart;
use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    eta_prior_omega_natural_derivatives, eta_prior_omega_natural_hessian, evaluate_subject,
    omega_inverse_natural_derivatives, omega_inverse_natural_second_derivatives, solve_cholesky,
};
use mantra_information::{
    subject_laplace_implicit_function_theorem_closure_with_precomputed, OmegaPrecomputedDerivatives,
};
use mantra_model::{
    cholesky, ExecutableModelPlan, GradingPolicy, HigherOrderDual, ModelPackage, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::json;

/// Constructs a valid ExecutableModelPlan with q random effects by modifying the oral fixture.
#[allow(clippy::needless_range_loop)]
fn create_n_eta_model(q: usize) -> ExecutableModelPlan {
    let base_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
    let mut val: serde_json::Value = serde_json::from_slice(base_bytes).unwrap();

    let effects: Vec<String> = (0..q).map(|i| format!("ETA_{i}")).collect();
    let mut cov = vec![vec![0.0; q]; q];
    for i in 0..q {
        cov[i][i] = 0.09 + 0.01 * (i as f64);
        for j in 0..i {
            let c = 0.01 / (1.0 + (i - j) as f64);
            cov[i][j] = c;
            cov[j][i] = c;
        }
    }

    val["scientific_model"]["random_effects"][0]["effects"] = json!(effects);
    val["scientific_model"]["random_effects"][0]["covariance"] = json!(cov);

    // Wire individual parameters
    let cl_eta = if q > 3 {
        let mut add_args = vec![json!({"op": "random_effect", "id": "ETA_0"})];
        for i in 3..q {
            add_args.push(json!({"op": "random_effect", "id": format!("ETA_{i}")}));
        }
        json!({"op": "add", "args": add_args})
    } else {
        json!({"op": "random_effect", "id": "ETA_0"})
    };

    let cl_expr = json!({
        "op": "multiply",
        "args": [
            {"op": "fixed", "id": "CL"},
            {"op": "exp", "arg": cl_eta}
        ]
    });

    let v_expr = if q >= 2 {
        json!({
            "op": "multiply",
            "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_1"}}
            ]
        })
    } else {
        json!({"op": "fixed", "id": "V"})
    };

    let ka_expr = if q >= 3 {
        json!({
            "op": "multiply",
            "args": [
                {"op": "fixed", "id": "Ka"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_2"}}
            ]
        })
    } else {
        json!({"op": "fixed", "id": "Ka"})
    };

    val["scientific_model"]["individual_parameters"] = json!([
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": cl_expr},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": v_expr},
        {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": ka_expr}
    ]);

    let package: ModelPackage = serde_json::from_value(val).unwrap();
    package.compile().expect("model compilation failed")
}

/// Coordinate-level unoptimized Laplace log-determinant tensor contractions.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn coordinate_tensor_contractions(
    omega: &[Vec<f64>],
    omega_jacobian: &[Vec<f64>],
    omega_second: &[Vec<Vec<f64>>],
    omega_eta_cross: &[Vec<f64>],
    omega_rows: usize,
    _m: usize,
    p: usize,
    r: usize,
    q: usize,
    theta_dim: usize,
    eta_hat: &[f64],
    eta_theta_sensitivity: &[Vec<f64>],
    h_lower: &[Vec<f64>],
    h_inverse: &[Vec<f64>],
    higher: &HigherOrderDual,
    gradient: &[f64],
    base_hessian: &[Vec<f64>],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let eta_pos = |k: usize| p + r + k;
    let is_omega = |c: usize| c >= p + r;

    let omega_inv_first = omega_inverse_natural_derivatives(omega).unwrap();
    let omega_inv_second = omega_inverse_natural_second_derivatives(omega).unwrap();
    let mut omega_eta_second_cross = vec![vec![vec![0.0; q]; omega_rows]; omega_rows];
    for row in 0..omega_rows {
        for row2 in 0..omega_rows {
            for k in 0..q {
                omega_eta_second_cross[row][row2][k] = (0..q)
                    .map(|l| omega_inv_second[row][row2][k][l] * eta_hat[l])
                    .sum();
            }
        }
    }

    let mut d_h_dtheta: Vec<Vec<Vec<f64>>> = Vec::with_capacity(theta_dim);
    for c in 0..theta_dim {
        let mut matrix = vec![vec![0.0; q]; q];
        for k in 0..q {
            for l in 0..q {
                let direct = if !is_omega(c) {
                    higher.d3[[eta_pos(k), eta_pos(l), c]]
                } else {
                    let co = c - (p + r);
                    (0..omega_rows)
                        .map(|row| omega_inv_first[row][k][l] * omega_jacobian[row][co])
                        .sum()
                };
                let chain: f64 = (0..q)
                    .map(|mm| {
                        higher.d3[[eta_pos(k), eta_pos(l), eta_pos(mm)]]
                            * eta_theta_sensitivity[mm][c]
                    })
                    .sum();
                matrix[k][l] = direct + chain;
            }
        }
        d_h_dtheta.push(matrix);
    }

    let mut logdet_gradient = vec![0.0; theta_dim];
    for c in 0..theta_dim {
        let mut trace = 0.0;
        for k in 0..q {
            for l in 0..q {
                trace += h_inverse[k][l] * d_h_dtheta[c][k][l];
            }
        }
        logdet_gradient[c] = trace;
    }
    let total_gradient: Vec<f64> = gradient
        .iter()
        .zip(&logdet_gradient)
        .map(|(g, lg)| g + 0.5 * lg)
        .collect();

    let mut d2_eta_hat: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; q]; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..theta_dim {
            let mut rhs = vec![0.0; q];
            for k in 0..q {
                let t1 = if !is_omega(a) && !is_omega(b) {
                    higher.d3[[eta_pos(k), a, b]]
                } else if is_omega(a) && is_omega(b) {
                    let co_a = a - (p + r);
                    let co_b = b - (p + r);
                    let mut value = 0.0;
                    for row in 0..omega_rows {
                        for row2 in 0..omega_rows {
                            value += omega_eta_second_cross[row][row2][k]
                                * omega_jacobian[row][co_a]
                                * omega_jacobian[row2][co_b];
                        }
                        value += omega_eta_cross[row][k] * omega_second[row][co_a][co_b];
                    }
                    value
                } else {
                    0.0
                };
                let t2: f64 = (0..q)
                    .map(|nn| {
                        let raw = if !is_omega(a) {
                            higher.d3[[eta_pos(k), eta_pos(nn), a]]
                        } else {
                            let co_a = a - (p + r);
                            (0..omega_rows)
                                .map(|row| omega_inv_first[row][k][nn] * omega_jacobian[row][co_a])
                                .sum()
                        };
                        raw * eta_theta_sensitivity[nn][b]
                    })
                    .sum();
                let t3: f64 = (0..q)
                    .map(|mm| {
                        let raw = if !is_omega(b) {
                            higher.d3[[eta_pos(k), eta_pos(mm), b]]
                        } else {
                            let co_b = b - (p + r);
                            (0..omega_rows)
                                .map(|row| omega_inv_first[row][k][mm] * omega_jacobian[row][co_b])
                                .sum()
                        };
                        raw * eta_theta_sensitivity[mm][a]
                    })
                    .sum();
                let t4: f64 = (0..q)
                    .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                    .map(|(mm, nn)| {
                        higher.d3[[eta_pos(k), eta_pos(mm), eta_pos(nn)]]
                            * eta_theta_sensitivity[mm][a]
                            * eta_theta_sensitivity[nn][b]
                    })
                    .sum();
                rhs[k] = t1 + t2 + t3 + t4;
            }
            let solved = solve_cholesky(h_lower, &rhs).unwrap();
            for (k, value) in solved.into_iter().enumerate() {
                d2_eta_hat[a][b][k] = -value;
            }
        }
    }

    let mut total_hessian = base_hessian.to_vec();
    for a in 0..theta_dim {
        for b in 0..theta_dim {
            let mut d2_g = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..q {
                    let direct2 = if !is_omega(a) && !is_omega(b) {
                        higher.d4[[eta_pos(k), eta_pos(l), a, b]]
                    } else if is_omega(a) && is_omega(b) {
                        let co_a = a - (p + r);
                        let co_b = b - (p + r);
                        let mut value = 0.0;
                        for row in 0..omega_rows {
                            for row2 in 0..omega_rows {
                                value += omega_inv_second[row][row2][k][l]
                                    * omega_jacobian[row][co_a]
                                    * omega_jacobian[row2][co_b];
                            }
                            value += omega_inv_first[row][k][l] * omega_second[row][co_a][co_b];
                        }
                        value
                    } else {
                        0.0
                    };
                    let term2: f64 = (0..q)
                        .map(|mm| {
                            let raw = if !is_omega(a) {
                                higher.d4[[eta_pos(k), eta_pos(l), eta_pos(mm), a]]
                            } else {
                                0.0
                            };
                            raw * eta_theta_sensitivity[mm][b]
                        })
                        .sum();
                    let term3: f64 = (0..q)
                        .map(|nn| {
                            let raw = if !is_omega(b) {
                                higher.d4[[eta_pos(k), eta_pos(l), eta_pos(nn), b]]
                            } else {
                                0.0
                            };
                            raw * eta_theta_sensitivity[nn][a]
                        })
                        .sum();
                    let term4: f64 = (0..q)
                        .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                        .map(|(mm, nn)| {
                            higher.d4[[eta_pos(k), eta_pos(l), eta_pos(mm), eta_pos(nn)]]
                                * eta_theta_sensitivity[mm][a]
                                * eta_theta_sensitivity[nn][b]
                        })
                        .sum();
                    let term5: f64 = (0..q)
                        .map(|mm| {
                            higher.d3[[eta_pos(k), eta_pos(l), eta_pos(mm)]] * d2_eta_hat[a][b][mm]
                        })
                        .sum();
                    d2_g[k][l] = direct2 + term2 + term3 + term4 + term5;
                }
            }
            let solve_matrix = |source: &[Vec<f64>]| -> Vec<Vec<f64>> {
                let mut out = vec![vec![0.0; q]; q];
                for col in 0..q {
                    let rhs: Vec<f64> = (0..q).map(|row| source[row][col]).collect();
                    let solved = solve_cholesky(h_lower, &rhs).unwrap();
                    for (row, value) in solved.into_iter().enumerate() {
                        out[row][col] = value;
                    }
                }
                out
            };
            let x_a = solve_matrix(&d_h_dtheta[a]);
            let x_b = solve_matrix(&d_h_dtheta[b]);
            let mut trace_xbxa = 0.0;
            for k in 0..q {
                for l in 0..q {
                    trace_xbxa += x_b[k][l] * x_a[l][k];
                }
            }
            let mut trace_h_inv_d2g = 0.0;
            for k in 0..q {
                for l in 0..q {
                    trace_h_inv_d2g += h_inverse[k][l] * d2_g[k][l];
                }
            }
            let logdet_hessian_ab = -trace_xbxa + trace_h_inv_d2g;
            total_hessian[a][b] += 0.5 * logdet_hessian_ab;
        }
    }

    for a in 0..theta_dim {
        for b in (a + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[a][b] + total_hessian[b][a]);
            total_hessian[a][b] = averaged;
            total_hessian[b][a] = averaged;
        }
    }

    (total_gradient, total_hessian)
}

/// Coordinate-free algebraic matrix calculus Laplace log-determinant tensor contractions with precomputed derivatives.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn matrix_calculus_tensor_contractions(
    precomputed: &OmegaPrecomputedDerivatives,
    p: usize,
    r: usize,
    q: usize,
    theta_dim: usize,
    eta_hat: &[f64],
    eta_theta_sensitivity: &[Vec<f64>],
    h_lower: &[Vec<f64>],
    h_inverse: &[Vec<f64>],
    higher: &HigherOrderDual,
    gradient: &[f64],
    base_hessian: &[Vec<f64>],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let eta_pos = |k: usize| p + r + k;
    let is_omega = |c: usize| c >= p + r;

    let mut d_h_dtheta: Vec<Vec<Vec<f64>>> = Vec::with_capacity(theta_dim);
    for c in 0..theta_dim {
        let mut matrix = vec![vec![0.0; q]; q];
        for k in 0..q {
            for l in 0..=k {
                let direct = if !is_omega(c) {
                    higher.d3[[eta_pos(k), eta_pos(l), c]]
                } else {
                    let co = c - (p + r);
                    precomputed.d1_omega_inv[co][k][l]
                };
                let chain: f64 = (0..q)
                    .map(|mm| {
                        higher.d3[[eta_pos(k), eta_pos(l), eta_pos(mm)]]
                            * eta_theta_sensitivity[mm][c]
                    })
                    .sum();
                let val = direct + chain;
                matrix[k][l] = val;
                matrix[l][k] = val;
            }
        }
        d_h_dtheta.push(matrix);
    }

    let mut logdet_gradient = vec![0.0; theta_dim];
    for c in 0..theta_dim {
        let mut trace = 0.0;
        for k in 0..q {
            for l in 0..q {
                trace += h_inverse[k][l] * d_h_dtheta[c][k][l];
            }
        }
        logdet_gradient[c] = trace;
    }
    let total_gradient: Vec<f64> = gradient
        .iter()
        .zip(&logdet_gradient)
        .map(|(g, lg)| g + 0.5 * lg)
        .collect();

    let mut d2_eta_hat: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; q]; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..=a {
            let mut rhs = vec![0.0; q];
            for k in 0..q {
                let t1 = if !is_omega(a) && !is_omega(b) {
                    higher.d3[[eta_pos(k), a, b]]
                } else if is_omega(a) && is_omega(b) {
                    let co_a = a - (p + r);
                    let co_b = b - (p + r);
                    let mut value = 0.0;
                    for l in 0..q {
                        value += precomputed.d2_omega_inv()[co_a][co_b][k][l] * eta_hat[l];
                    }
                    value
                } else {
                    0.0
                };
                let t2: f64 = (0..q)
                    .map(|nn| {
                        let raw = if !is_omega(a) {
                            higher.d3[[eta_pos(k), eta_pos(nn), a]]
                        } else {
                            let co_a = a - (p + r);
                            precomputed.d1_omega_inv[co_a][k][nn]
                        };
                        raw * eta_theta_sensitivity[nn][b]
                    })
                    .sum();
                let t3: f64 = (0..q)
                    .map(|mm| {
                        let raw = if !is_omega(b) {
                            higher.d3[[eta_pos(k), eta_pos(mm), b]]
                        } else {
                            let co_b = b - (p + r);
                            precomputed.d1_omega_inv[co_b][k][mm]
                        };
                        raw * eta_theta_sensitivity[mm][a]
                    })
                    .sum();
                let t4: f64 = (0..q)
                    .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                    .map(|(mm, nn)| {
                        higher.d3[[eta_pos(k), eta_pos(mm), eta_pos(nn)]]
                            * eta_theta_sensitivity[mm][a]
                            * eta_theta_sensitivity[nn][b]
                    })
                    .sum();
                rhs[k] = t1 + t2 + t3 + t4;
            }
            let solved = solve_cholesky(h_lower, &rhs).unwrap();
            for (k, value) in solved.into_iter().enumerate() {
                d2_eta_hat[a][b][k] = -value;
            }
            if a != b {
                d2_eta_hat[b][a] = d2_eta_hat[a][b].clone();
            }
        }
    }

    let mut x_c: Vec<Vec<Vec<f64>>> = Vec::with_capacity(theta_dim);
    for c in 0..theta_dim {
        let mut x_mat = vec![vec![0.0; q]; q];
        for col in 0..q {
            let rhs: Vec<f64> = (0..q).map(|row| d_h_dtheta[c][row][col]).collect();
            let solved = solve_cholesky(h_lower, &rhs).unwrap();
            for (row, value) in solved.into_iter().enumerate() {
                x_mat[row][col] = value;
            }
        }
        x_c.push(x_mat);
    }

    let mut total_hessian = base_hessian.to_vec();
    for a in 0..theta_dim {
        for b in 0..=a {
            let mut d2_g = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..q {
                    let direct2 = if !is_omega(a) && !is_omega(b) {
                        higher.d4[[eta_pos(k), eta_pos(l), a, b]]
                    } else if is_omega(a) && is_omega(b) {
                        let co_a = a - (p + r);
                        let co_b = b - (p + r);
                        precomputed.d2_omega_inv()[co_a][co_b][k][l]
                    } else {
                        0.0
                    };
                    let term2: f64 = (0..q)
                        .map(|mm| {
                            let raw = if !is_omega(a) {
                                higher.d4[[eta_pos(k), eta_pos(l), eta_pos(mm), a]]
                            } else {
                                0.0
                            };
                            raw * eta_theta_sensitivity[mm][b]
                        })
                        .sum();
                    let term3: f64 = (0..q)
                        .map(|nn| {
                            let raw = if !is_omega(b) {
                                higher.d4[[eta_pos(k), eta_pos(l), eta_pos(nn), b]]
                            } else {
                                0.0
                            };
                            raw * eta_theta_sensitivity[nn][a]
                        })
                        .sum();
                    let term4: f64 = (0..q)
                        .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                        .map(|(mm, nn)| {
                            higher.d4[[eta_pos(k), eta_pos(l), eta_pos(mm), eta_pos(nn)]]
                                * eta_theta_sensitivity[mm][a]
                                * eta_theta_sensitivity[nn][b]
                        })
                        .sum();
                    let term5: f64 = (0..q)
                        .map(|mm| {
                            higher.d3[[eta_pos(k), eta_pos(l), eta_pos(mm)]] * d2_eta_hat[a][b][mm]
                        })
                        .sum();
                    d2_g[k][l] = direct2 + term2 + term3 + term4 + term5;
                }
            }

            let mut trace_xbxa = 0.0;
            for k in 0..q {
                for l in 0..q {
                    trace_xbxa += x_c[b][k][l] * x_c[a][l][k];
                }
            }
            let mut trace_h_inv_d2g = 0.0;
            for k in 0..q {
                for l in 0..q {
                    trace_h_inv_d2g += h_inverse[k][l] * d2_g[k][l];
                }
            }
            let logdet_hessian_ab = -trace_xbxa + trace_h_inv_d2g;
            let term = 0.5 * logdet_hessian_ab;
            total_hessian[a][b] += term;
            if a != b {
                total_hessian[b][a] += term;
            }
        }
    }

    for a in 0..theta_dim {
        for b in (a + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[a][b] + total_hessian[b][a]);
            total_hessian[a][b] = averaged;
            total_hessian[b][a] = averaged;
        }
    }

    (total_gradient, total_hessian)
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let reports_dir = root.join("validation/derivatives/reports");
    fs::create_dir_all(&reports_dir).expect("create reports directory");

    let dimensions = [1, 2, 3, 4, 5, 6, 8];
    let policy = RuntimePolicy::default();

    println!("=========================================================================================================");
    println!(" Issue #83: IFT Population Laplace Log-Determinant Tensor Contraction Optimization Benchmark");
    println!("=========================================================================================================");
    println!(
        "{:<3} | {:<5} | {:<7} | {:<16} | {:<16} | {:<10} | {:<14} | {:<12}",
        "q",
        "dim_Ω",
        "theta_D",
        "Coord Cont(ms)",
        "MatCalc Cont(ms)",
        "Cont Speed",
        "Full Subj(ms)",
        "Max Abs Diff"
    );
    println!("---------------------------------------------------------------------------------------------------------");

    let mut report_rows = Vec::new();

    for &q in &dimensions {
        let plan = create_n_eta_model(q);
        let dim_omega = q * (q + 1) / 2;
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let theta_dim = p + r + dim_omega;

        // Synthetic rich observations for 1 subject
        let records = vec![
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("S1".into()),
                time: 0.0,
                order: None,
                source_row: 0,
                event: EventKind::ExtravascularDose { amount: 100.0 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("S1".into()),
                time: 1.0,
                order: None,
                source_row: 1,
                event: EventKind::Observation { value: 4.2 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("S1".into()),
                time: 4.0,
                order: None,
                source_row: 2,
                event: EventKind::Observation { value: 1.8 },
            },
            EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("S1".into()),
                time: 8.0,
                order: None,
                source_row: 3,
                event: EventKind::Observation { value: 0.7 },
            },
        ];
        let population = compile_events(&records).unwrap();
        let subject = &population.subjects[0];

        // Precompute base evaluation quantities common to both implementations
        let evaluation = evaluate_subject(&plan, subject, &policy).unwrap();
        let eta_hat = evaluation.eta;
        let (_, joint_gradient, joint_hessian) = conditional_nll_joint_gradient_hessian(
            &plan,
            subject,
            &eta_hat,
            policy.generic_ode_solver,
        )
        .unwrap();
        let higher = conditional_nll_joint_higher_order_derivatives(
            &plan,
            subject,
            &eta_hat,
            GradingPolicy::Hessian,
            policy.generic_ode_solver,
        )
        .unwrap();

        let omega_point = plan.omega_chart_point().unwrap();
        let (_, omega_jacobian) = omega_point
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        let (_, omega_second) = omega_point
            .natural_lower_triangle_second_coordinate_derivatives()
            .unwrap();
        let omega_rows = omega_jacobian.len();
        let m = omega_jacobian.first().map_or(0, |row| row.len());

        let (omega_gradient, omega_eta_cross) =
            eta_prior_omega_natural_derivatives(&eta_hat, &plan.omega).unwrap();
        let omega_hessian = eta_prior_omega_natural_hessian(&eta_hat, &plan.omega).unwrap();

        let mut gradient = vec![0.0; theta_dim];
        let mut hessian = vec![vec![0.0; theta_dim]; theta_dim];
        let mut cross = vec![vec![0.0; q]; theta_dim];

        for i in 0..(p + r) {
            gradient[i] = joint_gradient[i];
            for j in 0..(p + r) {
                hessian[i][j] = joint_hessian[i][j];
            }
            for k in 0..q {
                cross[i][k] = joint_hessian[i][p + r + k];
            }
        }
        for c in 0..m {
            let mut g = 0.0;
            for row in 0..omega_rows {
                g += omega_gradient[row] * omega_jacobian[row][c];
            }
            gradient[p + r + c] = g;
            for k in 0..q {
                let mut value = 0.0;
                for row in 0..omega_rows {
                    value += omega_eta_cross[row][k] * omega_jacobian[row][c];
                }
                cross[p + r + c][k] = value;
            }
            for e in 0..m {
                let mut value = 0.0;
                for row_a in 0..omega_rows {
                    for row_b in 0..omega_rows {
                        value += omega_hessian[row_a][row_b]
                            * omega_jacobian[row_a][c]
                            * omega_jacobian[row_b][e];
                    }
                    value += omega_gradient[row_a] * omega_second[row_a][c][e];
                }
                hessian[p + r + c][p + r + e] = value;
            }
        }

        let eta_pos = |k: usize| p + r + k;
        let h: Vec<Vec<f64>> = (0..q)
            .map(|i| joint_hessian[eta_pos(i)][eta_pos(0)..eta_pos(0) + q].to_vec())
            .collect();
        let h_lower = cholesky(&h).unwrap();
        let mut eta_theta_sensitivity = vec![vec![0.0; theta_dim]; q];
        for c in 0..theta_dim {
            let solved = solve_cholesky(&h_lower, &cross[c]).unwrap();
            for (k, value) in solved.into_iter().enumerate() {
                eta_theta_sensitivity[k][c] = -value;
            }
        }

        let mut base_hessian = vec![vec![0.0; theta_dim]; theta_dim];
        for c in 0..theta_dim {
            for e in 0..theta_dim {
                let mut value = hessian[c][e];
                for k in 0..q {
                    value += cross[c][k] * eta_theta_sensitivity[k][e];
                }
                base_hessian[c][e] = value;
            }
        }

        let mut h_inverse = vec![vec![0.0; q]; q];
        for a in 0..q {
            let mut basis = vec![0.0; q];
            basis[a] = 1.0;
            let column = solve_cholesky(&h_lower, &basis).unwrap();
            for (row, value) in column.into_iter().enumerate() {
                h_inverse[row][a] = value;
            }
        }

        let precomputed = OmegaPrecomputedDerivatives::new(&plan.omega).unwrap();

        // 1. Benchmark isolated legacy tensor contractions
        let legacy_iters = match q {
            1..=3 => 20,
            4 => 10,
            5 => 5,
            6 => 3,
            8 => 1,
            _ => 1,
        };

        // Warmup runs to avoid first-call allocation and CPU cache cold-start skew
        for _ in 0..5 {
            let _ = coordinate_tensor_contractions(
                &plan.omega,
                &omega_jacobian,
                &omega_second,
                &omega_eta_cross,
                omega_rows,
                m,
                p,
                r,
                q,
                theta_dim,
                &eta_hat,
                &eta_theta_sensitivity,
                &h_lower,
                &h_inverse,
                &higher,
                &gradient,
                &base_hessian,
            );
            let _ = matrix_calculus_tensor_contractions(
                &precomputed,
                p,
                r,
                q,
                theta_dim,
                &eta_hat,
                &eta_theta_sensitivity,
                &h_lower,
                &h_inverse,
                &higher,
                &gradient,
                &base_hessian,
            );
        }

        let start_leg = Instant::now();
        let mut leg_g = Vec::new();
        let mut leg_h = Vec::new();
        for _ in 0..legacy_iters {
            let (g, h) = coordinate_tensor_contractions(
                &plan.omega,
                &omega_jacobian,
                &omega_second,
                &omega_eta_cross,
                omega_rows,
                m,
                p,
                r,
                q,
                theta_dim,
                &eta_hat,
                &eta_theta_sensitivity,
                &h_lower,
                &h_inverse,
                &higher,
                &gradient,
                &base_hessian,
            );
            leg_g = g;
            leg_h = h;
        }
        let leg_cont_ms = (start_leg.elapsed().as_secs_f64() * 1000.0) / (legacy_iters as f64);

        // 2. Benchmark isolated algebraic matrix calculus tensor contractions
        let opt_iters = match q {
            1..=4 => 50,
            5..=6 => 30,
            8 => 20,
            _ => 10,
        };
        let start_opt = Instant::now();
        let mut opt_g = Vec::new();
        let mut opt_h = Vec::new();
        for _ in 0..opt_iters {
            let (g, h) = matrix_calculus_tensor_contractions(
                &precomputed,
                p,
                r,
                q,
                theta_dim,
                &eta_hat,
                &eta_theta_sensitivity,
                &h_lower,
                &h_inverse,
                &higher,
                &gradient,
                &base_hessian,
            );
            opt_g = g;
            opt_h = h;
        }
        let opt_cont_ms = (start_opt.elapsed().as_secs_f64() * 1000.0) / (opt_iters as f64);
        let cont_speedup = leg_cont_ms / opt_cont_ms;

        // 3. Measure full subject closure with optimized path
        let start_full = Instant::now();
        let full_iters = if q <= 4 { 10 } else { 3 };
        for _ in 0..full_iters {
            let _ = subject_laplace_implicit_function_theorem_closure_with_precomputed(
                &plan,
                subject,
                &policy,
                &precomputed,
            )
            .unwrap();
        }
        let full_subj_ms = (start_full.elapsed().as_secs_f64() * 1000.0) / (full_iters as f64);

        // 4. Verify numerical equivalence between coordinate contraction and matrix calculus
        let diff_g = opt_g
            .iter()
            .zip(&leg_g)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let diff_h = opt_h
            .iter()
            .flatten()
            .zip(leg_h.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_diff = diff_g.max(diff_h);

        println!(
            "{:<3} | {:<5} | {:<7} | {:<16.3} | {:<16.3} | {:<10.1}x | {:<14.2} | {:<12.2e}",
            q, dim_omega, theta_dim, leg_cont_ms, opt_cont_ms, cont_speedup, full_subj_ms, max_diff
        );

        report_rows.push(json!({
            "q": q,
            "dim_omega": dim_omega,
            "theta_dim": theta_dim,
            "coordinate_contraction_ms": leg_cont_ms,
            "matrix_calculus_contraction_ms": opt_cont_ms,
            "legacy_contraction_ms": leg_cont_ms,
            "optimized_contraction_ms": opt_cont_ms,
            "contraction_speedup_ratio": cont_speedup,
            "full_subject_ms": full_subj_ms,
            "max_gradient_difference": diff_g,
            "max_hessian_difference": diff_h,
            "max_difference": max_diff,
        }));
    }

    println!("=========================================================================================================");

    let report = json!({
        "description": "IFT Laplace log-determinant Hessian tensor contraction benchmark and equivalence report (Issue #83).",
        "rows": report_rows,
    });

    let report_path = reports_dir.join("ift_tensor_contraction_benchmark.json");
    fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .expect("write report");
    println!("Wrote benchmark report: {}", report_path.display());
}
