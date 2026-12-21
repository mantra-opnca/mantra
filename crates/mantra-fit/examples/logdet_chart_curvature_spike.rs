//! Issue #146 round 1 decision-gate spike: does a curvature-informed local *affine*
//! reparametrization of `theta = [fixed_log; residual_log]` shrink the magnitude of the raw
//! 3rd/4th-order tensor entries the Laplace log-determinant term needs?
//!
//! **Purely diagnostic — no production code changes.** Nothing in `mantra-model`,
//! `mantra-engine`, `mantra-information`, or `mantra-manifolds` is touched. This spike only reads
//! already-`pub` values through already-`pub` accessors and does its own linear algebra on the
//! result, matching `validation/generic_ode_solver_comparison`'s and
//! `validation/ift_predictor_spike`'s precedent for exploratory research harnesses.
//!
//! ## Why this scope
//!
//! `crates/mantra-information/src/population_conditional_nll_closure.rs`'s module doc states
//! `theta = [fixed_log; residual_log; omega_log_cholesky]`, but the genuinely expensive
//! augmented-ODE-state 3rd/4th-order `Q_i` tensor machinery
//! (`conditional_nll_joint_higher_order_derivatives`, the path #137 benchmarked) is only ever
//! read at fixed/residual theta positions — the Omega leg uses closed-form matrix calculus
//! chained through `SpdPoint`'s chart Jacobian, and cross terms (fixed/residual x Omega) are
//! exactly zero by construction. So this spike only reparametrizes `[fixed_log; residual_log]`
//! (`p + r` dimensions); Omega is untouched.
//!
//! A **nonlinear** chart change would need new chain-rule derivative terms this codebase doesn't
//! compute today. A **constant affine** map `theta = theta_0 + L * theta_tilde` has zero
//! second-and-higher derivatives, so pushing the raw tensor entries through it is a pure
//! multilinear contraction of already-computed values — representable exactly, no new derivative
//! derivation needed. That's why round 1 is scoped to an affine chart only.
//!
//! `L` is diagonal: `L = diag(1 / sqrt(diag(H)))`, where `H` is the diagonal of the *full* Laplace
//! closure's Hessian (`conditional_nll` + 0.5*logdet correction) restricted to the `[fixed_log;
//! residual_log]` block at the evaluated point — a curvature-informed per-coordinate rescaling.
//! A full dense (non-diagonal) Cholesky whitening was considered and rejected for round 1
//! specifically because the `wide_carrier` fixture's five extra fixed effects
//! (`B1..B5`, all entering only through `CL_i = CL0*exp(B1+..+B5+ETA_CL)`) are, by #137's own
//! design, perfectly collinear in that block — `d(log CL_i)/dB_j = 1` for every `j`, so the joint
//! curvature across `(B1..B5)` is exactly rank-1 and a dense Cholesky factorization of it fails
//! without an arbitrary regularization choice. Diagonal scaling sidesteps that entirely (each
//! parameter's own diagonal curvature is still strictly positive) while still directly testing
//! the "curvature-informed affine reparametrization" hypothesis.
//!
//! ## What this measures
//!
//! The **raw** 3rd/4th-order tensor entries the augmented-ODE machinery must produce — not the
//! fully chain-ruled `d(logdet H_i)/d(theta)` gradient/Hessian scalars, which also mix in
//! `d(eta_hat)/d(theta)` (a separate, cheap linear-algebra step on top of the already-computed
//! tensor, not part of the expensive ODE integration #137 benchmarked):
//!
//! - **theta-degree-1 block of the 3rd-order tensor**: `A[k,l,c] = d3[[eta_k, eta_l, theta_c]]`
//!   for `c` in `0..(p+r)` — the piece that feeds `dH_i/d(theta_c)`'s *direct* term.
//! - **theta-degree-2 block of the 4th-order tensor**: `B[k,l,a,b] = d4[[eta_k, eta_l, theta_a,
//!   theta_b]]` for `a, b` in `0..(p+r)` — the piece that feeds the log-det Hessian's *direct*
//!   term.
//!
//! Both blocks stay within `Grading::hessian`'s theta-degree-2 cap (`crates/mantra-model/src/
//! tensor.rs`), so every entry read here is one the closure already computes and retains in
//! production — nothing new is computed, only summarized differently.
//!
//! ## Correctness check
//!
//! At one entry (`k=l=0`, `c'=0`), the affine-transformed 3rd-order value is checked against an
//! independent central finite difference: perturb the *model's own* fixed_log/residual_log
//! coordinates along `L`'s zeroth column and re-evaluate the eta-eta entry of
//! `conditional_nll_joint_gradient_hessian`'s Hessian (order-2 only, cheaper than the full
//! 3rd/4th-order call) at both perturbed points, holding `eta` fixed at the unperturbed `eta_hat`
//! — this isolates `d(Q_i)/d(theta)` as a literal multivariable derivative, independent of the
//! `d(eta_hat)/d(theta)` implicit-function machinery, which is exactly what the raw-tensor
//! magnitude claim above needs to be true of.
//!
//! Generates `validation/logdet_chart_curvature_spike/reports/logdet_chart_curvature_spike.json`.
//! On-demand only (`just logdet-chart-curvature-spike`) — not part of `just validation`.

use std::fs;
use std::path::Path;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
};
use mantra_information::{
    subject_laplace_implicit_function_theorem_closure_with_precomputed, OmegaPrecomputedDerivatives,
};
use mantra_model::{
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, GradingPolicy, HigherOrderDual,
    IndividualParameter, ObservationLikelihood, ParameterDomain, ParameterRole,
    PopulationParameter, PredictionSource, RandomEffectBlock, RuntimePolicy, ScientificModel,
    StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

/// Linear one-compartment elimination, `CL_i = CL0 * exp(B1+..+B5+ETA_CL)`: joint dimension 7
/// (`CL0`, `B1..B5`, `SIGMA_ADD` in `[fixed_log; residual_log]`, plus one eta). Duplicated from
/// `generic_ode_solver_comparison.rs`'s `wide_carrier_fixture` (self-contained example
/// convention, matching that file's own precedent) rather than factored into a shared module.
fn wide_carrier_fixture() -> (ExecutableModelPlan, SubjectEvents) {
    let extra_ids = ["B1", "B2", "B3", "B4", "B5"];
    let mut parameters = vec![
        PopulationParameter {
            id: SemanticId("CL0".into()),
            value: 0.3,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("SIGMA_ADD".into()),
            value: 1.0,
            unit: Unit::new("ng/mL").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Residual,
        },
    ];
    for id in extra_ids {
        parameters.push(PopulationParameter {
            id: SemanticId(id.into()),
            value: 0.0,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
    }
    let mut exponent_args = vec![Expression::RandomEffect {
        id: SemanticId("ETA_CL".into()),
    }];
    for id in extra_ids {
        exponent_args.push(Expression::Fixed {
            id: SemanticId(id.into()),
        });
    }
    let model = ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        covariates: Vec::new(),
        id: SemanticId("wide_carrier".into()),
        parameters,
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![0.09]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![IndividualParameter {
            id: SemanticId("CL_i".into()),
            unit: Unit::new("1/h").unwrap(),
            expression: Expression::Multiply {
                args: vec![
                    Expression::Fixed {
                        id: SemanticId("CL0".into()),
                    },
                    Expression::Exp {
                        arg: Box::new(Expression::Add {
                            args: exponent_args,
                        }),
                    },
                ],
            },
        }],
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
            history: Default::default(),
            state_units: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("Central".into())],
            derivatives: vec![Expression::Negate {
                arg: Box::new(Expression::Multiply {
                    args: vec![
                        Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        },
                        Expression::State {
                            id: SemanticId("Central".into()),
                        },
                    ],
                }),
            }],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("Central".into()),
            },
            assignments: Vec::new(),
            algebraic: Vec::new(),
            process_noise: None,
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::Compartment {
                id: SemanticId("Central".into()),
            },
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    };
    let plan = model.compile().expect("wide_carrier fixture compiles");
    let mut row = 0usize;
    let mut records = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::BolusDose { amount: 100.0 },
    }];
    row += 1;
    records.extend([0.5, 1.0, 2.0, 4.0, 8.0].iter().map(|&time| {
        let record = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value: 0.0 },
        };
        row += 1;
        record
    }));
    let population: SegmentedPopulation =
        compile_events(&records).expect("fixture population compiles");
    let subject = population.subjects.into_iter().next().expect("one subject");
    (plan, subject)
}

/// `A[k][l][c] = d3[[eta_k, eta_l, theta_c]]` for `c` in `0..(p+r)` — theta-degree-1, always
/// retained under `Grading::hessian`.
fn theta_degree1_block(
    higher: &HigherOrderDual,
    p: usize,
    r: usize,
    q: usize,
) -> Vec<Vec<Vec<f64>>> {
    let eta_pos = |k: usize| p + r + k;
    (0..q)
        .map(|k| {
            (0..q)
                .map(|l| {
                    (0..p + r)
                        .map(|c| higher.d3[[eta_pos(k), eta_pos(l), c]])
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// `B[k][l][a][b] = d4[[eta_k, eta_l, theta_a, theta_b]]` for `a, b` in `0..(p+r)` —
/// theta-degree-2, the maximum this closure ever retains.
fn theta_degree2_block(
    higher: &HigherOrderDual,
    p: usize,
    r: usize,
    q: usize,
) -> Vec<Vec<Vec<Vec<f64>>>> {
    let eta_pos = |k: usize| p + r + k;
    let theta_dim = p + r;
    (0..q)
        .map(|k| {
            (0..q)
                .map(|l| {
                    (0..theta_dim)
                        .map(|a| {
                            (0..theta_dim)
                                .map(|b| higher.d4[[eta_pos(k), eta_pos(l), a, b]])
                                .collect()
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn scale_order1(block: &[Vec<Vec<f64>>], scale: &[f64]) -> Vec<Vec<Vec<f64>>> {
    block
        .iter()
        .map(|row| {
            row.iter()
                .map(|inner| inner.iter().zip(scale).map(|(v, s)| v * s).collect())
                .collect()
        })
        .collect()
}

fn scale_order2(block: &[Vec<Vec<Vec<f64>>>], scale: &[f64]) -> Vec<Vec<Vec<Vec<f64>>>> {
    block
        .iter()
        .map(|row| {
            row.iter()
                .map(|mat| {
                    mat.iter()
                        .zip(scale)
                        .map(|(inner_row, sa)| {
                            inner_row
                                .iter()
                                .zip(scale)
                                .map(|(v, sb)| v * sa * sb)
                                .collect()
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn flatten3(block: &[Vec<Vec<f64>>]) -> Vec<f64> {
    block
        .iter()
        .flat_map(|a| a.iter().flat_map(|b| b.iter().copied()))
        .collect()
}

fn flatten4(block: &[Vec<Vec<Vec<f64>>>]) -> Vec<f64> {
    block
        .iter()
        .flat_map(|a| {
            a.iter()
                .flat_map(|b| b.iter().flat_map(|c| c.iter().copied()))
        })
        .collect()
}

#[derive(Serialize)]
struct TensorMagnitude {
    entry_count: usize,
    frobenius_norm: f64,
    max_abs: f64,
}

fn magnitude(values: &[f64]) -> TensorMagnitude {
    let sum_sq: f64 = values.iter().map(|v| v * v).sum();
    let max_abs = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    TensorMagnitude {
        entry_count: values.len(),
        frobenius_norm: sum_sq.sqrt(),
        max_abs,
    }
}

#[derive(Serialize)]
struct PointResult {
    label: &'static str,
    eta_hat: Vec<f64>,
    raw_diagonal_curvature: Vec<f64>,
    negative_curvature_coordinates: Vec<usize>,
    chart_scale_diagonal: Vec<f64>,
    order3_theta_degree1_baseline: TensorMagnitude,
    order3_theta_degree1_affine: TensorMagnitude,
    order4_theta_degree2_baseline: TensorMagnitude,
    order4_theta_degree2_affine: TensorMagnitude,
}

#[derive(Serialize)]
struct CorrectnessCheck {
    description: &'static str,
    finite_difference_step: f64,
    finite_difference_value: f64,
    pushforward_value: f64,
    absolute_difference: f64,
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: &'static str,
    fixture: &'static str,
    fixed_effect_count: usize,
    residual_parameter_count: usize,
    eta_dim: usize,
    points: Vec<PointResult>,
    correctness_check: CorrectnessCheck,
}

/// `(this point's summary, eta_hat, theta-degree-1 3rd-order block)` — the third element is
/// returned only so `main` can run the correctness check against the truth point's own raw
/// tensor without recomputing it.
type PointEvaluation = (PointResult, Vec<f64>, Vec<Vec<Vec<f64>>>);

fn evaluate_point(
    label: &'static str,
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    p: usize,
    r: usize,
) -> Result<PointEvaluation, Box<dyn std::error::Error>> {
    let closure = subject_laplace_implicit_function_theorem_closure_with_precomputed(
        plan,
        subject,
        policy,
        precomputed,
    )?;
    let q = closure.eta_hat.len();
    let higher = conditional_nll_joint_higher_order_derivatives(
        plan,
        subject,
        &closure.eta_hat,
        GradingPolicy::Hessian,
        policy.generic_ode_solver,
    )?;

    // `closure.hessian`'s diagonal is the *full* Laplace closure's curvature (conditional_nll +
    // 0.5*logdet correction), which is not guaranteed positive coordinate-by-coordinate — the
    // log-det correction can locally overwhelm the conditional_nll term's own convexity. A
    // negative or near-zero entry here is a real finding (not a bug): that coordinate is left
    // unscaled (`scale_c = 1.0`) rather than papering over the sign with an arbitrary |.|/ridge
    // convention (AGENTS.md invariant 5's "no silent ridge or pseudoinverse convention," applied
    // here even though this is a spike, not a production information report) — see
    // `negative_curvature_coordinates` in the report for which coordinates this affected.
    let theta_dim = p + r;
    let raw_diagonal_curvature: Vec<f64> = (0..theta_dim).map(|c| closure.hessian[c][c]).collect();
    let negative_curvature_coordinates: Vec<usize> = raw_diagonal_curvature
        .iter()
        .enumerate()
        .filter(|(_, &c)| c <= 0.0)
        .map(|(i, _)| i)
        .collect();
    let scale: Vec<f64> = raw_diagonal_curvature
        .iter()
        .map(|&curvature| {
            if curvature > 0.0 {
                1.0 / curvature.sqrt()
            } else {
                1.0
            }
        })
        .collect();

    let order3_baseline = theta_degree1_block(&higher, p, r, q);
    let order3_affine = scale_order1(&order3_baseline, &scale);
    let order4_baseline = theta_degree2_block(&higher, p, r, q);
    let order4_affine = scale_order2(&order4_baseline, &scale);

    let result = PointResult {
        label,
        eta_hat: closure.eta_hat.clone(),
        raw_diagonal_curvature,
        negative_curvature_coordinates,
        chart_scale_diagonal: scale,
        order3_theta_degree1_baseline: magnitude(&flatten3(&order3_baseline)),
        order3_theta_degree1_affine: magnitude(&flatten3(&order3_affine)),
        order4_theta_degree2_baseline: magnitude(&flatten4(&order4_baseline)),
        order4_theta_degree2_affine: magnitude(&flatten4(&order4_affine)),
    };
    Ok((result, closure.eta_hat, order3_baseline))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (plan, subject) = wide_carrier_fixture();
    let policy = RuntimePolicy::default();
    let precomputed = OmegaPrecomputedDerivatives::new(&plan.omega)?;
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();

    let (truth_result, truth_eta_hat, truth_order3) =
        evaluate_point("truth", &plan, &subject, &policy, &precomputed, p, r)?;

    // A stand-in for a mid-fit iterate (no multi-theta sweep machinery exists to reuse — see the
    // module doc): shift every fixed_log/residual_log coordinate by a small fixed amount away
    // from truth.
    let base_fixed_log = plan.fixed_log_coordinates();
    let perturbed_fixed_log: Vec<f64> = base_fixed_log.iter().map(|v| v + 0.3).collect();
    let base_residual_log = plan.residual_log_coordinates();
    let perturbed_residual_log: Vec<f64> = base_residual_log.iter().map(|v| v + 0.2).collect();
    let perturbed_plan = plan
        .with_fixed_log_coordinates(&perturbed_fixed_log)?
        .with_residual_log_coordinates(&perturbed_residual_log)?;
    let (perturbed_result, _, _) = evaluate_point(
        "perturbed",
        &perturbed_plan,
        &subject,
        &policy,
        &precomputed,
        p,
        r,
    )?;

    // Correctness check: independent central finite difference of the eta-eta Hessian entry
    // (k=l=0, c'=0) against the pushforward's prediction, at the truth point.
    let scale0 = truth_result.chart_scale_diagonal[0];
    let h = 1e-4;
    let mut fixed_plus = base_fixed_log.clone();
    let mut fixed_minus = base_fixed_log.clone();
    let mut residual_plus = base_residual_log.clone();
    let mut residual_minus = base_residual_log.clone();
    if p > 0 {
        fixed_plus[0] += scale0 * h;
        fixed_minus[0] -= scale0 * h;
    } else {
        residual_plus[0] += scale0 * h;
        residual_minus[0] -= scale0 * h;
    }
    let plan_plus = plan
        .with_fixed_log_coordinates(&fixed_plus)?
        .with_residual_log_coordinates(&residual_plus)?;
    let plan_minus = plan
        .with_fixed_log_coordinates(&fixed_minus)?
        .with_residual_log_coordinates(&residual_minus)?;
    let (_, _, d2_plus) = conditional_nll_joint_gradient_hessian(
        &plan_plus,
        &subject,
        &truth_eta_hat,
        policy.generic_ode_solver,
    )?;
    let (_, _, d2_minus) = conditional_nll_joint_gradient_hessian(
        &plan_minus,
        &subject,
        &truth_eta_hat,
        policy.generic_ode_solver,
    )?;
    let eta_index = p + r;
    let finite_difference_value =
        (d2_plus[eta_index][eta_index] - d2_minus[eta_index][eta_index]) / (2.0 * h);
    let pushforward_value = scale0 * truth_order3[0][0][0];
    let correctness_check = CorrectnessCheck {
        description: "central FD of d(eta,eta Hessian)/d(theta_tilde_0) at the truth point vs. \
                       the affine pushforward's prediction, entry (k=0,l=0,c'=0)",
        finite_difference_step: h,
        finite_difference_value,
        pushforward_value,
        absolute_difference: (finite_difference_value - pushforward_value).abs(),
    };

    let report = Report {
        schema_version: "mantra.logdet-chart-curvature-spike/v1".into(),
        description: "Issue #146 round 1: raw 3rd/4th-order Q_i tensor magnitude, existing \
                       log-positive chart vs. a curvature-informed diagonal affine \
                       reparametrization, on the wide_carrier fixture.",
        fixture: "wide_carrier",
        fixed_effect_count: p,
        residual_parameter_count: r,
        eta_dim: truth_eta_hat.len(),
        points: vec![truth_result, perturbed_result],
        correctness_check,
    };

    let out_dir = Path::new("validation/logdet_chart_curvature_spike/reports");
    fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join("logdet_chart_curvature_spike.json");
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", out_path.display());

    Ok(())
}
