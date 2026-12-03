//! MANTRA side of the issue #23 fixed-point comparison against FeRx.
//!
//! `ferx_fixed_point MODEL EVENTS [ETA]` evaluates the model at the parameters declared in MODEL
//! (the runner writes the comparison point into the model package; no fitting happens) and prints
//! one JSON document: per subject the conditional negative log density `Q_i`, its exact score and
//! Hessian in `eta` at the requested `eta` (`zero`, the default, or `mode`), the conditional mode
//! and its Laplace term, plus the population `LaplaceContinuous` objective, the exact
//! implicit-adjoint gradient and the observed negative Hessian of that objective.
//!
//! A model with an occasion-level block takes the occasion-aware path: the latent vector is
//! `[eta; kappa per occasion]` and `eta` in the output is that latent vector. The population gradient is the
//! occasion closure's (`population_occasion_laplace_nll_closure`: exact conditional term plus the declared
//! central-finite-difference log-determinant candidate, labelled `gradient_source`), and the Hessian of the
//! objective is a central finite difference of that gradient along each chart coordinate
//! (`hessian_source = central_fd_of_occasion_gradient`): `mantra-information` has no analytic observed Hessian for
//! an occasion model, so the label says what it is.
//!
//! Run with: `cargo run --release -p mantra-api --example ferx_fixed_point -- MODEL EVENTS [zero|mode]`

use std::fs;

use mantra_data::compile_event_document;
use mantra_data::load_event_document;
use mantra_engine::covariates::resolve_subject_covariates;
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_joint_gradient_hessian,
    evaluate_subject_occasion_aware_laplace_detailed,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::{
    conditional_nll_gradient_hessian, evaluate_population, evaluate_population_with_approximation,
};
use mantra_information::{
    occasion_model_at_theta, occasion_theta_coordinates, population_agq_nll_gradient_cached,
    population_laplace_nll_implicit_adjoint_gradient, population_observed_hessian,
    population_occasion_laplace_nll_closure, LogdetGradientCandidate, OccasionClosureSettings,
};
use mantra_model::{
    load_model_package, AgqSpec, GenericOdeSolverMethod, GenericOdeSolverPolicy, GridFactor,
    MarginalApproximation, RuntimePolicy,
};
use serde_json::json;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: ferx_fixed_point MODEL EVENTS [zero|mode]"
    );
    let started = std::time::Instant::now();
    let eta_at = args.get(2).map_or("zero", String::as_str);
    assert!(
        matches!(eta_at, "zero" | "mode"),
        "eta must be zero or mode"
    );

    let model_bytes = fs::read(&args[0]).expect("read model");
    let plan = load_model_package(&model_bytes)
        .expect("load model package")
        .package
        .compile()
        .expect("compile model package");
    let events_bytes = fs::read(&args[1]).expect("read events");
    let document = load_event_document(&events_bytes)
        .expect("load events")
        .document;
    let population = compile_event_document(&document).expect("compile events");
    let setup_seconds = started.elapsed().as_secs_f64();

    let mut policy = RuntimePolicy::default();
    // MANTRA_ODE_SOLVER=bdf|tsit45|esdirk34|rodas4|rodas4_jet applies one stepper at every derivative order;
    // MANTRA_ODE_SOLVER_{VALUE_ONLY,FIRST_ORDER,SECOND_ORDER,HIGHER_ORDER} then override a single order (issue #251).
    let parse_method = |name: &str| match name {
        "bdf" => GenericOdeSolverMethod::Bdf,
        "tsit45" => GenericOdeSolverMethod::Tsit45,
        "esdirk34" => GenericOdeSolverMethod::Esdirk34,
        "rodas4" => GenericOdeSolverMethod::Rodas4,
        "rodas4_jet" => GenericOdeSolverMethod::Rodas4Jet,
        other => panic!("unknown stepper {other}"),
    };
    if let Ok(name) = std::env::var("MANTRA_ODE_SOLVER") {
        let method = parse_method(&name);
        policy.generic_ode_solver = GenericOdeSolverPolicy {
            value_only: method,
            first_order: method,
            second_order: method,
            higher_order: method,
            ..GenericOdeSolverPolicy::default()
        };
    }
    for (variable, target) in [
        (
            "MANTRA_ODE_SOLVER_VALUE_ONLY",
            &mut policy.generic_ode_solver.value_only,
        ),
        (
            "MANTRA_ODE_SOLVER_FIRST_ORDER",
            &mut policy.generic_ode_solver.first_order,
        ),
        (
            "MANTRA_ODE_SOLVER_SECOND_ORDER",
            &mut policy.generic_ode_solver.second_order,
        ),
        (
            "MANTRA_ODE_SOLVER_HIGHER_ORDER",
            &mut policy.generic_ode_solver.higher_order,
        ),
    ] {
        if let Ok(name) = std::env::var(variable) {
            *target = parse_method(&name);
        }
    }
    // MANTRA_ETA_TOLERANCE overrides the conditional-mode gradient tolerance (a diagnostic for the occasion population gradient).
    if let Ok(text) = std::env::var("MANTRA_ETA_TOLERANCE") {
        policy.eta_tolerance = text.parse().expect("MANTRA_ETA_TOLERANCE must be a number");
    }
    // MANTRA_ODE_RTOL / MANTRA_ODE_ATOL / MANTRA_ODE_DERIV_ATOL_FACTOR override the generic_ode integrator tolerances (issues #251, #256).
    for (variable, target) in [
        (
            "MANTRA_ODE_RTOL",
            &mut policy.generic_ode_solver.tolerances.rtol,
        ),
        (
            "MANTRA_ODE_ATOL",
            &mut policy.generic_ode_solver.tolerances.atol,
        ),
        (
            "MANTRA_ODE_DERIV_ATOL_FACTOR",
            &mut policy.generic_ode_solver.tolerances.deriv_atol_factor,
        ),
    ] {
        if let Ok(text) = std::env::var(variable) {
            *target = text
                .parse()
                .unwrap_or_else(|_| panic!("{variable} must be a number"));
        }
    }
    // The cross-validation compares FeRx's integrator with MANTRA's, so a FeRx case that MANTRA
    // proves affine in its state (warfarin_ode, issue #139) is integrated here too.
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;
    policy
        .generic_ode_solver
        .tolerances
        .validate()
        .expect("generic_ode tolerances");
    if let Some(block) = plan.occasion_block.as_ref() {
        let mut subjects = Vec::new();
        let mut objective = 0.0;
        let mut ordered: Vec<_> = population.subjects.iter().collect();
        ordered.sort_by(|a, b| a.subject.cmp(&b.subject));
        for subject in ordered {
            let schedule =
                build_subject_schedule(block.observed_rule("this example").unwrap(), subject)
                    .expect("occasion schedule");
            let detailed = evaluate_subject_occasion_aware_laplace_detailed(
                &plan,
                subject,
                &schedule,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                None,
            )
            .expect("occasion-aware Laplace");
            let mode = detailed.result.mode.clone();
            let latent = if eta_at == "mode" {
                mode.clone()
            } else {
                vec![0.0; mode.len()]
            };
            let (q, joint_score, joint_hessian) =
                conditional_nll_occasion_aware_joint_gradient_hessian(
                    &plan,
                    subject,
                    &schedule,
                    &latent,
                    policy.generic_ode_solver,
                )
                .expect("occasion-aware conditional nll gradient hessian");
            // The carrier is over [fixed_log; residual_log; eta; kappa...]; the latent block is the trailing
            // `latent.len()` coordinates and is algebraically the latent-only carrier (the engine pins this).
            let offset = joint_score.len() - latent.len();
            let score: Vec<f64> = joint_score[offset..].to_vec();
            let hessian: Vec<Vec<f64>> = joint_hessian[offset..]
                .iter()
                .map(|row| row[offset..].to_vec())
                .collect();
            objective += detailed.result.laplace_nll;
            subjects.push(json!({
                "subject": subject.subject,
                "n_records": subject.events.len(),
                "occasion_groups": schedule.group_count(),
                "eta": latent, "q": q, "score": score, "hessian": hessian,
                "mode": {
                    "eta": mode, "q": detailed.result.conditional_nll,
                    "laplace_nll": detailed.result.laplace_nll,
                    "log_det_hessian": detailed.result.hessian_log_determinant,
                    "iterations": detailed.result.iterations, "converged": detailed.result.converged,
                    "gradient_norm": detailed.result.gradient_norm,
                },
            }));
        }
        // Population gradient and Hessian of the occasion-aware objective in the occasion closure's chart
        // (`[fixed; residual; omega_log_cholesky; pi_log_cholesky]`).
        // Opt-in (`FERX_POPULATION_DERIVATIVES=1`): the finite-difference Hessian is ~2 x (coordinates) occasion closures, which a
        // plain re-score of the objective does not need.
        let logdet_step: f64 = std::env::var("MANTRA_LOGDET_FD_STEP")
            .ok()
            .map_or(1e-4, |v| {
                v.parse().expect("MANTRA_LOGDET_FD_STEP must be a number")
            });
        // MANTRA_LOGDET_CANDIDATE=resolve selects the re-solved-mode finite difference (the noise-limited
        // comparison arm of issue #257); the default is the linearized-mode difference.
        let logdet_gradient = match std::env::var("MANTRA_LOGDET_CANDIDATE").as_deref() {
            Ok("resolve") => LogdetGradientCandidate::CentralFiniteDifference { step: logdet_step },
            Ok("linearized") | Err(_) => {
                LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step: logdet_step }
            }
            Ok(other) => {
                panic!("MANTRA_LOGDET_CANDIDATE must be resolve or linearized, got {other}")
            }
        };
        let settings = OccasionClosureSettings { logdet_gradient };
        let closure = if std::env::var("FERX_POPULATION_DERIVATIVES").is_ok() {
            population_occasion_laplace_nll_closure(&plan, &population, &policy, &settings, None)
        } else {
            Err(mantra_types::MantraError::Unsupported(
                "occasion population derivatives are computed only when FERX_POPULATION_DERIVATIVES is set".into(),
            ))
        };
        let (population_gradient, observed_hessian) = match closure {
            Ok(c) => {
                let names = c.gradient.gradient.parameters.clone();
                let chart = c.gradient.gradient.chart.clone();
                let theta0 = occasion_theta_coordinates(&plan).expect("occasion theta coordinates");
                let n = theta0.len();
                assert_eq!(
                    n,
                    names.len(),
                    "chart coordinates and gradient parameters must align"
                );
                let step = 1e-3;
                let gradient_at = |j: usize, delta: f64| -> Vec<f64> {
                    let mut theta = theta0.clone();
                    theta[j] += delta;
                    let shifted =
                        occasion_model_at_theta(&plan, &theta).expect("shift occasion model");
                    population_occasion_laplace_nll_closure(
                        &shifted,
                        &population,
                        &policy,
                        &settings,
                        None,
                    )
                    .expect("occasion closure at shifted theta")
                    .gradient
                    .gradient
                    .values
                };
                // `columns[j][i] = d gradient_i / d theta_j`; the Hessian is its symmetrized transpose-average.
                let columns: Vec<Vec<f64>> = (0..n)
                    .map(|j| {
                        let (plus, minus) = (gradient_at(j, step), gradient_at(j, -step));
                        plus.iter()
                            .zip(&minus)
                            .map(|(p, m)| (p - m) / (2.0 * step))
                            .collect()
                    })
                    .collect();
                let hessian: Vec<Vec<f64>> = (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| 0.5 * (columns[j][i] + columns[i][j]))
                            .collect()
                    })
                    .collect();
                (
                    json!({
                        "evaluated_subjects": c.subjects.len(),
                        "unconverged_subjects": c.unconverged_subjects,
                        "gradient_source": "occasion closure: exact conditional term + central finite-difference log-determinant (step 1e-4)",
                        "gradient": c.gradient,
                    }),
                    json!({
                        "chart": chart, "parameters": names, "values": hessian,
                        "kind": "population_observed_hessian",
                        "hessian_source": "central_fd_of_occasion_gradient",
                        "fd_step": step,
                        "expectation": "none - observed Hessian of the occasion-aware joint-Laplace objective at the realized data",
                    }),
                )
            }
            Err(e) => {
                let reason = json!({"value": null, "unavailable_reason": e.to_string()});
                (reason.clone(), reason)
            }
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "tool": "mantra",
                "objective_id": "laplace_exact_hessian_n1",
                "objective_name": "occasion_aware_joint_laplace",
                "objective": objective,
                "subjects": subjects,
                "population_gradient": population_gradient,
                "observed_negative_hessian": observed_hessian,
            }))
            .unwrap()
        );
        return;
    }
    // `FERX_TIMING=1`: in-process cost of the pieces the issue #23 efficiency section separates. Setup is model load + compile + event
    // compile; the first population objective call is the cold one (it builds the lazily created per-thread slot plans, caches, ...), the next
    // three are warm; the gradient is the exact implicit-adjoint one and the Hessian the observed one (both after the objective is warm).
    // `FERX_TIMING=objective` times only the objective calls (the same work as FeRx's `ferx_timing`, so the process-level wall, CPU and RSS compare);
    // any other value also times the gradient and the observed Hessian. Both modes print the timing and exit.
    let timing_mode = std::env::var("FERX_TIMING").ok();
    let timing = if let Some(mode) = timing_mode.as_deref() {
        let clock = |f: &mut dyn FnMut()| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64()
        };
        let mut objective = || {
            evaluate_population(&plan, &population, &policy).expect("timed objective");
        };
        let cold = clock(&mut objective);
        let warm: Vec<f64> = (0..3).map(|_| clock(&mut objective)).collect();
        let derivatives = mode != "objective";
        let gradient = derivatives.then(|| {
            clock(&mut || {
                let _ =
                    population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy);
            })
        });
        let hessian = derivatives.then(|| {
            clock(&mut || {
                let _ = population_observed_hessian(&plan, &population, &policy, 1e-4);
            })
        });
        json!({"setup_seconds": setup_seconds, "objective_cold_seconds": cold, "objective_warm_seconds": warm,
               "gradient_seconds": gradient, "observed_hessian_seconds": hessian,
               "note": "objective = conditional modes of every subject + Laplace log-determinants, one thread per RAYON_NUM_THREADS"})
    } else {
        serde_json::Value::Null
    };
    if timing_mode.is_some() {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"tool": "mantra", "timing": timing})).unwrap()
        );
        return;
    }
    let evaluation = evaluate_population(&plan, &population, &policy).expect("evaluate population");
    let mut subjects = Vec::new();
    for (subject, evaluated) in population.subjects.iter().zip(&evaluation.subjects) {
        let eta: Vec<f64> = if eta_at == "mode" {
            evaluated.eta.clone()
        } else {
            vec![0.0; evaluated.eta.len()]
        };
        // Time-invariant covariates resolve per subject, as in `evaluate_population`.
        let subject_plan = plan
            .with_covariates(&resolve_subject_covariates(subject))
            .expect("bind subject covariates");
        let (q, score, hessian) = conditional_nll_gradient_hessian(
            &subject_plan,
            subject,
            &eta,
            policy.generic_ode_solver,
        )
        .expect("conditional nll gradient hessian");
        subjects.push(json!({
            "subject": evaluated.subject,
            "n_records": subject.events.len(),
            "eta": eta, "q": q, "score": score, "hessian": hessian,
            "mode": {
                "eta": evaluated.eta, "q": evaluated.conditional_nll,
                "laplace_nll": evaluated.laplace_nll,
                "log_det_hessian": evaluated.hessian_log_determinant,
                "iterations": evaluated.iterations, "converged": evaluated.converged,
                "gradient_norm": evaluated.gradient_norm,
            },
        }));
    }
    // Issue #252: `MANTRA_AGQ_NODES=1,3,5,9` also scores the same point under the adaptive
    // Gauss-Hermite objective at each node count (`1` is the Laplace term itself), so the FeRx
    // `n_agq` ladder has a MANTRA counterpart at the identical parameters and conditional modes.
    // `MANTRA_AGQ_GRID_FACTOR=inverse_transpose_cholesky` scores the ladder on the FeRx orientation
    // (`L_H^-T`) instead of the default lower Cholesky factor of `H^-1`.
    let grid_factor = match std::env::var("MANTRA_AGQ_GRID_FACTOR").ok().as_deref() {
        None | Some("") | Some("lower_cholesky_of_inverse") => GridFactor::LowerCholeskyOfInverse,
        Some("inverse_transpose_cholesky") => GridFactor::InverseTransposeCholesky,
        Some(other) => panic!("unknown MANTRA_AGQ_GRID_FACTOR {other}"),
    };
    let agq = std::env::var("MANTRA_AGQ_NODES").ok().map(|list| {
        list.split(',')
            .map(|text| {
                let nodes: usize = text.trim().parse().expect("MANTRA_AGQ_NODES is a comma list of integers");
                let started = std::time::Instant::now();
                let spec = AgqSpec::new(nodes, grid_factor);
                let approximation = MarginalApproximation::from_spec(spec).expect("node count");
                match evaluate_population_with_approximation(
                    &plan, &population, &policy, approximation, None, None,
                ) {
                    Ok(evaluated) => {
                        let gradient = (nodes >= 2).then(|| {
                            population_agq_nll_gradient_cached(&plan, &population, &policy, spec, None)
                                .map(|g| json!({"parameters": g.gradient.gradient.parameters, "values": g.gradient.gradient.values}))
                                .map_err(|e| e.to_string())
                        });
                        json!({
                            "nodes_per_dimension": nodes,
                            "grid_factor": grid_factor.name(),
                            "objective_name": evaluated.objective_name,
                            "objective": evaluated.objective,
                            "evaluated_subjects": evaluated.evaluated_subjects,
                            "failed_subjects": evaluated.failed_subjects,
                            "nodes_per_subject": evaluated.marginal_approximation.as_ref().map(|d| d.nodes_per_subject),
                            "seconds": started.elapsed().as_secs_f64(),
                            "subjects": evaluated.subjects.iter().map(|subject| json!({
                                "subject": subject.subject,
                                "nll": subject.laplace_nll,
                                "laplace_nll": subject.quadrature.as_ref().map_or(subject.laplace_nll, |q| q.laplace_nll),
                                "log_marginal_gain": subject.quadrature.as_ref().map(|q| q.log_marginal_gain),
                                "effective_nodes": subject.quadrature.as_ref().map(|q| q.effective_nodes),
                                "outer_shell_mass": subject.quadrature.as_ref().and_then(|q| q.outer_shell_mass),
                            })).collect::<Vec<_>>(),
                            "gradient": gradient.map(|r| match r { Ok(v) => v, Err(e) => json!({"unavailable_reason": e}) }),
                        })
                    }
                    Err(error) => json!({"nodes_per_dimension": nodes, "error": error.to_string()}),
                }
            })
            .collect::<Vec<_>>()
    });
    // Issue #222: the three named lower-Laplace objectives at the same point, each subject's term
    // and the total, or the refusal by name (censored records, occasion-level plans).
    let lower_laplace = {
        use mantra_information::linearization::LinearizationPoint;
        let law = |point: LinearizationPoint| {
            match mantra_information::first_order_gaussian_evaluation(
                &plan,
                &population,
                point,
                mantra_information::FirstOrderInformationVariant::Full,
                mantra_information::FirstOrderWant::Value,
                &policy,
            ) {
                Ok(evaluation) if evaluation.is_complete() => json!({
                    "objective": evaluation.value,
                    "subjects": evaluation.subjects.iter().map(|s| json!({"subject": s.subject, "value": s.value})).collect::<Vec<_>>(),
                }),
                Ok(evaluation) => {
                    json!({"error": evaluation.failures.iter().map(|f| f.message.clone()).collect::<Vec<_>>().join("; ")})
                }
                Err(error) => json!({"error": error.to_string()}),
            }
        };
        let expected = match evaluate_population_with_approximation(
            &plan,
            &population,
            &mantra_model::RuntimePolicy {
                capture_subject_failures: true,
                ..policy.clone()
            },
            MarginalApproximation::LaplaceExpectedCurvatureContinuous,
            None,
            None,
        ) {
            Ok(evaluation) if evaluation.failures.is_empty() => json!({
                "objective": evaluation.objective,
                "subjects": evaluation.subjects.iter().map(|s| json!({"subject": s.subject, "value": s.laplace_nll})).collect::<Vec<_>>(),
            }),
            Ok(evaluation) => {
                json!({"error": evaluation.failures.iter().map(|f| f.message.clone()).collect::<Vec<_>>().join("; ")})
            }
            Err(error) => json!({"error": error.to_string()}),
        };
        json!({
            "first_order_gaussian": law(LinearizationPoint::Zero),
            "first_order_conditional_gaussian": law(LinearizationPoint::ConditionalMode),
            "expected_curvature": expected,
        })
    };
    let gradient = population_laplace_nll_implicit_adjoint_gradient(&plan, &population, &policy)
        .map(|g| serde_json::to_value(g).unwrap())
        .map_err(|e| e.to_string());
    let observed = population_observed_hessian(&plan, &population, &policy, 1e-4)
        .map(|h| serde_json::to_value(h).unwrap())
        .map_err(|e| e.to_string());
    let unavailable = |r: std::result::Result<serde_json::Value, String>| match r {
        Ok(v) => v,
        Err(reason) => json!({"value": null, "unavailable_reason": reason}),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "tool": "mantra",
            "objective_id": "laplace_exact_hessian_n1",
            "objective_name": evaluation.objective_name,
            "objective": evaluation.objective,
            "subjects": subjects,
            "population_gradient": unavailable(gradient),
            "observed_negative_hessian": unavailable(observed),
            "agq": agq,
            "lower_laplace": lower_laplace,
            "timing": timing,
        }))
        .unwrap()
    );
}
