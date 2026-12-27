//! Issue #308: a trajectory-driven time-to-event endpoint (issue #387) under the stages that
//! refused one, against the model written out. The amount is `D exp(-k t)` with `k = K exp(eta)`,
//! the hazard `H0 + B A`, so the cumulative hazard is `H0 t + B D (1 - exp(-k t)) / k`; an event at
//! `T` scores `H(T) - ln h(T)`, a subject without one by the end of follow-up `H(F)`. Each
//! subject's marginal is the fixed Simpson rule of `support/record_families.rs`.

#[path = "support/record_families.rs"]
mod record_families;
#[path = "support/trajectory_hazard.rs"]
mod trajectory_hazard;

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_fit::{
    fit_importance_em, fit_saem, FitConfig, ImportanceEmPolicy, PopulationObjective, SaemPolicy,
};
use mantra_model::{RuntimePolicy, ScientificModel};
use mantra_reference::agq::fd_gradient_hessian;
use mantra_types::math::{exp, ln};
use record_families::{invert, shifted_expectation};
use serde_json::json;
use trajectory_hazard as hazard;

/// `[ln K, ln H0, ln B, ln PROP, ln sd(ETA_K)]`.
fn chart(model: &ScientificModel) -> Vec<f64> {
    let mut x: Vec<f64> = ["K", "H0", "B", "PROP"]
        .iter()
        .map(|id| ln(hazard::estimate(model, id)))
        .collect();
    x.push(0.5 * ln(model.random_effects[0].covariance[0][0]));
    x
}

struct Records {
    amounts: Vec<(f64, f64)>,
    end: f64,
    event: bool,
}

fn records(population: &SegmentedPopulation) -> Vec<Records> {
    population
        .subjects
        .iter()
        .map(|subject| {
            let mut own = Records {
                amounts: Vec::new(),
                end: f64::NAN,
                event: false,
            };
            for record in &subject.events {
                let is_event = record.endpoint.as_ref().is_some_and(|e| e.0 == "EVENT");
                match record.event {
                    EventKind::Observation { .. } if is_event => {
                        (own.end, own.event) = (record.time, true)
                    }
                    EventKind::CensoredObservation { .. } => own.end = record.time,
                    EventKind::Observation { value } => own.amounts.push((record.time, value)),
                    _ => {}
                }
            }
            assert!(own.end.is_finite());
            own
        })
        .collect()
}

/// One subject's negative log-likelihood given its effect, every constant kept.
fn data_nll(x: &[f64], own: &Records, eta: f64) -> f64 {
    let (k, h0, b, prop) = (exp(x[0] + eta), exp(x[1]), exp(x[2]), exp(x[3]));
    let amount = |t: f64| hazard::DOSE * exp(-k * t);
    let normal: f64 = own
        .amounts
        .iter()
        .map(|&(t, y)| {
            let sd = prop * amount(t);
            let z = (y - amount(t)) / sd;
            0.5 * z * z + ln(sd) + 0.5 * ln(2.0 * std::f64::consts::PI)
        })
        .sum();
    let cumulative = h0 * own.end + b * (hazard::DOSE - amount(own.end)) / k;
    normal + cumulative
        - if own.event {
            ln(h0 + b * amount(own.end))
        } else {
            0.0
        }
}

/// Tolerances at which the solve agrees with the closed form to the comparison's digits.
fn policy() -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.rtol = 1e-10;
    policy.generic_ode_solver.tolerances.atol = 1e-12;
    policy
}

#[test]
fn a_samplers_target_holds_the_written_out_density() {
    let plan = hazard::plan(true);
    let population = hazard::simulated(&plan, 8, 308);
    let own = records(&population);
    assert!(own.iter().any(|r| r.event) && own.iter().any(|r| !r.event));
    let mut factors: Vec<_> = hazard::TRUTH
        .iter()
        .map(|(id, value)| {
            json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": "log_positive",
                "family": {"kind": "normal", "mean": ln(*value), "dispersion": {"sd": 0.5}}})
        })
        .collect();
    factors.push(
        json!({"kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_K"],
        "input": {"convention": "mode", "matrix": [[0.1]], "df": 6.0}}),
    );
    let prior = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1", "factors": factors}))
    .unwrap();
    let policy = policy();
    let target = PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
    let dimension = target.population_dimension();
    let likelihood = |state: &[f64]| target.potential_with_gradient(state).unwrap();
    // The production term may drop a constant; it is the same at every state.
    let gap = |state: &[f64]| {
        let x = chart(&target.plan_at(state).unwrap().model);
        let exact: f64 = own
            .iter()
            .enumerate()
            .map(|(i, r)| data_nll(&x, r, exp(x[4]) * state[dimension + i]))
            .sum();
        likelihood(state).parts.likelihood - exact
    };
    let start = target.start().unwrap();
    let constant = gap(&start);
    let mut state = start;
    for (i, x) in state.iter_mut().enumerate() {
        *x += 0.2 * mantra_types::math::sin(0.9 * i as f64 + 0.3);
    }
    assert!(
        (gap(&state) - constant).abs() < 1e-6,
        "{}",
        gap(&state) - constant
    );
    let found = likelihood(&state);
    for (i, gradient) in found.gradient.iter().enumerate() {
        let at = |delta: f64| {
            let mut moved = state.clone();
            moved[i] += delta;
            target.potential(&moved).unwrap().total()
        };
        let difference = (at(1e-4) - at(-1e-4)) / 2e-4;
        assert!(
            (gradient - difference).abs() < 1e-4 * (1.0 + gradient.abs()),
            "coordinate {i}: {gradient} against {difference}"
        );
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_draw_stages_reach_the_exact_estimate() {
    let truth = hazard::plan(true);
    let population = hazard::simulated(&truth, 80, 308);
    let own = records(&population);
    let objective = |x: &[f64]| -> f64 {
        own.iter()
            .map(|r| {
                let (baseline, mass) =
                    shifted_expectation(&|eta| data_nll(x, r, eta), exp(x[4]), &|_| 1.0);
                baseline - ln(mass)
            })
            .sum()
    };
    // Damped Newton from the truth on the marginal's central differences.
    let mut x = chart(&truth.model);
    let mut decrement = f64::INFINITY;
    for _ in 0..60 {
        let (gradient, hessian) = fd_gradient_hessian(&objective, &x, 1e-4);
        let step: Vec<f64> = invert(&hessian)
            .iter()
            .map(|row| -row.iter().zip(&gradient).map(|(h, g)| h * g).sum::<f64>())
            .collect();
        decrement = -0.5 * gradient.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>();
        if (0.0..1e-9).contains(&decrement) {
            break;
        }
        let longest = step.iter().fold(1.0_f64, |m, s| m.max(2.0 * s.abs()));
        for (x, s) in x.iter_mut().zip(&step) {
            *x += s / longest;
        }
    }
    assert!(
        (0.0..1e-6).contains(&decrement),
        "the reference ended at {decrement}"
    );
    let covariance = invert(&fd_gradient_hessian(&objective, &x, 1e-4).1);
    let start = hazard::perturbed(&truth);
    let check = |stage: &str, model: &ScientificModel| {
        let distances: Vec<f64> = chart(model)
            .iter()
            .zip(&x)
            .enumerate()
            .map(|(i, (found, exact))| (found - exact) / covariance[i][i].sqrt())
            .collect();
        let rms = (distances.iter().map(|d| d * d).sum::<f64>() / distances.len() as f64).sqrt();
        println!("{stage}: rms {rms:.3} of {distances:.3?}");
        assert!(rms < 0.35, "{stage}: rms {rms:.3} of {distances:.3?}");
    };
    let policy = RuntimePolicy::default();
    let saem = fit_saem(
        &start,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::StochasticApproximationEm,
            saem: Some(SaemPolicy {
                seed: 1,
                chains: 2,
                adaptation_iterations: 30,
                burn_in_iterations: 60,
                accumulation_iterations: 80,
                retained_iterations: 80,
                ..SaemPolicy::default()
            }),
            ..FitConfig::default()
        },
    )
    .unwrap();
    check("SAEM", &saem.model);
    let importance = fit_importance_em(
        &start,
        &population,
        &policy,
        &FitConfig {
            population_objective: PopulationObjective::ImportanceSamplingEm,
            importance_em: Some(ImportanceEmPolicy::default()),
            ..FitConfig::default()
        },
    )
    .unwrap();
    assert!(importance.failures.is_empty());
    check("importance EM", &importance.model);
}
