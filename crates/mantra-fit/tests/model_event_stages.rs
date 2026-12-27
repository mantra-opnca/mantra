//! Issue #308: the stages over draws, states and support points on a plan with model-triggered
//! events, against the model written out. A 10 mg bolus decays at `k = K exp(eta_k)`; the rule
//! adds 5 mg at `T = TRES exp(eta_t)`; the amount has a proportional error. Given the effects, a
//! record's density jumps where `T` crosses its time, which is what these stages were refused for.
//! Every marginal here is a Simpson rule on the pieces between the record times, where the
//! integrand is smooth.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::posterior_sampling::PosteriorTarget;
use mantra_fit::{
    evaluate_importance_sampling, fit_importance_em, fit_saem, fit_support_distribution, FitConfig,
    ImportanceEmPolicy, ImportanceSamplingPolicy, PopulationObjective, SaemPolicy,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_reference::agq::fd_gradient_hessian;
use mantra_types::math::{exp, ln, log_sum_exp};
use serde_json::{json, Value};

const TIMES: [f64; 7] = [1.0, 3.0, 5.0, 8.0, 10.0, 14.0, 20.0];
/// `[ln K, ln TRES, ln SIGMA, ln sd(eta_k), ln sd(eta_t)]` of the fixture.
fn truth() -> [f64; 5] {
    [ln(0.3), ln(6.0), ln(0.1), ln(0.3), ln(0.2)]
}

/// The fixture's package at `x`, its two effects independent; without `ETA_T` where `timed` is
/// false.
fn plan(x: &[f64], timed: bool) -> ExecutableModelPlan {
    let mut package: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/model_events/fixtures/rescue.model.json"
    ))
    .unwrap();
    let model = &mut package["scientific_model"];
    for (i, value) in x[..3].iter().enumerate() {
        model["parameters"][i]["value"] = json!(exp(*value));
    }
    let (k, t) = (exp(2.0 * x[3]), exp(2.0 * x[4]));
    let block = &mut model["random_effects"][0];
    if timed {
        block["covariance"] = json!([[k, 0.0], [0.0, t]]);
        block["structure"] = json!({"kind": "block_diagonal", "blocks": [["ETA_K"], ["ETA_T"]]});
    } else {
        block["effects"] = json!(["ETA_K"]);
        block["covariance"] = json!([[k]]);
        model["individual_parameters"][1]["expression"] = json!({"op": "fixed", "id": "TRES"});
    }
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn amount(k: f64, rescue: f64, t: f64) -> f64 {
    10.0 * exp(-k * t)
        + if t > rescue {
            5.0 * exp(-k * (t - rescue))
        } else {
            0.0
        }
}

/// `subjects` subjects drawn at the truth.
fn data(subjects: usize) -> (SegmentedPopulation, Vec<Vec<f64>>) {
    let mut state = 308_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut normal = || {
        (-2.0 * ln(uniform())).sqrt()
            * mantra_types::math::cos(2.0 * std::f64::consts::PI * uniform())
    };
    let x = truth();
    let (mut records, mut values) = (Vec::new(), Vec::new());
    for i in 0..subjects {
        let id = format!("{i:03}");
        let k = exp(x[0] + exp(x[3]) * normal());
        let rescue = exp(x[1] + exp(x[4]) * normal());
        records.push(
            json!({"subject": id, "time": 0.0, "order": 0, "source_row": records.len(),
            "kind": "dose", "administration": "iv", "amount": 10.0}),
        );
        let own: Vec<f64> = TIMES
            .iter()
            .map(|&t| amount(k, rescue, t) * (1.0 + exp(x[2]) * normal()))
            .collect();
        for (&time, value) in TIMES.iter().zip(&own) {
            records.push(json!({"subject": id, "time": time, "order": 1,
                "source_row": records.len(), "kind": "observation", "value": value}));
        }
        values.push(own);
    }
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/model_events/fixtures/rescue.events.json"
    ))
    .unwrap();
    document["records"] = json!(records);
    let events = load_event_document(&serde_json::to_vec(&document).unwrap()).unwrap();
    (compile_event_document(&events.document).unwrap(), values)
}

/// A subject's negative log-likelihood given its log rate and log rescue time.
fn data_nll(ln_k: f64, ln_t: f64, ln_sigma: f64, values: &[f64]) -> f64 {
    let (k, rescue) = (exp(ln_k), exp(ln_t));
    TIMES
        .iter()
        .zip(values)
        .map(|(&t, y)| {
            let f = amount(k, rescue, t);
            let sd = exp(ln_sigma) * f;
            let z = (y - f) / sd;
            0.5 * z * z + ln(sd) + 0.5 * ln(2.0 * std::f64::consts::PI)
        })
        .sum()
}

/// `ln int exp(f)` by Simpson's rule on each piece between `cuts`.
fn ln_integral(f: &dyn Fn(f64) -> f64, cuts: &[f64], panels: usize) -> f64 {
    let mut terms = Vec::new();
    for ends in cuts.windows(2) {
        let h = (ends[1] - ends[0]) / panels as f64;
        for i in 0..=panels {
            let weight = match i {
                0 => 1.0,
                i if i == panels => 1.0,
                i if i.is_multiple_of(2) => 2.0,
                _ => 4.0,
            };
            // A piece owns its open interior: its ends are read just inside.
            let inside = (ends[0] + i as f64 * h).clamp(ends[0] + 1e-12, ends[1] - 1e-12);
            terms.push(ln(weight * h / 3.0) + f(inside));
        }
    }
    log_sum_exp(&terms)
}

fn ln_normal(z: f64, ln_sd: f64) -> f64 {
    let scaled = z * exp(-ln_sd);
    -0.5 * scaled * scaled - ln_sd - 0.5 * ln(2.0 * std::f64::consts::PI)
}

/// A subject's marginal negative log-likelihood, over both effects.
fn marginal(x: &[f64], values: &[f64]) -> f64 {
    let half = 8.0 * exp(x[4]);
    let mut cuts = vec![x[1] - half];
    cuts.extend(
        TIMES
            .iter()
            .map(|t| ln(*t))
            .filter(|c| (c - x[1]).abs() < half),
    );
    cuts.push(x[1] + half);
    let given_time = |ln_t: f64| {
        let over_rate =
            |z: f64| ln_normal(z, 0.0) - data_nll(x[0] + exp(x[3]) * z, ln_t, x[2], values);
        ln_normal(ln_t - x[1], x[4]) + ln_integral(&over_rate, &[-7.0, 7.0], 160)
    };
    -ln_integral(&given_time, &cuts, 24)
}

fn chart(model: &ScientificModel) -> [f64; 5] {
    let value = |i: usize| ln(model.parameters[i].value);
    let variance = |i: usize| 0.5 * ln(model.random_effects[0].covariance[i][i]);
    [value(0), value(1), value(2), variance(0), variance(1)]
}

#[test]
fn the_importance_evaluation_is_the_marginal_by_quadrature() {
    let (population, values) = data(8);
    let config = FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingContinuous,
        importance_sampling: Some(ImportanceSamplingPolicy {
            draws: 4000,
            ..ImportanceSamplingPolicy::default()
        }),
        ..FitConfig::default()
    };
    let found = evaluate_importance_sampling(
        &plan(&truth(), true),
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let exact: f64 = values.iter().map(|v| marginal(&truth(), v)).sum();
    println!(
        "{} (se {}) against {exact}",
        found.objective, found.standard_error
    );
    assert!(found.standard_error < 0.2);
    assert!((found.objective - exact).abs() < 4.0 * found.standard_error + 1e-3);
}

/// The samplers' target at states on both sides of the jumps, which a step in `eta_t` crosses.
#[test]
fn a_samplers_target_is_the_written_out_density_across_the_jumps() {
    let (population, values) = data(6);
    let plan = plan(&truth(), true);
    let scalar = |id: &str| {
        json!({"kind": "scalar", "parameter": id, "measure": "chart", "chart": "log_positive",
            "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": 2.0}}})
    };
    let variance = |effect: &str| {
        json!({"kind": "inverse_wishart", "block": "IIV", "effects": [effect],
            "input": {"convention": "mode", "matrix": [[0.06]], "df": 6.0}})
    };
    let prior = serde_json::from_value(json!({
        "schema_version": "mantra.population-prior/v1alpha1",
        "factors": [scalar("K"), scalar("TRES"), scalar("SIGMA_PROP"),
            variance("ETA_K"), variance("ETA_T")]}))
    .unwrap();
    let policy = RuntimePolicy::default();
    let target = PosteriorTarget::new(&plan, &population, &policy, &prior, "nuts").unwrap();
    let dimension = target.population_dimension();
    let mut jumps = 0;
    let mut previous: Option<Vec<usize>> = None;
    for step in 0..12 {
        let mut state = target.start().unwrap();
        for (i, z) in state[dimension..].iter_mut().enumerate() {
            *z = if i % 2 == 0 {
                0.4
            } else {
                -2.0 + 0.37 * f64::from(step)
            };
        }
        let x = chart(&target.plan_at(&state).unwrap().model);
        let latent = |i: usize| {
            (
                x[0] + exp(x[3]) * state[dimension + 2 * i],
                x[1] + exp(x[4]) * state[dimension + 2 * i + 1],
            )
        };
        let exact: f64 = values
            .iter()
            .enumerate()
            .map(|(i, v)| data_nll(latent(i).0, latent(i).1, x[2], v))
            .sum();
        let found = target
            .potential_with_gradient(&state)
            .unwrap()
            .parts
            .likelihood;
        assert!(
            (found - exact).abs() < 1e-5 * exact.abs().max(1.0),
            "step {step}: {found} against {exact}"
        );
        let before: Vec<usize> = (0..values.len())
            .map(|i| TIMES.iter().filter(|t| ln(**t) < latent(i).1).count())
            .collect();
        jumps += usize::from(previous.is_some_and(|p| p != before));
        previous = Some(before);
    }
    assert!(jumps >= 2, "the states cross {jumps} jumps");
}

#[test]
fn a_support_distributions_likelihood_is_the_written_out_density() {
    let (population, values) = data(8);
    let config = FitConfig {
        population_objective: PopulationObjective::DiscreteMixingContinuous,
        support_distribution: Some(
            serde_json::from_value(json!({
                "box": {"lower": [-1.0, -0.8], "upper": [1.0, 0.8]}, "initial_points": 64}))
            .unwrap(),
        ),
        ..FitConfig::default()
    };
    let found = fit_support_distribution(
        &plan(&truth(), true),
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let x = chart(&found.model);
    for (subject, values) in found.subjects.iter().zip(&values) {
        let terms: Vec<f64> = found
            .support
            .iter()
            .map(|s| ln(s.weight) - data_nll(x[0] + s.eta[0], x[1] + s.eta[1], x[2], values))
            .collect();
        let exact = log_sum_exp(&terms);
        assert!(
            (subject.log_density - exact).abs() < 1e-4 * exact.abs().max(1.0),
            "{} against {exact}",
            subject.log_density
        );
    }
}

/// Why a rescue time with no effect of its own is refused: at a fixed latent rate, the average of
/// the likelihood's derivative in `ln TRES` is not the marginal's. With the effect, the same
/// derivative is the mean of `(ln T - ln TRES) / omega^2`, which has no jump, and is.
#[test]
fn fishers_identity_fails_for_a_parameter_that_moves_a_jump() {
    let (_, values) = data(1);
    let (mut x, values) = (truth(), &values[0]);
    // Scored with a wide residual error, so that the rescue time may fall on either side of an
    // observation; at the truth's error this subject's lies between two, where nothing jumps.
    x[2] = ln(0.3);
    // The rescue time enters as TRES exp(eta_t) with eta_t the latent variable.
    let cuts_at = |ln_tres: f64| -> Vec<f64> {
        let mut cuts = vec![-1.6];
        cuts.extend(
            TIMES
                .iter()
                .map(|t| ln(*t) - ln_tres)
                .filter(|c| c.abs() < 1.6),
        );
        cuts.push(1.6);
        cuts
    };
    let joint =
        |eta: f64, ln_tres: f64| ln_normal(eta, x[4]) - data_nll(x[0], ln_tres + eta, x[2], values);
    let ln_marginal =
        |ln_tres: f64| ln_integral(&|eta| joint(eta, ln_tres), &cuts_at(ln_tres), 400);
    let h = 1e-5;
    let score = (ln_marginal(x[1] + h) - ln_marginal(x[1] - h)) / (2.0 * h);
    let average = |f: &dyn Fn(f64) -> f64| {
        // A shift keeps the integrand positive, so that the log rule applies.
        let shift = 1e6;
        let all = ln_integral(
            &|eta| joint(eta, x[1]) + ln(f(eta) + shift),
            &cuts_at(x[1]),
            400,
        );
        exp(all - ln_marginal(x[1])) - shift
    };
    let pathwise = average(&|eta| {
        let inside = |d: f64| -data_nll(x[0], x[1] + eta + d, x[2], values);
        // The derivative within the piece, taken away from its ends.
        let side = if TIMES
            .iter()
            .any(|t| (ln(*t) - x[1] - eta - 1e-6).abs() < 1e-6)
        {
            -1e-6
        } else {
            1e-6
        };
        (inside(side) - inside(0.0)) / side
    });
    let centered = average(&|eta| eta * exp(-2.0 * x[4]));
    println!("score {score}, pathwise {pathwise}, mu-referenced {centered}");
    assert!((centered - score).abs() < 1e-3 * (1.0 + score.abs()));
    assert!(
        (pathwise - score).abs() > 0.05,
        "{pathwise} against {score}"
    );
}

fn saem(policy: SaemPolicy) -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::StochasticApproximationEm,
        saem: Some(policy),
        ..FitConfig::default()
    }
}

fn importance_em() -> FitConfig {
    FitConfig {
        population_objective: PopulationObjective::ImportanceSamplingEm,
        importance_em: Some(ImportanceEmPolicy::default()),
        ..FitConfig::default()
    }
}

#[test]
fn an_em_stage_refuses_a_parameter_that_moves_a_jump() {
    let (population, _) = data(6);
    let plan = plan(&truth(), false);
    let policy = RuntimePolicy::default();
    let errors = [
        fit_saem(&plan, &population, &policy, &saem(SaemPolicy::default())).err(),
        fit_importance_em(&plan, &population, &policy, &importance_em()).err(),
    ];
    for error in errors {
        let error = error.unwrap().to_string();
        assert!(error.contains("no exact step for TRES"), "{error}");
        assert!(error.contains("mu-referenced"), "{error}");
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_em_stages_reach_the_exact_estimate_where_every_parameter_is_mu_referenced() {
    let (population, values) = data(48);
    let objective = |x: &[f64]| -> f64 { values.iter().map(|v| marginal(x, v)).sum() };
    let mut x = truth().to_vec();
    let mut decrement = f64::INFINITY;
    for _ in 0..30 {
        let (gradient, hessian) = fd_gradient_hessian(&objective, &x, 1e-3);
        let factor = mantra_model::cholesky(&hessian).unwrap();
        let step = mantra_engine::solve_cholesky(&factor, &gradient).unwrap();
        decrement = 0.5 * gradient.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>();
        if decrement < 1e-7 {
            break;
        }
        let longest = step.iter().fold(1.0_f64, |m, s| m.max(4.0 * s.abs()));
        for (x, s) in x.iter_mut().zip(&step) {
            *x -= s / longest;
        }
    }
    assert!(decrement < 1e-5, "the reference ended at {decrement}");
    let hessian = fd_gradient_hessian(&objective, &x, 1e-3).1;
    let factor = mantra_model::cholesky(&hessian).unwrap();
    let errors: Vec<f64> = (0..5)
        .map(|i| {
            let unit: Vec<f64> = (0..5).map(|j| f64::from(u8::from(i == j))).collect();
            mantra_engine::solve_cholesky(&factor, &unit).unwrap()[i].sqrt()
        })
        .collect();
    let moved: Vec<f64> = truth()
        .iter()
        .zip([0.2, -0.15, 0.4, 0.3, 0.3])
        .map(|(x, d)| x + d)
        .collect();
    let start = plan(&moved, true);
    let check = |stage: &str, model: &ScientificModel| {
        let distances: Vec<f64> = chart(model)
            .iter()
            .zip(&x)
            .zip(&errors)
            .map(|((found, exact), se)| (found - exact) / se)
            .collect();
        let rms = (distances.iter().map(|d| d * d).sum::<f64>() / 5.0).sqrt();
        println!("{stage}: rms {rms:.3} of {distances:.3?}");
        assert!(rms < 0.35, "{stage}: rms {rms:.3} of {distances:.3?}");
    };
    let policy = RuntimePolicy::default();
    let found = fit_saem(
        &start,
        &population,
        &policy,
        &saem(SaemPolicy {
            seed: 1,
            chains: 2,
            adaptation_iterations: 30,
            burn_in_iterations: 60,
            accumulation_iterations: 80,
            retained_iterations: 80,
            ..SaemPolicy::default()
        }),
    )
    .unwrap();
    check("SAEM", &found.model);
    let found = fit_importance_em(&start, &population, &policy, &importance_em()).unwrap();
    check("importance EM", &found.model);
}
