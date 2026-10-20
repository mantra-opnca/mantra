//! Issue #97: parameter recovery through the default `Rtr` for models whose expressions read the
//! covariance (`omega`) and a residual scale (`sigma`).
//!
//! This is the primary evidence for the leaves' derivatives. Everything else — finite differences
//! of the Laplace gradient and Hessian, the reference agreement, the derivative tensors by order —
//! checks that the arithmetic is right; this checks that fitting a model that *needs* the leaf
//! returns the parameter that generated the data, and that the model without it does not.
//!
//! Both scenarios are mean-scale parameterizations. A lognormal `P * exp(eta)` has median `P` and
//! mean `P * exp(Omega/2)`, so a modeler who wants the population mean as the estimated parameter
//! must write the variance into the expression; with two correlated etas the mean of the rate
//! constant `k = CL / V` reads a covariance. The naive model (no correction) is the control: it
//! fits the same likelihood and simply estimates the median, so it is off by the factor the leaf
//! supplies. The generator, model builders and fit helper live in `support/omega_sigma.rs`, shared
//! with `examples/omega_sigma_evidence.rs` so the committed evidence runs identical code.
use mantra_types::math;

#[path = "support/omega_sigma.rs"]
mod support;

use support::{
    fit, median, omega_cohort, rate_log_variance, sigma_cohort, OmegaModel, SigmaModel, SUBJECTS,
    TRUE_K_MEAN, TRUE_V_MEAN,
};

const SEEDS: [u64; 6] = [1, 2, 3, 4, 5, 6];

fn relative(estimate: f64, truth: f64) -> f64 {
    (estimate - truth) / truth
}

/// **The primary evidence for the `omega` leaf.** Fitting the mean-scale rate constant with the
/// covariance read recovers `K_MEAN`; the same model without the read recovers the median.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_omega_leaf_recovers_the_mean_scale_rate_constant_that_the_median_scale_model_misses() {
    let cohorts: Vec<_> = SEEDS.iter().map(|&s| omega_cohort(s, SUBJECTS)).collect();
    let estimates = |model: OmegaModel| -> Vec<f64> {
        cohorts
            .iter()
            .map(|population| {
                let fitted = fit(&model.start_plan(), population);
                if model != OmegaModel::WrongForm {
                    assert!(fitted.converged, "{} must converge", model.name());
                    assert!(fitted.gradient_norm < 1e-3, "{}", fitted.gradient_norm);
                }
                fitted.fixed["K"]
            })
            .collect()
    };
    let by_variance = median(estimates(OmegaModel::VarianceForm));
    let by_sd = median(estimates(OmegaModel::SdForm));
    let naive = median(estimates(OmegaModel::Naive));
    println!(
        "K_MEAN {TRUE_K_MEAN}: variance form {by_variance:.4} ({:+.1}%), sd form {by_sd:.4}, \
naive {naive:.4} ({:+.1}%)",
        100.0 * relative(by_variance, TRUE_K_MEAN),
        100.0 * relative(naive, TRUE_K_MEAN)
    );
    assert!(
        relative(by_variance, TRUE_K_MEAN).abs() < 0.08,
        "the omega leaf recovered K_MEAN as {by_variance}, truth {TRUE_K_MEAN}"
    );
    // The two spellings of the same quantity are one model.
    assert!(
        (by_variance - by_sd).abs() < 1e-6 * by_variance,
        "{by_variance} vs {by_sd}"
    );
    // The control estimates the median, which is off by exp(-Var/2) ~ 15% at this truth.
    assert!(
        relative(naive, TRUE_K_MEAN) < -0.10,
        "the uncorrected model must be visibly biased against the mean-scale truth, got {naive}"
    );
}

/// Written correctly, the leaf is a reparametrization: `K_mean = K_median * exp(Var/2)` at the
/// fitted covariance, and the maximized objective is the naive model's to solver precision. A
/// gradient that missed `d(prediction)/d(omega)` stops elsewhere and fails one of the two.
#[test]
fn the_leaf_fit_is_the_median_fit_reparametrized_at_the_fitted_covariance() {
    for seed in [1_u64, 2, 3] {
        let population = omega_cohort(seed, SUBJECTS);
        let leaf = fit(&OmegaModel::VarianceForm.start_plan(), &population);
        let naive = fit(&OmegaModel::Naive.start_plan(), &population);
        let omega = [
            [leaf.omega[0][0], leaf.omega[0][1]],
            [leaf.omega[1][0], leaf.omega[1][1]],
        ];
        let implied = naive.fixed["K"] * math::exp(0.5 * rate_log_variance(&omega));
        assert!(
            (leaf.fixed["K"] - implied).abs() < 1e-4 * implied,
            "seed {seed}: leaf K {} vs median K reparametrized {implied}",
            leaf.fixed["K"]
        );
        assert!(
            (leaf.objective - naive.objective).abs() < 1e-6 * naive.objective.abs().max(1.0),
            "seed {seed}: objective {} vs {}",
            leaf.objective,
            naive.objective
        );
    }
}

/// A form confusion is a wrong model, not a rounding difference: reading the SD and correlation
/// where the variance and covariance belong biases the estimate away from the truth.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn reading_the_wrong_omega_form_is_visibly_wrong() {
    let estimates = |model: OmegaModel| -> f64 {
        median(
            SEEDS
                .iter()
                .map(|&s| fit(&model.start_plan(), &omega_cohort(s, SUBJECTS)).fixed["K"])
                .collect(),
        )
    };
    let right = estimates(OmegaModel::VarianceForm);
    let wrong = estimates(OmegaModel::WrongForm);
    println!("K_MEAN: right form {right:.4}, wrong form {wrong:.4}");
    assert!(
        (wrong - right).abs() > 0.03 * right,
        "the wrong form ({wrong}) must differ from the right one ({right})"
    );
}

/// **The primary evidence for the `sigma` leaf.** A lognormal residual with a mean-scale volume
/// `V_med = V * exp(sigma^2 / 2)`: the leaf recovers the mean-scale volume, the uncorrected model
/// the median-scale one, and the scale form where the variance form belongs a third, wrong value.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_sigma_leaf_recovers_the_mean_scale_volume_that_the_median_scale_model_misses() {
    let cohorts: Vec<_> = SEEDS.iter().map(|&s| sigma_cohort(s, SUBJECTS)).collect();
    let estimate = |model: SigmaModel| -> f64 {
        median(
            cohorts
                .iter()
                .map(|population| {
                    let fitted = fit(&model.start_plan(), population);
                    // The scale-form model's V and sigma are strongly coupled, which the
                    // trust-region metric (block diagonal, cross terms dropped) does not see; it
                    // can stop a hair over the gradient tolerance at the right optimum, so only
                    // stationarity is asserted for it.
                    if model != SigmaModel::WrongForm {
                        assert!(fitted.converged, "{} must converge", model.name());
                    }
                    assert!(fitted.gradient_norm < 1e-3, "{}", fitted.gradient_norm);
                    fitted.fixed["V"]
                })
                .collect(),
        )
    };
    let leaf = estimate(SigmaModel::VarianceForm);
    let naive = estimate(SigmaModel::Naive);
    let wrong = estimate(SigmaModel::WrongForm);
    println!(
        "V_mean {TRUE_V_MEAN}: variance form {leaf:.3} ({:+.1}%), naive {naive:.3} ({:+.1}%), \
scale form {wrong:.3} ({:+.1}%)",
        100.0 * relative(leaf, TRUE_V_MEAN),
        100.0 * relative(naive, TRUE_V_MEAN),
        100.0 * relative(wrong, TRUE_V_MEAN)
    );
    assert!(
        relative(leaf, TRUE_V_MEAN).abs() < 0.08,
        "the sigma leaf recovered V as {leaf}, truth {TRUE_V_MEAN}"
    );
    assert!(relative(naive, TRUE_V_MEAN) > 0.08, "naive V {naive}");
    assert!(relative(wrong, TRUE_V_MEAN) < -0.08, "scale-form V {wrong}");
}

/// The sigma leaf is a reparametrization too: `V_mean = V_median * exp(-sigma_hat^2 / 2)` and the
/// objective is unchanged, on every seed; the scale form gives the different `exp(-sigma_hat / 2)`.
#[test]
fn the_sigma_fit_is_the_median_fit_reparametrized_at_the_fitted_sigma() {
    for seed in [1_u64, 2, 3] {
        let population = sigma_cohort(seed, SUBJECTS);
        let leaf = fit(&SigmaModel::VarianceForm.start_plan(), &population);
        let naive = fit(&SigmaModel::Naive.start_plan(), &population);
        let wrong = fit(&SigmaModel::WrongForm.start_plan(), &population);
        let sigma = naive.residual["SIGMA_LN"];
        let implied = naive.fixed["V"] * math::exp(-0.5 * sigma * sigma);
        assert!(
            (leaf.fixed["V"] - implied).abs() < 1e-4 * implied,
            "seed {seed}: leaf V {} vs reparametrized {implied}",
            leaf.fixed["V"]
        );
        let implied_wrong = naive.fixed["V"] * math::exp(-0.5 * sigma);
        assert!(
            (wrong.fixed["V"] - implied_wrong).abs() < 1e-4 * implied_wrong,
            "seed {seed}: scale-form V {} vs {implied_wrong}",
            wrong.fixed["V"]
        );
        assert!((leaf.objective - naive.objective).abs() < 1e-6 * naive.objective.abs().max(1.0));
    }
}
