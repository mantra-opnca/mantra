//! Issue #82, stage 4: the time-to-event families, checked through the whole production stack.
//!
//! The scenarios and checks live in `support/tte.rs`, shared with the evidence example that renders
//! `validation/tte/README.md`. Each test names the wrong implementation it fails under.

use mantra_types::math;
#[path = "support/tte.rs"]
mod support;

use mantra_fit::OptimizerKind;
use mantra_reference::distributions::reference_log_sf;
use support::*;

fn grid(censor: f64, n: usize) -> Vec<f64> {
    (1..=n).map(|i| censor * i as f64 / n as f64).collect()
}

fn canonical(s: &Scenario) -> Vec<f64> {
    s.params.iter().map(|(_, v)| *v).collect()
}

#[test]
fn the_production_hazard_matches_the_closed_form_and_has_the_named_shape() {
    // The hazard is recovered as f/S from the production observed and right-censored expressions.
    // A mislabeled parametrisation (rate vs scale, AFT vs proportional hazards) changes either the
    // values or the shape; the shape check would also catch a decreasing hazard reported as rising.
    for s in scenarios() {
        let production = Production::new(&s);
        let times = grid(s.censor, 80);
        let mut series = Vec::new();
        for &t in &times {
            let h = production.hazard(t);
            let expected = closed_form_hazard(&s, t);
            assert!(
                (h - expected).abs() <= 1e-9 * expected.abs().max(1e-3),
                "{}: hazard at t = {t}: {h} vs {expected}",
                s.label
            );
            series.push(h);
        }
        assert_eq!(classify(&series), s.shape, "{}", s.label);
    }
}

#[test]
fn production_survival_and_interval_mass_agree_with_the_independent_oracle() {
    // Fails under a right-censored contribution that is not -ln S, or an interval mass that is not
    // S(lower) - S(upper).
    for s in scenarios() {
        let production = Production::new(&s);
        let canonical = canonical(&s);
        let survival =
            |t: f64| math::exp(reference_log_sf(s.family, t, &canonical).unwrap().unwrap());
        for &t in &grid(s.censor, 40) {
            let (got, want) = (production.survival(t), survival(t));
            assert!(
                (got - want).abs() < 1e-10,
                "{}: S({t}) = {got} vs {want}",
                s.label
            );
        }
        for (lower, upper) in [
            (0.1 * s.censor, 0.3 * s.censor),
            (0.4 * s.censor, 0.9 * s.censor),
            (0.2 * s.censor, s.censor),
        ] {
            let mass = survival(lower) - survival(upper);
            let got = production.interval_nll(lower, upper);
            assert!(
                (got + math::ln(mass)).abs() < 1e-8,
                "{}: interval ({lower}, {upper}): {got} vs {}",
                s.label,
                -math::ln(mass)
            );
        }
    }
}

#[test]
fn simulated_event_times_follow_the_model_survival_function() {
    // The Kaplan–Meier estimate of event times drawn by the production simulator (exact sampler,
    // administrative right-censoring) must stay within the DKW bound of the model survival. The
    // negative control re-analyses the same draws under an inverted censoring direction (the
    // former left-only rule applied to a right limit) and must exceed the same bound, so the
    // metric has the power to see the bug.
    let bound = dkw_bound(KM_SUBJECTS, 1e-3);
    for s in scenarios() {
        let production = Production::new(&s);
        let draws = simulate(&s, KM_SUBJECTS, 20260921);
        let (time, event) = draws.observed();
        let gap = sup_gap(&kaplan_meier(&time, &event), &|t| production.survival(t));
        assert!(
            gap < bound,
            "{}: KM vs model survival gap {gap} >= DKW bound {bound}",
            s.label
        );
        let (bad_time, bad_event) = draws.inverted();
        let bad = sup_gap(&kaplan_meier(&bad_time, &bad_event), &|t| {
            production.survival(t)
        });
        assert!(
            bad > 2.0 * bound,
            "{}: the inverted-direction negative control gap {bad} is not detected",
            s.label
        );

        // The censored fraction is Binomial(n, S(c)).
        let expected = production.survival(s.censor);
        let n = KM_SUBJECTS as f64;
        let fraction = draws.censored.iter().filter(|c| **c).count() as f64 / n;
        let z = (fraction - expected) / (expected * (1.0 - expected) / n).sqrt();
        assert!(
            z.abs() < 4.0,
            "{}: censored fraction {fraction} vs S(c) = {expected} (z = {z})",
            s.label
        );
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn right_censored_data_recover_the_family_parameters() {
    // Nine independently simulated right-censored datasets per family, each refit from a perturbed
    // start (structural prediction 1.5x off, shape parameter 2x off). The median estimate must be
    // within 25% of the truth: a wrong hazard, a right-censored contribution scored with the wrong
    // tail, or a wrong derivative pulls the estimates away from it.
    for s in scenarios() {
        let fits: Vec<_> = (1..=9u64).map(|seed| recover(&s, seed)).collect();
        for fit in &fits {
            // Issue #200: the default `Rtr` used to stall on `weibull_ph` and `gompertz` because
            // the shape parameter's metric entry was the bare ridge; every fit must now meet the
            // strict gradient certificate.
            assert!(fit.converged, "{}: Rtr did not converge", s.label);
            assert!(
                fit.final_gradient_norm < 1e-2,
                "{}: gradient norm {}",
                s.label,
                fit.final_gradient_norm
            );
        }
        let pred = median(fits.iter().map(|f| f.pred_estimate).collect());
        assert!(
            (pred - s.pred_value()).abs() / s.pred_value() < 0.25,
            "{}: {} estimate {pred} vs truth {}",
            s.label,
            s.pred_param,
            s.pred_value()
        );
        if let Some((name, truth)) = s.shape_param() {
            let shape = median(fits.iter().map(|f| f.shape_estimate.unwrap()).collect());
            assert!(
                (shape - truth).abs() / truth < 0.25,
                "{}: {name} estimate {shape} vs truth {truth}",
                s.label
            );
        }
    }
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn rtr_and_lbfgs_reach_the_same_optimum_on_every_family() {
    // Issue #200: `Rtr` froze the prediction-bound parameter at its start for `weibull_ph` and
    // `gompertz` and ended at a worse objective than `Lbfgs`. Two optimizers that share no step
    // logic must agree on the estimates.
    for s in scenarios() {
        for seed in 1..=4u64 {
            let rtr = recover_with(&s, seed, OptimizerKind::Rtr);
            let lbfgs = recover_with(&s, seed, OptimizerKind::Lbfgs);
            let close = |a: f64, b: f64| (a - b).abs() <= 2e-3 * b.abs();
            assert!(
                close(rtr.pred_estimate, lbfgs.pred_estimate),
                "{} seed {seed}: {} Rtr {} vs Lbfgs {}",
                s.label,
                s.pred_param,
                rtr.pred_estimate,
                lbfgs.pred_estimate
            );
            if let (Some(a), Some(b)) = (rtr.shape_estimate, lbfgs.shape_estimate) {
                assert!(
                    close(a, b),
                    "{} seed {seed}: shape Rtr {a} vs Lbfgs {b}",
                    s.label
                );
            }
        }
    }
}

#[test]
fn rejected_candidates_report_why_they_failed() {
    // Issue #200: a candidate that cannot be evaluated was recorded only as
    // `CandidateEvaluationError`, so an overflowing coordinate and a non-finite subject evaluation
    // looked identical. A unit-radius-times-a-million first step overflows `V` on these families
    // (the trace must say which parameter and why); an iteration that accepted a step, or that was
    // rejected for another reason, carries no detail.
    use mantra_fit::{fit_with_optimizer, FitConfig, IterationRejectionReason};
    use mantra_model::RuntimePolicy;
    for prefix in ["weibull_ph", "lognormal"] {
        let s = scenarios()
            .into_iter()
            .find(|s| s.label.starts_with(prefix))
            .unwrap();
        let draws = simulate(&s, FIT_SUBJECTS, 1);
        let population = fit_population(&s, &draws);
        let config = FitConfig {
            max_iterations: 30,
            initial_step: 1e6,
            ..FitConfig::default()
        };
        let fit = fit_with_optimizer(
            OptimizerKind::Rtr,
            &start_plan(&s),
            &population,
            &RuntimePolicy::default(),
            &config,
        )
        .unwrap();
        let failed: Vec<_> = fit
            .iterations
            .iter()
            .filter(|i| {
                i.rejection_reason == Some(IterationRejectionReason::CandidateEvaluationError)
            })
            .collect();
        assert!(
            !failed.is_empty(),
            "{prefix}: the forcing case no longer fails a candidate"
        );
        for iteration in &failed {
            let detail = iteration.rejection_detail.as_deref().unwrap_or("");
            assert!(
                !detail.is_empty() && detail.len() <= 310,
                "{prefix}: detail {detail:?}"
            );
        }
        assert!(
            failed.iter().any(|i| i
                .rejection_detail
                .as_deref()
                .unwrap_or("")
                .contains("declared domain")),
            "{prefix}: no candidate reported the overflowing parameter"
        );
        for iteration in fit
            .iterations
            .iter()
            .filter(|i| i.rejection_reason.is_none())
        {
            assert!(iteration.rejection_detail.is_none());
        }
    }
}

#[test]
fn a_quasi_newton_fit_does_not_call_a_survival_shape_collapsed() {
    // Issue #390: a fitter that assembles no metric reads the expected-information blocks once at
    // the point it reports. The prediction-bound Fisher weight of `weibull_ph` does not depend on
    // its shape, so the expected residual block is exactly zero there (issue #200); read without
    // the empirical repair the metric fitters use, the shape was reported as "a variance or a scale
    // going to zero" and the fit's uncertainty unqualified. Fails under that reading.
    use mantra_fit::{fit_with_optimizer, FitConfig};
    use mantra_model::RuntimePolicy;
    let s = scenarios()
        .into_iter()
        .find(|s| s.label.starts_with("weibull_ph"))
        .unwrap();
    let draws = simulate(&s, 120, 1);
    let population = fit_population(&s, &draws);
    let config = FitConfig {
        max_iterations: 150,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        OptimizerKind::Bfgs,
        &start_plan(&s),
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    assert!(fit.converged, "{:?}", fit.boundary_diagnostics);
    // The scenario simulates no random effects, so its Omega variance does collapse and is
    // reported; the shape is informed by the scores and is not.
    assert!(
        !fit.boundary_diagnostics.iter().any(|line| line
            .contains("of the residual-error expected-information block have negligible")),
        "{:?}",
        fit.boundary_diagnostics
    );
    assert!(
        fit.boundary_diagnostics
            .iter()
            .any(|line| line.contains("of the Omega expected-information block have negligible")),
        "{:?}",
        fit.boundary_diagnostics
    );
    // A quasi-Newton fit steps with no metric, so it has no metric provenance either.
    assert!(
        fit.fit_metric_provenance.is_empty(),
        "{:?}",
        fit.fit_metric_provenance
    );
}
