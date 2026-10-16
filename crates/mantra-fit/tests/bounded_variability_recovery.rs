//! Issue #109: parameter recovery through the default `Rtr` for a volume declared bounded, with
//! its random effect declared on the bounded chart (`bounded_variability`, `inverse_logit`).
//!
//! The data are generated from the chart form directly, by a plain xorshift generator that owes
//! nothing to production simulation: `V_i = L + (U - L) * expit(logit((V - L)/(U - L)) + eta)`.
//! The control is the model a user had to write before the declaration existed, `V * exp(eta)` on
//! the same bounded parameter. It fits the same likelihood but puts the variability on the log
//! scale, so it neither estimates the chart-scale variance that generated the data nor keeps the
//! individual volume inside the declared bounds.

#[path = "support/omega_sigma.rs"]
mod omega_sigma;
#[path = "support/bounded_variability.rs"]
mod support;

use omega_sigma::median;
use support::{estimate, plan, LOWER, SEEDS, TRUE_OMEGA_V, TRUE_V, UPPER};

fn medians(declared: bool) -> (f64, f64) {
    let rows: Vec<_> = SEEDS.iter().map(|&s| estimate(declared, s)).collect();
    for row in &rows {
        // Stationarity is checked on the gradient itself, not on `converged`: a fit that stops at
        // the tolerance edge with a stationary objective is not a wrong optimum. (Every fit of the
        // checked-in report meets the convergence threshold, gradient norm <= 6.2e-6.)
        assert!(
            row.gradient_norm < 1e-3,
            "declared={declared} seed {} not stationary: {}",
            row.seed,
            row.gradient_norm
        );
    }
    (
        median(rows.iter().map(|r| r.volume).collect()),
        median(rows.iter().map(|r| r.omega_volume).collect()),
    )
}

/// **Primary evidence.** The declared model recovers both the bounded population volume and the
/// chart-scale variance; the log-scale control cannot recover the latter, because it estimates
/// the variance of a different quantity.
#[test]
fn declared_bounded_variability_recovers_the_chart_scale_variance_the_log_scale_model_misses() {
    let (dv, dw) = medians(true);
    let (nv, nw) = medians(false);
    println!(
        "truth V {TRUE_V} omega_V {TRUE_OMEGA_V}: declared V {dv:.3} omega {dw:.3}; \
log-scale control V {nv:.3} omega {nw:.3}"
    );
    assert!((dv - TRUE_V).abs() / TRUE_V < 0.06, "declared V {dv}");
    assert!(
        (dw - TRUE_OMEGA_V).abs() / TRUE_OMEGA_V < 0.30,
        "declared omega_V {dw} vs {TRUE_OMEGA_V}"
    );
    assert!(
        (nw - TRUE_OMEGA_V).abs() / TRUE_OMEGA_V > 0.45,
        "the log-scale control must miss the chart-scale variance, got {nw}"
    );
}

/// The declared placement cannot leave its bounds at any eta; the multiplicative form can, at the
/// same typical value.
#[test]
fn declared_individual_volumes_stay_inside_the_bounds_where_the_multiplicative_form_leaves_them() {
    let declared = plan(true);
    let control = plan(false);
    let mut breaches = 0;
    for eta in [-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0] {
        let v = declared
            .individual_values(&[0.0, eta])
            .unwrap()
            .volume
            .value;
        assert!(
            v > LOWER && v < UPPER,
            "eta {eta}: declared V_i {v} left ({LOWER}, {UPPER})"
        );
        let m = control.individual_values(&[0.0, eta]).unwrap().volume.value;
        if m <= LOWER || m >= UPPER {
            breaches += 1;
        }
    }
    assert!(
        breaches >= 2,
        "the multiplicative control should breach, got {breaches}"
    );
}
