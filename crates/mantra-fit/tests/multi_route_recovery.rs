//! Issue #259: one `one_compartment_linear` model with `routes: {iv, extravascular}` recovers
//! absolute bioavailability from a crossover, through the default `Rtr`.
//!
//! **Primary evidence.** The route-scoped bioavailability sits on the oral route only, so one
//! model estimates clearance from the intravenous leg and `F` from the oral leg's exposure ratio.
//! The controls are what a user without a route set has to do:
//!
//! - an **oral-only** dataset with `F` fixed at 1 estimates `CL/F` and `V/F`, so clearance is
//!   biased by `1/F - 1` (about +61% at `F = 0.62`);
//! - the **same** `routes` declaration with the bioavailability applied to *both* routes (what a
//!   single model-level `dose_values.bioavailability` imposes) leaves `F` an exactly null
//!   direction: it scales every dose alike, so it cannot move any prediction ratio and the fit
//!   leaves it at its start.

#[path = "support/omega_sigma.rs"]
mod omega_sigma;
#[path = "support/multi_route.rs"]
mod support;

use omega_sigma::median;
use support::{estimate, Design, Model, SEEDS, SUBJECTS, TRUE_CL, TRUE_F, TRUE_KA, TRUE_V};

fn medians(model: Model, design: Design) -> std::collections::BTreeMap<String, f64> {
    let rows: Vec<_> = SEEDS
        .iter()
        .map(|&seed| estimate(model, design, seed, SUBJECTS))
        .collect();
    for row in &rows {
        assert!(
            row.fitted.gradient_norm < 1e-2,
            "{} on {} seed {} not stationary: {}",
            model.name(),
            design.name(),
            row.seed,
            row.fitted.gradient_norm
        );
    }
    rows[0]
        .fitted
        .fixed
        .keys()
        .map(|id| {
            (
                id.clone(),
                median(rows.iter().map(|r| r.fitted.fixed[id]).collect()),
            )
        })
        .collect()
}

#[test]
fn a_route_scoped_bioavailability_is_recovered_from_a_crossover() {
    let m = medians(Model::RouteScopedF, Design::Crossover);
    println!(
        "truth CL {TRUE_CL} V {TRUE_V} Ka {TRUE_KA} F {TRUE_F}: route-scoped fit CL {:.3} V {:.3} Ka {:.3} F {:.3}",
        m["CL"], m["V"], m["Ka"], m["F"]
    );
    assert!((m["F"] - TRUE_F).abs() / TRUE_F < 0.10, "F {}", m["F"]);
    assert!((m["CL"] - TRUE_CL).abs() / TRUE_CL < 0.10, "CL {}", m["CL"]);
    assert!((m["V"] - TRUE_V).abs() / TRUE_V < 0.10, "V {}", m["V"]);
    assert!((m["Ka"] - TRUE_KA).abs() / TRUE_KA < 0.25, "Ka {}", m["Ka"]);
}

#[test]
fn an_oral_only_fit_with_f_fixed_at_one_misses_clearance_by_about_one_over_f() {
    let m = medians(Model::OralFixedF, Design::OralOnly);
    println!(
        "oral-only, F fixed at 1: CL {:.3} V {:.3} (truth {TRUE_CL}, {TRUE_V}; CL/F = {:.3})",
        m["CL"],
        m["V"],
        TRUE_CL / TRUE_F
    );
    // It estimates the apparent CL/F, not CL.
    assert!(
        (m["CL"] - TRUE_CL / TRUE_F).abs() / (TRUE_CL / TRUE_F) < 0.15,
        "apparent CL {}",
        m["CL"]
    );
    assert!(
        (m["CL"] - TRUE_CL) / TRUE_CL > 0.40,
        "the control must be biased high, got {}",
        m["CL"]
    );
}

#[test]
fn bioavailability_applied_to_both_routes_is_an_exactly_null_direction_and_misfits_the_crossover() {
    let start = 0.9;
    let rows: Vec<_> = SEEDS
        .iter()
        .map(|&seed| {
            (
                estimate(Model::FOnBothRoutes, Design::Crossover, seed, SUBJECTS),
                estimate(Model::RouteScopedF, Design::Crossover, seed, SUBJECTS),
            )
        })
        .collect();
    for (both, scoped) in &rows {
        println!(
            "seed {}: F on both routes F {:.4} objective {:.1}; route-scoped F {:.4} objective {:.1}",
            both.seed,
            both.fitted.fixed["F"],
            both.fitted.objective,
            scoped.fitted.fixed["F"],
            scoped.fitted.objective
        );
        // F scales every dose alike, so no prediction depends on it: the fit leaves it where it
        // started rather than moving it toward the truth.
        assert!(
            (both.fitted.fixed["F"] - start).abs() < 0.05,
            "F moved to {}",
            both.fitted.fixed["F"]
        );
        assert!((both.fitted.fixed["F"] - TRUE_F).abs() > 0.2);
        // Because the oral leg's exposure ratio to the IV leg can no longer differ from one, the
        // crossover is misfit: the route-scoped model's objective is lower by a wide margin.
        assert!(
            both.fitted.objective - scoped.fitted.objective > 100.0,
            "seed {}: {} vs {}",
            both.seed,
            both.fitted.objective,
            scoped.fitted.objective
        );
    }
}
