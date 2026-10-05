//! Issue #259 evidence: absolute bioavailability recovered from a crossover by one
//! `one_compartment_linear` model with a route set, against two controls. Writes
//! `validation/multi_route/reports/crossover_recovery.json`; the figure and README tables are
//! regenerated from it by `validation/scripts/plot_multi_route.py`.
//!
//! Shares its generator, model builder and fit helper with `tests/multi_route_recovery.rs`
//! (`tests/support/multi_route.rs`).

#[path = "../tests/support/omega_sigma.rs"]
mod omega_sigma;
#[path = "../tests/support/multi_route.rs"]
mod support;

use serde_json::{json, Value};
use support::{
    estimate, Design, Model, SUBJECTS, TRUE_CL, TRUE_F, TRUE_KA, TRUE_OMEGA, TRUE_SIGMA_ADD,
    TRUE_SIGMA_PROP, TRUE_V,
};

/// More seeds than the every-commit test, still seconds in release.
const SEEDS: std::ops::RangeInclusive<u64> = 1..=16;

fn rows(model: Model, design: Design) -> Vec<Value> {
    SEEDS
        .map(|seed| {
            let e = estimate(model, design, seed, SUBJECTS);
            let f = &e.fitted;
            json!({
                "seed": seed,
                "CL": f.fixed["CL"], "V": f.fixed["V"], "Ka": f.fixed["Ka"],
                "F": f.fixed.get("F"),
                "objective": f.objective, "gradient_norm": f.gradient_norm,
                "converged": f.converged,
            })
        })
        .collect()
}

fn main() {
    let report = json!({
        "issue": 259,
        "subjects_per_cohort": SUBJECTS,
        "seeds": SEEDS.collect::<Vec<_>>(),
        "truth": {"CL": TRUE_CL, "V": TRUE_V, "Ka": TRUE_KA, "F": TRUE_F,
                  "omega": TRUE_OMEGA, "sigma_add": TRUE_SIGMA_ADD,
                  "sigma_prop": TRUE_SIGMA_PROP, "start_F": 0.9},
        "route_scoped_f_crossover": rows(Model::RouteScopedF, Design::Crossover),
        "f_on_both_routes_crossover": rows(Model::FOnBothRoutes, Design::Crossover),
        "oral_only_f_fixed_at_one": rows(Model::OralFixedF, Design::OralOnly),
    });
    let path = "validation/multi_route/reports/crossover_recovery.json";
    std::fs::create_dir_all("validation/multi_route/reports").unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("wrote {path}");
}
