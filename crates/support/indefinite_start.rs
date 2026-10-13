//! Issue #276: a population with one Laplace block whose mode search, capped at one step, stops
//! at a point where the block's Hessian is not positive definite, although it is positive
//! definite both at the prior mean the search starts from and at the mode.
//!
//! Shared by the engine, information and fit tests of that issue:
//!
//! ```ignore
//! #[path = "../../support/indefinite_start.rs"]
//! mod indefinite_start;
//! ```
//!
//! The model is a `generic_ode` ramp, `Central' = R exp(e)`, where `e` is the sum of every random
//! effect the layout declares, with an additive-normal residual. A block that holds one subject
//! with one observation `y` at `t = 1` after a dose `D` has `f = D + g`, `g = R exp(e)`, and the
//! data term `(y - f)^2 / (2 sigma^2)` has the second derivative `g (2g - (y - D)) / sigma^2` in
//! `e`. The effects' variances sum to one in every layout, so in the basis where the block's
//! priors are the identity its Hessian is the identity plus that number times `v v'`, with
//! `v_k` the standard deviation of effect `k` and `|v| = 1`: one eigenvalue is
//!
//! ```text
//! W(e) = 1 + g (2g - (y - D)) / sigma^2
//! ```
//!
//! and the rest are one. Every prior standard deviation is below one, so a mode search's own
//! coordinates (`PriorWhitening::for_search`) are that basis itself.
//!
//! With `R = 0.05`, `sigma = 1` and `y - D = 10`: `W(0) = 0.505`, the full Newton step from the
//! prior mean lands at `e_1 = 0.9851` with a lower objective (49.15 against 49.50) and is taken,
//! and `W(e_1) = -0.303`. `W` is negative for `e` between 0.71 and 4.59; the mode is near 5.2,
//! where `W` is about 85.

#![allow(dead_code)]

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::SubjectId;
use serde_json::{json, Value};

pub const RATE: f64 = 0.05;
pub const SIGMA: f64 = 1.0;
pub const DOSE: f64 = 10.0;
/// `y - D` of the outlying block's one observation.
pub const EXCESS: f64 = 10.0;

/// Which Laplace block the population is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// A subject's `[eta; kappa]`.
    Occasion,
    /// A group's `[kappa_g; eta..]`.
    Group,
    /// A group's `[kappa_g; (eta; kappa)..]`.
    GroupOccasion,
    /// A top-level unit's `[study; site; eta..]`.
    GroupChain,
}

pub const LAYOUTS: [Layout; 4] = [
    Layout::Occasion,
    Layout::Group,
    Layout::GroupOccasion,
    Layout::GroupChain,
];

impl Layout {
    fn has_occasion(self) -> bool {
        matches!(self, Self::Occasion | Self::GroupOccasion)
    }

    fn has_site(self) -> bool {
        !matches!(self, Self::Occasion)
    }

    fn has_study(self) -> bool {
        matches!(self, Self::GroupChain)
    }

    /// The variance of each effect the layout declares; they sum to one.
    pub fn variances(self) -> Vec<f64> {
        match self {
            Self::Occasion | Self::Group => vec![0.5, 0.5],
            Self::GroupOccasion | Self::GroupChain => vec![0.25, 0.25, 0.5],
        }
    }

    /// The name the outlying block goes by: the subject, the group, or the unit's root label.
    pub fn outlying_block(self) -> &'static str {
        match self {
            Self::Occasion => "odd",
            Self::Group | Self::GroupOccasion | Self::GroupChain => "ODD",
        }
    }

    /// Blocks in the population.
    pub fn blocks(self) -> usize {
        match self {
            Self::Occasion => 5,
            Self::Group | Self::GroupOccasion | Self::GroupChain => 3,
        }
    }
}

/// `g = R exp(e)` at `t = 1`.
pub fn slope(e: f64) -> f64 {
    RATE * e.exp()
}

/// The eigenvalue of the outlying block's whitened Hessian that is not one, at summed effect `e`.
pub fn eigenvalue(e: f64) -> f64 {
    let g = slope(e);
    1.0 + g * (2.0 * g - EXCESS) / (SIGMA * SIGMA)
}

/// The summed effect after the one full Newton step from the prior mean.
pub fn first_step() -> f64 {
    let g = slope(0.0);
    (EXCESS - g) * g / (SIGMA * SIGMA) / eigenvalue(0.0)
}

/// The diagonal shift that makes every Gershgorin disc of the outlying block's whitened Hessian
/// non-negative at summed effect `e`, where its eigenvalue is negative: the first rung of
/// `mantra_model::factor_with_damping_floor`'s schedule, less its `1e-8` margin. With
/// `J = eigenvalue(e) - 1 < 0` row `k` of `I + J v v'` has the lower bound `1 + J v_k sum(v)`.
pub fn gershgorin_shift(layout: Layout, e: f64) -> f64 {
    let deviations: Vec<f64> = layout.variances().iter().map(|v| v.sqrt()).collect();
    let sum: f64 = deviations.iter().sum();
    let largest = deviations.iter().copied().fold(0.0, f64::max);
    -(1.0 + (eigenvalue(e) - 1.0) * largest * sum)
}

pub fn plan(layout: Layout) -> ExecutableModelPlan {
    let variances = layout.variances();
    let mut next_variance = variances.iter().copied();
    let mut effect = |id: &str, level: Option<Value>| {
        let mut block = json!({
            "id": format!("BLOCK_{id}"),
            "effects": [id],
            "covariance": [[next_variance.next().unwrap()]],
        });
        if let Some(level) = level {
            block["level"] = level;
        }
        block
    };
    let mut random_effects = vec![effect("ETA", None)];
    let mut ids = vec!["ETA"];
    if layout.has_occasion() {
        random_effects.push(effect(
            "KAPPA",
            Some(json!({"occasion": {
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"}})),
        ));
        ids.push("KAPPA");
    }
    if layout.has_site() {
        let level = if layout.has_study() {
            json!({"group": {"covariate": "SITE", "parent": "STUDY"}})
        } else {
            json!({"group": {"covariate": "SITE"}})
        };
        random_effects.push(effect("KAPPA_SITE", Some(level)));
        ids.push("KAPPA_SITE");
    }
    if layout.has_study() {
        random_effects.push(effect(
            "KAPPA_STUDY",
            Some(json!({"group": {"covariate": "STUDY"}})),
        ));
        ids.push("KAPPA_STUDY");
    }
    let summed: Vec<Value> = ids
        .iter()
        .map(|id| json!({"op": "random_effect", "id": id}))
        .collect();
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "indefinite-start",
            "parameters": [
                {"id": "R", "value": RATE, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": SIGMA, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {"id": "r_i", "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "R"},
                    {"op": "exp", "arg": {"op": "add", "args": summed}}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "individual", "id": "r_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject(
    id: &str,
    site: Option<&str>,
    study: Option<&str>,
    observations: &[(f64, f64)],
) -> SubjectEvents {
    let record = |row: usize, time: f64, order: Option<i32>, event: EventKind| EventRecord {
        endpoint: None,
        subject: SubjectId(id.into()),
        time,
        order,
        source_row: row,
        event,
    };
    let mut events = Vec::new();
    for (order, (covariate, level)) in [("SITE", site), ("STUDY", study)].into_iter().enumerate() {
        if let Some(level) = level {
            events.push(record(
                events.len(),
                0.0,
                Some(order as i32 - 2),
                EventKind::CovariateValue {
                    covariate: covariate.into(),
                    value: Some(SeriesValue::Level(level.into())),
                    missing: None,
                },
            ));
        }
    }
    events.push(record(
        events.len(),
        0.0,
        None,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(DOSE),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    ));
    for (time, value) in observations {
        events.push(record(
            events.len(),
            *time,
            None,
            EventKind::Observation { value: *value },
        ));
    }
    SubjectEvents {
        subject: SubjectId(id.into()),
        events,
    }
}

/// Ordinary blocks, each observed close to the ramp at the prior mean, and the outlying one
/// (`Layout::outlying_block`): one subject, alone in its group and study, observed once at
/// `t = 1` at `D + EXCESS`.
pub fn population(layout: Layout) -> SegmentedPopulation {
    let ordinary = |factor: f64| {
        [
            (1.0, DOSE + RATE * factor),
            (2.0, DOSE + 2.0 * RATE * factor),
        ]
    };
    let outlier = [(1.0, DOSE + EXCESS)];
    // (subject, site, study, observations)
    type Row = (&'static str, &'static str, &'static str, Vec<(f64, f64)>);
    let rows: Vec<Row> = match layout {
        Layout::Occasion => vec![
            ("s1", "", "", ordinary(0.8).to_vec()),
            ("s2", "", "", ordinary(0.9).to_vec()),
            ("s3", "", "", ordinary(1.1).to_vec()),
            ("s4", "", "", ordinary(1.2).to_vec()),
            ("odd", "", "", outlier.to_vec()),
        ],
        Layout::Group | Layout::GroupOccasion => vec![
            ("a1", "A", "", ordinary(0.8).to_vec()),
            ("a2", "A", "", ordinary(0.9).to_vec()),
            ("b1", "B", "", ordinary(1.1).to_vec()),
            ("b2", "B", "", ordinary(1.2).to_vec()),
            ("odd", "ODD", "", outlier.to_vec()),
        ],
        Layout::GroupChain => vec![
            ("a1", "T1A", "T1", ordinary(0.8).to_vec()),
            ("a2", "T1A", "T1", ordinary(0.9).to_vec()),
            ("b1", "T1B", "T1", ordinary(1.1).to_vec()),
            ("c1", "T2A", "T2", ordinary(1.2).to_vec()),
            ("c2", "T2A", "T2", ordinary(0.95).to_vec()),
            ("odd", "ODDSITE", "ODD", outlier.to_vec()),
        ],
    };
    let levels = |pick: fn(&Row) -> &'static str| {
        let mut levels: Vec<String> = Vec::new();
        for row in &rows {
            let level = pick(row).to_string();
            if !levels.contains(&level) {
                levels.push(level);
            }
        }
        levels
    };
    let declaration = |id: &str, levels: Vec<String>| CovariateDeclaration {
        id: id.into(),
        value: DeclaredValueType::Categorical { levels },
        missingness: MissingnessDeclaration::Forbidden,
    };
    let mut covariates = Vec::new();
    if layout.has_site() {
        covariates.push(declaration("SITE", levels(|row| row.1)));
    }
    if layout.has_study() {
        covariates.push(declaration("STUDY", levels(|row| row.2)));
    }
    let subjects: Vec<SubjectEvents> = rows
        .iter()
        .map(|(id, site, study, observations)| {
            subject(
                id,
                layout.has_site().then_some(*site),
                layout.has_study().then_some(*study),
                observations,
            )
        })
        .collect();
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates,
            ..EventDeclarations::default()
        },
    }
}

/// A policy whose mode searches take `steps` Newton steps at most.
pub fn capped(steps: usize) -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: steps,
        ..RuntimePolicy::default()
    }
}
