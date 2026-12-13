//! Shared test fixtures for issue #52 Stage 2's latent-treatment strategy modules
//! (`shrink_to_prior_mean`, `block_elimination`, `linearized_kappa`): small model plans, IV
//! designs with controllable carry-over, and independent quadrature-oracle wrappers. Test-only;
//! not every strategy module uses every fixture.
#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_model::{
    load_model_package, ExecutableModelPlan, OccasionRule, OccasionSharing, OccasionTrigger,
    PreBoundaryPolicy,
};
use mantra_types::SubjectId;
use serde_json::json;
use std::collections::BTreeMap;

use crate::occasion_execution::simulate_subject_occasion_aware;
use crate::occasions::SubjectOccasionSchedule;
use crate::record_nll_derivatives;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Kernel {
    Analytical,
    GenericOde,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Residual {
    Proportional(f64),
    Additive(f64),
    /// `(sigma_add, sigma_prop)`.
    Combined(f64, f64),
    LogNormal(f64),
}

fn residual_json(residual: Residual) -> (serde_json::Value, serde_json::Value) {
    match residual {
        Residual::Proportional(sigma) => (
            json!({"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
            json!({"kind": "proportional_normal", "sigma_prop": "SIGMA"}),
        ),
        Residual::Additive(sigma) => (
            json!({"id": "SIGMA", "value": sigma, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}),
            json!({"kind": "additive_normal", "sigma_add": "SIGMA"}),
        ),
        Residual::Combined(sigma_add, sigma_prop) => (
            json!([
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIGMA_PROP", "value": sigma_prop, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ]),
            json!({"kind": "combined_normal", "sigma_add": "SIGMA", "sigma_prop": "SIGMA_PROP"}),
        ),
        Residual::LogNormal(sigma) => (
            json!({"id": "SIGMA", "value": sigma, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
            json!({"kind": "log_normal", "sigma_log": "SIGMA"}),
        ),
    }
}

fn compile(package: serde_json::Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One-compartment IV model, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, and — when `pi` is 2x2 —
/// `V_i = V exp(KAPPA_V)` with `pi` as the joint `[KAPPA_CL, KAPPA_V]` covariance. Every-dose,
/// independent occasions. `kernel` picks the analytical kernel or an equivalent `generic_ode`.
pub(crate) fn iv_iov_plan(
    kernel: Kernel,
    omega: f64,
    pi: &[Vec<f64>],
    residual: Residual,
) -> ExecutableModelPlan {
    let two_kappa = pi.len() == 2;
    let effects: Vec<&str> = if two_kappa {
        vec!["KAPPA_CL", "KAPPA_V"]
    } else {
        vec!["KAPPA_CL"]
    };
    let volume = if two_kappa {
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_V"}}
        ]})
    } else {
        json!({"op": "fixed", "id": "V"})
    };
    let (sigma_parameters, likelihood) = residual_json(residual);
    let mut parameters = vec![
        json!({"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
    ];
    match sigma_parameters {
        serde_json::Value::Array(values) => parameters.extend(values),
        value => parameters.push(value),
    }
    let (component, prediction) = match kernel {
        Kernel::Analytical => (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
        ),
        Kernel::GenericOde => (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                   "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                       {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                       {"op": "state", "id": "Central"}
                   ]}}],
                   "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
        ),
    };
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-test-support-iv",
            "parameters": parameters,
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                {
                    "id": "IOV", "effects": effects, "covariance": pi,
                    "level": {"occasion": {
                        "trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"
                    }}
                }
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}
                    ]}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": volume}
            ],
            "components": [component],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": prediction, "likelihood": likelihood}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    }))
}

/// As [`iv_iov_plan`], with a period-level block (`KAPPA_PERIOD`) nested inside the occasion-level
/// block, both reaching `CL_i` (issue #81 Stage 2a phase 5b) — the occasion boundary fires every
/// *other* dose (`every_nth: 2`) so an occasion instance can span more than one period, and the
/// period boundary fires on every dose, so a genuine period-only switch (no occasion switch) is
/// exercisable, exactly like `occasion_execution::tests::period_iov_plan`'s own fixture.
pub(crate) fn iv_iov_period_plan(
    kernel: Kernel,
    omega: f64,
    pi: f64,
    rho: f64,
    residual: Residual,
) -> ExecutableModelPlan {
    let (sigma_parameters, likelihood) = residual_json(residual);
    let mut parameters = vec![
        json!({"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"}),
    ];
    match sigma_parameters {
        serde_json::Value::Array(values) => parameters.extend(values),
        value => parameters.push(value),
    }
    let (component, prediction) = match kernel {
        Kernel::Analytical => (
            json!({"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                   "clearance": "CL_i", "volume": "V_i"}),
            json!("central_concentration"),
        ),
        Kernel::GenericOde => (
            json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                   "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                       {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"}, "denominator": {"op": "individual", "id": "V_i"}},
                       {"op": "state", "id": "Central"}
                   ]}}],
                   "dosing": {"mode": "direct", "dose_compartment": "Central"}}),
            json!({"compartment": {"id": "Central"}}),
        ),
    };
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-test-support-period-iv",
            "parameters": parameters,
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]},
                {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi * pi]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose", "every_nth": 2},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[rho * rho]],
                 "level": {"period": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}]},
                        {"op": "random_effect", "id": "KAPPA_PERIOD"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [component],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": prediction, "likelihood": likelihood}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    }))
}

/// A subject for [`iv_iov_period_plan`]: `doses` doses `spacing` apart, `observations` samples
/// after each. With the plan's `every_nth: 2` occasion rule, occasion instances span two doses
/// each, so every second dose is a period-only switch (no occasion switch) — the case a naive
/// implementation would get wrong.
pub(crate) fn period_iv_subject(doses: usize, spacing: f64, observations: usize) -> SubjectEvents {
    let mut records = Vec::new();
    for dose in 0..doses {
        let start = dose as f64 * spacing;
        records.push((start, Some(100.0)));
        for i in 1..=observations {
            records.push((start + i as f64 * spacing / (observations + 1) as f64, None));
        }
    }
    subject_from(&records, 1.0)
}

/// `plan`'s model with a SHASH (`epsilon`, `delta`) declared on the occasion-level `effect`
/// (issue #191), recompiled. The shape parameters are appended as `<effect>_EPSILON` (`real`) and
/// `<effect>_DELTA` (`greater_than` 0.05, inside SHASH's monotone-admissible set).
pub(crate) fn with_shash_on(
    plan: &ExecutableModelPlan,
    effect: &str,
    epsilon: f64,
    delta: f64,
) -> ExecutableModelPlan {
    use mantra_model::{
        ParameterDomain, ParameterRole, PopulationParameter, RandomEffectTransform,
        RandomEffectTransformDeclaration,
    };
    use mantra_types::{SemanticId, Unit};
    let mut model = plan.model.clone();
    let (epsilon_id, delta_id) = (format!("{effect}_EPSILON"), format!("{effect}_DELTA"));
    model.parameters.push(PopulationParameter {
        id: SemanticId(epsilon_id.clone()),
        value: epsilon,
        unit: Unit::new("1").unwrap(),
        domain: ParameterDomain::Real,
        role: ParameterRole::Structural,
    });
    model.parameters.push(PopulationParameter {
        id: SemanticId(delta_id.clone()),
        value: delta,
        unit: Unit::new("1").unwrap(),
        domain: ParameterDomain::GreaterThan { lower: 0.05 },
        role: ParameterRole::Structural,
    });
    model.random_effect_transforms = vec![RandomEffectTransformDeclaration {
        id: SemanticId(format!("{effect}_SHASH")),
        effect: SemanticId(effect.into()),
        transform: RandomEffectTransform::Shash {
            epsilon: SemanticId(epsilon_id),
            delta: SemanticId(delta_id),
            mu: None,
            sigma: None,
        },
    }];
    model.compile().unwrap()
}

/// A `generic_ode` "ramp" whose prediction is *exactly linear* in every latent coordinate:
/// `dA/dt = RATE + ETA + KAPPA`, so `A(t) = dose + Σ_occasions (RATE + ETA + KAPPA_g)·Δt_g`. With
/// additive normal error the marginal likelihood is exactly Gaussian, so Laplace, every
/// linearization, and the quadrature oracle must all agree up to their own numerical error.
pub(crate) fn linear_ramp_plan(omega: f64, pi: f64, sigma_add: f64) -> ExecutableModelPlan {
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-test-support-linear-ramp",
            "parameters": [
                {"id": "RATE", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_RATE"], "covariance": [[omega * omega]]},
                {
                    "id": "IOV", "effects": ["KAPPA_RATE"], "covariance": [[pi * pi]],
                    "level": {"occasion": {
                        "trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"
                    }}
                }
            ],
            "individual_parameters": [
                {"id": "RATE_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"},
                    {"op": "random_effect", "id": "ETA_RATE"},
                    {"op": "random_effect", "id": "KAPPA_RATE"}
                ]}}
            ],
            "components": [
                {"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                 "derivatives": [{"op": "individual", "id": "RATE_i"}],
                 "dosing": {"mode": "direct", "dose_compartment": "Central"}}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    }))
}

pub(crate) fn every_dose_rule() -> OccasionRule {
    OccasionRule {
        trigger: OccasionTrigger::Dose {
            every_nth: None,
            administration_change: false,
            tag_change: None,
        },
        sharing: OccasionSharing::Independent,
        before_first_boundary: PreBoundaryPolicy::OwnOccasion,
        missing_value: None,
    }
}

pub(crate) fn dose(time: f64, source_row: usize, amount: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row,
        event: EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: BTreeMap::new(),
        },
    }
}

pub(crate) fn observation(time: f64, source_row: usize, value: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row,
        event: EventKind::Observation { value },
    }
}

/// A subject built from `(time, Some(amount))` doses and `(time, None)` observations, in order;
/// observation values follow a plausible `5 exp(-0.2 (t - last dose))` shape scaled by
/// `value_scale` — the exact values never matter for comparisons of strategies on the same data.
pub(crate) fn subject_from(records: &[(f64, Option<f64>)], value_scale: f64) -> SubjectEvents {
    let mut last_dose = 0.0;
    let events = records
        .iter()
        .enumerate()
        .map(|(row, &(time, amount))| match amount {
            Some(amount) => {
                last_dose = time;
                dose(time, row, amount)
            }
            None => observation(
                time,
                row,
                value_scale * 5.0 * math::exp(-0.2 * (time - last_dose)),
            ),
        })
        .collect();
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    }
}

/// Two IV occasions: a dose at 0 with **no** samples of its own (group 0, `CarryOverOnly`), then
/// a second dose at `gap` followed by `observations` samples over the next 9h (group 1, directly
/// observed). Group 0's kappa reaches the likelihood only through the amount it leaves behind at
/// `gap`, so its data information falls as `gap` grows past `V/CL`.
pub(crate) fn carry_over_subject(gap: f64, observations: usize) -> SubjectEvents {
    let mut records = vec![(0.0, Some(100.0)), (gap, Some(100.0))];
    for i in 1..=observations {
        records.push((gap + i as f64 * 9.0 / observations as f64, None));
    }
    subject_from(&records, 1.0)
}

/// `K` richly sampled IV occasions `spacing` hours apart, `observations` samples in each.
pub(crate) fn repeated_occasions_subject(
    occasions: usize,
    spacing: f64,
    observations: usize,
) -> SubjectEvents {
    let mut records = Vec::new();
    for occasion in 0..occasions {
        let start = occasion as f64 * spacing;
        records.push((start, Some(100.0)));
        for i in 1..=observations {
            records.push((start + i as f64 * 9.0 / observations as f64, None));
        }
    }
    subject_from(&records, 1.0)
}

/// Three IV occasions 12 h apart, four samples each at 2.25–9 h, with values simulated from `plan`
/// at the latent `[0.1, 0.25, -0.2, 0.1]` (deterministic ±5% noise) and then scaled by
/// `value_scale`: off the model's profile for any scale far from 1, with ~9% carry-over per switch
/// on the `iv_iov_plan` clearance model.
pub(crate) fn off_profile_iv_subject(
    plan: &ExecutableModelPlan,
    value_scale: f64,
) -> SubjectEvents {
    let mut records = Vec::new();
    for occasion in 0..3 {
        let start = 12.0 * occasion as f64;
        records.push((start, Some(100.0)));
        records.extend((1..=4).map(|i| (start + 2.25 * i as f64, None)));
    }
    let mut subject = subject_from(&records, 1.0);
    let schedule = crate::occasions::build_subject_schedule(&every_dose_rule(), &subject).unwrap();
    let predictions = simulate_subject_occasion_aware(
        plan,
        &subject,
        &schedule,
        &[0.1, 0.25, -0.2, 0.1],
        Default::default(),
    )
    .unwrap();
    let mut index = 0.0_f64;
    for event in &mut subject.events {
        if let EventKind::Observation { value } = &mut event.event {
            let prediction = predictions
                .iter()
                .find(|prediction| prediction.source_row == event.source_row)
                .unwrap()
                .prediction;
            *value = value_scale * prediction * (1.0 + 0.05 * math::sin(2.3 * index + 1.0));
            index += 1.0;
        }
    }
    subject
}

/// Data-only conditional NLL `-log p(y | latent)`, independent of every strategy's own objective.
pub(crate) fn data_nll(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    latent: &[f64],
) -> f64 {
    simulate_subject_occasion_aware(plan, subject, schedule, latent, Default::default())
        .unwrap()
        .iter()
        .filter_map(|prediction| {
            record_nll_derivatives(prediction, plan.endpoint_residual(prediction.endpoint))
                .unwrap()
                .map(|(nll, ..)| nll)
        })
        .sum()
}

/// The independent 3D quadrature marginal NLL for a one-eta, one-kappa, K=2 subject.
pub(crate) fn oracle_nll_3d(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    omega: f64,
    pi: f64,
    intervals: usize,
) -> f64 {
    -mantra_reference::marginal_likelihood::reference_marginal_loglik_3d(
        |eta, kappa_0, kappa_1| data_nll(plan, subject, schedule, &[eta, kappa_0, kappa_1]),
        [[omega, 0.0, 0.0], [0.0, pi, 0.0], [0.0, 0.0, pi]],
        8.0,
        intervals,
    )
}

pub(crate) fn relative_error(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / reference.abs()
}

/// One-compartment first-order oral model shaped like the large-scale design (#16): `CL = 1`,
/// `V = 10`, `Ka = 0.8`, IIV on CL/V/Ka (`q = 3`) and every-dose independent IOV on Ka only
/// (`KAPPA_KA`, `r = 1`), proportional error.
pub(crate) fn oral_ka_iov_plan(pi: f64) -> ExecutableModelPlan {
    let exp_of = |fixed: &str, effects: &[&str]| {
        let sum: Vec<serde_json::Value> = effects
            .iter()
            .map(|id| json!({"op": "random_effect", "id": id}))
            .collect();
        let exponent = if sum.len() == 1 {
            sum[0].clone()
        } else {
            json!({"op": "add", "args": sum})
        };
        json!({"op": "multiply", "args": [
            {"op": "fixed", "id": fixed},
            {"op": "exp", "arg": exponent}
        ]})
    };
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-test-support-oral-ka",
            "parameters": [
                {"id": "CL", "value": 1.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": 0.8, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_CL", "ETA_V", "ETA_KA"],
                 "covariance": [[0.09, 0.018, 0.0], [0.018, 0.04, 0.0], [0.0, 0.0, 0.04]]},
                {
                    "id": "IOV", "effects": ["KAPPA_KA"], "covariance": [[pi * pi]],
                    "level": {"occasion": {
                        "trigger": {"kind": "dose"},
                        "sharing": {"mode": "independent"},
                        "before_first_boundary": "own_occasion"
                    }}
                }
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &["ETA_CL"])},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": exp_of("V", &["ETA_V"])},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": exp_of("Ka", &["ETA_KA", "KAPPA_KA"])}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "extravascular_first_order",
                 "clearance": "CL_i", "volume": "V_i", "absorption_rate": "Ka_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    }))
}

/// `doses` once-daily 100 mg oral doses; samples at the given hours after the given dose indices
/// (`(dose_index, hours_after)`), with values from the typical oral profile scaled by
/// `value_scale`. Every dose after the last sampled one is structurally non-informative.
pub(crate) fn oral_qd_subject(
    doses: usize,
    samples: &[(usize, f64)],
    value_scale: f64,
) -> SubjectEvents {
    let (k, ka, v) = (0.1_f64, 0.8_f64, 10.0_f64);
    let concentration = |t: f64| -> f64 {
        (0..doses)
            .map(|d| t - 24.0 * d as f64)
            .filter(|&dt| dt > 0.0)
            .map(|dt| 100.0 * ka / (v * (ka - k)) * (math::exp(-k * dt) - math::exp(-ka * dt)))
            .sum()
    };
    let mut events = Vec::new();
    for d in 0..doses {
        let time = 24.0 * d as f64;
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time,
            order: None,
            source_row: events.len(),
            event: EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: BTreeMap::new(),
            },
        });
        let mut own: Vec<f64> = samples
            .iter()
            .filter(|(index, _)| *index == d)
            .map(|(_, hours)| *hours)
            .collect();
        own.sort_by(f64::total_cmp);
        for hours in own {
            let t = time + hours;
            let row = events.len();
            events.push(observation(t, row, value_scale * concentration(t)));
        }
    }
    SubjectEvents {
        subject: SubjectId("s1".into()),
        events,
    }
}
