//! Shared support for issue #81 axis 1 item C, phase C-viii/C-xii: the naive-control recovery
//! fixture for the group+occasion combination (`tests/group_occasion_recovery.rs`'s own truth/
//! naive models, subject/population builders, and fitted-model accessors), reused by
//! `examples/group_occasion_recovery_evidence.rs` so the committed evidence numbers and the
//! every-commit test run identical code — the same split `support/group_hub_recovery.rs`
//! established for the group-only case.

#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_model::{ExecutableModelPlan, RandomEffectLevel};
use mantra_types::SubjectId;

pub const TRUE_CL: f64 = 5.0;
pub const TRUE_V: f64 = 20.0;
pub const TRUE_SIGMA_ADD: f64 = 0.3;
pub const TRUE_OMEGA_VAR: f64 = 0.04;
pub const TRUE_PI_VAR: f64 = 0.03;
pub const TRUE_SIGMA_GROUP_VAR: f64 = 0.09;
/// Issue #81 axis 1, phase C-xvi: the group+occasion+period triple's own period-tier variance —
/// distinct in scale from `TRUE_PI_VAR`/`TRUE_SIGMA_GROUP_VAR` so a misattribution between tiers
/// is visible rather than accidentally masked by two tiers sharing one true value.
pub const TRUE_RHO_VAR: f64 = 0.02;
pub const N_OCCASIONS: usize = 2;
/// Issue #81 axis 1, phase C-xvi: periods nested inside each occasion instance for the triple
/// fixture, exactly `group_occasion_hub_recovery.rs`'s own `DOSES = 4, every_nth: 2` convention
/// (2 occasions of 2 doses each; a plain `dose`-trigger period boundary opens once per dose within
/// its own occasion instance, so `PERIODS_PER_OCCASION` periods per occasion).
pub const PERIODS_PER_OCCASION: usize = 2;
const SAMPLE_TIMES: [f64; 2] = [0.5, 4.0];

pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn uniform(&mut self) -> f64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 11) as f64 / (1_u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * math::exp(-(cl / v) * t)
}

/// The true model: subject `ETA_CL`, occasion `KAPPA_CL`, group `KAPPA_SITE`.
pub fn group_occasion_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    pi_var: f64,
    sigma_group_var: f64,
) -> ExecutableModelPlan {
    let package = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-recovery-truth",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV_CL", "effects": ["ETA_CL"], "covariance": [[omega_var]]},
                {"id": "IOV_CL", "effects": ["KAPPA_CL"], "covariance": [[pi_var]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[sigma_group_var]],
                 "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}]},
                        {"op": "random_effect", "id": "KAPPA_SITE"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The naive control: identical except the group-level block is never declared at all —
/// `CL_i = CL * exp(ETA_CL + KAPPA_CL)`.
pub fn occasion_only_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    pi_var: f64,
) -> ExecutableModelPlan {
    let package = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-recovery-naive",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV_CL", "effects": ["ETA_CL"], "covariance": [[omega_var]]},
                {"id": "IOV_CL", "effects": ["KAPPA_CL"], "covariance": [[pi_var]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "random_effect", "id": "ETA_CL"},
                        {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The group+occasion+period triple's truth model (issue #81 axis 1, phase C-xvi): subject
/// `ETA_CL`, occasion `KAPPA_CL` (`every_nth: 2` — 2 doses per occasion instance), period
/// `KAPPA_PERIOD` nested inside it (plain `dose` trigger, so one period per dose within its own
/// occasion instance), group `KAPPA_SITE`. Extends [`group_occasion_model`] with exactly the
/// period block `group_occasion_hub_recovery.rs`'s own `group_occasion_period_linear_ramp_plan`
/// already uses for its closed-form oracle, so the two fixtures' schedules line up.
pub fn group_occasion_period_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    pi_var: f64,
    rho_var: f64,
    sigma_group_var: f64,
) -> ExecutableModelPlan {
    let package = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-period-recovery-truth",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV_CL", "effects": ["ETA_CL"], "covariance": [[omega_var]]},
                {"id": "IOV_CL", "effects": ["KAPPA_CL"], "covariance": [[pi_var]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose", "every_nth": 2},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOP_CL", "effects": ["KAPPA_PERIOD"], "covariance": [[rho_var]],
                 "level": {"period": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[sigma_group_var]],
                 "level": {"group": {"covariate": "SITE"}}}
            ],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": [
                        {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_PERIOD"}]},
                        {"op": "random_effect", "id": "KAPPA_SITE"}]}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// Naive control #1 for the triple (issue #81 axis 1, phase C-xvi): identical to
/// [`group_occasion_period_model`] except the group-level block is never declared —
/// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`. Fit via the sole production occasion+
/// period fitter, `fit_trust_region_occasion` (already period-capable, axis-2 phase
/// 4), so the missing group-level variance has nowhere to go but the subject tier, exactly
/// mirroring [`occasion_only_model`]'s own role for the pair.
pub fn occasion_period_only_model(
    cl: f64,
    v: f64,
    sigma_add: f64,
    omega_var: f64,
    pi_var: f64,
    rho_var: f64,
) -> ExecutableModelPlan {
    let package = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-period-recovery-naive-occasion-period",
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV_CL", "effects": ["ETA_CL"], "covariance": [[omega_var]]},
                {"id": "IOV_CL", "effects": ["KAPPA_CL"], "covariance": [[pi_var]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose", "every_nth": 2},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOP_CL", "effects": ["KAPPA_PERIOD"], "covariance": [[rho_var]],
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
            "components": [{"kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject_events(id: &str, site: &str, observations_by_occasion: &[Vec<f64>]) -> SubjectEvents {
    let covariate = EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(id.into()),
        time: 0.0,
        order: Some(-1),
        source_row: 0,
        event: EventKind::CovariateValue {
            covariate: "SITE".into(),
            value: Some(SeriesValue::Level(site.into())),
            missing: None,
        },
    };
    let mut events = vec![covariate];
    let mut row = 1;
    for (occasion, observations) in observations_by_occasion.iter().enumerate() {
        let dose_time = occasion as f64 * 24.0;
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time: dose_time,
            order: None,
            source_row: row,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        row += 1;
        for (&sample_time, &value) in SAMPLE_TIMES.iter().zip(observations) {
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(id.into()),
                time: dose_time + sample_time,
                order: None,
                source_row: row,
                event: EventKind::Observation { value },
            });
            row += 1;
        }
    }
    SubjectEvents {
        subject: SubjectId(id.into()),
        events,
    }
}

/// `n_groups` groups of `subjects_per_group` subjects each, `N_OCCASIONS` occasions per subject,
/// simulated under the truth model's own kernel with a plain, MANTRA-independent RNG.
pub fn generate_population(
    seed: u64,
    n_groups: usize,
    subjects_per_group: usize,
) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(n_groups * subjects_per_group);
    for group in 0..n_groups {
        let site = format!("S{group}");
        let kappa_group = TRUE_SIGMA_GROUP_VAR.sqrt() * rng.normal();
        for member in 0..subjects_per_group {
            let eta_i = TRUE_OMEGA_VAR.sqrt() * rng.normal();
            let observations_by_occasion: Vec<Vec<f64>> = (0..N_OCCASIONS)
                .map(|_| {
                    let kappa_occasion = TRUE_PI_VAR.sqrt() * rng.normal();
                    let cl_i = TRUE_CL * math::exp(eta_i + kappa_occasion + kappa_group);
                    SAMPLE_TIMES
                        .iter()
                        .map(|&t| {
                            let pred = one_compartment_bolus(cl_i, TRUE_V, 100.0, t);
                            (pred + TRUE_SIGMA_ADD * rng.normal()).max(0.01)
                        })
                        .collect()
                })
                .collect();
            let id = format!("g{group}s{member}");
            subjects.push(subject_events(&id, &site, &observations_by_occasion));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical {
                    levels: (0..n_groups).map(|g| format!("S{g}")).collect(),
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

/// `n_groups` groups of `subjects_per_group` subjects each, `N_OCCASIONS` occasions of
/// `PERIODS_PER_OCCASION` periods each (`N_OCCASIONS * PERIODS_PER_OCCASION` doses total, one per
/// period instance — issue #81 axis 1, phase C-xvi), simulated under the triple truth model's own
/// kernel with the same plain, MANTRA-independent RNG [`generate_population`] uses. `kappa_period`
/// is drawn once per period instance, nested inside its own occasion's `kappa_occasion` draw,
/// exactly mirroring how [`generate_population`] nests `kappa_group` outside `kappa_occasion`.
pub fn generate_population_with_period(
    seed: u64,
    n_groups: usize,
    subjects_per_group: usize,
) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(n_groups * subjects_per_group);
    for group in 0..n_groups {
        let site = format!("S{group}");
        let kappa_group = TRUE_SIGMA_GROUP_VAR.sqrt() * rng.normal();
        for member in 0..subjects_per_group {
            let eta_i = TRUE_OMEGA_VAR.sqrt() * rng.normal();
            let mut observations_by_dose: Vec<Vec<f64>> =
                Vec::with_capacity(N_OCCASIONS * PERIODS_PER_OCCASION);
            for _occasion in 0..N_OCCASIONS {
                let kappa_occasion = TRUE_PI_VAR.sqrt() * rng.normal();
                for _period in 0..PERIODS_PER_OCCASION {
                    let kappa_period = TRUE_RHO_VAR.sqrt() * rng.normal();
                    let cl_i =
                        TRUE_CL * math::exp(eta_i + kappa_occasion + kappa_period + kappa_group);
                    observations_by_dose.push(
                        SAMPLE_TIMES
                            .iter()
                            .map(|&t| {
                                let pred = one_compartment_bolus(cl_i, TRUE_V, 100.0, t);
                                (pred + TRUE_SIGMA_ADD * rng.normal()).max(0.01)
                            })
                            .collect(),
                    );
                }
            }
            let id = format!("g{group}s{member}");
            subjects.push(subject_events(&id, &site, &observations_by_dose));
        }
    }
    let total_records = subjects.iter().map(|s| s.events.len()).sum();
    SegmentedPopulation {
        subjects,
        total_records,
        declarations: EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical {
                    levels: (0..n_groups).map(|g| format!("S{g}")).collect(),
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

pub fn omega_variance(random_effects: &[mantra_model::RandomEffectBlock]) -> f64 {
    random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Subject))
        .unwrap()
        .covariance[0][0]
}

pub fn pi_variance(random_effects: &[mantra_model::RandomEffectBlock]) -> f64 {
    random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Occasion(_)))
        .unwrap()
        .covariance[0][0]
}

pub fn rho_variance(random_effects: &[mantra_model::RandomEffectBlock]) -> Option<f64> {
    random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Period(_)))
        .map(|b| b.covariance[0][0])
}

pub fn sigma_group_variance(random_effects: &[mantra_model::RandomEffectBlock]) -> Option<f64> {
    random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Group { .. }))
        .map(|b| b.covariance[0][0])
}

pub fn cl(model: &mantra_model::ScientificModel) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value
}

pub fn sigma_add(model: &mantra_model::ScientificModel) -> f64 {
    model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA")
        .unwrap()
        .value
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}
