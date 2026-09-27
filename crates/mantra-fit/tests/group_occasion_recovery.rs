//! Issue #81 axis 1 item C, phase C-viii: validation evidence for the group+occasion combination
//! (`mantra_fit::group_occasion_fit::fit_trust_region_group_occasion_experimental`) beyond
//! `group_occasion_fit.rs`'s own single-cohort recovery check — a naive control on the *same*
//! simulated data, mirroring phase 4b-ii-G's own primary-evidence pattern for the group-only case
//! ("a naive control has nowhere for the group-level variance to go but the subject-level one").
//!
//! Here the naive control is `fit_trust_region_occasion_experimental` (the sole production
//! occasion-only fitter) on a model that never declares the group-level block at all, fit to
//! exactly the same cohort `fit_trust_region_group_occasion_experimental` recovers — showing the
//! missing group-level variance component gets misattributed to the subject-level one it collapses
//! into, not merely that the group+occasion fit itself runs.

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_fit::group_occasion_fit::{
    fit_trust_region_group_occasion_experimental, GroupOccasionFitConfig,
};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion_experimental, OccasionFitConfig, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{ExecutableModelPlan, RandomEffectLevel, RuntimePolicy};
use mantra_types::SubjectId;

const TRUE_CL: f64 = 5.0;
const TRUE_V: f64 = 20.0;
const TRUE_SIGMA_ADD: f64 = 0.3;
const TRUE_OMEGA_VAR: f64 = 0.04;
const TRUE_PI_VAR: f64 = 0.03;
const TRUE_SIGMA_GROUP_VAR: f64 = 0.09;
const N_GROUPS: usize = 8;
const SUBJECTS_PER_GROUP: usize = 4;
const N_OCCASIONS: usize = 2;
const SAMPLE_TIMES: [f64; 2] = [0.5, 4.0];

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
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
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * (-(cl / v) * t).exp()
}

/// The true model: subject `ETA_CL`, occasion `KAPPA_CL`, group `KAPPA_SITE` — the group+occasion
/// fixture `group_occasion_fit.rs` also uses, unchanged.
fn group_occasion_model(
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
/// `CL_i = CL * exp(ETA_CL + KAPPA_CL)` — the model a modeller reaches for having only ever
/// declared subject/occasion tiers, fit to the *same* simulated data.
fn occasion_only_model(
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

fn subject_events(id: &str, site: &str, observations_by_occasion: &[Vec<f64>]) -> SubjectEvents {
    let covariate = EventRecord {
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

fn generate_population(seed: u64) -> SegmentedPopulation {
    let mut rng = Rng::new(seed);
    let mut subjects = Vec::with_capacity(N_GROUPS * SUBJECTS_PER_GROUP);
    for group in 0..N_GROUPS {
        let site = format!("S{group}");
        let kappa_group = TRUE_SIGMA_GROUP_VAR.sqrt() * rng.normal();
        for member in 0..SUBJECTS_PER_GROUP {
            let eta_i = TRUE_OMEGA_VAR.sqrt() * rng.normal();
            let observations_by_occasion: Vec<Vec<f64>> = (0..N_OCCASIONS)
                .map(|_| {
                    let kappa_occasion = TRUE_PI_VAR.sqrt() * rng.normal();
                    let cl_i = TRUE_CL * (eta_i + kappa_occasion + kappa_group).exp();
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
                    levels: (0..N_GROUPS).map(|g| format!("S{g}")).collect(),
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

fn omega_variance(random_effects: &[mantra_model::RandomEffectBlock]) -> f64 {
    random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Subject))
        .unwrap()
        .covariance[0][0]
}

#[test]
fn naive_occasion_only_control_misattributes_the_group_variance_to_the_subject_tier() {
    let population = generate_population(0x81_0C0D_E081_0C0D);

    // The group+occasion fit: deliberately perturbed start in every block.
    let group_occasion_start = group_occasion_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let group_occasion_config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 100,
        ..RuntimePolicy::default()
    };
    let group_occasion_result = fit_trust_region_group_occasion_experimental(
        &group_occasion_start,
        &population,
        &policy,
        &group_occasion_config,
    )
    .expect("the group+occasion fit runs to completion");
    assert!(group_occasion_result.converged);
    let group_occasion_omega = omega_variance(&group_occasion_result.model.random_effects);

    // The naive control: same data, same perturbed subject/occasion start, but the model never
    // declares a group-level block at all.
    let naive_start = occasion_only_model(3.0, TRUE_V, 0.6, 0.16, 0.12);
    let naive_config = OccasionFitConfig {
        fit: FitConfig {
            max_iterations: 60,
            gradient_tolerance: 1e-4,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStartWithPredictor,
        logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference { step: 1e-4 },
    };
    let naive_result =
        fit_trust_region_occasion_experimental(&naive_start, &population, &policy, &naive_config)
            .expect("the naive occasion-only fit runs to completion");
    assert!(naive_result.converged);
    let naive_omega = omega_variance(&naive_result.model.random_effects);

    println!(
        "true subject variance: {TRUE_OMEGA_VAR:.4}, true group variance: {TRUE_SIGMA_GROUP_VAR:.4}"
    );
    println!(
        "group+occasion fit subject variance: {group_occasion_omega:.4} \
         (rel. err {:.1}%)",
        (group_occasion_omega - TRUE_OMEGA_VAR).abs() / TRUE_OMEGA_VAR * 100.0
    );
    println!(
        "naive occasion-only control subject variance: {naive_omega:.4} (rel. err {:.1}%)",
        (naive_omega - TRUE_OMEGA_VAR).abs() / TRUE_OMEGA_VAR * 100.0
    );

    // The operational point of a naive control (mirroring phase 4b-ii-G's own group-only
    // finding): with nowhere else for the group-level variance to go, the naive fit's own
    // subject-level variance is biased substantially higher than the group+occasion fit's own,
    // on exactly the same simulated cohort.
    assert!(
        naive_omega > group_occasion_omega,
        "expected the naive occasion-only control's subject variance ({naive_omega}) to exceed \
         the group+occasion fit's own ({group_occasion_omega}) -- the group-level variance has \
         nowhere else to go"
    );
    assert!(
        (group_occasion_omega - TRUE_OMEGA_VAR).abs() < (naive_omega - TRUE_OMEGA_VAR).abs(),
        "expected the group+occasion fit's subject variance ({group_occasion_omega}) to be \
         closer to the truth ({TRUE_OMEGA_VAR}) than the naive control's ({naive_omega})"
    );
}
