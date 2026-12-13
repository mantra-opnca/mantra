//! Issue #81 axis 1 item C, phase C-vi: the group+occasion production fit entry point
//! (`mantra_fit::group_occasion_fit::fit_trust_region_group_occasion`).
//!
//! Generates a synthetic multi-group, multi-occasion cohort under the model's own kernel (no
//! model misspecification confound) with a plain, MANTRA-independent xorshift RNG (the same
//! convention `crates/mantra-fit/tests/group_fit.rs` uses), fits from a deliberately perturbed
//! start, and checks the fit converges and recovers every parameter — including the occasion-
//! level `Pi` variance `group_fit.rs`'s own test has no analogue for — closer to the truth than
//! the perturbed start.
use mantra_types::math;

use mantra_data::{
    CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
    EventRecord, MissingnessDeclaration, SegmentedPopulation, SeriesValue, SubjectEvents,
};
use mantra_fit::group_occasion_fit::{fit_trust_region_group_occasion, GroupOccasionFitConfig};
use mantra_fit::FitConfig;
use mantra_model::{ExecutableModelPlan, RandomEffectLevel, RuntimePolicy};
use mantra_types::SubjectId;

const TRUE_CL: f64 = 5.0;
const TRUE_V: f64 = 20.0;
const TRUE_SIGMA_ADD: f64 = 0.3;
const TRUE_OMEGA_VAR: f64 = 0.04;
const TRUE_PI_VAR: f64 = 0.03;
const TRUE_SIGMA_GROUP_VAR: f64 = 0.09;
const N_GROUPS: usize = 4;
const SUBJECTS_PER_GROUP: usize = 3;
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
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

fn one_compartment_bolus(cl: f64, v: f64, dose: f64, t: f64) -> f64 {
    (dose / v) * math::exp(-(cl / v) * t)
}

/// One subject-level eta, one occasion-level kappa (every dose starts a new
/// occasion), one group-level kappa on a declared `SITE` covariate —
/// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_SITE)`.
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
            "id": "group-occasion-fit-test",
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

/// `N_OCCASIONS` doses, each with its own occasion boundary, `SAMPLE_TIMES.len()`
/// observations after each dose.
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
                    levels: (0..N_GROUPS).map(|g| format!("S{g}")).collect(),
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        },
    }
}

#[test]
fn fit_converges_and_recovers_every_parameter_closer_to_truth_than_the_perturbed_start() {
    let population = generate_population(0x9E37_79B9_7F4A_7C15);
    // Deliberately off in every block: fixed effect, omega, pi, and sigma_group all start far
    // from the generating truth.
    let start = group_occasion_model(3.0, TRUE_V, 0.6, 0.16, 0.12, 0.25);
    let config = GroupOccasionFitConfig {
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
    let result = fit_trust_region_group_occasion(&start, &population, &policy, &config)
        .expect("the group+occasion fit runs to completion");

    assert!(
        result.converged,
        "expected convergence within the iteration budget: {:?}",
        result.iterations.last()
    );
    // Fails under: a trust-region model without the log-determinant curvature, which crept along
    // the variance directions and was stopped by a relative plateau rule two orders of magnitude
    // above the gradient tolerance (issue #231).
    let final_gradient_norm = result.iterations.last().unwrap().gradient_norm;
    assert!(
        final_gradient_norm < config.fit.gradient_tolerance,
        "the fit should stop on its gradient tolerance, not on a plateau: {final_gradient_norm}"
    );
    assert_eq!(result.group_count, N_GROUPS);
    assert!(result.group_closures.iter().all(|g| g.converged));

    let cl_fit = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    let sigma_fit = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA")
        .unwrap()
        .value;
    let omega_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Subject))
        .unwrap()
        .covariance[0][0];
    let pi_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Occasion(_)))
        .unwrap()
        .covariance[0][0];
    let sigma_group_fit = result
        .model
        .random_effects
        .iter()
        .find(|b| matches!(b.level, RandomEffectLevel::Group { .. }))
        .unwrap()
        .covariance[0][0];

    assert!(
        (cl_fit - TRUE_CL).abs() < (3.0_f64 - TRUE_CL).abs(),
        "CL should move closer to {TRUE_CL} than the start (3.0): fitted {cl_fit}"
    );
    assert!(
        (cl_fit - TRUE_CL).abs() / TRUE_CL < 0.3,
        "CL should recover within 30% of {TRUE_CL}: fitted {cl_fit}"
    );
    assert!(
        (sigma_fit - TRUE_SIGMA_ADD).abs() < (0.6_f64 - TRUE_SIGMA_ADD).abs(),
        "SIGMA should move closer to {TRUE_SIGMA_ADD} than the start (0.6): fitted {sigma_fit}"
    );
    assert!(
        (omega_fit - TRUE_OMEGA_VAR).abs() < (0.16_f64 - TRUE_OMEGA_VAR).abs(),
        "omega variance should move closer to {TRUE_OMEGA_VAR} than the start (0.16): fitted \
{omega_fit}"
    );
    assert!(
        (pi_fit - TRUE_PI_VAR).abs() < (0.12_f64 - TRUE_PI_VAR).abs(),
        "pi variance should move closer to {TRUE_PI_VAR} than the start (0.12): fitted {pi_fit}"
    );
    assert!(
        (sigma_group_fit - TRUE_SIGMA_GROUP_VAR).abs() < (0.25_f64 - TRUE_SIGMA_GROUP_VAR).abs(),
        "sigma_group variance should move closer to {TRUE_SIGMA_GROUP_VAR} than the start \
(0.25): fitted {sigma_group_fit}"
    );

    let first_objective = result.iterations.first().unwrap().objective;
    assert!(
        result.objective < first_objective,
        "objective should decrease: {first_objective} -> {}",
        result.objective
    );
}

#[test]
fn a_group_only_model_is_rejected_by_name() {
    let population = generate_population(1);
    let mut plan = group_occasion_model(
        TRUE_CL,
        TRUE_V,
        TRUE_SIGMA_ADD,
        TRUE_OMEGA_VAR,
        TRUE_PI_VAR,
        TRUE_SIGMA_GROUP_VAR,
    );
    plan.occasion_block = None;
    let config = GroupOccasionFitConfig {
        fit: FitConfig::default(),
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy::default();
    let error = fit_trust_region_group_occasion(&plan, &population, &policy, &config)
        .expect_err("a group-only plan (no occasion block) must be rejected, not silently fit");
    assert!(error.to_string().contains("occasion-level"), "{error}");
}

/// Issue #81 axis 3 phase 10: a Subject-level residual-effect binding now fits end to end through
/// this experimental fitter (phase 5 only proved it was rejected rather than silently unapplied;
/// phase 10 built the real support).
#[test]
fn fits_a_subject_level_residual_effect_binding() {
    let package = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-fit-residual-binding-test",
            "parameters": [
                {"id": "CL", "value": TRUE_CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": TRUE_V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": TRUE_SIGMA_ADD, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV_CL", "effects": ["ETA_CL"], "covariance": [[TRUE_OMEGA_VAR]]},
                {"id": "IOV_CL", "effects": ["KAPPA_CL"], "covariance": [[TRUE_PI_VAR]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[TRUE_SIGMA_GROUP_VAR]],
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
            ],
            "residual_effects": [
                {"id": "ROG_SIGMA", "scale": "SIGMA", "effect": "ETA_CL"}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan: ExecutableModelPlan =
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
    let population = generate_population(1);
    let config = GroupOccasionFitConfig {
        fit: FitConfig::default(),
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy::default();
    let result = fit_trust_region_group_occasion(&plan, &population, &policy, &config)
        .expect("a Subject-level residual-effect binding should fit end to end");
    assert!(
        result.converged,
        "fit did not converge: {:?}",
        result.iterations.last()
    );
}

/// The `Group`-level (`KAPPA_SITE`) sibling of the test above — the genuinely new capability this
/// phase adds, exercising `require_single_group_tier`'s tier-0-only case combined with a live
/// occasion block on the real multi-group, multi-occasion fitter.
#[test]
fn fits_a_group_level_residual_effect_binding() {
    let package = serde_json::json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "group-occasion-fit-group-residual-binding-test",
            "parameters": [
                {"id": "CL", "value": TRUE_CL, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": TRUE_V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": TRUE_SIGMA_ADD, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV_CL", "effects": ["ETA_CL"], "covariance": [[TRUE_OMEGA_VAR]]},
                {"id": "IOV_CL", "effects": ["KAPPA_CL"], "covariance": [[TRUE_PI_VAR]],
                 "level": {"occasion": {
                     "trigger": {"kind": "dose"},
                     "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"}}},
                {"id": "IOG_SITE", "effects": ["KAPPA_SITE"], "covariance": [[TRUE_SIGMA_GROUP_VAR]],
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
            ],
            "residual_effects": [
                {"id": "ROG_SIGMA", "scale": "SIGMA", "effect": "KAPPA_SITE"}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    let plan: ExecutableModelPlan =
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
    assert_eq!(
        plan.residual_effect_bindings[0].level,
        mantra_model::ResidualEffectLevel::Group(0)
    );
    let population = generate_population(1);
    // This identity-metric MVP fitter (see the module doc) is documented as needing many
    // iterations on some cohorts; the bar here is material progress toward a stationary point, not
    // `converged`, mirroring `group_chain_fit.rs`'s own bar for its Group-level second-tier test.
    let config = GroupOccasionFitConfig {
        fit: FitConfig {
            max_iterations: 400,
            ..FitConfig::default()
        },
        logdet_step: 1e-4,
    };
    let policy = RuntimePolicy::default();
    let result = fit_trust_region_group_occasion(&plan, &population, &policy, &config)
        .expect("a Group-level residual-effect binding should fit end to end");
    let first_gradient_norm = result
        .iterations
        .first()
        .expect("at least one iteration")
        .gradient_norm;
    let last_gradient_norm = result
        .iterations
        .last()
        .expect("at least one iteration")
        .gradient_norm;
    assert!(
        result.converged || last_gradient_norm < 0.1 * first_gradient_norm,
        "expected convergence or the gradient norm to shrink by an order of magnitude, went from \
         {first_gradient_norm} to {last_gradient_norm}"
    );
}
