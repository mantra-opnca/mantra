//! Shared generator, oracles and model builders for issue #81 Stage 2a phase 6 (parameter
//! recovery for a genuine 3-tier `Period`-inside-`Occasion`-inside-`Subject` model, against an
//! independent oracle, plus a naive 2-tier-collapsed control).
//!
//! Used by `tests/nested_period_recovery.rs` and `examples/nested_period_recovery_evidence.rs`,
//! so the committed evidence and the every-commit test exercise identical code. The nonlinear
//! one-compartment fixture here is a fresh copy of the shape already exercised by
//! `crates/mantra-fit/src/occasion_fit.rs`'s own `period_iov_plan`/`period_synthetic_cohort` (that
//! module's builders are `pub(crate)`, so this file does not import them across the crate
//! boundary) — same truth/start values, same "every_nth: 2" occasion / "every dose" period design
//! that keeps Pi and Rho identifiable from each other (issue #81 Stage 2a phase 4's own
//! coincident-boundary finding).

#![allow(dead_code)]
use mantra_types::math;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::observation_nll;
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace_and_period, simulate_subject_occasion_aware_with_period,
};
use mantra_engine::occasions::{build_subject_period_schedule, build_subject_schedule};
use mantra_fit::occasion_fit::{
    fit_trust_region_occasion, OccasionFitConfig, OccasionFitResult, OccasionInnerTreatment,
};
use mantra_fit::FitConfig;
use mantra_information::LogdetGradientCandidate;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::SubjectId;
use serde_json::json;

/// `(CL, V, omega^2, pi^2, rho^2, sigma_add)` — identical to `occasion_fit.rs`'s own
/// `PERIOD_TRUTH`/`PERIOD_START`, so this evidence and that regression test describe the same
/// scientific scenario.
pub const TRUTH: (f64, f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.05, 0.2);
pub const START: (f64, f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.01, 0.4);

/// A plain xorshift + Box-Muller, so the generated cohorts owe nothing to the production RNG
/// (adapted from `tests/support/mbma.rs`'s own `Rng`).
pub struct Rng(pub u64);

impl Rng {
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u1)).sqrt() * math::cos(2.0 * std::f64::consts::PI * u2)
    }
}

pub fn one_compartment_package(
    id: &str,
    cl: f64,
    v: f64,
    omega_variance: f64,
    pi_variance: f64,
    rho_variance: Option<f64>,
    sigma_add: f64,
) -> serde_json::Value {
    let mut random_effects = vec![
        json!({"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]}),
        json!({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
               "level": {"occasion": {"trigger": {"kind": "dose", "every_nth": 2},
                         "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
    ];
    let mut clearance_terms = vec![
        json!({"op": "random_effect", "id": "ETA_CL"}),
        json!({"op": "random_effect", "id": "KAPPA_CL"}),
    ];
    if let Some(rho_variance) = rho_variance {
        random_effects.push(json!({"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[rho_variance]],
               "level": {"period": {"trigger": {"kind": "dose"},
                         "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}));
        clearance_terms.push(json!({"op": "random_effect", "id": "KAPPA_PERIOD"}));
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": id,
            "parameters": [
                {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "add", "args": clearance_terms}}
                ]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [
                {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                 "clearance": "CL_i", "volume": "V_i"}
            ],
            "endpoints": [
                {"id": "DV", "component": "PK", "prediction": "central_concentration",
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
            ]
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {}
    })
}

/// The true 3-tier model: `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`.
pub fn truth_plan(
    cl: f64,
    v: f64,
    omega_variance: f64,
    pi_variance: f64,
    rho_variance: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = one_compartment_package(
        "nested-period-recovery-truth",
        cl,
        v,
        omega_variance,
        pi_variance,
        Some(rho_variance),
        sigma_add,
    );
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// The naive 2-tier-collapsed control: `CL_i = CL * exp(ETA_CL + KAPPA_CL)` — the period-level
/// random effect and its block removed entirely, the direct analogue of issue #52's own
/// IIV-only-vs-true-IOV naive control (`crates/mantra-engine/examples/
/// iov_variance_component_evidence.rs`'s `eta_only_objective`), one tier deeper: this model is
/// fitted to data that was actually simulated with a real period effect.
pub fn naive_plan(
    cl: f64,
    v: f64,
    omega_variance: f64,
    pi_variance: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = one_compartment_package(
        "nested-period-recovery-naive",
        cl,
        v,
        omega_variance,
        pi_variance,
        None,
        sigma_add,
    );
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `n` subjects, `k` occasions of 2 doses each (so `k` occasion groups, `2k` period groups per
/// subject — genuinely nested, not coincident-boundary), simulated through the real production
/// kernel at `truth` with seeded Gaussian latent draws and residual noise — independent replicates
/// for a bias/recovery table, not the fixed no-RNG pattern `occasion_fit.rs`'s own regression
/// fixture uses for a single convergence check.
pub fn cohort(truth: &ExecutableModelPlan, seed: u64, n: usize, k: usize) -> SegmentedPopulation {
    compile_events(&cohort_records(truth, seed, n, k)).unwrap()
}

/// The raw records `cohort` compiles, exposed separately so a fixture-writing caller can dump
/// them to disk in `mantra.events/v1alpha5` shape without recompiling.
pub fn cohort_records(
    truth: &ExecutableModelPlan,
    seed: u64,
    n: usize,
    k: usize,
) -> Vec<EventRecord> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let omega = TRUTH.2.sqrt();
    let pi = TRUTH.3.sqrt();
    let rho = TRUTH.4.sqrt();
    let sigma = TRUTH.5;
    let occasion_rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let period_rule = &truth.period_block.as_ref().unwrap().rule;
    let mut records = Vec::new();
    for i in 0..n {
        let subject = SubjectId(format!("subject-{i:03}"));
        let mut design: Vec<(f64, Option<f64>)> = Vec::new();
        for occasion in 0..k {
            let base = occasion as f64 * 24.0;
            design.push((base, Some(100.0)));
            design.push((base + 1.0, None));
            design.push((base + 12.0, Some(100.0)));
            design.push((base + 13.0, None));
        }
        let template: Vec<EventRecord> = design
            .iter()
            .enumerate()
            .map(|(row, &(time, amount))| EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time,
                order: None,
                source_row: records.len() + row,
                event: match amount {
                    Some(amount) => EventKind::Dose {
                        administration: mantra_data::DoseAdministration::Iv,
                        amount: Some(amount),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: Default::default(),
                    },
                    None => EventKind::Observation { value: 0.0 },
                },
            })
            .collect();
        let subject_events = SubjectEvents {
            subject: subject.clone(),
            events: template.clone(),
        };
        let occasion_schedule = build_subject_schedule(occasion_rule, &subject_events).unwrap();
        assert_eq!(occasion_schedule.group_count(), k);
        let period_schedule =
            build_subject_period_schedule(&occasion_schedule, period_rule, &subject_events)
                .unwrap();
        assert_eq!(period_schedule.group_count(), 2 * k);
        let mut latent = vec![omega * rng.normal()];
        latent.extend((0..k).map(|_| pi * rng.normal()));
        latent.extend((0..2 * k).map(|_| rho * rng.normal()));
        let predictions = simulate_subject_occasion_aware_with_period(
            truth,
            &subject_events,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut predicted = predictions.iter();
        for record in template {
            let event = match record.event {
                EventKind::Observation { .. } => {
                    let prediction = predicted.next().unwrap().prediction;
                    EventKind::Observation {
                        value: prediction + sigma * rng.normal(),
                    }
                }
                other => other,
            };
            records.push(EventRecord {
                endpoint: None,
                event,
                ..record
            });
        }
    }
    records
}

pub struct Fitted {
    pub cl: f64,
    pub v: f64,
    pub omega_variance: f64,
    pub pi_variance: f64,
    pub rho_variance: Option<f64>,
    pub sigma_add: f64,
    pub converged: bool,
    pub gradient_norm: f64,
    pub metric: String,
}

fn occasion_policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-7,
        eta_max_iterations: 200,
        ..RuntimePolicy::default()
    }
}

fn occasion_fit_config() -> OccasionFitConfig {
    OccasionFitConfig {
        fit: FitConfig {
            // Issue #81 Stage 2a phase 4's own regression test needed a larger budget and a looser
            // gradient tolerance than the occasion-only case: one more variance-component block to
            // move (Rho, alongside CL/V/omega/pi/sigma).
            max_iterations: 300,
            gradient_tolerance: 1e-3,
            ..FitConfig::default()
        },
        inner: OccasionInnerTreatment::WarmStart,
        logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
            step: 1e-4,
        },
        metric_density: Default::default(),
    }
}

/// Fits `plan` to `population` through `fit_trust_region_occasion` — the sole
/// production entry point for occasion/period-level fitting (`mantra fit`/the default `Rtr`
/// rejects every occasion-level model outright, unrelated to issue #81).
pub fn fit(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Fitted {
    let result: OccasionFitResult =
        fit_trust_region_occasion(plan, population, &occasion_policy(), &occasion_fit_config())
            .expect("the occasion-aware fitter runs");
    let fixed_cl = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "CL")
        .unwrap()
        .value;
    let fixed_v = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "V")
        .unwrap()
        .value;
    let sigma_add = result
        .model
        .parameters
        .iter()
        .find(|p| p.id.0 == "SIGMA_ADD")
        .unwrap()
        .value;
    let fitted = load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": result.model,
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap();
    Fitted {
        cl: fixed_cl,
        v: fixed_v,
        omega_variance: fitted.omega[0][0],
        pi_variance: fitted.occasion_block.as_ref().unwrap().pi[0][0],
        rho_variance: fitted.period_block.as_ref().map(|block| block.rho[0][0]),
        sigma_add,
        converged: result.converged,
        gradient_norm: result
            .iterations
            .last()
            .map_or(f64::NAN, |iteration| iteration.gradient_norm),
        metric: result.metric,
    }
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

// ---- exact linear-in-latent oracle (issue #52's own "linear_control", one tier deeper) ---------

/// `dA/dt = RATE + ETA_RATE + KAPPA_RATE + KAPPA_PERIOD`, additive error: predictions exactly
/// linear in every latent, so Laplace is exact and disagreement with the independent dense
/// Gaussian marginal is a defect, not an approximation — the direct sibling of `crates/
/// mantra-engine/examples/iov_variance_component_evidence.rs`'s own `linear_ramp_plan`, extended
/// with a period tier.
pub fn linear_ramp_period_plan(
    omega: f64,
    pi: f64,
    rho: f64,
    sigma_add: f64,
) -> ExecutableModelPlan {
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "nested-period-recovery-linear-ramp",
            "parameters": [
                {"id": "RATE", "value": 0.5, "unit": {"symbol": "mg/h"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA", "value": sigma_add, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_RATE"], "covariance": [[omega * omega]]},
                {"id": "IOV", "effects": ["KAPPA_RATE"], "covariance": [[pi * pi]],
                 "level": {"occasion": {"trigger": {"kind": "dose", "every_nth": 2},
                           "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}},
                {"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[rho * rho]],
                 "level": {"period": {"trigger": {"kind": "dose"},
                           "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}
            ],
            "individual_parameters": [
                {"id": "RATE_i", "unit": {"symbol": "mg/h"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"},
                    {"op": "random_effect", "id": "ETA_RATE"},
                    {"op": "random_effect", "id": "KAPPA_RATE"},
                    {"op": "random_effect", "id": "KAPPA_PERIOD"}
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
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn linear_ramp_subject(name: &str, doses: usize) -> SubjectEvents {
    let mut events = Vec::new();
    for d in 0..doses {
        let time = 24.0 * d as f64;
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time,
            order: None,
            source_row: events.len(),
            event: EventKind::Dose {
                administration: mantra_data::DoseAdministration::Iv,
                amount: Some(5.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for offset in [6.0, 20.0] {
            let row = events.len();
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(name.into()),
                time: time + offset,
                order: None,
                source_row: row,
                event: EventKind::Observation { value: 0.0 },
            });
        }
    }
    SubjectEvents {
        subject: SubjectId(name.into()),
        events,
    }
}

/// One subject's exact-linear design: `y`, the typical-value `mean`, and `Z` whose column `j` is
/// `d(prediction)/d(latent_j)` — checked against the kernel at unit latents before being trusted,
/// exactly as `iov_variance_component_evidence.rs`'s own `linear_control` does one tier shallower.
struct LinearSubject {
    y: Vec<f64>,
    mean: Vec<f64>,
    z: Vec<Vec<f64>>,
}

fn linear_subject_design(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    doses: usize,
    max_design_check: &mut f64,
) -> LinearSubject {
    let occasion_rule = &plan
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let period_rule = &plan.period_block.as_ref().unwrap().rule;
    let occasion_schedule = build_subject_schedule(occasion_rule, subject).unwrap();
    let k = occasion_schedule.group_count();
    let period_schedule =
        build_subject_period_schedule(&occasion_schedule, period_rule, subject).unwrap();
    let m = period_schedule.group_count();
    let width = 1 + k + m;
    let (mut y, mut mean, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for event in &subject.events {
        if let EventKind::Observation { value } = event.event {
            let t = event.time;
            let doses_so_far = (0..doses).filter(|d| 24.0 * *d as f64 <= t).count() as f64;
            y.push(value);
            mean.push(5.0 * doses_so_far + 0.5 * t);
            let mut row = vec![t];
            // Doses are 24h apart and the occasion trigger is `every_nth: 2`, so each occasion
            // group spans two doses (48h); the period trigger fires on every dose, so each period
            // group is exactly one dose-to-next-dose window (24h).
            row.extend((0..k).map(|g| (t - 48.0 * g as f64).clamp(0.0, 48.0)));
            row.extend((0..m).map(|g| (t - 24.0 * g as f64).clamp(0.0, 24.0)));
            z.push(row);
        }
    }
    let at = |latent: &[f64]| -> Vec<f64> {
        simulate_subject_occasion_aware_with_period(
            plan,
            subject,
            &occasion_schedule,
            Some(&period_schedule),
            latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
    };
    let base = at(&vec![0.0; width]);
    for (i, prediction) in base.iter().enumerate() {
        *max_design_check = max_design_check.max((prediction - mean[i]).abs());
    }
    for j in 0..width {
        let mut unit = vec![0.0; width];
        unit[j] = 1.0;
        for (i, prediction) in at(&unit).iter().enumerate() {
            *max_design_check = max_design_check.max((prediction - base[i] - z[i][j]).abs());
        }
    }
    LinearSubject { y, mean, z }
}

pub struct ExactOracleResult {
    pub reference_nll: f64,
    pub laplace_nll: f64,
    pub design_matrix_max_abs_kernel_mismatch: f64,
}

/// The exact control: builds `Z`/`G` for `reference_gaussian_marginal_loglik` from
/// `linear_ramp_period_plan`'s own event times and occasion/period group assignment, `G`
/// block-diagonal `diag(omega^2, pi^2 * I_k, rho^2 * I_m)` matching `LatentPrior`'s declared
/// `Omega (+) (I_K tensor Pi) (+) (I_M tensor Rho)` structure, and compares the sum against the
/// production Laplace value (`joint_laplace`, exact here since the model is linear).
#[allow(clippy::needless_range_loop)]
pub fn exact_reference(
    omega: f64,
    pi: f64,
    rho: f64,
    sigma_add: f64,
    subjects: usize,
) -> ExactOracleResult {
    const DOSES: usize = 4;
    let truth = linear_ramp_period_plan(omega, pi, rho, sigma_add);
    let mut max_design_check = 0.0_f64;
    let mut reference_nll = 0.0;
    let mut laplace_nll = 0.0;
    for i in 0..subjects {
        let name = format!("L{i:02}");
        let subject = linear_ramp_subject(&name, DOSES);
        // Simulate at a fixed, reproducible latent draw (not a stochastic replicate — this section
        // checks agreement at declared variance components, not recovery).
        let mut rng = Rng(0xA5A5_5A5A_1234_5678_u64.wrapping_add(i as u64));
        let occasion_rule = &truth
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let period_rule = &truth.period_block.as_ref().unwrap().rule;
        let occasion_schedule = build_subject_schedule(occasion_rule, &subject).unwrap();
        let period_schedule =
            build_subject_period_schedule(&occasion_schedule, period_rule, &subject).unwrap();
        let k = occasion_schedule.group_count();
        let m = period_schedule.group_count();
        let mut latent = vec![omega * rng.normal()];
        latent.extend((0..k).map(|_| pi * rng.normal()));
        latent.extend((0..m).map(|_| rho * rng.normal()));
        let predictions = simulate_subject_occasion_aware_with_period(
            &truth,
            &subject,
            &occasion_schedule,
            Some(&period_schedule),
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        let mut observed_subject = subject.clone();
        let mut predicted = predictions.iter();
        for event in &mut observed_subject.events {
            if let EventKind::Observation { value } = &mut event.event {
                *value = predicted.next().unwrap().prediction + sigma_add * rng.normal();
            }
        }
        let design = linear_subject_design(&truth, &observed_subject, DOSES, &mut max_design_check);
        let width = 1 + k + m;
        let mut g = vec![vec![0.0; width]; width];
        g[0][0] = omega * omega;
        for index in 1..(1 + k) {
            g[index][index] = pi * pi;
        }
        for index in (1 + k)..width {
            g[index][index] = rho * rho;
        }
        reference_nll += -mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik(
            &design.y,
            &design.mean,
            &vec![sigma_add * sigma_add; design.y.len()],
            &design.z,
            &g,
        );
        let laplace = evaluate_subject_occasion_aware_laplace_and_period(
            &truth,
            &observed_subject,
            &occasion_schedule,
            Some(&period_schedule),
            1e-10,
            200,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap();
        laplace_nll += laplace.laplace_nll;
    }
    ExactOracleResult {
        reference_nll,
        laplace_nll,
        design_matrix_max_abs_kernel_mismatch: max_design_check,
    }
}

// ---- smallest nonlinear 3-scalar oracle (K=1 occasion, M=1 nested period) -----------------------

/// A single subject with exactly one dose: `every_nth: 2` never fires a second occasion boundary,
/// and the period's own "every dose" trigger produces exactly one period group coinciding with it
/// — the smallest genuinely-3-scalar case (one eta, one kappa, one rho), the direct analogue of
/// issue #52's own "smallest oracle that covers one eta plus two kappa" (`reference_marginal_
/// loglik_3d`'s own doc), one tier deeper. This is a value-agreement check (does the production
/// period-aware Laplace kernel marginalize the third tier correctly?), not an identifiability
/// check — [`cohort`]'s richer, non-coincident design is what tests recovery.
fn oracle_subject() -> SubjectEvents {
    let name = "oracle-subject";
    let mut events = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(name.into()),
        time: 0.0,
        order: None,
        source_row: 0,
        event: EventKind::Dose {
            administration: mantra_data::DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    }];
    for (row, &t) in [1.0, 4.0, 8.0, 16.0].iter().enumerate() {
        events.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time: t,
            order: None,
            source_row: row + 1,
            event: EventKind::Observation { value: 0.0 },
        });
    }
    SubjectEvents {
        subject: SubjectId(name.into()),
        events,
    }
}

pub struct OracleProfilePoint {
    pub omega: f64,
    pub pi: f64,
    pub rho: f64,
    pub oracle_nll: f64,
    pub laplace_nll: f64,
}

/// Profiles the K=1/M=1 nonlinear case's production Laplace value against
/// `reference_marginal_loglik_3d` over a small `(omega, pi, rho)` grid, at a fixed observed
/// subject (simulated once at the grid's own truth point).
pub fn oracle_profile(intervals: usize, grid: &[(f64, f64, f64)]) -> Vec<OracleProfilePoint> {
    let (truth_omega, truth_pi, truth_rho) = grid[0];
    let truth = truth_plan(
        TRUTH.0,
        TRUTH.1,
        truth_omega.powi(2),
        truth_pi.powi(2),
        truth_rho.powi(2),
        TRUTH.5,
    );
    let occasion_rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("test")
        .unwrap();
    let period_rule = &truth.period_block.as_ref().unwrap().rule;
    let subject = oracle_subject();
    let occasion_schedule = build_subject_schedule(occasion_rule, &subject).unwrap();
    assert_eq!(occasion_schedule.group_count(), 1);
    let period_schedule =
        build_subject_period_schedule(&occasion_schedule, period_rule, &subject).unwrap();
    assert_eq!(period_schedule.group_count(), 1);
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let latent = [
        truth_omega * rng.normal(),
        truth_pi * rng.normal(),
        truth_rho * rng.normal(),
    ];
    let predictions = simulate_subject_occasion_aware_with_period(
        &truth,
        &subject,
        &occasion_schedule,
        Some(&period_schedule),
        &latent,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let mut observed = subject.clone();
    let mut predicted = predictions.iter();
    for event in &mut observed.events {
        if let EventKind::Observation { value } = &mut event.event {
            *value = predicted.next().unwrap().prediction + TRUTH.5 * rng.normal();
        }
    }
    grid.iter()
        .map(|&(omega, pi, rho)| {
            let model = truth_plan(
                TRUTH.0,
                TRUTH.1,
                omega.powi(2),
                pi.powi(2),
                rho.powi(2),
                TRUTH.5,
            );
            let oracle_nll = -reference_marginal_likelihood_3d_wrapper(
                &model,
                &observed,
                &occasion_schedule,
                &period_schedule,
                omega,
                pi,
                rho,
                intervals,
            );
            let laplace = evaluate_subject_occasion_aware_laplace_and_period(
                &model,
                &observed,
                &occasion_schedule,
                Some(&period_schedule),
                1e-10,
                200,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            OracleProfilePoint {
                omega,
                pi,
                rho,
                oracle_nll,
                laplace_nll: laplace.laplace_nll,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn reference_marginal_likelihood_3d_wrapper(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    occasion_schedule: &mantra_engine::occasions::SubjectOccasionSchedule,
    period_schedule: &mantra_engine::occasions::SubjectPeriodSchedule,
    omega: f64,
    pi: f64,
    rho: f64,
    intervals: usize,
) -> f64 {
    mantra_reference::marginal_likelihood::reference_marginal_loglik_3d(
        |eta, kappa, period_kappa| {
            observation_nll(
                &simulate_subject_occasion_aware_with_period(
                    model,
                    subject,
                    occasion_schedule,
                    Some(period_schedule),
                    &[eta, kappa, period_kappa],
                    GenericOdeSolverPolicy::default(),
                )
                .unwrap(),
                model.primary_residual(),
            )
            .unwrap()
        },
        [[omega, 0.0, 0.0], [0.0, pi, 0.0], [0.0, 0.0, rho]],
        8.0,
        intervals,
    )
}
