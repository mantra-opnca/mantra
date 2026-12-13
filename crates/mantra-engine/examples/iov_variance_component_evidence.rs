//! Variance-component evidence for issue #52 Stage 2, RQ2–RQ4: how well ω (IIV) and π (IOV) are
//! recovered under every-dose IOV, how they are identified individually and at the population
//! level, and how the objective behaves as π → 0.
//!
//! **Estimator (research, not production).** θ and σ are held at truth; only `(log ω, log π)` is
//! searched, by a bounded Nelder–Mead on the population sum of per-subject occasion-aware Laplace
//! NLLs (`evaluate_population_occasion_aware`). `π` is bounded below by `PI_MIN`; an estimate at
//! that bound is a boundary hit and stays in every denominator. Fitting with a Π block is Stage 4.
//!
//! **Treatments.** `joint_laplace` (the reference), and the composed pipeline (structural trimming,
//! relative-information screening at 0.01, `block_elimination` along the lookahead Jacobian with the
//! lookahead-1 nats check) at nats tolerances 0.01 and 0.1. Evidence settings, not Gate 1 defaults.
//!
//! **Sections.**
//! - `linear_control`: a model linear in eta and kappa, where Laplace is exact, against the
//!   independent dense Gaussian marginal (`reference_gaussian_marginal_loglik`).
//! - `oracle_profile`: a nonlinear K = 2 design, population Laplace profile in π against the 3D
//!   quadrature oracle, so Laplace variance-component bias is measured directly.
//! - `continuity`: occasion-aware Laplace as π → 0 against the eta-only (IIV-only) objective.
//! - `information`: observed information in `(log ω², log π²)` at truth by central differences,
//!   population and per subject, across designs.
//! - `profile_smoothness`: fine π profiles of the composed objective against joint, whose per-subject
//!   block/fallback switches make the population objective discontinuous.
//! - `recovery`: simulation–estimation replicates, with the IIV-only misspecified fit and the
//!   likelihood-ratio statistic for π.
//! - `cohort` (own mode): the #16 K = 181 cohort, as is (true π = 0) and stochastically resimulated
//!   at π = 0.3, profiled in π at the truth θ and Ω.
//!
//! `--mode smoke` is inline in `just validation`; `--mode full` and `--mode cohort` run on demand.
//! `validation/scripts/verify_iov_variance_components.py` and `plot_iov_variance_components.py`
//! check and render the report.
use mantra_types::math;

use mantra_data::{
    compile_event_document, load_event_document, DoseAdministration, EventKind, EventRecord,
    SegmentedPopulation, SubjectEvents,
};
use mantra_engine::block_elimination::BlockSearchDirection;
use mantra_engine::composed_latent_treatment::{
    CarryOverCheck, CarryOverTolerance, CarryOverTreatment, ComposedLatentTreatmentPolicy,
    ScreeningRule, PRODUCTION_MODE_GUARD, PRODUCTION_SCREENING_NATS,
};
use mantra_engine::observation_nll;
use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware, OccasionPopulationEvaluation, OccasionPopulationSettings,
    OccasionPopulationTreatment, OccasionSubjectOutcome,
    PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS,
};
use mantra_engine::occasions::build_subject_schedule;
use mantra_engine::simulate::{
    simulate_subject_occasion_aware_stochastic, simulate_subject_stochastic, SimulationConfig,
};
use mantra_engine::{evaluate_population, SubjectEvaluation};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_reference::marginal_likelihood::{
    reference_gaussian_marginal_loglik, reference_marginal_loglik_3d,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PI_MIN: f64 = 1e-3;
const PI_MAX: f64 = 3.0;
const OMEGA_BOUNDS: (f64, f64) = (1e-2, 3.0);
const OMEGA_TRUE: f64 = 0.3;
const SIGMA_PROP: f64 = 0.1;
/// The same gradient-norm tolerance the other IOV evidence uses. At `1e-8` the mode searches stop
/// reporting convergence on subjects whose values are already identical to a looser run's, because
/// the prior precision `1/π²` scales the gradient: a tolerance that does not scale with it measures
/// nothing at small `π`.
const TOLERANCE: f64 = 1e-6;
const MAX_ITERATIONS: usize = 100;
/// Composed evidence settings, not Gate 1 defaults.
/// Gate 1's per-coordinate screening allowance, the value it chose.
const SCREENING_NATS_THRESHOLD: f64 = PRODUCTION_SCREENING_NATS;
/// The limits swept for the block mode's distance from the prior mean, in prior sd. Gate 1 chose
/// the last of them; the sweep is what shows why the looser two are not enough.
const MODE_GUARD_SWEEP: [f64; 3] = [6.0, 4.0, PRODUCTION_MODE_GUARD];
const RELATIVE_THRESHOLD: f64 = 0.01;
const SEED: u64 = 20260915;

// ---------------------------------------------------------------------------------------------
// Models and designs
// ---------------------------------------------------------------------------------------------

/// Where the occasion effect acts: on the same parameter as the subject effect (CL), or on a
/// different one (Ka).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Placement {
    SameParameter,
    DifferentParameter,
}

impl Placement {
    fn label(self) -> &'static str {
        match self {
            Placement::SameParameter => "kappa_on_cl",
            Placement::DifferentParameter => "kappa_on_ka",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Sampling {
    /// Four samples per dosing interval (1, 3, 8, 20 h).
    Rich,
    /// One sample per interval, rotating through 1, 3, 8, 20 h.
    Sparse,
}

impl Sampling {
    fn label(self) -> &'static str {
        match self {
            Sampling::Rich => "rich",
            Sampling::Sparse => "sparse",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Design {
    placement: Placement,
    doses: usize,
    sampling: Sampling,
    subjects: usize,
}

impl Design {
    fn label(&self) -> String {
        format!(
            "{}_k{}_{}",
            self.placement.label(),
            self.doses,
            self.sampling.label()
        )
    }
}

fn compile(package: Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One-compartment oral model, `CL_i = CL·exp(ETA_CL [+ KAPPA])`, `Ka_i = Ka [·exp(KAPPA)]`,
/// proportional error. `pi = None` is the same model without its occasion block (IIV only).
fn oral_plan(placement: Placement, omega: f64, pi: Option<f64>) -> ExecutableModelPlan {
    let exp_of = |fixed: &str, effects: &[&str]| {
        let args: Vec<Value> = effects
            .iter()
            .map(|id| json!({"op": "random_effect", "id": id}))
            .collect();
        let exponent = if args.len() == 1 {
            args[0].clone()
        } else {
            json!({"op": "add", "args": args})
        };
        json!({"op": "multiply", "args": [{"op": "fixed", "id": fixed}, {"op": "exp", "arg": exponent}]})
    };
    let with_kappa = pi.is_some();
    let (cl_effects, ka) = match (placement, with_kappa) {
        (Placement::SameParameter, true) => {
            (vec!["ETA_CL", "KAPPA"], json!({"op": "fixed", "id": "Ka"}))
        }
        (Placement::DifferentParameter, true) => (vec!["ETA_CL"], exp_of("Ka", &["KAPPA"])),
        (_, false) => (vec!["ETA_CL"], json!({"op": "fixed", "id": "Ka"})),
    };
    let mut random_effects =
        vec![json!({"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega * omega]]})];
    if let Some(pi) = pi {
        random_effects.push(json!({
            "id": "IOV", "effects": ["KAPPA"], "covariance": [[pi * pi]],
            "level": {"occasion": {
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"
            }}
        }));
    }
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": format!("iov-variance-components-{}", placement.label()),
            "parameters": [
                {"id": "CL", "value": 1.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 10.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "Ka", "value": 0.8, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": SIGMA_PROP, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": exp_of("CL", &cl_effects)},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
                {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": ka}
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

/// `dA/dt = RATE + ETA + KAPPA`, additive error: predictions exactly linear in every latent.
fn linear_ramp_plan(omega: f64, pi: f64, sigma_add: f64) -> ExecutableModelPlan {
    compile(json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "iov-variance-components-linear-ramp",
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

fn record(subject: &str, time: f64, source_row: usize, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row,
        event,
    }
}

fn oral_dose(amount: f64) -> EventKind {
    EventKind::Dose {
        administration: DoseAdministration::Extravascular,
        amount: Some(amount),
        rate: None,
        duration: None,
        lag: None,
        bioavailability: None,
        tags: BTreeMap::new(),
    }
}

/// `doses` doses every 24 h with the given per-interval sample offsets; observation values are
/// placeholders that simulation replaces.
fn subject_events(
    name: &str,
    doses: usize,
    administration: EventKind,
    offsets: impl Fn(usize) -> Vec<f64>,
) -> SubjectEvents {
    let mut events = Vec::new();
    for d in 0..doses {
        let time = 24.0 * d as f64;
        events.push(record(name, time, events.len(), administration.clone()));
        for offset in offsets(d) {
            let row = events.len();
            events.push(record(
                name,
                time + offset,
                row,
                EventKind::Observation { value: 1.0 },
            ));
        }
    }
    SubjectEvents {
        subject: SubjectId(name.into()),
        events,
    }
}

fn design_population(design: &Design) -> SegmentedPopulation {
    const TIMES: [f64; 4] = [1.0, 3.0, 8.0, 20.0];
    let subjects: Vec<SubjectEvents> = (0..design.subjects)
        .map(|i| {
            let sampling = design.sampling;
            subject_events(
                &format!("S{i:03}"),
                design.doses,
                oral_dose(100.0),
                move |d| match sampling {
                    Sampling::Rich => TIMES.to_vec(),
                    Sampling::Sparse => vec![TIMES[(d + i) % 4]],
                },
            )
        })
        .collect();
    population(subjects)
}

fn population(subjects: Vec<SubjectEvents>) -> SegmentedPopulation {
    SegmentedPopulation {
        total_records: subjects.iter().map(|s| s.events.len()).sum(),
        subjects,
        declarations: Default::default(),
    }
}

/// Replaces every observation value with a simulated one, drawn from `plan` (occasion-aware when
/// it has an occasion block, eta-only otherwise: both use the same eta and residual streams).
fn simulate_population(
    plan: &ExecutableModelPlan,
    template: &SegmentedPopulation,
    replicate: usize,
    run_id: &str,
) -> SegmentedPopulation {
    let config = SimulationConfig {
        seed: SEED,
        run_id: Some(run_id.into()),
        ..SimulationConfig::default()
    };
    let subjects = template
        .subjects
        .iter()
        .map(|subject| {
            let records = match &plan.occasion_block {
                Some(block) => {
                    let schedule = build_subject_schedule(
                        block.observed_rule("this example").unwrap(),
                        subject,
                    )
                    .unwrap();
                    simulate_subject_occasion_aware_stochastic(
                        plan, subject, &schedule, replicate, &config,
                    )
                    .unwrap()
                    .records
                }
                None => simulate_subject_stochastic(plan, subject, replicate, &config).unwrap(),
            };
            let by_row: BTreeMap<usize, f64> = records
                .iter()
                .filter_map(|r| r.simulated_observation.map(|value| (r.source_row, value)))
                .collect();
            let mut subject = subject.clone();
            for event in &mut subject.events {
                if let EventKind::Observation { value } = &mut event.event {
                    *value = by_row[&event.source_row];
                }
            }
            subject
        })
        .collect();
    population(subjects)
}

// ---------------------------------------------------------------------------------------------
// Objectives
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Treatment {
    name: &'static str,
    treatment: OccasionPopulationTreatment,
}

fn composed(nats_tolerance: f64) -> OccasionPopulationTreatment {
    OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
        structural_marginalization: true,
        screening: ScreeningRule::RelativeInformation {
            threshold: RELATIVE_THRESHOLD,
        },
        carry_over: CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::LookaheadOneStep {
                tolerance: CarryOverTolerance::Absolute {
                    nats: nats_tolerance,
                },
            },
            direction: BlockSearchDirection::LookaheadJacobian,
            mode_guard: None,
        },
    })
}

/// A composed policy with every Gate 1 knob explicit.
fn composed_with(
    screening: ScreeningRule,
    tolerance: CarryOverTolerance,
    mode_guard: Option<f64>,
) -> OccasionPopulationTreatment {
    OccasionPopulationTreatment::Composed(ComposedLatentTreatmentPolicy {
        structural_marginalization: true,
        screening,
        carry_over: CarryOverTreatment::BlockElimination {
            check: CarryOverCheck::LookaheadOneStep { tolerance },
            direction: BlockSearchDirection::LookaheadJacobian,
            mode_guard,
        },
    })
}

fn relative_screening() -> ScreeningRule {
    ScreeningRule::RelativeInformation {
        threshold: RELATIVE_THRESHOLD,
    }
}

fn nats_screening() -> ScreeningRule {
    ScreeningRule::EstimatedNats {
        nats_threshold: SCREENING_NATS_THRESHOLD,
        subject_budget: None,
    }
}

fn absolute(nats: f64) -> CarryOverTolerance {
    CarryOverTolerance::Absolute { nats }
}

/// One guarded evaluation: its objective against the `joint_laplace` reference, what the population
/// estimate said before and after any budget pass, and what the guards actually did.
#[allow(clippy::too_many_arguments)]
fn guard_row(
    name: &str,
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    treatment: OccasionPopulationTreatment,
    budget: Option<f64>,
    omega: f64,
    pi: f64,
    reference: Option<f64>,
) -> Value {
    let model = with_variance_components(plan, omega, pi);
    let settings = OccasionPopulationSettings {
        population_carry_over_budget: budget,
        ..settings(treatment)
    };
    let started = Instant::now();
    let evaluation = evaluate_population_occasion_aware(&model, data, &settings).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    json!({
        "variant": name,
        "nll": evaluation.objective,
        "offset_vs_joint": evaluation.objective.zip(reference).map(|(c, j)| c - j),
        "estimated_carry_over_error_nats": evaluation.estimated_carry_over_error_nats,
        "estimated_carry_over_error_nats_after_budget":
            evaluation.estimated_carry_over_error_nats_after_budget,
        "budget_reruns": evaluation.budget_reruns,
        "fallback_subjects": evaluation.fallback_subjects,
        "non_converged_subjects": evaluation.non_converged_subjects,
        "max_block_mode_prior_distance": max_block_mode_prior_distance(&evaluation),
        "wall_time_s": seconds,
    })
}

/// The largest block-mode distance from the prior mean, in prior standard deviations, over the
/// subjects that kept a block result — the quantity `mode_guard` gates on.
fn max_block_mode_prior_distance(evaluation: &OccasionPopulationEvaluation) -> f64 {
    evaluation
        .subjects
        .iter()
        .filter_map(|outcome| {
            let OccasionSubjectOutcome::Evaluated(subject) = outcome else {
                return None;
            };
            let composed = subject.composed.as_ref()?;
            if composed.fallback.is_some() {
                return None;
            }
            Some(composed.block_attempt.as_ref()?.max_group_prior_distance)
        })
        .fold(0.0, f64::max)
}

/// Decision Gate 1's three guards, on the design and the large-π points where a per-subject nats
/// tolerance was shown not to be enough (`validation/iov/README.md` §6): a far root survived the
/// 0.01 tolerance at 60 subjects, and screening's relative rule shifted the π → 0 limit.
fn guards(design: &Design, pis: &[f64], budget: f64) -> Value {
    let truth = oral_plan(design.placement, OMEGA_TRUE, Some(0.3));
    // The same dataset the profile-smoothness section uses, so the far root is the same one.
    let data = simulate_population(&truth, &design_population(design), 0, "profile_smoothness");
    let rows: Vec<Value> = pis
        .iter()
        .map(|&pi| {
            let mut tally = Tally::default();
            let reference = occasion_objective(
                &truth,
                &data,
                OccasionPopulationTreatment::JointLaplace,
                OMEGA_TRUE,
                pi,
                &mut tally,
            )
            .objective;
            let row = |name: &str, treatment, budget| {
                guard_row(
                    name, &truth, &data, treatment, budget, OMEGA_TRUE, pi, reference,
                )
            };
            let baseline = composed_with(relative_screening(), absolute(0.01), None);
            let mut variants = vec![
                row("relative_screening_tol_0_01", baseline, None),
                row(
                    "nats_screening_tol_0_01",
                    composed_with(nats_screening(), absolute(0.01), None),
                    None,
                ),
            ];
            for limit in MODE_GUARD_SWEEP {
                variants.push(row(
                    &format!("nats_screening_mode_guard_{limit}"),
                    composed_with(nats_screening(), absolute(0.01), Some(limit)),
                    None,
                ));
            }
            variants.push(row(
                "nats_screening_population_budget",
                composed_with(nats_screening(), absolute(0.01), None),
                Some(budget),
            ));
            // Both guards together, each at the value Gate 1 chose.
            variants.push(row(
                "nats_screening_mode_guard_and_budget",
                composed_with(
                    nats_screening(),
                    absolute(0.01),
                    Some(PRODUCTION_MODE_GUARD),
                ),
                Some(budget),
            ));
            json!({"pi": pi, "joint_laplace_nll": reference, "variants": variants,
                   "joint_tally": tally.json()})
        })
        .collect();
    json!({
        "description": "Decision Gate 1's guards on the design that kept a far root: the nats screening rule, a sweep of the block-mode prior-range guard, and the population carry-over budget, each against joint_laplace at the same (omega, pi).",
        "design": design.label(), "subjects": design.subjects,
        "screening_nats_threshold": SCREENING_NATS_THRESHOLD,
        "mode_guard_sweep": MODE_GUARD_SWEEP,
        "population_budget_nats": budget,
        "rows": rows,
    })
}

fn treatments() -> [Treatment; 3] {
    [
        Treatment {
            name: "joint_laplace",
            treatment: OccasionPopulationTreatment::JointLaplace,
        },
        Treatment {
            name: "composed_tol_0_01",
            treatment: composed(0.01),
        },
        Treatment {
            name: "composed_tol_0_1",
            treatment: composed(0.1),
        },
    ]
}

fn settings(treatment: OccasionPopulationTreatment) -> OccasionPopulationSettings {
    OccasionPopulationSettings {
        treatment,
        tolerance: TOLERANCE,
        max_iterations: MAX_ITERATIONS,
        generic_ode_solver: Default::default(),
        population_carry_over_budget: None,
    }
}

fn with_variance_components(
    plan: &ExecutableModelPlan,
    omega: f64,
    pi: f64,
) -> ExecutableModelPlan {
    plan.with_omega(&[vec![omega * omega]])
        .unwrap()
        .with_pi(&[vec![pi * pi]])
        .unwrap()
}

/// What each subject that could not be evaluated says, so a point with no objective names why.
fn failure_messages(evaluation: &OccasionPopulationEvaluation) -> Vec<Value> {
    evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            OccasionSubjectOutcome::Failed(failure) => {
                Some(json!({"subject": failure.subject.0, "message": failure.message}))
            }
            OccasionSubjectOutcome::Evaluated(_) => None,
        })
        .collect()
}

/// Counts every evaluation's failures and non-convergence, so an estimate never hides them.
#[derive(Debug, Default, Clone)]
struct Tally {
    evaluations: usize,
    failed_evaluations: usize,
    /// The distinct things failed subjects said, in the order first met.
    failure_messages: Vec<String>,
    non_converged_subject_evaluations: usize,
    fallback_subject_evaluations: usize,
}

impl Tally {
    fn add(&mut self, evaluation: &OccasionPopulationEvaluation) {
        self.evaluations += 1;
        if evaluation.objective.is_none() {
            self.failed_evaluations += 1;
        }
        for outcome in &evaluation.subjects {
            if let OccasionSubjectOutcome::Failed(failure) = outcome {
                if !self.failure_messages.contains(&failure.message) {
                    self.failure_messages.push(failure.message.clone());
                }
            }
        }
        self.non_converged_subject_evaluations += evaluation.non_converged_subjects;
        self.fallback_subject_evaluations += evaluation.fallback_subjects;
    }

    fn json(&self) -> Value {
        json!({
            "evaluations": self.evaluations,
            "failed_evaluations": self.failed_evaluations,
            "failure_messages": self.failure_messages,
            "non_converged_subject_evaluations": self.non_converged_subject_evaluations,
            "fallback_subject_evaluations": self.fallback_subject_evaluations,
        })
    }
}

fn occasion_objective(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    treatment: OccasionPopulationTreatment,
    omega: f64,
    pi: f64,
    tally: &mut Tally,
) -> OccasionPopulationEvaluation {
    let model = with_variance_components(plan, omega, pi);
    let evaluation =
        evaluate_population_occasion_aware(&model, data, &settings(treatment)).unwrap();
    tally.add(&evaluation);
    evaluation
}

fn eta_only_objective(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    omega: f64,
) -> Option<f64> {
    let model = plan.with_omega(&[vec![omega * omega]]).unwrap();
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..RuntimePolicy::default()
    };
    evaluate_population(&model, data, &policy)
        .ok()
        .and_then(|evaluation| evaluation.objective)
}

fn subject_laplace(evaluation: &OccasionPopulationEvaluation) -> Vec<f64> {
    evaluation
        .subjects
        .iter()
        .map(|outcome| match outcome {
            OccasionSubjectOutcome::Evaluated(e) => e.laplace_nll,
            OccasionSubjectOutcome::Failed(_) => f64::NAN,
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------------------------

/// Bounded Nelder–Mead on `f` over a box; points are projected onto the box before evaluation, so
/// an optimum on a bound is reached and reported there. Deterministic.
fn nelder_mead(
    f: &mut dyn FnMut(&[f64]) -> f64,
    start: &[f64],
    step: f64,
    lower: &[f64],
    upper: &[f64],
    max_evaluations: usize,
) -> (Vec<f64>, f64, usize) {
    let n = start.len();
    let project = |x: &[f64]| -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, v)| v.clamp(lower[i], upper[i]))
            .collect()
    };
    let mut evaluations = 0;
    let mut eval = |x: &[f64], evaluations: &mut usize| {
        *evaluations += 1;
        let value = f(x);
        if value.is_finite() {
            value
        } else {
            f64::INFINITY
        }
    };
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::new();
    let x0 = project(start);
    let f0 = eval(&x0, &mut evaluations);
    simplex.push((x0.clone(), f0));
    for i in 0..n {
        let mut x = x0.clone();
        x[i] += step;
        if x[i] > upper[i] {
            x[i] = x0[i] - step;
        }
        let x = project(&x);
        let fx = eval(&x, &mut evaluations);
        simplex.push((x, fx));
    }
    while evaluations < max_evaluations {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let spread = simplex[n].1 - simplex[0].1;
        let size = simplex
            .iter()
            .skip(1)
            .map(|(x, _)| {
                x.iter()
                    .zip(&simplex[0].0)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        if spread.abs() < 1e-7 && size < 1e-4 {
            break;
        }
        let centroid: Vec<f64> = (0..n)
            .map(|i| simplex[..n].iter().map(|(x, _)| x[i]).sum::<f64>() / n as f64)
            .collect();
        let towards = |t: f64, from: &[f64]| -> Vec<f64> {
            project(
                &centroid
                    .iter()
                    .zip(from)
                    .map(|(c, w)| c + t * (c - w))
                    .collect::<Vec<_>>(),
            )
        };
        let worst = simplex[n].0.clone();
        let reflected = towards(1.0, &worst);
        let fr = eval(&reflected, &mut evaluations);
        if fr < simplex[0].1 {
            let expanded = towards(2.0, &worst);
            let fe = eval(&expanded, &mut evaluations);
            simplex[n] = if fe < fr {
                (expanded, fe)
            } else {
                (reflected, fr)
            };
        } else if fr < simplex[n - 1].1 {
            simplex[n] = (reflected, fr);
        } else {
            let contracted = if fr < simplex[n].1 {
                towards(0.5, &worst)
            } else {
                towards(-0.5, &worst)
            };
            let fc = eval(&contracted, &mut evaluations);
            if fc < simplex[n].1.min(fr) {
                simplex[n] = (contracted, fc);
            } else {
                let best = simplex[0].0.clone();
                for vertex in simplex.iter_mut().skip(1) {
                    let x = project(
                        &vertex
                            .0
                            .iter()
                            .zip(&best)
                            .map(|(v, b)| b + 0.5 * (v - b))
                            .collect::<Vec<_>>(),
                    );
                    let fx = eval(&x, &mut evaluations);
                    *vertex = (x, fx);
                }
            }
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    (simplex[0].0.clone(), simplex[0].1, evaluations)
}

/// Golden-section minimization of a scalar function on `[lo, hi]`.
fn golden(f: &mut dyn FnMut(f64) -> f64, mut lo: f64, mut hi: f64, tolerance: f64) -> (f64, f64) {
    let ratio = 0.618_033_988_749_895;
    let mut c = hi - ratio * (hi - lo);
    let mut d = lo + ratio * (hi - lo);
    let (mut fc, mut fd) = (f(c), f(d));
    while hi - lo > tolerance {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - ratio * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + ratio * (hi - lo);
            fd = f(d);
        }
    }
    if fc < fd {
        (c, fc)
    } else {
        (d, fd)
    }
}

struct Estimate {
    omega: f64,
    pi: f64,
    objective: f64,
    at_pi_bound: bool,
    evaluations: usize,
    tally: Tally,
}

fn estimate_variance_components(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    treatment: OccasionPopulationTreatment,
) -> Estimate {
    let mut tally = Tally::default();
    let mut objective = |x: &[f64]| {
        occasion_objective(
            plan,
            data,
            treatment,
            math::exp(x[0]),
            math::exp(x[1]),
            &mut tally,
        )
        .objective
        .unwrap_or(f64::INFINITY)
    };
    // A fixed start that is neither truth nor a bound.
    let start = [math::ln(0.5_f64), math::ln(0.15_f64)];
    let lower = [math::ln(OMEGA_BOUNDS.0), math::ln(PI_MIN)];
    let upper = [math::ln(OMEGA_BOUNDS.1), math::ln(PI_MAX)];
    let (x, value, evaluations) = nelder_mead(&mut objective, &start, 0.4, &lower, &upper, 140);
    Estimate {
        omega: math::exp(x[0]),
        pi: math::exp(x[1]),
        objective: value,
        at_pi_bound: x[1] <= math::ln(PI_MIN) + 1e-2,
        evaluations,
        tally,
    }
}

// ---------------------------------------------------------------------------------------------
// Sections
// ---------------------------------------------------------------------------------------------

/// Laplace is exact for a model linear in its latent vector with additive error, so the occasion-aware
/// population objective must equal the independent dense Gaussian marginal at every (ω, π).
fn linear_control() -> Value {
    const SIGMA_ADD: f64 = 0.4;
    const DOSES: usize = 4;
    let times = |d: usize| vec![6.0 + 4.0 * (d % 3) as f64, 20.0];
    let template = population(
        (0..12)
            .map(|i| {
                subject_events(
                    &format!("L{i:02}"),
                    DOSES,
                    EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(5.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: BTreeMap::new(),
                    },
                    times,
                )
            })
            .collect(),
    );
    let truth = linear_ramp_plan(0.2, 0.15, SIGMA_ADD);
    let data = simulate_population(&truth, &template, 0, "linear_control");

    // The design matrix, derived from the event times alone: A(t) = Σ doses + ∫(RATE + η + κ_g).
    // It is checked against the kernel at unit latents before it is trusted.
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let mut max_design_check = 0.0_f64;
    /// One subject's observations, their typical-value means, and the design matrix `Z` whose
    /// column `j` is `∂y/∂latent_j`.
    struct LinearSubject {
        y: Vec<f64>,
        mean: Vec<f64>,
        z: Vec<Vec<f64>>,
    }
    let subjects: Vec<LinearSubject> = data
        .subjects
        .iter()
        .map(|subject| {
            let schedule = build_subject_schedule(rule, subject).unwrap();
            let k = schedule.group_count();
            let (mut y, mut mean, mut z) = (Vec::new(), Vec::new(), Vec::new());
            for event in &subject.events {
                if let EventKind::Observation { value } = event.event {
                    let t = event.time;
                    let doses = (0..DOSES).filter(|d| 24.0 * *d as f64 <= t).count() as f64;
                    y.push(value);
                    mean.push(5.0 * doses + 0.5 * t);
                    let mut row = vec![t];
                    row.extend((0..k).map(|g| (t - 24.0 * g as f64).clamp(0.0, 24.0)));
                    z.push(row);
                }
            }
            let at = |latent: &[f64]| -> Vec<f64> {
                simulate_subject_occasion_aware(
                    &truth,
                    subject,
                    &schedule,
                    latent,
                    Default::default(),
                )
                .unwrap()
                .into_iter()
                .map(|p| p.prediction)
                .collect()
            };
            let base = at(&vec![0.0; 1 + k]);
            for (i, prediction) in base.iter().enumerate() {
                max_design_check = max_design_check.max((prediction - mean[i]).abs());
            }
            for j in 0..1 + k {
                let mut unit = vec![0.0; 1 + k];
                unit[j] = 1.0;
                for (i, prediction) in at(&unit).iter().enumerate() {
                    max_design_check = max_design_check.max((prediction - base[i] - z[i][j]).abs());
                }
            }
            LinearSubject { y, mean, z }
        })
        .collect();
    let reference = |omega: f64, pi: f64| -> f64 {
        subjects
            .iter()
            .map(|subject| {
                let k = subject.z[0].len() - 1;
                let mut g = vec![vec![0.0; 1 + k]; 1 + k];
                g[0][0] = omega * omega;
                for (index, row) in g.iter_mut().enumerate().skip(1).take(k) {
                    row[index] = pi * pi;
                }
                -reference_gaussian_marginal_loglik(
                    &subject.y,
                    &subject.mean,
                    &vec![SIGMA_ADD * SIGMA_ADD; subject.y.len()],
                    &subject.z,
                    &g,
                )
            })
            .sum()
    };

    let mut points = Vec::new();
    let mut max_abs_difference = BTreeMap::new();
    for (omega, pi) in [(0.2, 0.15), (0.1, 0.4), (0.5, 0.05), (0.3, PI_MIN)] {
        let exact = reference(omega, pi);
        let mut row = json!({"omega": omega, "pi": pi, "reference_nll": exact});
        for treatment in [treatments()[0], treatments()[1]] {
            let mut tally = Tally::default();
            let value =
                occasion_objective(&truth, &data, treatment.treatment, omega, pi, &mut tally)
                    .objective;
            let difference = value.map(|v| v - exact);
            let entry = max_abs_difference.entry(treatment.name).or_insert(0.0_f64);
            *entry = entry.max(difference.map_or(f64::INFINITY, f64::abs));
            row[treatment.name] =
                json!({"laplace_nll": value, "difference": difference, "tally": tally.json()});
        }
        points.push(row);
    }
    // Both searches run on the same exact objective, so their estimates must agree with the
    // reference's own minimizer.
    let reference_estimate = {
        let mut f = |x: &[f64]| reference(math::exp(x[0]), math::exp(x[1]));
        let (x, value, evaluations) = nelder_mead(
            &mut f,
            &[math::ln(0.5_f64), math::ln(0.15_f64)],
            0.4,
            &[math::ln(OMEGA_BOUNDS.0), math::ln(PI_MIN)],
            &[math::ln(OMEGA_BOUNDS.1), math::ln(PI_MAX)],
            140,
        );
        json!({"omega": math::exp(x[0]), "pi": math::exp(x[1]), "objective": value, "evaluations": evaluations})
    };
    let joint_estimate =
        estimate_variance_components(&truth, &data, OccasionPopulationTreatment::JointLaplace);
    json!({
        "description": "Model linear in eta and kappa (generic_ode ramp, additive error): Laplace is exact, so the population objective must equal the independent dense Gaussian marginal.",
        "subjects": subjects.len(), "doses": DOSES,
        "design_matrix_max_abs_kernel_mismatch": max_design_check,
        "points": points,
        "max_abs_difference": max_abs_difference,
        "reference_estimate": reference_estimate,
        "joint_laplace_estimate": {
            "omega": joint_estimate.omega, "pi": joint_estimate.pi,
            "objective": joint_estimate.objective, "evaluations": joint_estimate.evaluations,
            "tally": joint_estimate.tally.json(),
        },
    })
}

/// Nonlinear K = 2 (two doses), κ on Ka: population Laplace profile in π against the independent 3D
/// quadrature oracle, at ω = truth. Shows the Laplace variance-component bias directly.
fn oracle_profile(subjects: usize, intervals: usize, grid: &[f64]) -> Value {
    let design = Design {
        placement: Placement::DifferentParameter,
        doses: 2,
        sampling: Sampling::Rich,
        subjects,
    };
    let truth = oral_plan(design.placement, OMEGA_TRUE, Some(0.3));
    let data = simulate_population(&truth, &design_population(&design), 0, "oracle_profile");
    let rule = &truth
        .occasion_block
        .as_ref()
        .unwrap()
        .observed_rule("this example")
        .unwrap();
    let schedules: Vec<_> = data
        .subjects
        .iter()
        .map(|s| build_subject_schedule(rule, s).unwrap())
        .collect();
    let rows: Vec<Value> =
        mantra_exec::map_outer_items(mantra_exec::Axis::Point, None, grid, |&pi| {
            let model = with_variance_components(&truth, OMEGA_TRUE, pi);
            let oracle: f64 = data
                .subjects
                .iter()
                .zip(&schedules)
                .map(|(subject, schedule)| {
                    -reference_marginal_loglik_3d(
                        |eta, k0, k1| {
                            observation_nll(
                                &simulate_subject_occasion_aware(
                                    &model,
                                    subject,
                                    schedule,
                                    &[eta, k0, k1],
                                    Default::default(),
                                )
                                .unwrap(),
                                model.primary_residual(),
                            )
                            .unwrap()
                        },
                        [[OMEGA_TRUE, 0.0, 0.0], [0.0, pi, 0.0], [0.0, 0.0, pi]],
                        8.0,
                        intervals,
                    )
                })
                .sum();
            let mut tally = Tally::default();
            let joint = occasion_objective(
                &truth,
                &data,
                OccasionPopulationTreatment::JointLaplace,
                OMEGA_TRUE,
                pi,
                &mut tally,
            )
            .objective;
            json!({"pi": pi, "oracle_nll": oracle, "joint_laplace_nll": joint,
                   "laplace_minus_oracle": joint.map(|j| j - oracle), "tally": tally.json()})
        })
        .unwrap();
    let argmin = |key: &str| {
        rows.iter()
            .filter_map(|r| Some((r["pi"].as_f64()?, r[key].as_f64()?)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(pi, _)| pi)
    };
    json!({
        "description": "K = 2, kappa on Ka, rich sampling: population profile in pi at omega = truth, joint_laplace against the 3D quadrature oracle.",
        "design": design.label(), "subjects": subjects, "oracle_intervals": intervals,
        "rows": rows,
        "oracle_argmin_pi": argmin("oracle_nll"), "laplace_argmin_pi": argmin("joint_laplace_nll"),
    })
}

/// As π → 0 the occasion-aware objective must approach the eta-only objective of the same model
/// without its occasion block, with a gap shrinking like π².
fn continuity(design: &Design) -> Value {
    let truth = oral_plan(design.placement, OMEGA_TRUE, Some(0.3));
    let iiv = oral_plan(design.placement, OMEGA_TRUE, None);
    let data = simulate_population(&truth, &design_population(design), 0, "continuity");
    let eta_only = eta_only_objective(&iiv, &data, OMEGA_TRUE);
    let rows: Vec<Value> = [0.1, 0.03, 0.01, 3e-3, PI_MIN]
        .iter()
        .map(|&pi| {
            let mut tally = Tally::default();
            let joint = occasion_objective(
                &truth,
                &data,
                OccasionPopulationTreatment::JointLaplace,
                OMEGA_TRUE,
                pi,
                &mut tally,
            )
            .objective;
            let composed_value =
                occasion_objective(&truth, &data, composed(0.01), OMEGA_TRUE, pi, &mut tally)
                    .objective;
            // The same pipeline with the nats screening rule in place of the relative one: the
            // only difference between these two columns is which coordinates screening pinned.
            let nats_screened = occasion_objective(
                &truth,
                &data,
                composed_with(nats_screening(), absolute(0.01), None),
                OMEGA_TRUE,
                pi,
                &mut tally,
            )
            .objective;
            json!({
                "pi": pi,
                "joint_laplace_nll": joint,
                "composed_tol_0_01_nll": composed_value,
                "composed_nats_screening_nll": nats_screened,
                "joint_minus_eta_only": joint.zip(eta_only).map(|(j, e)| j - e),
                "composed_minus_eta_only": composed_value.zip(eta_only).map(|(c, e)| c - e),
                "composed_nats_screening_minus_eta_only":
                    nats_screened.zip(eta_only).map(|(c, e)| c - e),
                "composed_minus_joint": composed_value.zip(joint).map(|(c, j)| c - j),
                "composed_nats_screening_minus_joint": nats_screened.zip(joint).map(|(c, j)| c - j),
                "tally": tally.json(),
            })
        })
        .collect();
    json!({
        "description": "Occasion-aware objective as pi -> 0 against the eta-only objective of the same model without its occasion block (omega at truth), under both screening rules.",
        "design": design.label(), "subjects": design.subjects,
        "eta_only_nll": eta_only, "rows": rows,
    })
}

fn symmetric_eigen_2x2(m: [[f64; 2]; 2]) -> (f64, f64) {
    let (a, b, d) = (m[0][0], 0.5 * (m[0][1] + m[1][0]), m[1][1]);
    let mean = 0.5 * (a + d);
    let radius = (0.25 * (a - d) * (a - d) + b * b).sqrt();
    (mean - radius, mean + radius)
}

fn information_summary(m: [[f64; 2]; 2]) -> Value {
    let (low, high) = symmetric_eigen_2x2(m);
    let positive = low > 0.0;
    let correlation = if positive {
        // Correlation of the inverse (asymptotic covariance): −b/√(ad).
        -m[0][1] / (m[0][0] * m[1][1]).sqrt()
    } else {
        f64::NAN
    };
    json!({
        "matrix": m, "eigenvalues": [low, high],
        "positive_definite": positive,
        "condition_number": if positive { high / low } else { f64::INFINITY },
        "asymptotic_correlation_log_omega2_log_pi2": correlation,
    })
}

/// Central-difference observed information in `(log ω², log π²)` at `(ω, π)`, population and per
/// subject, at two step sizes.
fn observed_information(
    plan: &ExecutableModelPlan,
    data: &SegmentedPopulation,
    treatment: OccasionPopulationTreatment,
    omega: f64,
    pi: f64,
    step: f64,
    tally: &mut Tally,
) -> ([[f64; 2]; 2], Vec<[[f64; 2]; 2]>) {
    // Coordinates u = (log ω², log π²): ω = exp(u₀/2).
    let (u0, u1) = (math::ln(omega * omega), math::ln(pi * pi));
    let mut at = |d0: f64, d1: f64| {
        subject_laplace(&occasion_objective(
            plan,
            data,
            treatment,
            math::exp((u0 + d0) / 2.0),
            math::exp((u1 + d1) / 2.0),
            tally,
        ))
    };
    let h = step;
    let center = at(0.0, 0.0);
    let (p0, m0, p1, m1) = (at(h, 0.0), at(-h, 0.0), at(0.0, h), at(0.0, -h));
    let (pp, pm, mp, mm) = (at(h, h), at(h, -h), at(-h, h), at(-h, -h));
    let per_subject: Vec<[[f64; 2]; 2]> = (0..center.len())
        .map(|i| {
            let a = (p0[i] - 2.0 * center[i] + m0[i]) / (h * h);
            let d = (p1[i] - 2.0 * center[i] + m1[i]) / (h * h);
            let b = (pp[i] - pm[i] - mp[i] + mm[i]) / (4.0 * h * h);
            [[a, b], [b, d]]
        })
        .collect();
    let mut total = [[0.0; 2]; 2];
    for m in &per_subject {
        for i in 0..2 {
            for j in 0..2 {
                total[i][j] += m[i][j];
            }
        }
    }
    (total, per_subject)
}

fn information(designs: &[Design], pi: f64) -> Value {
    let rows: Vec<Value> = designs
        .iter()
        .map(|design| {
            let truth = oral_plan(design.placement, OMEGA_TRUE, Some(pi));
            let data = simulate_population(&truth, &design_population(design), 0, "information");
            let mut tally = Tally::default();
            let treatment = OccasionPopulationTreatment::JointLaplace;
            let (coarse, _) = observed_information(&truth, &data, treatment, OMEGA_TRUE, pi, 0.2, &mut tally);
            let (fine, per_subject) =
                observed_information(&truth, &data, treatment, OMEGA_TRUE, pi, 0.1, &mut tally);
            let step_agreement = (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| (fine[i][j] - coarse[i][j]).abs() / fine[i][j].abs().max(1e-6))
                .fold(0.0, f64::max);
            let individually_indefinite = per_subject
                .iter()
                .filter(|m| symmetric_eigen_2x2(**m).0 <= 0.0)
                .count();
            let individually_ill_conditioned = per_subject
                .iter()
                .filter(|m| {
                    let (low, high) = symmetric_eigen_2x2(**m);
                    low <= 0.0 || high / low > 1e3
                })
                .count();
            // Kappa information relative to the prior precision, per subject group (screening's rule).
            let mut composed_tally = Tally::default();
            let screened = occasion_objective(&truth, &data, composed(0.01), OMEGA_TRUE, pi, &mut composed_tally);
            let mut relative: Vec<f64> = screened
                .subjects
                .iter()
                .filter_map(|o| match o {
                    OccasionSubjectOutcome::Evaluated(e) => e.composed.as_ref().map(|c| c.relative_information.clone()),
                    OccasionSubjectOutcome::Failed(_) => None,
                })
                .flatten()
                .collect();
            relative.sort_by(f64::total_cmp);
            json!({
                "design": design.label(), "placement": design.placement.label(),
                "doses": design.doses, "sampling": design.sampling.label(), "subjects": design.subjects,
                "pi": pi,
                "population": information_summary(fine),
                "population_step_0_2": information_summary(coarse),
                "max_relative_step_disagreement": step_agreement,
                "subjects_individually_indefinite": individually_indefinite,
                "subjects_individually_ill_conditioned": individually_ill_conditioned,
                "per_subject_eigenvalues": per_subject.iter().map(|m| {
                    let (low, high) = symmetric_eigen_2x2(*m);
                    json!([low, high])
                }).collect::<Vec<_>>(),
                "relative_kappa_information": {
                    "count": relative.len(),
                    "median": relative.get(relative.len() / 2),
                    "max": relative.last(),
                    "below_0_01": relative.iter().filter(|&&v| v < 0.01).count(),
                },
                "tally": tally.json(),
            })
        })
        .collect();
    json!({
        "description": "Observed information of the population joint_laplace NLL in (log omega^2, log pi^2) at truth, by central differences (steps 0.1 and 0.2), population and per subject.",
        "rows": rows,
    })
}

/// Fine π profiles of every treatment on one dataset, and the largest jump of each composed profile
/// relative to joint between neighbouring grid points.
fn profile_smoothness(design: &Design, points: usize) -> Value {
    let truth = oral_plan(design.placement, OMEGA_TRUE, Some(0.3));
    let data = simulate_population(&truth, &design_population(design), 0, "profile_smoothness");
    let grid: Vec<f64> = (0..points)
        .map(|i| {
            math::exp(
                math::ln(0.05_f64)
                    + (math::ln(0.8_f64) - math::ln(0.05_f64)) * i as f64 / (points - 1) as f64,
            )
        })
        .collect();
    let mut profiles = serde_json::Map::new();
    let mut joint_values = Vec::new();
    for treatment in treatments() {
        let mut tally = Tally::default();
        let values: Vec<Option<f64>> = grid
            .iter()
            .map(|&pi| {
                occasion_objective(
                    &truth,
                    &data,
                    treatment.treatment,
                    OMEGA_TRUE,
                    pi,
                    &mut tally,
                )
                .objective
            })
            .collect();
        let mut entry = json!({"values": values, "tally": tally.json()});
        if treatment.name == "joint_laplace" {
            joint_values = values.clone();
        } else {
            let offsets: Vec<f64> = values
                .iter()
                .zip(&joint_values)
                .map(|(c, j)| c.zip(*j).map_or(f64::NAN, |(c, j)| c - j))
                .collect();
            let max_jump = offsets
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f64::max);
            let max_offset = offsets.iter().map(|o| o.abs()).fold(0.0, f64::max);
            entry["offset_vs_joint"] = json!(offsets);
            entry["max_neighbour_jump_of_offset"] = json!(max_jump);
            entry["max_abs_offset"] = json!(max_offset);
        }
        profiles.insert(treatment.name.into(), entry);
    }
    json!({
        "description": "Population NLL profile in pi (omega at truth) for every treatment on one dataset; composed offsets from joint and their largest jump between neighbouring grid points.",
        "design": design.label(), "subjects": design.subjects, "pi_grid": grid, "profiles": profiles,
    })
}

/// One simulation–estimation replicate: every treatment's (ω̂, π̂), the IIV-only fit, and the LRT.
fn replicate(design: &Design, pi_true: f64, index: usize, run_treatments: &[Treatment]) -> Value {
    let template = design_population(design);
    let iiv = oral_plan(design.placement, OMEGA_TRUE, None);
    let run_id = format!("recovery/{}/pi_{pi_true}", design.label());
    let data = if pi_true == 0.0 {
        // No occasion block to draw from: the eta-only simulator shares the eta and residual streams.
        simulate_population(&iiv, &template, index, &run_id)
    } else {
        simulate_population(
            &oral_plan(design.placement, OMEGA_TRUE, Some(pi_true)),
            &template,
            index,
            &run_id,
        )
    };
    let model = oral_plan(design.placement, OMEGA_TRUE, Some(0.3));
    let (log_omega_iiv, iiv_objective) = golden(
        &mut |log_omega| {
            eta_only_objective(&iiv, &data, math::exp(log_omega)).unwrap_or(f64::INFINITY)
        },
        math::ln(OMEGA_BOUNDS.0),
        math::ln(OMEGA_BOUNDS.1),
        1e-4,
    );
    let mut estimates = serde_json::Map::new();
    for treatment in run_treatments {
        let started = Instant::now();
        let e = estimate_variance_components(&model, &data, treatment.treatment);
        // The π = 0 limit of the occasion-aware objective is the eta-only objective (continuity), so
        // the IOV fit is never worse than it; the raw statistic is reported too.
        let lrt_raw = 2.0 * (iiv_objective - e.objective);
        estimates.insert(
            treatment.name.into(),
            json!({
                "omega": e.omega, "pi": e.pi, "objective": e.objective, "at_pi_bound": e.at_pi_bound,
                "evaluations": e.evaluations, "tally": e.tally.json(),
                "lrt_raw": lrt_raw, "lrt": lrt_raw.max(0.0),
                "wall_time_s": started.elapsed().as_secs_f64(),
            }),
        );
    }
    json!({
        "replicate": index,
        "iiv_only": {"omega": math::exp(log_omega_iiv), "objective": iiv_objective},
        "estimates": estimates,
    })
}

fn recovery(
    designs: &[Design],
    pis: &[f64],
    replicates: usize,
    run_treatments: &[Treatment],
) -> Value {
    let cells: Vec<(Design, f64)> = designs
        .iter()
        .flat_map(|d| pis.iter().map(move |&pi| (*d, pi)))
        .collect();
    let rows: Vec<Value> = cells
        .iter()
        .map(|(design, pi)| {
            let started = Instant::now();
            let reps: Vec<Value> = mantra_exec::map_outer(mantra_exec::Axis::Replicate, None, replicates, |index| replicate(design, *pi, index, run_treatments)).unwrap();
            println!(
                "recovery {} pi={pi}: {replicates} replicates in {:.1} s",
                design.label(),
                started.elapsed().as_secs_f64()
            );
            json!({
                "design": design.label(), "placement": design.placement.label(),
                "doses": design.doses, "sampling": design.sampling.label(), "subjects": design.subjects,
                "pi_true": pi, "omega_true": OMEGA_TRUE, "replicates": reps,
            })
        })
        .collect();
    json!({
        "description": "Simulation-estimation: (omega, pi) by bounded Nelder-Mead at truth theta and sigma for each treatment; IIV-only omega fit; LRT = 2 (NLL_IIV - NLL_IOV), floored at 0 by continuity (raw value kept).",
        "pi_min": PI_MIN, "rows": rows,
    })
}

// ---------------------------------------------------------------------------------------------
// Cohort mode: #16, K = 181
// ---------------------------------------------------------------------------------------------

const COHORT_PI: f64 = 0.3;

fn cohort_plan(root: &Path, with_iov: bool) -> ExecutableModelPlan {
    let path = root.join("validation/large_scale/fixtures/sparse_multidose_study.model.json");
    let mut package: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    if !with_iov {
        return compile(package);
    }
    let model = &mut package["scientific_model"];
    model["id"] = json!("sparse-multidose-truth-every-dose-ka-iov");
    model["random_effects"].as_array_mut().unwrap().push(json!({
        "id": "IOV", "effects": ["KAPPA_KA"], "covariance": [[COHORT_PI * COHORT_PI]],
        "level": {"occasion": {
            "trigger": {"kind": "dose"},
            "sharing": {"mode": "independent"},
            "before_first_boundary": "own_occasion"
        }}
    }));
    let ka = model["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|parameter| parameter["id"] == "Ka_i")
        .expect("Ka_i in the large-scale model");
    ka["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "Ka"},
        {"op": "exp", "arg": {"op": "add", "args": [
            {"op": "random_effect", "id": "ETA_KA"},
            {"op": "random_effect", "id": "KAPPA_KA"}
        ]}}
    ]});
    compile(package)
}

fn cohort(root: &Path) -> Value {
    let plan = cohort_plan(root, true);
    let iiv = cohort_plan(root, false);
    let events = load_event_document(
        &std::fs::read(
            root.join("validation/large_scale/fixtures/sparse_multidose_study.events.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let as_is = compile_event_document(&events.document).unwrap();
    assert_eq!(as_is.subjects.len(), 300);
    let resimulated = simulate_population(&plan, &as_is, 0, "cohort/resimulated");
    let grid = [PI_MIN, 0.01, 0.03, 0.1, 0.2, 0.3, 0.45];
    // The three §6 treatments, plus Gate 1's chosen policy: this profile is where the relative
    // screening rule moved the as-is minimum from pi = 0.03 to 0.1, so it is where the nats rule
    // has to put it back.
    let cohort_treatments = [
        treatments()[0],
        treatments()[1],
        treatments()[2],
        Treatment {
            name: "composed_gate1_default",
            treatment: OccasionPopulationTreatment::Composed(
                ComposedLatentTreatmentPolicy::production(),
            ),
        },
    ];
    let mut variants = serde_json::Map::new();
    for (variant, data, pi_true) in [
        ("as_is", &as_is, 0.0),
        ("resimulated", &resimulated, COHORT_PI),
    ] {
        let eta_only = {
            let policy = RuntimePolicy {
                capture_subject_failures: true,
                ..RuntimePolicy::default()
            };
            let evaluation = evaluate_population(&iiv, data, &policy).unwrap();
            json!({
                "objective": evaluation.objective,
                "failed_subjects": evaluation.failed_subjects,
                "non_converged_subjects": evaluation.subjects.iter().filter(|s: &&SubjectEvaluation| !s.converged).count(),
            })
        };
        let mut profiles = serde_json::Map::new();
        for treatment in cohort_treatments {
            let mut tally = Tally::default();
            let mut rows = Vec::new();
            for &pi in &grid {
                let started = Instant::now();
                let model = plan.with_pi(&[vec![pi * pi]]).unwrap();
                let mut run = settings(treatment.treatment);
                if treatment.name == "composed_gate1_default" {
                    run.population_carry_over_budget =
                        Some(PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS);
                }
                let evaluation = evaluate_population_occasion_aware(&model, data, &run).unwrap();
                tally.add(&evaluation);
                let seconds = started.elapsed().as_secs_f64();
                println!(
                    "cohort {variant} {} pi={pi}: {:?} ({seconds:.1} s)",
                    treatment.name, evaluation.objective
                );
                rows.push(json!({
                    "pi": pi, "objective": evaluation.objective,
                    "failed_subjects": evaluation.failed_subjects,
                    "non_converged_subjects": evaluation.non_converged_subjects,
                    "fallback_subjects": evaluation.fallback_subjects,
                    "estimated_carry_over_error_nats": evaluation.estimated_carry_over_error_nats,
                    "estimated_carry_over_error_nats_after_budget":
                        evaluation.estimated_carry_over_error_nats_after_budget,
                    "budget_reruns": evaluation.budget_reruns,
                    "failures": failure_messages(&evaluation),
                    "wall_time_s": seconds,
                }));
            }
            profiles.insert(
                treatment.name.into(),
                json!({"rows": rows, "tally": tally.json()}),
            );
        }
        variants.insert(
            variant.into(),
            json!({"pi_true": pi_true, "eta_only": eta_only, "profiles": profiles}),
        );
    }
    json!({
        "description": "#16 cohort with every-dose KAPPA_KA (K = 181): population NLL profile in pi at the truth theta and Omega, as is (true pi = 0) and stochastically resimulated at pi = 0.3, against the eta-only objective.",
        "pi_grid": grid, "variants": variants,
    })
}

// ---------------------------------------------------------------------------------------------

fn main() {
    let mut mode = String::from("smoke");
    let mut output: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().expect("--mode expects smoke|full|cohort"),
            "--output" => {
                output = Some(PathBuf::from(args.next().expect("--output expects a path")))
            }
            other => panic!("unknown argument '{other}'"),
        }
    }
    assert!(
        ["smoke", "full", "cohort"].contains(&mode.as_str()),
        "--mode expects smoke|full|cohort, got '{mode}'"
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = output.unwrap_or_else(|| {
        root.join(format!(
            "validation/iov/reports/variance_components_{mode}.json"
        ))
    });
    let started = Instant::now();
    let mut sections = serde_json::Map::new();
    let mut timed = |name: &str, run: &mut dyn FnMut() -> Value| {
        let section_started = Instant::now();
        let value = run();
        let seconds = section_started.elapsed().as_secs_f64();
        println!("{name}: {seconds:.1} s");
        sections.insert(
            name.into(),
            json!({"wall_time_s": seconds, "result": value}),
        );
    };

    let design = |placement, doses, sampling, subjects| Design {
        placement,
        doses,
        sampling,
        subjects,
    };
    match mode.as_str() {
        "cohort" => timed("cohort", &mut || cohort(&root)),
        _ => {
            let full = mode == "full";
            let subjects = if full { 60 } else { 24 };
            let grid_designs: Vec<Design> =
                [Placement::SameParameter, Placement::DifferentParameter]
                    .iter()
                    .flat_map(|&p| {
                        [4, 16].into_iter().flat_map(move |k| {
                            [Sampling::Rich, Sampling::Sparse]
                                .into_iter()
                                .map(move |s| design(p, k, s, subjects))
                        })
                    })
                    .collect();
            timed("linear_control", &mut linear_control);
            timed("oracle_profile", &mut || {
                if full {
                    oracle_profile(24, 64, &[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
                } else {
                    oracle_profile(8, 32, &[0.1, 0.2, 0.3, 0.45])
                }
            });
            timed("continuity", &mut || {
                continuity(&design(
                    Placement::DifferentParameter,
                    16,
                    Sampling::Rich,
                    subjects,
                ))
            });
            timed("information", &mut || {
                // Smoke keeps one placement's four designs; full runs both placements.
                let designs: Vec<Design> = if full {
                    grid_designs.clone()
                } else {
                    grid_designs
                        .iter()
                        .filter(|d| d.placement == Placement::DifferentParameter)
                        .copied()
                        .collect()
                };
                information(&designs, 0.3)
            });
            timed("guards", &mut || {
                let guard_design = design(
                    Placement::DifferentParameter,
                    16,
                    Sampling::Sparse,
                    subjects,
                );
                if full {
                    // The large-pi points where the far root and the screening shift both appear.
                    guards(
                        &guard_design,
                        &[0.3, 0.57, 0.8],
                        PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS,
                    )
                } else {
                    guards(
                        &guard_design,
                        &[0.3, 0.8],
                        PRODUCTION_POPULATION_CARRY_OVER_BUDGET_NATS,
                    )
                }
            });
            timed("profile_smoothness", &mut || {
                profile_smoothness(
                    &design(
                        Placement::DifferentParameter,
                        16,
                        Sampling::Sparse,
                        subjects,
                    ),
                    if full { 41 } else { 9 },
                )
            });
            timed("recovery", &mut || {
                if full {
                    // The sparse designs at pi_true in {0, 0.3}: the rich cells cost several times
                    // more per replicate and told the same story at smoke scale, and pi_true = 0.1
                    // sits between two cells that already bracket it.
                    let sparse: Vec<Design> = grid_designs
                        .iter()
                        .filter(|d| d.sampling == Sampling::Sparse)
                        .copied()
                        .collect();
                    recovery(&sparse, &[0.0, 0.3], 20, &treatments())
                } else {
                    recovery(
                        &[design(Placement::DifferentParameter, 4, Sampling::Rich, 24)],
                        &[0.0, 0.3],
                        2,
                        &treatments()[..2],
                    )
                }
            });
        }
    }

    let report = json!({
        "issue": 52,
        "stage": 2,
        "description": "Variance-component evidence (RQ2-RQ4): omega/pi recovery at truth theta and sigma, identifiability in (log omega^2, log pi^2), and pi -> 0 behaviour, for joint_laplace and the composed treatment.",
        "mode": mode,
        "settings": {
            "omega_true": OMEGA_TRUE, "sigma_prop": SIGMA_PROP, "pi_min": PI_MIN, "pi_max": PI_MAX,
            "omega_bounds": [OMEGA_BOUNDS.0, OMEGA_BOUNDS.1], "tolerance": TOLERANCE,
            "max_iterations": MAX_ITERATIONS, "relative_threshold": RELATIVE_THRESHOLD, "seed": SEED,
            "screening_nats_threshold": SCREENING_NATS_THRESHOLD,
            "mode_guard_sweep": MODE_GUARD_SWEEP,
            "threads": mantra_exec::current_threads(),
        },
        "wall_time_s": started.elapsed().as_secs_f64(),
        "sections": sections,
    });
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    println!(
        "wrote {} in {:.1} s",
        output.display(),
        started.elapsed().as_secs_f64()
    );
}
