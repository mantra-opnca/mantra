//! Dose-boundary BDF restart cost fixture (issue #120's "spike-to-decision" revisit).
//!
//! #112/#124/#126 batched consecutive *observation*-only records into one continuous solve, but
//! every genuine dose/infusion boundary still falls through to its own fresh `OdeBuilder::build()`
//! in `crates/mantra-engine/src/ode.rs`'s four driver loops — confirmed by direct reading: each of
//! `simulate_subject_ode_forward`/`_second_order`/`_higher_order` (plus the value-only variant)
//! batches a maximal run of `is_observation_like` records into one `solve_ode_run*` call, but calls
//! its own `solve_ode_segment*` the moment it hits a dose/infusion record. No fixture anywhere in
//! this repo exercises `generic_ode` at population-fit scale with more than one dose per subject
//! (issue #120's own "Verification" ask) — this fixture closes that gap and supplies the *absolute*
//! measurement the issue's deferred "spike-to-decision" step needs, now that #124/#126 have shrunk
//! the observation-side cost.
//!
//! **Design: isolate the dose-boundary restart tax from observation-run restarts.** A subject with
//! `N` dose boundaries and `R` maximal observation runs produces `N + R` fresh solver constructions
//! (`record_solve_telemetry` is called identically from `solve_ode_segment*` and `solve_ode_run*`,
//! so a snapshot's per-order `solves` count sums both indistinguishably). Putting zero observations
//! between doses and collecting all sampling in one trailing block after the last dose makes `N`
//! (dose-boundary restarts) and `N + 1` (total constructions) both known in closed form from this
//! fixture's own parameters, rather than inferred.
//!
//! Two populations share subjects/dynamics and only vary dosing interval: `short_interval` (24h QD)
//! and `long_interval` (168h Q1W), both with 30 dose boundaries/subject. If `mean_steps_per_solve`
//! is close between them despite a 7x difference in elapsed segment time, that is direct evidence a
//! fixed per-restart ramp — not genuine per-segment dynamics — dominates step count (dynamics-driven
//! cost should scale with elapsed time; a fixed restart ramp should not). A third, secondary
//! `interleaved` population (one trough observation before each dose) is reported separately and
//! explicitly not used for that isolation claim, since it mixes segment- and run-attributed solves.
//!
//! Also reports `construction_wall_time_ns` (via `mantra_engine::telemetry`'s issue-#120 addition)
//! as a fraction of total wall time — the one thing a diffsol `root`/`reset` redesign could actually
//! save, since `Bdf::apply_reset` (`diffsol-0.16.2/src/ode_solver/bdf.rs:1017`) delegates to a state
//! type (`ode_solver/state.rs:69-79, 246-306`) that only touches `y`/`dy`, never `order`/`diff` (the
//! Nordsieck history living only on `BdfState`, `bdf_state.rs:11-34`) — so `reset` cannot preserve
//! BDF step-size/order history across a bolus, only avoid re-running `OdeBuilder::build()` and the
//! HNW `h0` search.
//!
//! Generates `validation/dose_boundary_restart/reports/generic_ode_dose_boundary_restart_cost.json`.
//! Wired into `just validation`.
use mantra_types::math;

use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{evaluate_population, telemetry};
use mantra_fit::{fit_natural_gradient, FitConfig};
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_model::{
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, IndividualParameter,
    ObservationLikelihood, ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
    RandomEffectBlock, RuntimePolicy, ScientificModel, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

const TRUTH_CL: f64 = 0.2;
const TRUTH_OMEGA: f64 = 0.09;
const TRUTH_SIGMA_ADD: f64 = 5.0;
const DOSE_AMOUNT: f64 = 100.0;
const ETAS: [f64; 5] = [-0.2, -0.1, 0.0, 0.1, 0.2];
const N_DOSES: usize = 30;

/// Deterministic quasi-random unit noise in `[-1, 1]` (golden-ratio low-discrepancy sequence) —
/// avoids depending on a `rand` crate for a fixture whose observations only need to be
/// non-degenerate, not a calibrated noise model (this is cost evidence, not a scientific fit gate).
fn noise_unit(index: usize) -> f64 {
    let frac = (index as f64 * 0.618_033_988_749_895).fract();
    frac * 2.0 - 1.0
}

/// One fixed effect `CL` (log-domain, with `ETA_CL`), additive-normal residual error, IV bolus
/// dosing into a single `Central` compartment with linear elimination — same elimination dynamics
/// as `ode_fit_cost_comparison.rs`'s twin fixture (issue #122), reused here since dosing schedule,
/// not dynamics, is what this fixture varies.
fn base_model() -> ScientificModel {
    ScientificModel {
        unit_definitions: None,
        parameter_relations: Vec::new(),
        model_events: Vec::new(),
        model_event_registers: Vec::new(),
        hidden_markov_chains: Vec::new(),
        networks: Vec::new(),
        spatial_fields: Vec::new(),
        iov_lumped: Vec::new(),
        random_effect_transforms: Vec::new(),
        residual_effects: Vec::new(),
        bounded_variability: Vec::new(),
        frem: None,
        processed_values: Vec::new(),
        dose_values: None,
        population_mixture: None,
        gauss_hermite_cohort: None,
        covariates: Vec::new(),
        id: SemanticId("DoseBoundaryRestartCost".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("CL".into()),
                value: TRUTH_CL,
                unit: Unit::new("1/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: TRUTH_SIGMA_ADD,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![TRUTH_OMEGA]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![IndividualParameter {
            id: SemanticId("CL_i".into()),
            unit: Unit::new("1/h").unwrap(),
            expression: Expression::Multiply {
                args: vec![
                    Expression::Fixed {
                        id: SemanticId("CL".into()),
                    },
                    Expression::Exp {
                        arg: Box::new(Expression::RandomEffect {
                            id: SemanticId("ETA_CL".into()),
                        }),
                    },
                ],
            },
        }],
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
            history: Default::default(),
            state_units: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("Central".into())],
            derivatives: vec![Expression::Negate {
                arg: Box::new(Expression::Multiply {
                    args: vec![
                        Expression::Individual {
                            id: SemanticId("CL_i".into()),
                        },
                        Expression::State {
                            id: SemanticId("Central".into()),
                        },
                    ],
                }),
            }],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("Central".into()),
            },
            assignments: Vec::new(),
            algebraic: Vec::new(),
            process_noise: None,
        }],
        endpoints: vec![Endpoint {
            unit: None,
            id: SemanticId("DV".into()),
            component: SemanticId("PK".into()),
            prediction: PredictionSource::Compartment {
                id: SemanticId("Central".into()),
            },
            likelihood: ObservationLikelihood::AdditiveNormal {
                sigma_add: SemanticId("SIGMA_ADD".into()),
            },
        }],
        interface: None,
    }
}

fn generic_ode_model(cl: f64, omega: f64, sigma_add: f64) -> ExecutableModelPlan {
    let mut model = base_model();
    model.parameters[0].value = cl;
    model.parameters[1].value = sigma_add;
    model.random_effects[0].covariance = vec![vec![omega]];
    model.compile().expect("generic_ode model compiles")
}

/// Closed-form `Central` concentration at time `t` under repeated IV bolus dosing with linear
/// elimination — exact for this model (superposition of exponentials), so it is valid ground truth
/// for the trailing observation block without needing a numerical solve to generate data.
fn closed_form_concentration(t: f64, cl_i: f64, dose_times: &[f64]) -> f64 {
    dose_times
        .iter()
        .filter(|&&dose_time| dose_time <= t)
        .map(|&dose_time| DOSE_AMOUNT * math::exp(-cl_i * (t - dose_time)))
        .sum()
}

/// One population's dosing schedule: `n_doses` boluses spaced `interval_hours` apart, followed by
/// a trailing block of `TRAILING_OFFSETS` observations after the last dose. Zero observations are
/// interleaved between doses, so every dose record falls to `solve_ode_segment*` and the trailing
/// block is the only `solve_ode_run*` call per subject — `N` and `N + 1` solver constructions are
/// then exact, not inferred.
const TRAILING_OFFSETS: [f64; 4] = [1.0, 2.0, 4.0, 8.0];

fn dose_times(interval_hours: f64) -> Vec<f64> {
    (0..N_DOSES).map(|k| k as f64 * interval_hours).collect()
}

fn population(interval_hours: f64) -> SegmentedPopulation {
    let dose_times = dose_times(interval_hours);
    let last_dose = *dose_times.last().unwrap();
    let mut records = Vec::new();
    let mut source_row = 0usize;
    for (subject_index, eta_cl) in ETAS.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        let cl_i = TRUTH_CL * math::exp(*eta_cl);
        for &t in &dose_times {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: t,
                order: Some(0),
                source_row,
                event: EventKind::Dose {
                    tags: Default::default(),
                    administration: DoseAdministration::Iv,
                    amount: Some(DOSE_AMOUNT),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                },
            });
            source_row += 1;
        }
        for (offset_index, offset) in TRAILING_OFFSETS.iter().enumerate() {
            let t = last_dose + offset;
            let prediction = closed_form_concentration(t, cl_i, &dose_times);
            let noise = noise_unit(subject_index * TRAILING_OFFSETS.len() + offset_index);
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: t,
                order: None,
                source_row,
                event: EventKind::Observation {
                    value: prediction + TRUTH_SIGMA_ADD * noise,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).expect("dosing population compiles")
}

/// Secondary/optional population: one trough observation immediately before each dose. Reported
/// separately — this mixes `solve_ode_segment*`- and `solve_ode_run*`-attributed solves (every
/// observation here starts its own single-target run immediately preceding a dose boundary), so it
/// is not used for the clean short-vs-long isolation claim above.
fn interleaved_population(interval_hours: f64) -> SegmentedPopulation {
    let dose_times = dose_times(interval_hours);
    let mut records = Vec::new();
    let mut source_row = 0usize;
    for (subject_index, eta_cl) in ETAS.iter().enumerate() {
        let subject = SubjectId(format!("subject-{subject_index:02}"));
        let cl_i = TRUTH_CL * math::exp(*eta_cl);
        for (dose_index, &t) in dose_times.iter().enumerate() {
            if dose_index > 0 {
                let trough_t = t - 0.5;
                let prediction = closed_form_concentration(trough_t, cl_i, &dose_times);
                let noise = noise_unit(subject_index * dose_times.len() + dose_index);
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time: trough_t,
                    order: None,
                    source_row,
                    event: EventKind::Observation {
                        value: prediction + TRUTH_SIGMA_ADD * noise,
                    },
                });
                source_row += 1;
            }
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: subject.clone(),
                time: t,
                order: Some(0),
                source_row,
                event: EventKind::Dose {
                    tags: Default::default(),
                    administration: DoseAdministration::Iv,
                    amount: Some(DOSE_AMOUNT),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                },
            });
            source_row += 1;
        }
    }
    compile_events(&records).expect("interleaved population compiles")
}

#[derive(Serialize)]
struct FitCostSummary {
    converged: bool,
    outer_iterations: usize,
    wall_time_ms: f64,
    final_objective: f64,
    telemetry: telemetry::TelemetrySnapshot,
}

#[derive(Serialize)]
struct DoseBoundaryPopulationResult {
    population: String,
    subjects: usize,
    dose_boundaries_per_subject: usize,
    inter_dose_interval_hours: f64,
    /// Solver constructions one subject's own conditional-mode (empirical-Bayes eta) search pays
    /// **per candidate-eta trajectory pass**, computed in closed form from this fixture's own
    /// dosing schedule (not inferred from telemetry): every pass re-solves the whole subject
    /// trajectory from scratch because a new eta changes `CL_i` everywhere. The very first dose is
    /// always at `t=0` with the initial state already at `t=0`, so `dt == 0.0` short-circuits with
    /// no solver build (`ode.rs`'s `solve_ode_segment`/`solve_ode_run`) — leaving
    /// `dose_boundaries_per_subject - 1` genuine segment restarts, plus one trailing
    /// observation-run solve for `short_interval`/`long_interval`, or one run per subsequent dose's
    /// preceding trough observation (`dose_boundaries_per_subject - 1` of them) for `interleaved`.
    solves_per_conditional_mode_pass: u64,
    /// `dominant_order(...).solves / solves_per_conditional_mode_pass` — how many full
    /// candidate-eta trajectory passes the conditional-mode search actually took, summed across
    /// every subject. Not fixed by this fixture's parameters (depends on optimizer convergence),
    /// but must always be a whole number — a non-integer value here would mean
    /// `solves_per_conditional_mode_pass` no longer matches reality (e.g. a future change started
    /// batching across dose boundaries).
    total_conditional_mode_passes: u64,
    evaluate_population_ms: f64,
    evaluate_population_telemetry: telemetry::TelemetrySnapshot,
    gradient_ms: f64,
    gradient_telemetry: telemetry::TelemetrySnapshot,
    fit: FitCostSummary,
}

#[derive(Serialize)]
struct DecisionEvidence {
    mean_steps_per_solve_short_interval: f64,
    mean_steps_per_solve_long_interval: f64,
    /// ~1.0 confirms the restart ramp, not genuine per-segment dynamics, dominates step count,
    /// since ramp cost is fixed-per-restart while dynamics-driven cost should scale with elapsed
    /// segment time (7x longer for `long_interval`).
    steps_ratio_long_over_short: f64,
    /// Sum of `construction_wall_time_ns` across `short_interval` and `long_interval`'s
    /// `evaluate_population` pass, divided by their combined measured wall time — the fraction of
    /// total wall time a `reset`-based redesign could actually eliminate (it cannot touch the step
    /// ramp; see module doc).
    construction_wall_time_fraction_of_total: f64,
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: String,
    populations: Vec<DoseBoundaryPopulationResult>,
    decision_evidence: DecisionEvidence,
}

/// The `SolveOrder` bucket carrying the dose-boundary restarts this fixture measures. Rather than
/// assuming which order dominates (`RuntimePolicy::default()`'s `DampedNewton` conditional-mode
/// search needs the exact eta-Hessian per inner iteration for some calls and only the value for
/// others, so which bucket dominates is an empirical question, not a fixed assumption), pick
/// whichever bucket actually recorded the most solves.
fn dominant_order(snapshot: &telemetry::TelemetrySnapshot) -> &telemetry::OrderTelemetry {
    snapshot
        .by_order
        .iter()
        .max_by_key(|order| order.solves)
        .expect("telemetry always reports four order buckets")
}

fn run_population(
    label: &str,
    pop: &SegmentedPopulation,
    dose_boundaries_per_subject: usize,
    inter_dose_interval_hours: f64,
    expected_run_solves_per_subject: usize,
) -> DoseBoundaryPopulationResult {
    let subjects = ETAS.len();
    let truth = generic_ode_model(TRUTH_CL, TRUTH_OMEGA, TRUTH_SIGMA_ADD);
    // The study measures the integrator, also on a model proved affine in its state (issue #139).
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.backend = mantra_model::GenericOdeBackendChoice::Integrator;

    let recorder = telemetry::Recorder::new();
    let evaluate_population_ms = recorder.run(|| {
        let start = Instant::now();
        let eval = evaluate_population(&truth, pop, &policy).expect("evaluate_population succeeds");
        let _ = eval.objective_value().expect("objective value available");
        start.elapsed().as_secs_f64() * 1000.0
    });
    let evaluate_population_telemetry = recorder.snapshot();

    let recorder = telemetry::Recorder::new();
    let gradient_ms = recorder.run(|| {
        let start = Instant::now();
        let _ = population_laplace_nll_implicit_function_theorem_closure(&truth, pop, &policy)
            .expect("gradient closure succeeds");
        start.elapsed().as_secs_f64() * 1000.0
    });
    let gradient_telemetry = recorder.snapshot();

    let initial = generic_ode_model(TRUTH_CL * 0.6, 0.04, TRUTH_SIGMA_ADD * 0.6);
    let config = FitConfig {
        max_iterations: 10,
        ..FitConfig::default()
    };
    let recorder = telemetry::Recorder::new();
    let (result, fit_wall_time_ms) = recorder.run(|| {
        let start = Instant::now();
        let result = fit_natural_gradient(&initial, pop, &policy, &config)
            .expect("fit_natural_gradient runs");
        (result, start.elapsed().as_secs_f64() * 1000.0)
    });
    let fit_telemetry = recorder.snapshot();

    let order = dominant_order(&evaluate_population_telemetry);
    // Every candidate-eta trajectory pass re-solves the whole subject from scratch (a new eta
    // changes `CL_i` everywhere). The very first dose is at `t=0` with the state already at
    // `t=0`, so `dt == 0.0` short-circuits with no solver build — leaving
    // `dose_boundaries_per_subject - 1` genuine segment restarts, plus this population's
    // observation-run solves, per subject per pass.
    let solves_per_conditional_mode_pass =
        (dose_boundaries_per_subject - 1 + expected_run_solves_per_subject) as u64;
    println!(
        "{label:<14} evaluate_population: {:>8.2} ms ({} [{}] solves, {:.1} mean steps/solve); \
         fit: {:>3} iterations, {:>8.2} ms, converged={}",
        evaluate_population_ms,
        order.solves,
        order.order,
        order.mean_steps_per_solve,
        result.iterations.len(),
        fit_wall_time_ms,
        result.converged,
    );

    DoseBoundaryPopulationResult {
        population: label.to_string(),
        subjects,
        dose_boundaries_per_subject,
        inter_dose_interval_hours,
        solves_per_conditional_mode_pass,
        total_conditional_mode_passes: order.solves / solves_per_conditional_mode_pass,
        evaluate_population_ms,
        evaluate_population_telemetry,
        gradient_ms,
        gradient_telemetry,
        fit: FitCostSummary {
            converged: result.converged,
            outer_iterations: result.iterations.len(),
            wall_time_ms: fit_wall_time_ms,
            final_objective: result.objective,
            telemetry: fit_telemetry,
        },
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let short = population(24.0);
    let long = population(168.0);
    let interleaved = interleaved_population(24.0);

    let short_result = run_population("short_interval", &short, N_DOSES, 24.0, 1);
    let long_result = run_population("long_interval", &long, N_DOSES, 168.0, 1);
    let interleaved_result =
        run_population("interleaved", &interleaved, N_DOSES, 24.0, N_DOSES - 1);

    // --- Verification: catch a future change that silently starts batching across dose
    // boundaries (defeating this fixture's whole point) or breaks telemetry wiring. ---
    for result in [&short_result, &long_result, &interleaved_result] {
        let order = dominant_order(&result.evaluate_population_telemetry);
        if result.solves_per_conditional_mode_pass == 0
            || !order
                .solves
                .is_multiple_of(result.solves_per_conditional_mode_pass)
        {
            return Err(format!(
                "{}: {} solves in the dominant bucket [{}] is not an exact multiple of \
                 {} solves/conditional-mode-pass — dose-boundary restarts are no longer 1:1 with \
                 dose events, or telemetry broke",
                result.population,
                order.solves,
                order.order,
                result.solves_per_conditional_mode_pass
            )
            .into());
        }
        if result.total_conditional_mode_passes == 0 {
            return Err(format!(
                "{}: zero conditional-mode passes recorded — evaluate_population's eta search \
                 never ran, or telemetry never enabled",
                result.population
            )
            .into());
        }
        if !(50.0..=600.0).contains(&order.mean_steps_per_solve) {
            return Err(format!(
                "{}: mean_steps_per_solve {} is outside the [50, 600] sanity band — telemetry \
                 wiring likely broken",
                result.population, order.mean_steps_per_solve
            )
            .into());
        }
        if order.construction_wall_time_ns == 0 {
            return Err(format!(
                "{}: construction_wall_time_ns is zero — the construction timer is unwired",
                result.population
            )
            .into());
        }
    }

    let (short_mean_steps, short_construction_ns) = {
        let order = dominant_order(&short_result.evaluate_population_telemetry);
        (order.mean_steps_per_solve, order.construction_wall_time_ns)
    };
    let (long_mean_steps, long_construction_ns) = {
        let order = dominant_order(&long_result.evaluate_population_telemetry);
        (order.mean_steps_per_solve, order.construction_wall_time_ns)
    };
    let steps_ratio_long_over_short = long_mean_steps / short_mean_steps;
    let total_construction_ns = short_construction_ns + long_construction_ns;
    let total_wall_ns =
        (short_result.evaluate_population_ms + long_result.evaluate_population_ms) * 1e6;
    let construction_wall_time_fraction_of_total = total_construction_ns as f64 / total_wall_ns;

    println!(
        "decision evidence: steps_ratio_long_over_short = {steps_ratio_long_over_short:.3}, \
         construction_wall_time_fraction_of_total = {construction_wall_time_fraction_of_total:.3}"
    );

    let report = Report {
        schema_version: "mantra.validation.generic-ode-dose-boundary-restart/v1alpha1".into(),
        description: "Dose-boundary BDF restart cost for generic_ode (issue #120): short- vs. \
            long-interval QD/Q1W dosing at matched dose-boundary count, plus a secondary \
            interleaved-observation population, with per-solve step counts and construction \
            wall-clock time via mantra_engine::telemetry."
            .into(),
        populations: vec![short_result, long_result, interleaved_result],
        decision_evidence: DecisionEvidence {
            mean_steps_per_solve_short_interval: short_mean_steps,
            mean_steps_per_solve_long_interval: long_mean_steps,
            steps_ratio_long_over_short,
            construction_wall_time_fraction_of_total,
        },
    };

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output_dir = root.join("validation/dose_boundary_restart/reports");
    fs::create_dir_all(&output_dir)?;
    let output_path = output_dir.join("generic_ode_dose_boundary_restart_cost.json");
    fs::write(&output_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", output_path.display());

    Ok(())
}
