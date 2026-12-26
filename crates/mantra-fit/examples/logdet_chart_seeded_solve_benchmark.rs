//! Issue #146 round 2: does a curvature-informed diagonal affine chart (round 1,
//! `logdet_chart_curvature_spike.rs`) make the augmented-ODE higher-order solve itself cheaper —
//! fewer BDF steps, less wall time — or does it only shrink already-computed tensor entries
//! post-hoc?
//!
//! Round 1 found that `L = diag(1/sqrt(diag(H)))` shrinks the *raw, already-computed* 3rd/4th-order
//! tensor entries' magnitude on `wide_carrier`, but never re-ran the ODE integration under the
//! transformed chart. This harness does: it adds a small, deliberately scoped production capability
//! (`ExecutableModelPlan::chart_scale`/`with_chart_scale`, wired only for `GenericOde`'s
//! higher-order fixed/residual seeding — see that field's own doc comment in
//! `crates/mantra-model/src/lib.rs`) and uses it to actually seed the augmented ODE's sensitivity
//! directions along the chart, then compares solve cost (telemetry step counts, wall time) between
//! the native log-positive chart and the round-1 diagonal-affine chart.
//!
//! **Scope**: `higher_order` only (the only seeding path this round wires), on `wide_carrier`
//! (resolves round 1's follow-up #1) and `mm_stiff` (resolves round 1's follow-up #2), at each
//! fixture's truth point and a perturbed point (mirroring round 1's own two-point method), across
//! all four `GenericOdeSolverMethod`s. `second_order` and the five analytical component kinds'
//! seeding are untouched this round — a chart-dimension sweep there would silently compare
//! identical runs, so it isn't attempted.
//!
//! **Correctness check** (distinct from round 1's own FD check, which only validated the
//! *post-hoc-multiply* method): before any benchmark number is trusted, each (fixture, point) is
//! checked two ways against the raw 3rd-order entry `d3[[eta,eta,0]]` — (1) the *seeded* value
//! (from a `with_chart_scale`-transformed plan) against round 1's own *post-hoc-scaled* value
//! (`scale[0] * baseline`, computed from the native plan), and (2) the seeded value against an
//! independent central finite difference (round 1's exact FD recipe, compared here against the
//! seeded value rather than the post-hoc one). A failing check aborts the run for that
//! (fixture, point) rather than reporting benchmark numbers built on an unvalidated mechanism.
//!
//! Every reported number carries its `fixture`/`point`/`chart` label explicitly (AGENTS.md: never
//! report a cost/tensor number without declaring which chart it's under).
//!
//! Generates
//! `validation/logdet_chart_curvature_spike/reports/logdet_chart_seeded_solve_benchmark.json`.
//! On-demand only (`just logdet-chart-seeded-solve-benchmark`) — not part of `just validation`.

use std::fmt;
use std::fs;
use std::path::Path;
use std::time::Instant;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::{
    conditional_nll_joint_gradient_hessian, conditional_nll_joint_higher_order_derivatives,
    simulate_subject_with_joint_higher_order_sensitivities, telemetry,
};
use mantra_information::{
    subject_laplace_implicit_function_theorem_closure_with_precomputed, OmegaPrecomputedDerivatives,
};
use mantra_model::{
    Endpoint, ExecutableModelPlan, Expression, GenericOdeDosing, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GradingPolicy, IndividualParameter, ObservationLikelihood,
    ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
    RuntimePolicy, ScientificModel, StructuralComponent,
};
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

const METHODS: [GenericOdeSolverMethod; 4] = [
    GenericOdeSolverMethod::Bdf,
    GenericOdeSolverMethod::Tsit45,
    GenericOdeSolverMethod::Esdirk34,
    GenericOdeSolverMethod::Rodas4,
];

/// Same convention as `generic_ode_solver_comparison.rs`: median of a small number of
/// `Instant`-timed repeats, not a full statistical benchmark harness.
const TIMING_REPEATS: usize = 5;

fn method_label(method: GenericOdeSolverMethod) -> &'static str {
    match method {
        GenericOdeSolverMethod::Bdf => "bdf",
        GenericOdeSolverMethod::Tsit45 => "tsit45",
        GenericOdeSolverMethod::Esdirk34 => "esdirk34",
        GenericOdeSolverMethod::Rodas4 => "rodas4",
        // Issue #145 phase 1: not in this benchmark's `METHODS` sweep yet; see
        // `rodas4_jet_comparison.rs` for the dedicated jet-valued-vs-widened comparison.
        GenericOdeSolverMethod::Auto => "auto",
        GenericOdeSolverMethod::Rodas4Jet => "rodas4_jet",
        GenericOdeSolverMethod::Tsit45Jet => "tsit45_jet",
        GenericOdeSolverMethod::Vern7Jet => "vern7_jet",
        GenericOdeSolverMethod::Rodas4StaticBdf => "rodas4_static_bdf",
    }
}

fn policy_for(method: GenericOdeSolverMethod) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        higher_order: method,
        ..Default::default()
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn observation_records(subject: &str, times: &[f64], next_row: &mut usize) -> Vec<EventRecord> {
    times
        .iter()
        .map(|&time| {
            let record = EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(subject.into()),
                time,
                order: None,
                source_row: *next_row,
                event: EventKind::Observation { value: 0.0 },
            };
            *next_row += 1;
            record
        })
        .collect()
}

fn one_subject(
    model: ScientificModel,
    dose: f64,
    times: &[f64],
) -> (ExecutableModelPlan, SubjectEvents) {
    let name = model.id.0.clone();
    let plan = model.compile().unwrap_or_else(|e| {
        panic!("fixture {name} failed to compile: {e}");
    });
    let mut row = 0usize;
    let mut records = vec![EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time: 0.0,
        order: Some(0),
        source_row: row,
        event: EventKind::BolusDose { amount: dose },
    }];
    row += 1;
    records.extend(observation_records("s1", times, &mut row));
    let population: SegmentedPopulation =
        compile_events(&records).expect("fixture population compiles");
    let subject = population.subjects.into_iter().next().expect("one subject");
    (plan, subject)
}

/// Linear one-compartment elimination, `CL_i = CL0 * exp(B1+..+B5+ETA_CL)`: joint dimension 7.
/// Duplicated from `generic_ode_solver_comparison.rs`'s `wide_carrier_fixture` (already duplicated
/// once by round 1's own spike; continuing that self-contained-example precedent rather than
/// factoring into a shared module, since Cargo examples can't import each other's symbols).
fn wide_carrier_fixture() -> (ExecutableModelPlan, SubjectEvents) {
    let extra_ids = ["B1", "B2", "B3", "B4", "B5"];
    let mut parameters = vec![
        PopulationParameter {
            id: SemanticId("CL0".into()),
            value: 0.3,
            unit: Unit::new("1/h").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Structural,
        },
        PopulationParameter {
            id: SemanticId("SIGMA_ADD".into()),
            value: 1.0,
            unit: Unit::new("ng/mL").unwrap(),
            domain: ParameterDomain::Positive,
            role: ParameterRole::Residual,
        },
    ];
    for id in extra_ids {
        parameters.push(PopulationParameter {
            id: SemanticId(id.into()),
            value: 0.0,
            unit: Unit::new("1").unwrap(),
            domain: ParameterDomain::Real,
            role: ParameterRole::Structural,
        });
    }
    let mut exponent_args = vec![Expression::RandomEffect {
        id: SemanticId("ETA_CL".into()),
    }];
    for id in extra_ids {
        exponent_args.push(Expression::Fixed {
            id: SemanticId(id.into()),
        });
    }
    let model = ScientificModel {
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
        id: SemanticId("wide_carrier".into()),
        parameters,
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_CL".into())],
            covariance: vec![vec![0.09]],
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
                        id: SemanticId("CL0".into()),
                    },
                    Expression::Exp {
                        arg: Box::new(Expression::Add {
                            args: exponent_args,
                        }),
                    },
                ],
            },
        }],
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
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
            history: Default::default(),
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
    };
    one_subject(model, 100.0, &[0.5, 1.0, 2.0, 4.0, 8.0])
}

/// Nonlinear Michaelis-Menten elimination, `VMAX/KM = 100/h` effective rate once `C < KM` — #137's
/// genuinely-stiff fixture. Duplicated from `generic_ode_solver_comparison.rs`'s
/// `mm_stiff_fixture` (same reasoning as `wide_carrier_fixture` above).
fn mm_stiff_fixture() -> (ExecutableModelPlan, SubjectEvents) {
    let model = ScientificModel {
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
        id: SemanticId("mm_stiff".into()),
        parameters: vec![
            PopulationParameter {
                id: SemanticId("VMAX".into()),
                value: 50.0,
                unit: Unit::new("ng/h").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("KM".into()),
                value: 0.5,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Structural,
            },
            PopulationParameter {
                id: SemanticId("SIGMA_ADD".into()),
                value: 1.0,
                unit: Unit::new("ng/mL").unwrap(),
                domain: ParameterDomain::Positive,
                role: ParameterRole::Residual,
            },
        ],
        random_effects: vec![RandomEffectBlock {
            level: Default::default(),
            id: SemanticId("OMEGA".into()),
            effects: vec![SemanticId("ETA_VMAX".into())],
            covariance: vec![vec![0.04]],
            same: Vec::new(),
            covariance_cholesky: None,
            structure: None,
        }],
        individual_parameters: vec![
            IndividualParameter {
                id: SemanticId("VMAX_i".into()),
                unit: Unit::new("ng/h").unwrap(),
                expression: Expression::Multiply {
                    args: vec![
                        Expression::Fixed {
                            id: SemanticId("VMAX".into()),
                        },
                        Expression::Exp {
                            arg: Box::new(Expression::RandomEffect {
                                id: SemanticId("ETA_VMAX".into()),
                            }),
                        },
                    ],
                },
            },
            IndividualParameter {
                id: SemanticId("KM_i".into()),
                unit: Unit::new("ng/mL").unwrap(),
                expression: Expression::Fixed {
                    id: SemanticId("KM".into()),
                },
            },
        ],
        components: vec![StructuralComponent::GenericOde {
            reactions: Default::default(),
            state_units: Default::default(),
            initial_state: Default::default(),
            id: SemanticId("PK".into()),
            compartments: vec![SemanticId("Central".into())],
            derivatives: vec![Expression::Negate {
                arg: Box::new(Expression::Divide {
                    numerator: Box::new(Expression::Multiply {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("VMAX_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                    denominator: Box::new(Expression::Add {
                        args: vec![
                            Expression::Individual {
                                id: SemanticId("KM_i".into()),
                            },
                            Expression::State {
                                id: SemanticId("Central".into()),
                            },
                        ],
                    }),
                }),
            }],
            dosing: GenericOdeDosing::Direct {
                dose_compartment: SemanticId("Central".into()),
            },
            assignments: Vec::new(),
            history: Default::default(),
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
    };
    let times = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0];
    one_subject(model, 100.0, &times)
}

/// Shifts every `[fixed_log; residual_log]` coordinate away from the plan's own truth point — a
/// stand-in for a mid-fit iterate, same magnitude as round 1's own perturbation.
fn perturbed_plan(
    plan: &ExecutableModelPlan,
) -> Result<ExecutableModelPlan, Box<dyn std::error::Error>> {
    let perturbed_fixed_log: Vec<f64> = plan
        .fixed_log_coordinates()
        .iter()
        .map(|v| v + 0.3)
        .collect();
    let perturbed_residual_log: Vec<f64> = plan
        .residual_log_coordinates()
        .iter()
        .map(|v| v + 0.2)
        .collect();
    Ok(plan
        .with_fixed_log_coordinates(&perturbed_fixed_log)?
        .with_residual_log_coordinates(&perturbed_residual_log)?)
}

struct ScaleResult {
    eta_hat: Vec<f64>,
    raw_diagonal_curvature: Vec<f64>,
    negative_curvature_coordinates: Vec<usize>,
    scale: Vec<f64>,
}

/// The curvature-informed diagonal chart from round 1: `scale_c = 1/sqrt(diag(H)_c)` where `H` is
/// the full Laplace closure's Hessian (conditional_nll + 0.5*logdet correction), or `1.0` (left
/// unscaled, not silently ridged/abs'd — AGENTS.md invariant 5) where that diagonal curvature is
/// non-positive.
fn compute_scale(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    p: usize,
    r: usize,
) -> Result<ScaleResult, Box<dyn std::error::Error>> {
    let closure = subject_laplace_implicit_function_theorem_closure_with_precomputed(
        plan,
        subject,
        policy,
        precomputed,
    )?;
    let theta_dim = p + r;
    let raw_diagonal_curvature: Vec<f64> = (0..theta_dim).map(|c| closure.hessian[c][c]).collect();
    let negative_curvature_coordinates: Vec<usize> = raw_diagonal_curvature
        .iter()
        .enumerate()
        .filter(|(_, &c)| c <= 0.0)
        .map(|(i, _)| i)
        .collect();
    let scale: Vec<f64> = raw_diagonal_curvature
        .iter()
        .map(|&curvature| {
            if curvature > 0.0 {
                1.0 / curvature.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    Ok(ScaleResult {
        eta_hat: closure.eta_hat,
        raw_diagonal_curvature,
        negative_curvature_coordinates,
        scale,
    })
}

#[derive(Serialize)]
struct CorrectnessCheck {
    description: &'static str,
    entry_index: usize,
    baseline_raw_entry: f64,
    post_hoc_scaled_entry: f64,
    seeded_entry: f64,
    seeded_vs_post_hoc_abs_diff: f64,
    seeded_vs_post_hoc_rel_diff: f64,
    finite_difference_step: f64,
    finite_difference_value: f64,
    seeded_vs_finite_difference_abs_diff: f64,
    seeded_vs_finite_difference_rel_diff: f64,
    passed: bool,
}

impl fmt::Debug for CorrectnessCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "seeded={:e} post_hoc={:e} rel_diff={:e} fd={:e} abs_diff_vs_fd={:e} \
             rel_diff_vs_fd={:e} passed={}",
            self.seeded_entry,
            self.post_hoc_scaled_entry,
            self.seeded_vs_post_hoc_rel_diff,
            self.finite_difference_value,
            self.seeded_vs_finite_difference_abs_diff,
            self.seeded_vs_finite_difference_rel_diff,
            self.passed
        )
    }
}

/// Round 2's own correctness check for the *seeding* mechanism (distinct from round 1's FD check,
/// which validated only the post-hoc-multiply method). Two layers at entry `d3[[eta,eta,0]]`:
/// seeded-vs-post-hoc-scaled (two different code paths computing what should be the same
/// quantity — loose relative tolerance, since the charted plan's ODE solve may legitimately take a
/// different step path than the native plan's, unlike a pure post-hoc linear-algebra comparison),
/// and seeded-vs-independent-FD-oracle (round 1's exact recipe, `O(h^2)` tolerance).
#[allow(clippy::too_many_arguments)]
fn correctness_check(
    native_plan: &ExecutableModelPlan,
    charted_plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta_hat: &[f64],
    scale: &[f64],
    p: usize,
    r: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<CorrectnessCheck, Box<dyn std::error::Error>> {
    let eta_index = p + r;

    let baseline_raw_entry = conditional_nll_joint_higher_order_derivatives(
        native_plan,
        subject,
        eta_hat,
        GradingPolicy::Hessian,
        generic_ode_solver,
    )?
    .d3[[eta_index, eta_index, 0]];
    let post_hoc_scaled_entry = scale[0] * baseline_raw_entry;

    let seeded_entry = conditional_nll_joint_higher_order_derivatives(
        charted_plan,
        subject,
        eta_hat,
        GradingPolicy::Hessian,
        generic_ode_solver,
    )?
    .d3[[eta_index, eta_index, 0]];

    let seeded_vs_post_hoc_abs_diff = (seeded_entry - post_hoc_scaled_entry).abs();
    let seeded_vs_post_hoc_rel_diff =
        seeded_vs_post_hoc_abs_diff / post_hoc_scaled_entry.abs().max(1e-12);

    // Independent FD oracle, round 1's exact recipe (central difference of the eta-eta Hessian
    // entry via conditional_nll_joint_gradient_hessian, perturbing the native plan's own
    // fixed_log/residual_log coordinate 0 by +-scale[0]*h), compared here against `seeded_entry`.
    let h = 1e-4;
    let base_fixed_log = native_plan.fixed_log_coordinates();
    let base_residual_log = native_plan.residual_log_coordinates();
    let mut fixed_plus = base_fixed_log.clone();
    let mut fixed_minus = base_fixed_log.clone();
    let mut residual_plus = base_residual_log.clone();
    let mut residual_minus = base_residual_log.clone();
    if p > 0 {
        fixed_plus[0] += scale[0] * h;
        fixed_minus[0] -= scale[0] * h;
    } else {
        residual_plus[0] += scale[0] * h;
        residual_minus[0] -= scale[0] * h;
    }
    let plan_plus = native_plan
        .with_fixed_log_coordinates(&fixed_plus)?
        .with_residual_log_coordinates(&residual_plus)?;
    let plan_minus = native_plan
        .with_fixed_log_coordinates(&fixed_minus)?
        .with_residual_log_coordinates(&residual_minus)?;
    let (_, _, d2_plus) =
        conditional_nll_joint_gradient_hessian(&plan_plus, subject, eta_hat, generic_ode_solver)?;
    let (_, _, d2_minus) =
        conditional_nll_joint_gradient_hessian(&plan_minus, subject, eta_hat, generic_ode_solver)?;
    let finite_difference_value =
        (d2_plus[eta_index][eta_index] - d2_minus[eta_index][eta_index]) / (2.0 * h);
    let seeded_vs_finite_difference_abs_diff = (seeded_entry - finite_difference_value).abs();
    let seeded_vs_finite_difference_rel_diff =
        seeded_vs_finite_difference_abs_diff / seeded_entry.abs().max(1.0);

    // Gate thresholds: layer 1 (two code paths, two separate ODE solves) allows for legitimate
    // step-path divergence between native/charted integration, so it's looser than a pure
    // linear-algebra comparison would need. Layer 2 mirrors the existing FD cross-check precedent
    // at `crates/mantra-engine/src/lib.rs`'s
    // `conditional_nll_gradient_hessian_matches_finite_difference_oracle` (same recipe, same 1e-3
    // constant): central-FD truncation error scales with the entry's own magnitude and local
    // curvature, not a fixed absolute number (issue #151 — a bare absolute 1e-3, calibrated
    // against `wide_carrier`'s O(100-500)-magnitude entries, spuriously failed `mm_stiff` truth's
    // O(34000)-magnitude entry despite its *relative* FD agreement being tighter than the passing
    // combinations').
    let passed = seeded_vs_post_hoc_rel_diff < 1e-2 && seeded_vs_finite_difference_rel_diff < 1e-3;

    Ok(CorrectnessCheck {
        description: "seeded (with_chart_scale) vs. round-1 post-hoc-scaled, and seeded vs. an \
                       independent central-FD oracle, at raw entry d3[[eta,eta,0]]",
        entry_index: 0,
        baseline_raw_entry,
        post_hoc_scaled_entry,
        seeded_entry,
        seeded_vs_post_hoc_abs_diff,
        seeded_vs_post_hoc_rel_diff,
        finite_difference_step: h,
        finite_difference_value,
        seeded_vs_finite_difference_abs_diff,
        seeded_vs_finite_difference_rel_diff,
        passed,
    })
}

#[derive(Serialize)]
struct CorrectnessCheckRecord {
    fixture: String,
    point: String,
    raw_diagonal_curvature: Vec<f64>,
    negative_curvature_coordinates: Vec<usize>,
    chart_scale: Vec<f64>,
    check: CorrectnessCheck,
}

#[derive(Serialize)]
struct RunResult {
    fixture: String,
    point: String,
    chart: String,
    method: String,
    ok: bool,
    error: Option<String>,
    wall_time_ms_median: Option<f64>,
    telemetry: Option<telemetry::OrderTelemetry>,
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: String,
    correctness_checks: Vec<CorrectnessCheckRecord>,
    runs: Vec<RunResult>,
    failures: Vec<FixtureFailure>,
}

fn higher_order_telemetry(recorder: &telemetry::Recorder) -> telemetry::OrderTelemetry {
    recorder
        .snapshot()
        .by_order
        .into_iter()
        .find(|entry| entry.order == "higher")
        .expect("higher-order telemetry is always present in a snapshot")
}

#[derive(Serialize)]
struct FixtureFailure {
    fixture: String,
    point: String,
    error: String,
}

/// Runs the correctness check plus the native/charted x method sweep for one (fixture, point).
/// Kept as its own function (rather than inline in `main`'s loop) so a failure on one
/// (fixture, point) — e.g. an existing, unrelated production limitation surfaced by exercising a
/// fixture combination nobody has run through the Laplace closure before — doesn't abort results
/// already earned for other fixtures/points (AGENTS.md: failures stay in reports, not silently
/// dropped, but also shouldn't take working results down with them).
#[allow(clippy::too_many_arguments)]
fn run_fixture_point(
    fixture_name: &str,
    point_label: &str,
    native_plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    p: usize,
    r: usize,
) -> Result<(CorrectnessCheckRecord, Vec<RunResult>), Box<dyn std::error::Error>> {
    let scale_result = compute_scale(native_plan, subject, policy, precomputed, p, r)?;
    let charted_plan = native_plan.with_chart_scale(&scale_result.scale)?;

    let check = correctness_check(
        native_plan,
        &charted_plan,
        subject,
        &scale_result.eta_hat,
        &scale_result.scale,
        p,
        r,
        policy.generic_ode_solver,
    )?;
    println!("  correctness: {check:?}");
    if !check.passed {
        return Err(format!(
            "correctness check failed for fixture {fixture_name} point {point_label}: {check:?} \
             — refusing to report benchmark numbers built on an unvalidated seeding mechanism"
        )
        .into());
    }

    let check_record = CorrectnessCheckRecord {
        fixture: fixture_name.to_string(),
        point: point_label.to_string(),
        raw_diagonal_curvature: scale_result.raw_diagonal_curvature.clone(),
        negative_curvature_coordinates: scale_result.negative_curvature_coordinates.clone(),
        chart_scale: scale_result.scale.clone(),
        check,
    };

    let mut runs = Vec::new();
    for (chart_label, chart_plan) in [("native", native_plan), ("charted", &charted_plan)] {
        for &method in &METHODS {
            let ode_policy = policy_for(method);
            let recorder = telemetry::Recorder::new();
            let single = recorder.run(|| {
                simulate_subject_with_joint_higher_order_sensitivities(
                    chart_plan,
                    subject,
                    &scale_result.eta_hat,
                    GradingPolicy::Dense,
                    ode_policy,
                )
            });

            let (ok, error, telem) = match &single {
                Ok(_) => (true, None, Some(higher_order_telemetry(&recorder))),
                Err(e) => (false, Some(e.to_string()), None),
            };

            let mut wall_time_ms_median = None;
            if ok {
                let mut times = Vec::with_capacity(TIMING_REPEATS);
                for _ in 0..TIMING_REPEATS {
                    let started = Instant::now();
                    let _ = simulate_subject_with_joint_higher_order_sensitivities(
                        chart_plan,
                        subject,
                        &scale_result.eta_hat,
                        GradingPolicy::Dense,
                        ode_policy,
                    );
                    times.push(started.elapsed().as_secs_f64() * 1000.0);
                }
                wall_time_ms_median = Some(median(times));
            }

            println!(
                "  {chart_label:<8} {:<9} ok={ok:<5} time_ms={:>8}{}",
                method_label(method),
                wall_time_ms_median
                    .map(|t| format!("{t:.3}"))
                    .unwrap_or_else(|| "-".into()),
                error
                    .as_ref()
                    .map(|e| format!(" error={e}"))
                    .unwrap_or_default(),
            );

            runs.push(RunResult {
                fixture: fixture_name.to_string(),
                point: point_label.to_string(),
                chart: chart_label.to_string(),
                method: method_label(method).to_string(),
                ok,
                error,
                wall_time_ms_median,
                telemetry: telem,
            });
        }
    }

    Ok((check_record, runs))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixtures: Vec<(&'static str, ExecutableModelPlan, SubjectEvents)> = {
        let (wide_plan, wide_subject) = wide_carrier_fixture();
        let (mm_plan, mm_subject) = mm_stiff_fixture();
        vec![
            ("wide_carrier", wide_plan, wide_subject),
            ("mm_stiff", mm_plan, mm_subject),
        ]
    };

    let policy = RuntimePolicy::default();
    let mut runs = Vec::new();
    let mut correctness_checks = Vec::new();
    let mut failures = Vec::new();

    for (fixture_name, native_base_plan, subject) in &fixtures {
        let p = native_base_plan.fixed_parameter_ids.len();
        let r = native_base_plan.residual_parameter_count();
        let precomputed = OmegaPrecomputedDerivatives::new(&native_base_plan.omega)?;

        let points: Vec<(&'static str, ExecutableModelPlan)> = vec![
            ("truth", native_base_plan.clone()),
            ("perturbed", perturbed_plan(native_base_plan)?),
        ];

        for (point_label, native_plan) in points {
            println!("=== fixture: {fixture_name} point: {point_label} ===");
            match run_fixture_point(
                fixture_name,
                point_label,
                &native_plan,
                subject,
                &policy,
                &precomputed,
                p,
                r,
            ) {
                Ok((check_record, mut point_runs)) => {
                    correctness_checks.push(check_record);
                    runs.append(&mut point_runs);
                }
                Err(e) => {
                    println!("  FAILED: {e}");
                    failures.push(FixtureFailure {
                        fixture: fixture_name.to_string(),
                        point: point_label.to_string(),
                        error: e.to_string(),
                    });
                }
            }
        }
    }

    let report = Report {
        schema_version: "mantra.logdet-chart-seeded-solve-benchmark/v1".into(),
        description: "Issue #146 round 2: native vs. round-1 diagonal-affine-charted \
            higher_order solve cost (telemetry + wall time) on wide_carrier and mm_stiff, at \
            truth and perturbed points, across bdf/tsit45/esdirk34/rodas4. Gated by a two-layer \
            correctness check on the new with_chart_scale seeding mechanism. A (fixture, point) \
            that fails (e.g. an existing, unrelated production limitation) is recorded in \
            `failures`, not silently dropped, and does not remove other (fixture, point) results."
            .into(),
        correctness_checks,
        runs,
        failures,
    };

    let out_dir = Path::new("validation/logdet_chart_curvature_spike/reports");
    fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join("logdet_chart_seeded_solve_benchmark.json");
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", out_path.display());

    Ok(())
}
