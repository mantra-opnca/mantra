//! Issue #149: `mm_stiff`'s conditional-mode Hessian is non-PD at its converged `eta_hat` under
//! the Laplace closure, discovered while scoping #146 round 2
//! (`crates/mantra-fit/examples/logdet_chart_seeded_solve_benchmark.rs`). Unrelated to #146's own
//! chart-cost question — that round's own investigation confirmed `chart_scale`/`with_chart_scale`
//! play no role in the closure path that fails here — so this gets its own investigation topic
//! rather than another round appended to `validation/logdet_chart_curvature_spike/README.md`.
//!
//! `mm_stiff` has exactly one random effect (`ETA_VMAX`), so its conditional-mode Hessian at any
//! point is a single scalar: the question "does the eta_hat search converge to a genuine
//! saddle/non-minimum, or does the true conditional-NLL surface have no PD-Hessian minimum
//! anywhere" is answerable by direct, exhaustive computation rather than by searching harder.
//!
//! - **Step A/B**: sweep `conditional_nll_gradient_hessian` — the same exact analytic Hessian
//!   `evaluate_subject_detailed_inner` builds and Cholesky-checks, no finite differencing, see that
//!   function's own doc comment — over a dense `eta` grid, find every zero-gradient point, and read
//!   off the Hessian's sign there.
//! - **Step C**: cross-checks the analytic gradient/Hessian at each stationary point (and at
//!   `eta=0`) against `mantra_reference::finite_difference_gradient_hessian`, an independent oracle
//!   (AGENTS.md: production and reference paths may share types, never algorithms) — rules out "the
//!   analytic Hessian is simply wrong in this stiff regime" as an explanation.
//! - **Step D**: runs the actual production eta_hat search (`evaluate_subject_detailed_seeded`)
//!   from several seeds under all three `EtaOptimizerMode`s, and checks where each lands against
//!   the independently-found stationary points.
//! - **Step E**: repeats the cheap sweep (pure function evaluations, no search) for a lighter dose
//!   and two narrower observation windows, to see whether the result is tied to this exact
//!   dose/schedule (open question 2) rather than `mm_stiff`'s parameters alone.
//!
//! Does not touch `carrier.hessian`, the Cholesky PD check, or `damped_newton_direction`'s
//! per-step damping — diagnostic-only (AGENTS.md invariant 5: no ad hoc ridge/regularization).
//!
//! Generates `validation/conditional_mode_hessian/reports/conditional_mode_hessian_spike.json`.
//! On-demand only (`just conditional-mode-hessian-spike`) — not part of `just validation`.

use std::fs;
use std::path::Path;

use mantra_data::{compile_events, EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::{conditional_nll_gradient_hessian, evaluate_subject_detailed_seeded};
use mantra_model::{
    Endpoint, EtaOptimizerMode, ExecutableModelPlan, Expression, GenericOdeDosing,
    GenericOdeSolverPolicy, IndividualParameter, ObservationLikelihood, ParameterDomain,
    ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock, RuntimePolicy,
    ScientificModel, StructuralComponent,
};
use mantra_reference::finite_difference_gradient_hessian;
use mantra_types::{SemanticId, SubjectId, Unit};
use serde::Serialize;

/// `mm_stiff`'s `ScientificModel` (`VMAX=50`, `KM=0.5`, single random effect `ETA_VMAX` with
/// covariance `0.04`). Duplicated from `logdet_chart_seeded_solve_benchmark.rs`'s
/// `mm_stiff_fixture` (itself duplicated from `generic_ode_solver_comparison.rs` — Cargo examples
/// can't share symbols, so this repo's convention is to duplicate rather than factor into a shared
/// module).
fn mm_stiff_model() -> ScientificModel {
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
    }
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

fn mm_stiff_fixture_variant(dose: f64, times: &[f64]) -> (ExecutableModelPlan, SubjectEvents) {
    one_subject(mm_stiff_model(), dose, times)
}

struct ScheduleVariant {
    label: &'static str,
    dose: f64,
    times: Vec<f64>,
}

/// `truth` matches #137/#146's own `mm_stiff` schedule exactly. The other three probe open
/// question 2 (does the result depend on this exact dose/schedule) with a deliberately small set
/// of variants — a lighter bolus (less MM elimination saturation) and two narrowed observation
/// windows — not a full design sweep.
fn schedule_variants() -> Vec<ScheduleVariant> {
    let truth_times = vec![0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0];
    vec![
        ScheduleVariant {
            label: "truth",
            dose: 100.0,
            times: truth_times.clone(),
        },
        ScheduleVariant {
            label: "light_dose",
            dose: 20.0,
            times: truth_times.clone(),
        },
        ScheduleVariant {
            label: "early_observations_only",
            dose: 100.0,
            times: vec![0.1, 0.25, 0.5, 1.0, 1.5, 2.0],
        },
        ScheduleVariant {
            label: "late_observations_only",
            dose: 100.0,
            times: vec![2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0],
        },
    ]
}

#[derive(Serialize, Clone)]
struct SweepPoint {
    eta: f64,
    nll: f64,
    gradient: f64,
    hessian: f64,
}

fn sweep(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    lo: f64,
    hi: f64,
    step: f64,
) -> Result<Vec<SweepPoint>, Box<dyn std::error::Error>> {
    let steps = ((hi - lo) / step).round() as i64;
    let mut points = Vec::with_capacity(steps as usize + 1);
    for i in 0..=steps {
        let eta = lo + step * i as f64;
        let (nll, gradient, hessian) =
            conditional_nll_gradient_hessian(plan, subject, &[eta], solver)?;
        points.push(SweepPoint {
            eta,
            nll,
            gradient: gradient[0],
            hessian: hessian[0][0],
        });
    }
    Ok(points)
}

#[derive(Serialize, Clone, Debug)]
struct StationaryPoint {
    eta: f64,
    gradient: f64,
    hessian: f64,
    classification: &'static str,
}

/// Bisection refinement of a gradient sign change found by [`sweep`] — cheap, since each
/// evaluation is one `conditional_nll_gradient_hessian` call (one ODE solve), and unambiguous for
/// a scalar objective.
fn refine_stationary_point(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    mut lo: f64,
    mut hi: f64,
) -> Result<StationaryPoint, Box<dyn std::error::Error>> {
    let gradient_at = |eta: f64| -> Result<f64, Box<dyn std::error::Error>> {
        let (_, gradient, _) = conditional_nll_gradient_hessian(plan, subject, &[eta], solver)?;
        Ok(gradient[0])
    };
    let mut g_lo = gradient_at(lo)?;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let g_mid = gradient_at(mid)?;
        if g_mid == 0.0 {
            lo = mid;
            hi = mid;
            break;
        }
        if g_lo.signum() == g_mid.signum() {
            lo = mid;
            g_lo = g_mid;
        } else {
            hi = mid;
        }
    }
    let eta = 0.5 * (lo + hi);
    let (_, gradient, hessian) = conditional_nll_gradient_hessian(plan, subject, &[eta], solver)?;
    let h = hessian[0][0];
    Ok(StationaryPoint {
        eta,
        gradient: gradient[0],
        hessian: h,
        classification: if h > 0.0 {
            "minimum"
        } else {
            "maximum_or_saddle"
        },
    })
}

fn find_stationary_points(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    sweep_points: &[SweepPoint],
) -> Result<Vec<StationaryPoint>, Box<dyn std::error::Error>> {
    let mut found = Vec::new();
    for window in sweep_points.windows(2) {
        let (a, b) = (&window[0], &window[1]);
        if a.gradient.signum() != b.gradient.signum() {
            found.push(refine_stationary_point(
                plan, subject, solver, a.eta, b.eta,
            )?);
        }
    }
    Ok(found)
}

#[derive(Serialize, Clone)]
struct VariantReport {
    label: String,
    dose: f64,
    times: Vec<f64>,
    stationary_points: Vec<StationaryPoint>,
    any_positive_hessian_stationary_point: bool,
}

#[derive(Serialize, Clone, Debug)]
struct FdCrossCheck {
    eta: f64,
    analytic_gradient: f64,
    fd_gradient: f64,
    gradient_abs_diff: f64,
    analytic_hessian: f64,
    fd_hessian: f64,
    hessian_abs_diff: f64,
    hessian_rel_diff: f64,
}

/// Independent central-FD cross-check (AGENTS.md: production/reference paths share types, not
/// algorithms) of `conditional_nll_gradient_hessian`'s analytic gradient/Hessian at a fixed `eta`,
/// matching the tolerance regime `mantra-engine`'s own `..._matches_finite_difference_oracle`
/// tests use for other fixtures (`step = 1e-4`), never yet applied to `mm_stiff`.
fn fd_cross_check(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
    eta: f64,
) -> Result<FdCrossCheck, Box<dyn std::error::Error>> {
    let (_, gradient, hessian) = conditional_nll_gradient_hessian(plan, subject, &[eta], solver)?;
    let objective = |x: &[f64]| -> Result<f64, String> {
        conditional_nll_gradient_hessian(plan, subject, x, solver)
            .map(|(nll, _, _)| nll)
            .map_err(|e| e.to_string())
    };
    let (fd_gradient, fd_hessian) = finite_difference_gradient_hessian(&[eta], 1e-4, &objective)?;
    let analytic_gradient = gradient[0];
    let analytic_hessian = hessian[0][0];
    let gradient_abs_diff = (analytic_gradient - fd_gradient[0]).abs();
    let hessian_abs_diff = (analytic_hessian - fd_hessian[0][0]).abs();
    let hessian_rel_diff = hessian_abs_diff / analytic_hessian.abs().max(1e-8);
    Ok(FdCrossCheck {
        eta,
        analytic_gradient,
        fd_gradient: fd_gradient[0],
        gradient_abs_diff,
        analytic_hessian,
        fd_hessian: fd_hessian[0][0],
        hessian_abs_diff,
        hessian_rel_diff,
    })
}

#[derive(Serialize, Clone, Debug)]
struct SearchOutcome {
    optimizer: &'static str,
    seed: f64,
    ok: bool,
    converged: Option<bool>,
    landing_eta: f64,
    gradient_norm: Option<f64>,
    error_kind: Option<String>,
    message: Option<String>,
    nearest_stationary_point: Option<f64>,
    nearest_stationary_point_distance: Option<f64>,
}

fn optimizer_label(mode: EtaOptimizerMode) -> &'static str {
    match mode {
        EtaOptimizerMode::DampedNewton => "damped_newton",
        EtaOptimizerMode::FisherScoring => "fisher_scoring",
        EtaOptimizerMode::TrustRegion => "trust_region",
    }
}

fn nearest_stationary(landing: f64, stationary: &[StationaryPoint]) -> Option<(f64, f64)> {
    stationary
        .iter()
        .map(|s| (s.eta, (s.eta - landing).abs()))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
}

/// Runs the actual production eta_hat search (`evaluate_subject_detailed_seeded`) from `seed`
/// under `optimizer`, and reports where it lands relative to the independently-found stationary
/// points from [`find_stationary_points`] — whether it succeeds (`Ok`) or fails the final
/// Cholesky PD check (`Err`, in which case `SubjectFailure.partial_state.eta` still exposes the
/// landing point).
fn run_search(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    optimizer: EtaOptimizerMode,
    seed: f64,
    stationary: &[StationaryPoint],
) -> SearchOutcome {
    let policy = RuntimePolicy {
        eta_optimizer: optimizer,
        ..RuntimePolicy::default()
    };
    match evaluate_subject_detailed_seeded(plan, subject, &policy, Some(&[seed])) {
        Ok(evaluation) => {
            let landing_eta = evaluation.eta[0];
            let nearest = nearest_stationary(landing_eta, stationary);
            SearchOutcome {
                optimizer: optimizer_label(optimizer),
                seed,
                ok: true,
                converged: Some(evaluation.converged),
                landing_eta,
                gradient_norm: Some(evaluation.gradient_norm),
                error_kind: None,
                message: None,
                nearest_stationary_point: nearest.map(|(eta, _)| eta),
                nearest_stationary_point_distance: nearest.map(|(_, d)| d),
            }
        }
        Err(failure) => {
            let landing_eta = failure
                .partial_state
                .as_ref()
                .map(|s| s.eta[0])
                .unwrap_or(f64::NAN);
            let nearest = if landing_eta.is_finite() {
                nearest_stationary(landing_eta, stationary)
            } else {
                None
            };
            SearchOutcome {
                optimizer: optimizer_label(optimizer),
                seed,
                ok: false,
                converged: None,
                landing_eta,
                gradient_norm: failure.partial_state.as_ref().and_then(|s| s.gradient_norm),
                error_kind: Some(format!("{:?}", failure.error_kind)),
                message: Some(failure.message.clone()),
                nearest_stationary_point: nearest.map(|(eta, _)| eta),
                nearest_stationary_point_distance: nearest.map(|(_, d)| d),
            }
        }
    }
}

#[derive(Serialize)]
struct Report {
    schema_version: String,
    description: String,
    sweep_range: [f64; 2],
    sweep_step: f64,
    variants: Vec<VariantReport>,
    fd_cross_checks: Vec<FdCrossCheck>,
    search_outcomes: Vec<SearchOutcome>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let solver = GenericOdeSolverPolicy::default();
    // An initial +-2.0 sweep (+-10 SD, sqrt(0.04)=0.2) found zero stationary points in range and
    // missed the genuine minimum entirely -- the production search (see Step D) converges (under
    // FisherScoring/TrustRegion, from every seed tried) to eta ~= 3.0, +15 SD from the prior mean.
    // Widened to [-2, 6] to bracket it with margin.
    let (lo, hi, step) = (-2.0, 6.0, 0.02);

    let mut variant_reports = Vec::new();
    let mut truth_stationary: Vec<StationaryPoint> = Vec::new();
    let mut truth_fixture: Option<(ExecutableModelPlan, SubjectEvents)> = None;

    for variant in schedule_variants() {
        let (plan, subject) = mm_stiff_fixture_variant(variant.dose, &variant.times);
        println!(
            "=== variant: {} (dose={}, n_obs={}) ===",
            variant.label,
            variant.dose,
            variant.times.len()
        );
        let sweep_points = sweep(&plan, &subject, solver, lo, hi, step)?;
        let stationary = find_stationary_points(&plan, &subject, solver, &sweep_points)?;
        for point in &stationary {
            println!(
                "  stationary point: eta={:.6} hessian={:.6} ({})",
                point.eta, point.hessian, point.classification
            );
        }
        let any_positive = stationary.iter().any(|point| point.hessian > 0.0);
        println!("  any_positive_hessian_stationary_point = {any_positive}");

        variant_reports.push(VariantReport {
            label: variant.label.to_string(),
            dose: variant.dose,
            times: variant.times.clone(),
            stationary_points: stationary.clone(),
            any_positive_hessian_stationary_point: any_positive,
        });

        if variant.label == "truth" {
            truth_stationary = stationary;
            truth_fixture = Some((plan, subject));
        }
    }

    let (truth_plan, truth_subject) = truth_fixture.expect("truth variant always present");

    println!("=== FD cross-check (truth variant) ===");
    let mut fd_points: Vec<f64> = vec![0.0];
    fd_points.extend(truth_stationary.iter().map(|point| point.eta));
    let mut fd_cross_checks = Vec::new();
    for eta in fd_points {
        let check = fd_cross_check(&truth_plan, &truth_subject, solver, eta)?;
        println!(
            "  eta={:.6}: analytic_hessian={:.6} fd_hessian={:.6} rel_diff={:.3e}",
            check.eta, check.analytic_hessian, check.fd_hessian, check.hessian_rel_diff
        );
        fd_cross_checks.push(check);
    }

    println!("=== production eta_hat search (truth variant) ===");
    let seeds = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let optimizers = [
        EtaOptimizerMode::DampedNewton,
        EtaOptimizerMode::FisherScoring,
        EtaOptimizerMode::TrustRegion,
    ];
    let mut search_outcomes = Vec::new();
    for &optimizer in &optimizers {
        for &seed in &seeds {
            let outcome = run_search(
                &truth_plan,
                &truth_subject,
                optimizer,
                seed,
                &truth_stationary,
            );
            println!(
                "  optimizer={:<14} seed={:>5.2} ok={:<5} landing_eta={:.6} nearest_stationary={:?}",
                outcome.optimizer, outcome.seed, outcome.ok, outcome.landing_eta, outcome.nearest_stationary_point
            );
            search_outcomes.push(outcome);
        }
    }

    let report = Report {
        schema_version: "mantra.conditional-mode-hessian-spike/v1".into(),
        description: "Issue #149: exhaustive scalar sweep of mm_stiff's conditional-mode NLL \
            surface (single random effect ETA_VMAX) to classify every stationary point's Hessian \
            sign, cross-checked against an independent finite-difference oracle, plus the actual \
            production eta_hat search's landing behavior from several seeds/optimizers, and a \
            bounded dose/schedule robustness check."
            .into(),
        sweep_range: [lo, hi],
        sweep_step: step,
        variants: variant_reports,
        fd_cross_checks,
        search_outcomes,
    };

    let out_dir = Path::new("validation/conditional_mode_hessian/reports");
    fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join("conditional_mode_hessian_spike.json");
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
    println!("wrote {}", out_path.display());

    Ok(())
}
