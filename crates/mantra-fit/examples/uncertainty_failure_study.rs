//! Issue #106: where a population covariance cannot be estimated, by which methods, and why.
//!
//! Every scenario is fitted, then every single-level uncertainty method is asked for a
//! covariance at the same fitted point: geometry with the full observed Laplace Hessian and with
//! the expected block-product information, and SIR from the fitted block covariance, the full
//! observed geometry and the expected-product geometry. Each method's outcome is recorded as it
//! is (a report, or the error that ended it), with the selected metric's spectrum before any
//! ridge, the ridge it took, its draws or candidates and every failure in their denominators.
//!
//! For the independent checks (`validation/scripts/verify_uncertainty_failure_oracle.py`) the
//! report also carries, per scenario, the objective along the weakest direction of the observed
//! Hessian (objective evaluations only, no curvature code) and the analytic null direction where
//! the model has one.
//!
//! ```text
//! cargo run --release -p mantra-fit --example uncertainty_failure_study -- --mode smoke|full
//! ```
//!
//! Writes `validation/uncertainty_failure/reports/study{_smoke}.json`.

use mantra_types::math;
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::{
    estimate_parameter_uncertainty, estimate_sir_uncertainty, fit_with_optimizer,
    DofvQualificationPolicy, FitConfig, FitResult, MetricOperator, OptimizerKind,
    ParameterUncertaintyReport, ParameterUncertaintyRequest, SirProposalSource, SirRequest,
    SirStage, UncertaintyDrawRequest,
};
use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use serde_json::{json, Value};

const MAX_ITERATIONS: usize = 200;
/// The objective along the weakest direction is read at these steps, in chart units.
const PROFILE_STEPS: [f64; 8] = [-0.3, -0.1, -0.03, -0.01, 0.01, 0.03, 0.1, 0.3];

struct Mode {
    name: &'static str,
    draws: usize,
    sir_schedule: &'static [(usize, usize)],
    scenarios: &'static [&'static str],
}

const SMOKE: Mode = Mode {
    name: "smoke",
    draws: 64,
    sir_schedule: &[(200, 50), (200, 100)],
    scenarios: &["S0", "S1", "S3"],
};

const FULL: Mode = Mode {
    name: "full",
    draws: 1000,
    sir_schedule: &[(1000, 200), (1000, 400)],
    scenarios: &["S0", "S1", "S2", "S3", "S4"],
};

fn parse_args() -> (&'static Mode, PathBuf) {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = &FULL;
    let mut output = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                mode = match args[i + 1].as_str() {
                    "smoke" => &SMOKE,
                    "full" => &FULL,
                    other => panic!("--mode expects smoke|full, got '{other}'"),
                };
                i += 2;
            }
            "--output" => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }
    // Without `--output`, a smoke run writes the smoke-marked report, never the full one (issue
    // #273).
    let output = output.unwrap_or_else(|| {
        root()
            .join("validation/uncertainty_failure/reports")
            .join(if mode.name == "smoke" {
                "study_smoke.json"
            } else {
                "study.json"
            })
    });
    (mode, output)
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root().join(path)).unwrap())
        .unwrap()
        .package
}

fn population(path: &str) -> SegmentedPopulation {
    let document = load_event_document(&std::fs::read(root().join(path)).unwrap()).unwrap();
    compile_event_document(&document.document).unwrap()
}

fn fit(
    package: &ModelPackage,
    population: &SegmentedPopulation,
    optimizer: OptimizerKind,
) -> FitResult {
    fit_with_optimizer(
        optimizer,
        &package.compile().unwrap(),
        population,
        &RuntimePolicy::default(),
        &FitConfig {
            max_iterations: MAX_ITERATIONS,
            ..FitConfig::default()
        },
    )
    .unwrap()
}

/// `package` with every parameter value and covariance taken from `fit`.
fn at_fit(package: &ModelPackage, fit: &FitResult) -> ModelPackage {
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    fitted
}

/// The symmetric flip-flop model started where the tied model (one rate for absorption and
/// elimination) is optimal: by the exchange symmetry a stationary point of the full model.
fn saddle_start(full: &ModelPackage, tied: &FitResult) -> ModelPackage {
    let mut start = full.clone();
    let value = |id: &str| {
        tied.model
            .parameters
            .iter()
            .find(|parameter| parameter.id.0 == id)
            .unwrap()
            .value
    };
    for parameter in &mut start.scientific_model.parameters {
        parameter.value = match parameter.id.0.as_str() {
            "KA" | "KE" => value("K"),
            other => value(other),
        };
    }
    start.scientific_model.random_effects = tied.model.random_effects.clone();
    start
}

fn fit_record(fit: &FitResult, population: &SegmentedPopulation) -> Value {
    json!({
        "converged": fit.converged,
        "objective": fit.objective,
        "iterations": fit.iterations.len(),
        "evaluated_subjects": fit.population_evaluation.evaluated_subjects,
        "total_subjects": population.subjects.len(),
        "failed_subjects": fit.population_evaluation.failed_subjects,
        "boundary_diagnostics": fit.boundary_diagnostics,
        "conditional_hessian_audit_flagged": fit.conditional_hessian_audit.as_ref().map(|audit| {
            audit.flagged.iter().map(|flagged| json!({
                "block": flagged.block,
                "smallest_prior_whitened_eigenvalue": flagged.smallest_prior_whitened_eigenvalue,
            })).collect::<Vec<_>>()
        }),
        "estimates": fit.model.parameters.iter()
            .map(|parameter| (parameter.id.0.clone(), json!(parameter.value)))
            .collect::<BTreeMap<_, _>>(),
        "omega": fit.model.random_effects.iter().map(|block| &block.covariance).collect::<Vec<_>>(),
    })
}

/// Why a report that is not qualified is not, criterion by criterion.
fn unqualified_because(report: &ParameterUncertaintyReport) -> Vec<String> {
    let q = &report.qualification;
    let mut reasons = Vec::new();
    if !q.fit.converged {
        reasons.push("fit_not_converged".to_string());
    }
    if !q.fit.all_subjects_evaluated || !q.fit.no_subject_failures {
        reasons.push("fit_subject_failures".into());
    }
    if !q.fit.no_boundary_diagnostics {
        reasons.push("fit_boundary_diagnostics".into());
    }
    if !q.metric.qualifies() {
        reasons.push(format!(
            "metric_{}",
            serde_json::to_value(q.metric).unwrap().as_str().unwrap()
        ));
    }
    if let Some(draws) = &q.draws {
        if !draws.failure_fraction_adequate {
            reasons.push("draw_failure_fraction".into());
        }
    }
    if let Some(d_ofv) = &q.d_ofv {
        if !d_ofv.cdf_adequate {
            reasons.push("d_ofv_cdf_above_chi_square".into());
        }
        if d_ofv.below_fitted_objective > 0 {
            reasons.push("d_ofv_below_fitted_objective".into());
        }
        if d_ofv.unconverged_draws > 0 {
            reasons.push("d_ofv_unconverged_draws".into());
        }
    }
    reasons
}

/// The covariance outcome a reader of the comparison table sees.
fn category(report: &ParameterUncertaintyReport) -> &'static str {
    if !report.metric_spectrum.outcome.unregularized() {
        "regularized"
    } else if report.qualification.qualified {
        "estimated"
    } else {
        "unqualified"
    }
}

fn failure_reasons<'a>(errors: impl Iterator<Item = &'a str>) -> BTreeMap<String, usize> {
    let mut reasons = BTreeMap::new();
    for error in errors {
        *reasons.entry(without_numbers(error)).or_insert(0) += 1;
    }
    reasons
}

/// `error` with every free-standing number replaced by `#`, so failures of one kind at different
/// points are counted together. Digits inside an identifier (a subject `s20`, a source row
/// `geometry-001`) are kept: they name where the failure was.
fn without_numbers(error: &str) -> String {
    let mut out = String::with_capacity(error.len());
    let mut chars = error.chars().peekable();
    let mut previous = ' ';
    while let Some(c) = chars.next() {
        let in_identifier = previous.is_ascii_alphanumeric() || matches!(previous, '_' | '-');
        let starts_number = !in_identifier
            && (c.is_ascii_digit()
                || (matches!(c, '-' | '+' | '.')
                    && chars.peek().is_some_and(char::is_ascii_digit)));
        previous = c;
        if starts_number {
            while chars.peek().is_some_and(|next| {
                next.is_ascii_digit() || matches!(next, '.' | 'e' | 'E' | '-' | '+')
            }) {
                chars.next();
            }
            out.push('#');
            previous = '0';
        } else {
            out.push(c);
        }
    }
    out
}

fn report_record(report: &ParameterUncertaintyReport) -> Value {
    json!({
        "covariance": category(report),
        "qualified": report.qualification.qualified,
        "unqualified_because": unqualified_because(report),
        "diagnostic_codes": report.diagnostics.iter().map(|d| &d.code).collect::<Vec<_>>(),
        "metric_spectrum": report.metric_spectrum,
        "metric_values": report.metric.values,
        "coordinate_names": report.coordinate_matrix_summary.parameters,
        "coordinate_covariance": report.coordinate_matrix_summary.covariance,
        "fitted_coordinates": report.fitted_point.coordinates,
        "natural_standard_deviation": report.parameter_summaries.iter()
            .map(|summary| (summary.descriptor.parameter.clone(), json!(summary.natural.standard_deviation)))
            .collect::<BTreeMap<_, _>>(),
        "draws": report.qualification.draws.as_ref().map(|_| json!({
            "requested": report.counts.requested,
            "successful": report.counts.successful,
            "failed": report.counts.failed,
            "failure_reasons": failure_reasons(report.draws.iter().filter_map(|draw| draw.error.as_deref())),
        })),
        "d_ofv": report.qualification.d_ofv,
    })
}

fn geometry(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    operator: MetricOperator,
    mode: &Mode,
) -> Value {
    let request = ParameterUncertaintyRequest {
        metric_operator: operator,
        draws: Some(UncertaintyDrawRequest {
            count: mode.draws,
            ..UncertaintyDrawRequest::default()
        }),
        d_ofv: Some(DofvQualificationPolicy::default()),
        ..ParameterUncertaintyRequest::default()
    };
    match estimate_parameter_uncertainty(
        package,
        fit,
        population,
        &RuntimePolicy::default(),
        &request,
    ) {
        Ok(report) => report_record(&report),
        Err(error) => json!({"covariance": "unavailable", "error": error.to_string()}),
    }
}

fn sir(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    source: SirProposalSource,
    mode: &Mode,
) -> Value {
    let request = SirRequest {
        proposal_source: source,
        schedule: mode
            .sir_schedule
            .iter()
            .map(|&(candidates, resamples)| SirStage {
                candidates,
                resamples,
            })
            .collect(),
        ..SirRequest::default()
    };
    match estimate_sir_uncertainty(
        package,
        fit,
        population,
        &RuntimePolicy::default(),
        &request,
    ) {
        Ok(report) => {
            let mut record = report_record(&report.uncertainty);
            let last = report.iterations.last().unwrap();
            record["sir"] = json!({
                "candidate_counts": report.candidate_counts,
                "iterations_executed": report.stopping.iterations_executed,
                "final_resample_adequate": report.stopping.final_resample_adequate,
                "final_proposal_under_dispersed": report.stopping.final_proposal_under_dispersed,
                "final_effective_sample_size": last.effective_sample_size,
                "final_maximum_normalized_weight": last.maximum_normalized_weight,
                "final_resample_below_fitted_objective": last.resample_d_ofv.qualification.below_fitted_objective,
                "initial_proposal_covariance_ridge": report.iterations[0].proposal.covariance_ridge,
                "candidate_failure_reasons": failure_reasons(report.iterations.iter()
                    .flat_map(|iteration| &iteration.candidates)
                    .filter_map(|candidate| candidate.error.as_deref())),
            });
            if !report.stopping.final_resample_adequate {
                record["unqualified_because"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!("sir_final_resample_not_adequate"));
            }
            if report.stopping.final_proposal_under_dispersed {
                record["unqualified_because"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!("sir_proposal_under_dispersed"));
            }
            record
        }
        Err(error) => json!({"covariance": "unavailable", "error": error.to_string()}),
    }
}

/// The objective at the fitted point plus each step along `direction` (a unit vector in chart
/// units, scaled by each coordinate's unit), by objective evaluations alone.
fn profile(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    direction: &[f64],
    unit_squared: &[f64],
) -> Value {
    curve_profile(package, fit, population, |_, base, step| {
        base.iter()
            .zip(direction)
            .zip(unit_squared)
            .map(|((x, v), s2)| x + step * v * s2.sqrt())
            .collect()
    })
}

/// S1's exact null curve: `F`, `CL` and `V` all multiplied by `e^step`, in the chart (log CL,
/// log V, logit F). Every concentration is the same along it.
fn bioavailability_null_curve(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
) -> Value {
    curve_profile(package, fit, population, |names, base, step| {
        let mut point = base.to_vec();
        for (index, name) in names.iter().enumerate() {
            match name.as_str() {
                "log_CL" | "log_V" => point[index] += step,
                "logit_F" => {
                    let f = 1.0 / (1.0 + math::exp(-base[index])) * math::exp(step);
                    point[index] = math::ln(f / (1.0 - f));
                }
                _ => {}
            }
        }
        point
    })
}

/// The objective at each step of `curve(names, fitted coordinates, step)`, by objective
/// evaluations alone.
fn curve_profile(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
    curve: impl Fn(&[String], &[f64], f64) -> Vec<f64>,
) -> Value {
    let plan = at_fit(package, fit).compile().unwrap();
    let policy = RuntimePolicy::default();
    let field = PopulationMetricField::new(
        &plan,
        population,
        &policy,
        ExperimentalMetricKind::ObservedLaplaceHessian,
        1e-4,
        0.0,
    )
    .unwrap();
    let base = field.coordinates().unwrap();
    let names = field.parameter_names().unwrap();
    let objective = |step: f64| {
        let point = curve(&names, &base, step);
        field
            .laplace_evaluation_at(&point)
            .map(|evaluation| evaluation.objective)
            .map_err(|error| error.to_string())
    };
    let fitted = objective(0.0).unwrap();
    json!({
        "fitted_objective": fitted,
        "points": PROFILE_STEPS.iter().map(|&step| match objective(step) {
            Ok(value) => json!({"step": step, "objective": value, "delta_objective": value - fitted}),
            Err(error) => json!({"step": step, "error": error}),
        }).collect::<Vec<_>>(),
    })
}

struct Scenario {
    id: &'static str,
    title: &'static str,
    model: &'static str,
    events: &'static str,
    /// The analytic null direction in chart coordinates, by coordinate name, as a function of
    /// the fitted values.
    analytic_null: fn(&FitResult) -> Option<BTreeMap<String, f64>>,
}

fn estimate(fit: &FitResult, id: &str) -> f64 {
    fit.model
        .parameters
        .iter()
        .find(|parameter| parameter.id.0 == id)
        .unwrap()
        .value
}

const EVENTS: &str = "validation/geometric_uncertainty/fixtures/population.events.json";

const SCENARIOS: &[Scenario] = &[
    Scenario {
        id: "S0",
        title: "positive control: the well-characterized 48-subject oral population",
        model: "validation/geometric_uncertainty/fixtures/positive_initial.model.json",
        events: EVENTS,
        analytic_null: |_| None,
    },
    Scenario {
        id: "S1",
        title: "absolute bioavailability from oral data only (exact structural null)",
        model: "validation/uncertainty_failure/fixtures/oral_bioavailability.model.json",
        events: EVENTS,
        // Scaling F, CL and V by one factor leaves every concentration unchanged: d log F =
        // d log CL = d log V, and d logit F = d log F / (1 - F).
        analytic_null: |fit| {
            let f = estimate(fit, "F");
            Some(BTreeMap::from([
                ("log_CL".to_string(), 1.0),
                ("log_V".to_string(), 1.0),
                ("logit_F".to_string(), 1.0 / (1.0 - f)),
            ]))
        },
    },
    Scenario {
        id: "S2",
        title: "an inter-individual variance on Ka the data were simulated without",
        model: "validation/uncertainty_failure/fixtures/absent_ka_iiv.model.json",
        events: EVENTS,
        analytic_null: |_| None,
    },
    Scenario {
        id: "S3",
        title: "a converged fit at the exchange-symmetry saddle of a flip-flop parameterization",
        model: "validation/uncertainty_failure/fixtures/symmetric_flip_flop.model.json",
        events: EVENTS,
        // The objective is symmetric under exchanging KA and KE, so on the diagonal the
        // antisymmetric direction is stationary and carries no first-order information.
        analytic_null: |_| {
            Some(BTreeMap::from([
                ("log_KA".to_string(), 1.0),
                ("log_KE".to_string(), -1.0),
            ]))
        },
    },
    Scenario {
        id: "S4",
        title: "a nearly singular conditional Hessian (stiff target binding, subject s20)",
        model: "validation/execution/fixtures/stiff_binding_64x.model.json",
        events: "validation/laplace_curvature/fixtures/stiff_binding_64x_seed11.events.json",
        analytic_null: |_| None,
    },
];

/// Where every optimizer goes from the symmetric start (`KA = KE`): the research record behind
/// S3's construction.
fn symmetric_start_fits(package: &ModelPackage, population: &SegmentedPopulation) -> Value {
    [
        ("rtr", OptimizerKind::Rtr),
        ("bfgs", OptimizerKind::Bfgs),
        ("lbfgs", OptimizerKind::Lbfgs),
        ("natural_gradient", OptimizerKind::NaturalGradient),
        ("fisher", OptimizerKind::Fisher),
    ]
    .iter()
    .map(|(name, optimizer)| {
        let fitted = fit(package, population, *optimizer);
        json!({
            "optimizer": name,
            "converged": fitted.converged,
            "objective": fitted.objective,
            "KA": estimate(&fitted, "KA"),
            "KE": estimate(&fitted, "KE"),
        })
    })
    .collect()
}

fn main() {
    let (mode, output) = parse_args();
    let mut report = json!({
        "schema": "mantra.validation.uncertainty-failure/v1",
        "issue": 106,
        "mode": mode.name,
        "draws_per_geometry_method": mode.draws,
        "sir_schedule": mode.sir_schedule,
        "max_iterations": MAX_ITERATIONS,
        "profile_steps_chart_units": PROFILE_STEPS,
    });
    evidence_provenance::stamp(&mut report, &root());
    let mut scenarios = Vec::new();
    for scenario in SCENARIOS.iter().filter(|s| mode.scenarios.contains(&s.id)) {
        eprintln!("{}: {}", scenario.id, scenario.title);
        let population = population(scenario.events);
        let source = package(scenario.model);
        let mut construction = json!({"optimizer": "rtr", "start": "the package's own values"});
        let (package, fitted) = if scenario.id == "S3" {
            let tied_package = package(
                "validation/uncertainty_failure/fixtures/symmetric_flip_flop_tied.model.json",
            );
            let tied = fit(&tied_package, &population, OptimizerKind::Rtr);
            let start = saddle_start(&source, &tied);
            let fitted = fit(&start, &population, OptimizerKind::Rtr);
            construction = json!({
                "optimizer": "rtr",
                "start": "the optimum of the tied model (one rate K = KA = KE), a stationary point of the full model by its exchange symmetry",
                "tied_fit": fit_record(&tied, &population),
                "from_the_symmetric_package_start": if mode.name == "full" {
                    symmetric_start_fits(&source, &population)
                } else {
                    Value::Null
                },
            });
            (start, fitted)
        } else {
            let fitted = fit(&source, &population, OptimizerKind::Rtr);
            (source, fitted)
        };
        let mut methods = serde_json::Map::new();
        for (name, operator) in [
            (
                "geometry_full_observed_laplace_hessian",
                MetricOperator::FullObservedLaplaceHessian,
            ),
            (
                "geometry_expected_block_product_information",
                MetricOperator::ExpectedBlockProductInformation,
            ),
        ] {
            eprintln!("  {name}");
            methods.insert(
                name.into(),
                geometry(&package, &fitted, &population, operator, mode),
            );
        }
        for (name, source) in [
            (
                "sir_fitted_block_covariance",
                SirProposalSource::FittedBlockCovariance,
            ),
            (
                "sir_full_observed_geometry",
                SirProposalSource::FullObservedGeometry,
            ),
            (
                "sir_expected_product_geometry",
                SirProposalSource::ExpectedProductGeometry,
            ),
        ] {
            eprintln!("  {name}");
            methods.insert(
                name.into(),
                sir(&package, &fitted, &population, source, mode),
            );
        }
        let observed = &methods["geometry_full_observed_laplace_hessian"];
        let weakest_profile = observed.get("metric_spectrum").map(|spectrum| {
            let direction: Vec<f64> =
                serde_json::from_value(spectrum["directions"][0]["vector"].clone()).unwrap();
            let units: Vec<f64> = spectrum["units"]
                .as_array()
                .unwrap()
                .iter()
                .map(|unit| unit["unit_squared"].as_f64().unwrap())
                .collect();
            profile(&package, &fitted, &population, &direction, &units)
        });
        scenarios.push(json!({
            "id": scenario.id,
            "title": scenario.title,
            "model": scenario.model,
            "events": scenario.events,
            "construction": construction,
            "fit": fit_record(&fitted, &population),
            "analytic_null_direction": (scenario.analytic_null)(&fitted),
            "weakest_observed_direction_profile": weakest_profile,
            "analytic_null_curve_profile": (scenario.id == "S1")
                .then(|| bioavailability_null_curve(&package, &fitted, &population)),
            "methods": methods,
        }));
    }
    report["scenarios"] = json!(scenarios);
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    std::fs::write(
        &output,
        serde_json::to_string_pretty(&report).unwrap() + "\n",
    )
    .unwrap();
    eprintln!("wrote {}", output.display());
}
