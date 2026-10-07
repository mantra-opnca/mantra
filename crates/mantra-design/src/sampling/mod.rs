//! Experimental design over observation times (issue #45): the smallest vertical slice.
//!
//! One compiled model, one group with a fixed subject count, `K` movable observation times
//! `0 < t_1 < ... < t_K < T_max`, and a D-optimality criterion `Phi_D = log det G(xi, Theta)` over
//! a fully declared expected-information object. The selection is checked against an independent
//! reference, a separate comparator search, and by simulation-estimation against a baseline
//! schedule. Multi-group allocation, robust/Bayesian criteria, clinical windows and the PopED/PFIM
//! adapters are #49.
//!
//! This is a design artifact, distinct from #66 decisions: the time schedule is a property of the
//! event scenario, never of the scientific model.

mod report;
mod request;
mod schedule;
mod search;
mod simest;

pub use report::*;
pub use request::*;
pub use schedule::Materializer;

use mantra_data::{
    canonical_hash, compile_event_document, scenario_fingerprint, CanonicalEventDocument,
};
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};

use schedule::Evaluator;

fn validate(request: &ExperimentalDesignRequest) -> Result<()> {
    let bad = |m: &str| Err(MantraError::Validation(m.into()));
    if request.schema_version != EXPERIMENTAL_DESIGN_REQUEST_SCHEMA {
        return bad(&format!(
            "schema_version must be {EXPERIMENTAL_DESIGN_REQUEST_SCHEMA}"
        ));
    }
    Evaluator::check_supported(&request.information)?;
    let (o, c) = (&request.optimizer, &request.comparator);
    if !(request.information.step.is_finite() && request.information.step > 0.0)
        || o.starts == 0
        || o.max_iterations == 0
        || o.gradient_tolerance <= 0.0
        || !(o.gradient_step > 0.0 && o.hessian_step > 0.0)
        || !(o.start_spread.is_finite() && o.start_spread > 0.0)
    {
        return bad("optimizer and information settings must be positive and finite");
    }
    if c.grid_points < request.observation_times.baseline.len() {
        return bad("comparator.grid_points must be at least K");
    }
    if let SingularityPolicy::Ridge { ridge } = request.singularity {
        if !(ridge.is_finite() && ridge > 0.0) {
            return bad("singularity ridge must be positive and finite");
        }
    }
    if request.reference.times.len() != request.observation_times.baseline.len() {
        return bad("reference.times must have K entries");
    }
    if request.reference.source.trim().is_empty() {
        return bad("reference.source must say where the reference came from");
    }
    Ok(())
}

/// The declared local point must be the compiled model's point, coordinate for coordinate.
fn check_local_point(point: &LocalPoint, plan: &mantra_model::ExecutableModelPlan) -> Result<()> {
    let bad = |m: String| {
        Err(MantraError::Validation(format!(
            "information.local_point: {m}"
        )))
    };
    let labels = plan.free_fixed_coordinate_labels();
    let declared: Vec<&str> = point.coordinates.iter().map(|c| c.label.as_str()).collect();
    if declared != labels.iter().map(String::as_str).collect::<Vec<_>>() {
        return bad(format!(
            "coordinates {declared:?} are not the model's ordered coordinates {labels:?}"
        ));
    }
    let values: std::collections::BTreeMap<String, f64> =
        plan.fixed_parameter_values().into_iter().collect();
    for c in &point.coordinates {
        let id = c.label.trim_start_matches("log_");
        let Some(&model) = values.get(id) else {
            return bad(format!("{} has no compiled parameter {id}", c.label));
        };
        if !c.natural_value.is_finite()
            || (c.natural_value - model).abs() > 1e-12 * model.abs().max(1.0)
        {
            return bad(format!(
                "{id} is declared as {} but the model package compiles to {model}",
                c.natural_value
            ));
        }
    }
    Ok(())
}

/// Efficiency of `a` relative to `b` in `p` parameters: `exp((Phi_a - Phi_b) / p)`.
fn efficiency(a: Option<f64>, b: Option<f64>, p: usize) -> Option<f64> {
    Some(((a? - b?) / p as f64).exp())
}

/// Runs an experimental-design request against a package and a template event scenario.
///
/// `policy.num_threads` bounds the worker pool of every parallel stage (information solves and
/// replicate fits). Every parallel stage reduces in a fixed order, so the report is bitwise
/// independent of the thread count.
pub fn run_experimental_design(
    package: &ModelPackage,
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    policy: &RuntimePolicy,
) -> Result<ExperimentalDesignReport> {
    match policy.num_threads {
        None => run_inner(package, template, request, policy),
        Some(n) => mantra_engine::telemetry::counted_pool_builder()
            .num_threads(n.max(1))
            .build()
            .map_err(|e| MantraError::Numerical(format!("thread pool: {e}")))?
            .install(|| run_inner(package, template, request, policy)),
    }
}

fn run_inner(
    package: &ModelPackage,
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    policy: &RuntimePolicy,
) -> Result<ExperimentalDesignReport> {
    validate(request)?;
    let model_hash = package.semantic_hash()?;
    let baseline_population = compile_event_document(template)?;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(
        package.compile()?,
        &baseline_population.declarations,
    )?;
    check_local_point(&request.information.local_point, &plan)?;
    let materializer = Materializer::new(template, &request.observation_times)?;
    let (k, max_time) = (materializer.count(), materializer.max_time());
    let eval = Evaluator {
        plan: &plan,
        materializer: &materializer,
        policy,
        information: &request.information,
        singularity: &request.singularity,
    };

    let baseline = eval.evaluate(&request.observation_times.baseline);
    if let Some(info) = &baseline.information {
        let point = &request.information.local_point;
        if info.chart != point.chart {
            return Err(MantraError::Validation(format!(
                "information.local_point: chart {:?} is not the information object's {:?}",
                point.chart, info.chart
            )));
        }
    }
    let parameters = baseline
        .information
        .as_ref()
        .map_or(0, |i| i.parameters.len());
    let started = std::time::Instant::now();
    let optimization = search::optimize(
        &eval,
        &request.observation_times.baseline,
        &request.optimizer,
    )?;

    // The selected start: the best final value among converged starts; if none converged, the best
    // iterate overall, reported as not converged.
    let best = |only_converged: bool| {
        optimization
            .starts
            .iter()
            .filter(|s| !only_converged || s.converged)
            .filter(|s| s.final_log_det.is_some())
            .max_by(|a, b| a.final_log_det.partial_cmp(&b.final_log_det).unwrap())
    };
    let chosen = best(true).or_else(|| best(false)).ok_or_else(|| {
        MantraError::Numerical(format!(
            "no start produced an evaluable schedule ({} starts; baseline: {:?}{})",
            optimization.starts.len(),
            baseline.status,
            baseline
                .message
                .as_ref()
                .map_or(String::new(), |m| format!(": {m}"))
        ))
    })?;
    let selected_eval = eval.evaluate(&chosen.final_times);
    let selected_value = selected_eval.log_det;
    let gradient_step = schedule::safe_step(
        &chosen.final_times,
        max_time,
        request.optimizer.gradient_step,
    );
    let agreeing = optimization
        .starts
        .iter()
        .filter(|s| {
            s.final_log_det
                .zip(selected_value)
                .is_some_and(|(a, b)| (a - b).abs() <= 1e-6 * (1.0 + b.abs()))
        })
        .count();
    let selected = SelectedSchedule {
        gradient: schedule::fd_gradient(&eval, &chosen.final_times, gradient_step),
        gradient_step,
        schedule: selected_eval.clone(),
        start_index: chosen.index,
        converged: chosen.converged,
        agreeing_starts: agreeing,
        boundary_margin: chosen.boundary_margin,
        boundary: schedule::boundary_diagnostics(&eval, &chosen.final_times, gradient_step),
    };

    let search_wall_seconds = started.elapsed().as_secs_f64();
    let comparator_started = std::time::Instant::now();
    let mut comparator = search::grid_comparator(&eval, &request.comparator);
    comparator.selected_minus_best = selected_value
        .zip(comparator.best_log_det)
        .map(|(s, g)| s - g);

    let comparator_wall_seconds = comparator_started.elapsed().as_secs_f64();
    let reference_eval = eval.evaluate(&request.reference.times);
    let reference = ReferenceComparison {
        kind: request.reference.kind,
        source: request.reference.source.clone(),
        declared_log_det: request.reference.log_det,
        log_det_gap_to_declared: reference_eval
            .log_det
            .zip(request.reference.log_det)
            .map(|(m, d)| m - d),
        selected_minus_reference: selected_value
            .zip(reference_eval.log_det)
            .map(|(s, r)| s - r),
        max_abs_time_difference: Some(
            chosen
                .final_times
                .iter()
                .zip(&request.reference.times)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max),
        ),
        schedule: reference_eval.clone(),
    };

    let gradient_step_study = vec![
        search::gradient_step_study(&eval, "baseline", &request.observation_times.baseline),
        search::gradient_step_study(&eval, "selected", &chosen.final_times),
    ];
    let selected_document = materializer.materialize(&chosen.final_times)?;
    let simest_started = std::time::Instant::now();
    let simulation_estimation = match &request.simulation_estimation {
        None => None,
        Some(spec) => Some(simest::simulate_and_estimate(
            package,
            &plan,
            &materializer,
            &[
                ("baseline", &baseline),
                ("selected", &selected_eval),
                ("reference", &reference_eval),
            ],
            spec,
            policy,
            &model_hash,
        )?),
    };

    let simulation_estimation_wall_seconds = simest_started.elapsed().as_secs_f64();

    Ok(ExperimentalDesignReport {
        schema_version: EXPERIMENTAL_DESIGN_REPORT_SCHEMA.into(),
        model_hash,
        request_hash: canonical_hash(request)?,
        template_fingerprint: scenario_fingerprint(&baseline_population)?,
        subjects: materializer.subjects(),
        observation_count: k,
        max_time,
        slots: materializer.slot_identities(),
        criterion: CriterionDescription {
            name: "d_optimality".into(),
            direction: "maximize".into(),
            formula: "Phi_D = log det G(xi, Theta)".into(),
            singularity: request.singularity.clone(),
            local_point: request.information.local_point.clone(),
        },
        efficiencies: Efficiencies {
            baseline_relative_to_selected: efficiency(baseline.log_det, selected_value, parameters),
            reference_relative_to_selected: efficiency(
                reference_eval.log_det,
                selected_value,
                parameters,
            ),
            parameters,
        },
        baseline,
        selected,
        reference,
        comparator_search: comparator,
        optimization,
        gradient_step_study,
        selected_events: selected_document,
        simulation_estimation,
        provenance: ReportProvenance::capture(),
        runtime: DesignRuntime {
            search_wall_seconds,
            comparator_wall_seconds,
            simulation_estimation_wall_seconds,
            total_wall_seconds: started.elapsed().as_secs_f64(),
        },
        notes: vec![
            "The criterion is the log-determinant of the individual expected FIM at eta = 0, summed over the group's identical-design subjects, in the log fixed-effect chart; it is a conditional design approximation that does not marginalize random effects.".into(),
            "The criterion gradient and Hessian model are central finite differences in time over materialized event documents (a named approximation, see gradient_step_study); the ordered-simplex chart Jacobian and curvature are exact.".into(),
            "Optimality is local per start; agreement across starts and the comparator search are the evidence of a global optimum, not a proof.".into(),
        ],
    })
}
