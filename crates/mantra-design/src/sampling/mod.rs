//! Experimental design over observation times and subject allocation (issues #45, #49).
//!
//! A request declares the information operator (the Laplace expected information by Monte Carlo,
//! the first-order Fisher-Rao information, or the eta-zero individual FIM), the chart and the
//! parameters the criterion is about, the criterion (D, A, c, or a compound of them), the worlds
//! (local, Bayesian or robust), the design space (groups of template subjects, fixed, movable and
//! optional samples, windows, spacing, allocation, budget, a clinical grid) and the search. The
//! result is the relaxed and the exact design with every branch, start, trace and comparator, and
//! optionally a simulation-estimation of the designs.
//!
//! This is a design artifact, distinct from #66 decisions: a design is a property of the event
//! scenario, never of the scientific model, whose hash it never changes.

mod allocation;
mod comparison;
mod criteria;
mod decision;
mod information;
mod posterior_study;
mod problem;
mod report;
mod request;
mod search;
mod simest;
mod space;
mod time_derivative;
mod worlds;

pub use allocation::{AllocationCandidate, AllocationReport, ExhaustiveAllocation};
pub use comparison::*;
pub use criteria::{CriterionAtInformation, TreatmentKind};
pub use decision::{
    DecisionAction, DecisionCounts, DecisionRate, PosteriorDecisionSummary, ReplicateDecision,
    DECISION_RESOLUTION_MCSE, LOCAL_GAUSSIAN_APPROXIMATION,
};
pub use posterior_study::{
    sampled_posterior_approximation, PosteriorSampleLedger, PosteriorStudySummary,
    SAMPLED_POSTERIOR_APPROXIMATION, SAMPLED_POSTERIOR_APPROXIMATION_METROPOLIS_GIBBS,
};
pub use problem::{LaplaceTotals, TermEvaluation, WorldEvaluation};
pub use report::*;
pub use request::*;
pub use search::{
    BoundaryConstraint, BoundaryDiagnostics, BranchResult, DoseGridSlice, DoseSliceState,
    DoseTimeGrid, GridComparison, SamplingGridCandidate, SamplingGridState, SamplingTimeAxis,
    SamplingTimeGrid, StartResult,
};
pub use space::{Branch, DesignSpace, RecordLineage, RemovedRecord};
pub use worlds::WorldDescription;

use mantra_data::{
    canonical_hash, compile_event_document, scenario_fingerprint, CanonicalEventDocument,
};
use mantra_model::{
    find_coordinate, labels_of, ChartCoordinate, CoordinateTarget, ExecutableModelPlan,
    ModelPackage, RuntimePolicy,
};
use mantra_types::math;
use mantra_types::{MantraError, Result};

use criteria::{Base, Matrix, ResolvedContrast, Treatment};
use information::{InformationSource, Operator};
use problem::{natural_charts, Problem, Term};
use space::DesignPoint;
use worlds::Rule;

fn validate(request: &ExperimentalDesignRequest) -> Result<()> {
    let bad = |m: &str| Err(MantraError::Validation(m.into()));
    if ![
        EXPERIMENTAL_DESIGN_REQUEST_SCHEMA,
        EXPERIMENTAL_DESIGN_REQUEST_SCHEMA_V1ALPHA2,
    ]
    .contains(&request.schema_version.as_str())
    {
        return bad(&format!(
            "schema_version must be {EXPERIMENTAL_DESIGN_REQUEST_SCHEMA}"
        ));
    }
    let s = &request.search;
    if let Some(axis) = &s.comparators.dose_axis {
        if !s.comparators.retain_grid || s.comparators.grid_points == 0 {
            return bad("a dose axis keeps the grid at each dose: it needs `comparators.retain_grid` and `grid_points`");
        }
        if axis.amounts.is_empty()
            || axis.amounts.iter().any(|a| !(a.is_finite() && *a > 0.0))
            || axis.amounts.windows(2).any(|w| w[0] >= w[1])
        {
            return bad("a dose axis's amounts must be finite, positive and strictly increasing");
        }
    }
    if s.starts == 0
        || s.max_iterations == 0
        || s.gradient_tolerance.is_nan()
        || s.gradient_tolerance <= 0.0
        || !(s.start_spread.is_finite() && s.start_spread > 0.0)
        || s.branches.max_branches == 0
    {
        return bad("search settings must be positive and finite");
    }
    match request.singularity {
        SingularityPolicy::Ridge { ridge } if !(ridge.is_finite() && ridge > 0.0) => {
            return bad("singularity ridge must be positive and finite")
        }
        SingularityPolicy::PseudoInverse { rank_tolerance }
            if !(rank_tolerance > 0.0 && rank_tolerance < 1.0) =>
        {
            return bad("pseudo_inverse rank_tolerance must be in (0, 1)")
        }
        SingularityPolicy::NonEvaluable {
            reciprocal_condition_floor,
        } if !(reciprocal_condition_floor > 0.0 && reciprocal_condition_floor < 1.0) => {
            return bad("non_evaluable reciprocal_condition_floor must be in (0, 1)")
        }
        _ => {}
    }
    for reference in &request.references {
        if reference.source.trim().is_empty() {
            return bad("a reference must say where it came from (source)");
        }
    }
    Ok(())
}

/// The declared local point must be the compiled model's point, quantity for quantity.
fn check_local_point(
    point: &LocalPoint,
    plan: &ExecutableModelPlan,
    operator: &[ChartCoordinate],
) -> Result<()> {
    const READER: &str = "information.local_point";
    let bad = |m: String| Err(MantraError::Validation(format!("{READER}: {m}")));
    // The natural quantities, under the operator's labels so that a request of the version that
    // named those is told what to write.
    let (known, values): (Vec<ChartCoordinate>, Vec<f64>) =
        criteria::natural_point(plan, operator.len())?
            .into_iter()
            .zip(operator)
            .map(|((natural, value), own)| {
                let label = own.label.clone();
                (ChartCoordinate { label, ..natural }, value)
            })
            .unzip();
    let mut declared = vec![false; known.len()];
    for c in &point.coordinates {
        let i = find_coordinate(READER, &known, Some(plan), &c.target)?;
        if std::mem::replace(&mut declared[i], true) {
            return bad(format!("{} is declared twice", c.target));
        }
        let model = values[i];
        if !c.natural_value.is_finite()
            || (c.natural_value - model).abs() > 1e-12 * model.abs().max(1.0)
        {
            return bad(format!(
                "{} is declared as {} but the model package compiles to {model}",
                c.target, c.natural_value
            ));
        }
    }
    let missing: Vec<String> = known
        .iter()
        .zip(&declared)
        .filter(|(_, declared)| !**declared)
        .map(|(c, _)| c.target.to_string())
        .collect();
    if !missing.is_empty() {
        return bad(format!(
            "the operator's information is also about {}, which it does not declare",
            missing.join(", ")
        ));
    }
    Ok(())
}

/// D-type efficiency of `a` relative to `b` in `p` parameters: `exp((Phi_a - Phi_b) / p)`.
fn efficiency(a: Option<f64>, b: Option<f64>, p: usize) -> Option<f64> {
    Some(math::exp((a? - b?) / p as f64))
}

/// The event document an exact design of `request` materializes into (every group at its integer
/// size, each sample at its time, every other template record kept), checked to compile: what a
/// study would run. A design that is not exact or not feasible is refused by name.
pub fn materialize_named_design(
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    design: &NamedDesign,
) -> Result<CanonicalEventDocument> {
    let space = DesignSpace::new(template, &request.design)?;
    let point = space.point_of(design)?;
    let (document, _, _) = space.materialize_exact(&point)?;
    compile_event_document(&document)?;
    Ok(document)
}

/// Runs an experimental-design request against a package and a template event scenario.
///
/// `policy.num_threads` bounds the worker pool of every parallel stage. Every parallel stage
/// reduces in a fixed order, so the report is bitwise independent of the thread count.
pub fn run_experimental_design(
    package: &ModelPackage,
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    policy: &RuntimePolicy,
) -> Result<ExperimentalDesignReport> {
    // Every replicate's fit would refuse an invalid policy: refuse it once, first (issue #444).
    policy.validate()?;
    mantra_exec::scope(policy.num_threads.map(|n| n.max(1)), || {
        // Every dose's template is checked before any design runs.
        let doses = request
            .search
            .comparators
            .dose_axis
            .as_ref()
            .map(|axis| dose_templates(template, request, axis).map(|t| (axis, t)))
            .transpose()?;
        let mut report = run_inner(package, template, request, policy)?;
        if let Some((axis, templates)) = doses {
            attach_dose_grid(&mut report, package, &templates, request, policy, axis)?;
        }
        Ok(report)
    })?
}

/// The template with every dose record of the design groups' template subjects at `amount`
/// (issue #429). A dose given by rate is refused: its duration would move with the amount.
fn template_at_dose(
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    amount: f64,
) -> Result<CanonicalEventDocument> {
    let subjects: std::collections::BTreeSet<&str> = request
        .design
        .groups
        .iter()
        .flat_map(|g| g.subjects.iter().map(String::as_str))
        .collect();
    mantra_data::refuse_dose_change_at_steady_state(
        template
            .records
            .iter()
            .filter(|record| subjects.contains(record.subject.0.as_str())),
        "a dose axis",
    )?;
    let mut out = template.clone();
    let mut doses = 0usize;
    for record in &mut out.records {
        if !subjects.contains(record.subject.0.as_str()) {
            continue;
        }
        if let mantra_data::EventKind::Dose {
            amount: dose, rate, ..
        } = &mut record.event
        {
            if rate.is_some() {
                return Err(MantraError::Validation(format!(
                    "a dose axis sets each template dose's amount; subject {} row {} gives its dose by rate, whose duration would move with the amount",
                    record.subject.0, record.source_row
                )));
            }
            if dose.is_none() {
                return Err(MantraError::Validation(format!(
                    "a dose axis sets each template dose's amount; subject {} row {} has no amount (a model-supplied dose is not the template's to set)",
                    record.subject.0, record.source_row
                )));
            }
            *dose = Some(amount);
            doses += 1;
        }
    }
    if doses == 0 {
        return Err(MantraError::Validation(
            "a dose axis needs a dose record in the design groups' template subjects".into(),
        ));
    }
    Ok(out)
}

/// The grid comparator's kept grid at each dose of `axis` (issue #429): the design rerun with the
/// template's doses at that amount, the dose axis and the simulation-estimation left out. A dose
/// whose design fails, or keeps no grid, or a grid with other time axes than the template's, is a
/// failed slice with its reason; it never stops the others.
/// The template at each dose of `axis`, in its order: refused by name in another unit than the
/// template's amounts (never converted), or where [`template_at_dose`] refuses.
fn dose_templates(
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    axis: &DoseAxisSpec,
) -> Result<Vec<CanonicalEventDocument>> {
    let unit = template.units.as_ref().map(|u| u.amount.as_str());
    if unit != Some(axis.unit.as_str()) {
        return Err(MantraError::Validation(format!(
            "the dose axis is in `{}` but the template's amounts are in `{}`; a dose axis is never converted",
            axis.unit,
            unit.unwrap_or("no declared unit")
        )));
    }
    axis.amounts
        .iter()
        .map(|&amount| template_at_dose(template, request, amount))
        .collect()
}

fn attach_dose_grid(
    report: &mut ExperimentalDesignReport,
    package: &ModelPackage,
    templates: &[CanonicalEventDocument],
    request: &ExperimentalDesignRequest,
    policy: &RuntimePolicy,
    axis: &DoseAxisSpec,
) -> Result<()> {
    let Some(comparison) = report
        .search
        .as_mut()
        .and_then(|s| s.grid_comparator.as_mut())
    else {
        return Err(MantraError::Validation(
            "a dose axis keeps the grid comparator's grid at each dose; this design ran no grid comparator".into(),
        ));
    };
    let reference_axes = comparison.grid.as_ref().map(|g| g.axes.clone());
    let mut at_dose = request.clone();
    at_dose.search.comparators.dose_axis = None;
    at_dose.simulation_estimation = None;
    let slices = axis
        .amounts
        .iter()
        .zip(templates)
        .map(|(&amount, events)| {
            let state = match run_inner(package, events, &at_dose, policy) {
                Err(e) => DoseSliceState::Failed {
                    reason: format!("the design at this dose did not run: {e}"),
                },
                Ok(r) => match r
                    .search
                    .and_then(|s| s.grid_comparator)
                    .and_then(|g| g.grid)
                {
                    None => DoseSliceState::Failed {
                        reason: "the design at this dose kept no grid (its comparator was skipped)"
                            .into(),
                    },
                    Some(grid) if Some(&grid.axes) != reference_axes.as_ref() => {
                        DoseSliceState::Failed {
                            reason:
                                "the grid at this dose searched other times than the template's"
                                    .into(),
                        }
                    }
                    Some(grid) => DoseSliceState::Kept { grid },
                },
            };
            DoseGridSlice { amount, state }
        })
        .collect();
    comparison.dose_grid = Some(DoseTimeGrid {
        unit: axis.unit.clone(),
        slices,
    });
    Ok(())
}

/// The terms of the objective and their descriptions.
fn resolve_terms(
    request: &ExperimentalDesignRequest,
    chart: &[ChartCoordinate],
    estimand: &dyn Fn(&EstimandSpec, &[ChartCoordinate]) -> Result<ResolvedContrast>,
) -> Result<(Vec<Term>, Vec<TermDescription>, bool)> {
    let mut terms = Vec::new();
    let mut descriptions = Vec::new();
    let mut add = |id: &str,
                   spec: &BaseCriterionSpec,
                   treatment: &ParameterTreatment,
                   weight: f64,
                   compound: bool|
     -> Result<()> {
        let treatment = Treatment::resolve(treatment, chart)?;
        let reduced: Vec<ChartCoordinate> = treatment
            .interest
            .iter()
            .map(|&i| chart[i].clone())
            .collect();
        let (base, provenance) = Base::resolve(spec, &reduced, &|e| estimand(e, &reduced))?;
        descriptions.push(TermDescription {
            id: id.into(),
            criterion: base.name().into(),
            formula: base.formula().into(),
            weight,
            treatment: treatment.kind,
            interest: labels_of(&reduced),
            references: None,
            reference_kind: None,
            contrast: match &base {
                Base::C(c) => Some(c.iter().copied().collect()),
                _ => None,
            },
            contrast_provenance: provenance,
            weight_matrix: match &base {
                Base::A(w) => Some(
                    (0..w.nrows())
                        .map(|i| (0..w.ncols()).map(|j| w[(i, j)]).collect())
                        .collect(),
                ),
                _ => None,
            },
        });
        terms.push(Term {
            id: id.into(),
            base,
            treatment,
            references: compound.then(Vec::new),
            weight,
        });
        Ok(())
    };
    let treatment = &request.parameters.treatment;
    let compound = match &request.criterion {
        CriterionSpec::D => {
            add("criterion", &BaseCriterionSpec::D, treatment, 1.0, false)?;
            false
        }
        CriterionSpec::A { weight } => {
            add(
                "criterion",
                &BaseCriterionSpec::A {
                    weight: weight.clone(),
                },
                treatment,
                1.0,
                false,
            )?;
            false
        }
        CriterionSpec::C { contrast } => {
            add(
                "criterion",
                &BaseCriterionSpec::C {
                    contrast: contrast.clone(),
                },
                treatment,
                1.0,
                false,
            )?;
            false
        }
        CriterionSpec::Compound { components } => {
            if components.is_empty() {
                return Err(MantraError::Validation(
                    "a compound criterion needs components".into(),
                ));
            }
            let mut ids = std::collections::BTreeSet::new();
            for c in components {
                if !ids.insert(c.id.clone()) {
                    return Err(MantraError::Validation(format!(
                        "compound component {} is repeated",
                        c.id
                    )));
                }
                if !(c.weight.is_finite() && c.weight >= 0.0) {
                    return Err(MantraError::Validation(format!(
                        "compound component {} has weight {}",
                        c.id, c.weight
                    )));
                }
                add(
                    &c.id,
                    &c.criterion,
                    c.treatment.as_ref().unwrap_or(treatment),
                    c.weight,
                    true,
                )?;
            }
            true
        }
    };
    Ok((terms, descriptions, compound))
}

/// The analysis prior's exact curvature at each world's point in the operator's coordinates (issue
/// #383), or `None` without one. A prior the operator cannot carry is refused by name; a world
/// where the curvature is not positive semidefinite (a natural-measure factor in a nonlinear chart,
/// a heavy-tailed factor away from its centre) keeps the reason and is not evaluable there, never
/// ridged into an information.
pub(crate) fn prior_curvature(
    request: &ExperimentalDesignRequest,
    source: &InformationSource<'_>,
) -> Result<Option<problem::PriorCurvature>> {
    let Some(document) = request.analysis_prior.as_deref() else {
        return Ok(None);
    };
    if matches!(source.operator, Operator::EtaZero { .. }) {
        return Err(MantraError::Unsupported(
            "an analysis prior needs an operator on the population coordinates; the eta-zero \
             individual FIM conditions on the random effects and carries the fixed effects only, \
             so a prior on them has no place in it"
                .into(),
        ));
    }
    let mut digest = String::new();
    let mut per_world = Vec::with_capacity(source.plans.len());
    for (w, plan) in source.plans.iter().enumerate() {
        let prior = mantra_fit::population_prior::population_prior_theta_hessian(document, plan)?;
        let theta = plan.chart_coordinates(&plan.theta_blocks());
        if labels_of(&theta) != prior.labels {
            return Err(MantraError::Numerical(
                "the analysis prior's coordinates are not the plan's theta coordinates".into(),
            ));
        }
        let position: Vec<usize> = source
            .operator
            .coordinates(plan)
            .iter()
            .map(|own| {
                let found = theta.iter().position(|c| c.target == own.target);
                found.ok_or_else(|| {
                    MantraError::Unsupported(format!(
                        "the operator's coordinate {} is not one of the fit's theta coordinates \
                         the analysis prior is read over",
                        own.describe()
                    ))
                })
            })
            .collect::<Result<_>>()?;
        if let Some(missing) = (0..prior.labels.len())
            .find(|j| !position.contains(j) && prior.hessian[*j].iter().any(|v| *v != 0.0))
        {
            return Err(MantraError::Unsupported(format!(
                "the analysis prior reaches {}, which {} does not carry: an approximate posterior \
                 precision needs every coordinate the prior curves in the operator's own",
                theta[missing].describe(),
                source.operator.name()
            )));
        }
        let matrix: Matrix = position
            .iter()
            .map(|&i| position.iter().map(|&j| prior.hessian[i][j]).collect())
            .collect();
        let eigenvalues = mantra_model::eigen::symmetric_eigenvalues(&matrix)?;
        let largest = eigenvalues.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        per_world.push(if smallest < -1e-10 * largest {
            Err(format!(
                "the analysis prior's curvature at world {w}'s point is indefinite (smallest \
                 eigenvalue {smallest:.6e} against a largest magnitude of {largest:.6e}): an \
                 approximate posterior precision is defined for a positive semidefinite prior \
                 curvature only"
            ))
        } else {
            Ok(matrix)
        });
        digest = prior.digest;
    }
    Ok(Some(problem::PriorCurvature { digest, per_world }))
}

struct Built<'a> {
    labels: Vec<String>,
    chart_labels: Vec<String>,
    problem: Problem<'a>,
}

#[allow(clippy::too_many_arguments)]
/// A generating structure is the analysis model's parameters under other expressions: its
/// parameters (id, role, domain), random-effect blocks (id, effects) and endpoints (id) are the
/// analysis model's, or the truth is refused by name.
fn same_parameters(analysis: &ModelPackage, structure: &ModelPackage) -> Result<()> {
    let (a, s) = (&analysis.scientific_model, &structure.scientific_model);
    let parameters = |m: &mantra_model::ScientificModel| {
        m.parameters
            .iter()
            .map(|p| format!("{} ({:?}, {:?})", p.id.0, p.role, p.domain))
            .collect::<Vec<_>>()
    };
    let blocks = |m: &mantra_model::ScientificModel| {
        m.random_effects
            .iter()
            .map(|b| {
                let effects: Vec<&str> = b.effects.iter().map(|e| e.0.as_str()).collect();
                format!("{} [{}]", b.id.0, effects.join(", "))
            })
            .collect::<Vec<_>>()
    };
    let endpoints = |m: &mantra_model::ScientificModel| {
        m.endpoints
            .iter()
            .map(|e| e.id.0.clone())
            .collect::<Vec<_>>()
    };
    for (what, x, y) in [
        ("parameters", parameters(a), parameters(s)),
        ("random effects", blocks(a), blocks(s)),
        ("endpoints", endpoints(a), endpoints(s)),
    ] {
        if x != y {
            return Err(MantraError::Validation(format!(
                "simulation_estimation.truth.structure: its {what} {y:?} are not the analysis \
                 model's {x:?}; a generating structure differs from the analysis model in its \
                 expressions or components only, so that recovery and decisions read the same \
                 parameters"
            )));
        }
    }
    Ok(())
}

fn build_problem<'a>(
    source: &'a InformationSource<'a>,
    request: &ExperimentalDesignRequest,
    world_ids: &[String],
    weights: &[f64],
    terms: Vec<Term>,
    rule: Rule,
) -> Result<Built<'a>> {
    let labels = source.operator.labels(&source.plans[0]);
    let prior = prior_curvature(request, source)?.map(std::rc::Rc::new);
    let natural = natural_charts(request.parameters.chart, source, &labels)?;
    let chart_labels = match request.parameters.chart {
        CriterionChart::Operator => labels.clone(),
        CriterionChart::Natural => natural[0].as_ref().unwrap().0.clone(),
    };
    Ok(Built {
        labels: labels.clone(),
        chart_labels,
        problem: Problem {
            source,
            labels,
            chart: request.parameters.chart,
            natural_charts: natural,
            terms,
            singularity: request.singularity.clone(),
            rule,
            weights: weights.to_vec(),
            world_ids: world_ids.to_vec(),
            world_indices: (0..weights.len()).collect(),
            robust_references: None,
            prior,
        },
    })
}

fn run_inner(
    package: &ModelPackage,
    template: &CanonicalEventDocument,
    request: &ExperimentalDesignRequest,
    policy: &RuntimePolicy,
) -> Result<ExperimentalDesignReport> {
    validate(request)?;
    let started = std::time::Instant::now();
    let model_hash = package.semantic_hash()?;
    let template_population = compile_event_document(template)?;
    let declarations = template_population.declarations.clone();
    let bind = |plan: ExecutableModelPlan| {
        mantra_engine::covariates::bind_series_backed_covariates(plan, &declarations)
    };
    let space = DesignSpace::new(template, &request.design)?;
    let operator = Operator::from_spec(&request.information.operator)?;
    let time_derivative =
        operator.resolve_time_derivative(request.information.time_derivative.as_ref())?;
    let worlds = worlds::worlds(package, &request.uncertainty, &bind)?;
    let plans: Vec<ExecutableModelPlan> = worlds.iter().map(|w| w.plan.clone()).collect();
    let rate_plans: Option<Vec<ExecutableModelPlan>> = match time_derivative {
        TimeDerivativeSpec::Exact => Some(
            worlds
                .iter()
                .map(|w| {
                    mantra_information::observation_rate_package(&w.package)
                        .and_then(|p| bind(p.compile()?))
                })
                .collect::<Result<_>>()?,
        ),
        TimeDerivativeSpec::CentralDifference { .. } => None,
    };
    let local_plan = bind(package.compile()?)?;
    space.check_limits(&local_plan)?;
    let reads_limits = |op: &Operator| -> Result<()> {
        if op.under_limits() && !space.declares_limits() {
            return Err(MantraError::Validation(format!(
                "{} needs a sample with a declared lloq",
                op.name()
            )));
        }
        Ok(())
    };
    reads_limits(&operator)?;
    if space.declares_limits() && !operator.under_limits() {
        return Err(MantraError::Unsupported(format!(
            "the design declares limits of quantification, and {} gives every record a reported \
             value's information; search with laplace_expected_under_declared_limits or \
             adaptive_gauss_hermite_expected_under_declared_limits (this operator may be a comparator, where it is named)",
            operator.name()
        )));
    }
    let coordinates = operator.coordinates(&local_plan);
    check_local_point(&request.information.local_point, &local_plan, &coordinates)?;
    // Two coefficients the data identify only as a sum (issue #383): with neither restricted by
    // a curved factor of the analysis prior, nothing identifies their split and the pair is
    // refused; with one restricted (an established relationship's prior beside a skeptical
    // deviation, an external typical value beside a target-population shift) the split is the
    // prior's by declaration, and the pair is reported by name so that it is never read as the
    // data's.
    let mut prior_split = Vec::new();
    if let Some(document) = request.analysis_prior.as_deref() {
        let restricted: std::collections::BTreeSet<String> = document
            .factors
            .iter()
            .filter(|f| {
                !matches!(
                    f,
                    mantra_fit::population_prior::PopulationPriorFactor::Flat { .. }
                )
            })
            .flat_map(|f| f.targets())
            .collect();
        for pair in mantra_fit::population_prior::structural_redundancies(
            &local_plan,
            &template_population,
        )? {
            let by: Vec<String> = [&pair.first, &pair.second]
                .into_iter()
                .filter(|id| restricted.contains(*id))
                .cloned()
                .collect();
            if by.is_empty() {
                return Err(MantraError::Unsupported(format!(
                    "under an analysis prior, `{}` and `{}` enter every template subject's \
                     individual parameters identically, so the data identify only their sum, and \
                     no curved factor of the prior restricts either: nothing would identify the \
                     split; write the model with one of them, hold one, or declare the prior that \
                     splits them (an established relationship beside a skeptical deviation)",
                    pair.first, pair.second
                )));
            }
            prior_split.push(report::PriorSplitRedundancy {
                first: pair.first,
                second: pair.second,
                restricted_by: by,
            });
        }
    }
    let source = InformationSource::new(
        &space,
        &plans,
        rate_plans.as_deref(),
        operator.clone(),
        time_derivative.clone(),
        policy,
    );
    let world_ids: Vec<String> = worlds.iter().map(|w| w.id.clone()).collect();
    let weights: Vec<f64> = worlds.iter().map(|w| w.weight).collect();
    let rule = Rule::of(&request.uncertainty)?;

    // The criterion chart's coordinates, for resolving the terms.
    let chart = criteria::criterion_coordinates(request.parameters.chart, &plans[0], &coordinates)?;
    let estimand = |e: &EstimandSpec, reduced: &[ChartCoordinate]| -> Result<ResolvedContrast> {
        estimand_contrast(e, reduced, &local_plan, template, &request.parameters.chart)
    };
    let (mut terms, mut term_descriptions, compound) = resolve_terms(request, &chart, &estimand)?;
    if compound && matches!(rule, Rule::Minimax { .. }) {
        return Err(MantraError::Unsupported(
            "a minimax-efficiency rule needs one base criterion; aggregate a compound criterion with \
             the Bayesian rule or CVaR"
                .into(),
        ));
    }
    let hessian_source = match &request.search.hessian_model {
        HessianModel::FirstOrderCriterion { variant } => {
            if matches!(operator, Operator::EtaZero { .. }) {
                return Err(MantraError::Unsupported(
                    "a first-order criterion Hessian model needs an operator on the population \
                     coordinates; the eta-zero FIM has the fixed effects only"
                        .into(),
                ));
            }
            let fo_rates: Option<Vec<ExecutableModelPlan>> = worlds
                .iter()
                .map(|w| {
                    mantra_information::observation_rate_package(&w.package)
                        .and_then(|p| bind(p.compile()?))
                        .ok()
                })
                .collect();
            let derivative = if fo_rates.is_some() {
                TimeDerivativeSpec::Exact
            } else {
                TimeDerivativeSpec::CentralDifference {
                    step_fraction: 1e-4,
                }
            };
            Some((fo_rates, Operator::FirstOrder(*variant), derivative))
        }
        _ => None,
    };
    let hessian_rates = hessian_source.as_ref().and_then(|h| h.0.clone());
    let hessian_info = hessian_source.as_ref().map(|(_, op, d)| {
        InformationSource::new(
            &space,
            &plans,
            hessian_rates.as_deref(),
            op.clone(),
            d.clone(),
            policy,
        )
    });
    let baseline = space.baseline();
    // Simulation-estimation runs the baseline as an exact design after the search; a baseline that
    // cannot run (its groups' sizes not the allocation's total, say) is refused now, not after it.
    if request.simulation_estimation.is_some() {
        space.materialize_exact(&baseline).map_err(|error| {
            MantraError::Validation(format!(
                "simulation-estimation runs the baseline design, which is not an exact design: \
                 {error}"
            ))
        })?;
    }
    let mut reference_optima = Vec::new();
    let search_spec = &request.search;

    // Compound references.
    if compound {
        let CriterionSpec::Compound { components } = &request.criterion else {
            unreachable!()
        };
        for (k, component) in components.iter().enumerate() {
            let mut values = Vec::with_capacity(worlds.len());
            for (w, world) in worlds.iter().enumerate() {
                let single = Term {
                    references: None,
                    weight: 1.0,
                    ..terms[k].clone()
                };
                let mut built = build_problem(
                    &source,
                    request,
                    std::slice::from_ref(&world.id),
                    &[1.0],
                    vec![single],
                    Rule::Local,
                )?;
                built.problem.world_indices = vec![w];
                let (value, design, how) = match &component.reference {
                    ComponentReference::Baseline => (
                        built.problem.evaluate(&baseline, &[], false).value,
                        None,
                        "baseline",
                    ),
                    ComponentReference::Declared { value, .. } => (Some(*value), None, "declared"),
                    ComponentReference::OwnOptimum => {
                        let (best, point) = best_over_branches(
                            &built.problem,
                            None,
                            &space,
                            &baseline,
                            search_spec,
                        );
                        (
                            best,
                            point.map(|p| space.to_named(&p, &format!("{}_optimum", component.id))),
                            "own_optimum",
                        )
                    }
                };
                let value = value.ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "compound component {}: its {how} reference is not evaluable at world {}",
                        component.id, world.id
                    ))
                })?;
                values.push(value);
                reference_optima.push(ReferenceOptimum {
                    of: component.id.clone(),
                    world: world.id.clone(),
                    value,
                    source: match &component.reference {
                        ComponentReference::Declared { source, .. } => source.clone(),
                        _ => how.into(),
                    },
                    design,
                });
            }
            terms[k].references = Some(values.clone());
            term_descriptions[k].references = Some(values);
            term_descriptions[k].reference_kind =
                Some(format!("{:?}", component.reference).to_lowercase());
        }
    }
    let mut built = build_problem(
        &source,
        request,
        &world_ids,
        &weights,
        terms.clone(),
        rule.clone(),
    )?;
    // Robust minimax references.
    if let UncertaintySpec::Robust {
        rule: RobustRule::MinimaxEfficiency { references },
        ..
    } = &request.uncertainty
    {
        let mut values = Vec::with_capacity(worlds.len());
        for (w, world) in worlds.iter().enumerate() {
            let value = match references {
                RobustReferences::Declared {
                    values: declared,
                    source: s,
                } => {
                    let v = *declared.get(&world.id).ok_or_else(|| {
                        MantraError::Validation(format!(
                            "robust references declare no value for world {}",
                            world.id
                        ))
                    })?;
                    reference_optima.push(ReferenceOptimum {
                        of: world.id.clone(),
                        world: world.id.clone(),
                        value: v,
                        source: s.clone(),
                        design: None,
                    });
                    v
                }
                RobustReferences::Computed => {
                    let mut single = build_problem(
                        &source,
                        request,
                        std::slice::from_ref(&world.id),
                        &[1.0],
                        terms.clone(),
                        Rule::Local,
                    )?;
                    single.problem.world_indices = vec![w];
                    let hessian = hessian_info.as_ref().map(|h| {
                        let mut p = build_problem(
                            h,
                            request,
                            std::slice::from_ref(&world.id),
                            &[1.0],
                            terms.clone(),
                            Rule::Local,
                        )
                        .ok()?
                        .problem;
                        p.world_indices = vec![w];
                        Some(p)
                    });
                    let hessian = hessian.flatten();
                    let (best, point) = best_over_branches(
                        &single.problem,
                        hessian.as_ref(),
                        &space,
                        &baseline,
                        search_spec,
                    );
                    let v = best.ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "the robust reference optimum of world {} is not evaluable",
                            world.id
                        ))
                    })?;
                    reference_optima.push(ReferenceOptimum {
                        of: world.id.clone(),
                        world: world.id.clone(),
                        value: v,
                        source: "computed: the same search on this world alone".into(),
                        design: point.map(|p| space.to_named(&p, &format!("{}_optimum", world.id))),
                    });
                    v
                }
            };
            values.push(value);
        }
        built.problem.robust_references = Some(values);
    }
    let problem = &built.problem;
    let hessian_problem = hessian_info
        .as_ref()
        .map(|h| {
            build_problem(
                h,
                request,
                &world_ids,
                &weights,
                terms.clone(),
                rule.clone(),
            )
            .map(|mut b| {
                b.problem.robust_references = problem.robust_references.clone();
                b.problem
            })
        })
        .transpose()?;

    // The baseline.
    let default_branch = space.default_branch();
    let searched_baseline = space
        .chart(&default_branch)
        .map(|c| c.searched_times())
        .unwrap_or_default();
    let baseline_eval = describe(
        problem,
        &space,
        &baseline,
        "baseline",
        &searched_baseline,
        true,
    );
    let time_derivative_check =
        derivative_check(problem, &space, &baseline, &searched_baseline, "baseline");

    let mut report_search = None;
    let mut allocation_report = None;
    let mut grid_stage = None;
    let mut relaxed_eval = None;
    let mut selected_eval = None;
    let mut selected_point: Option<DesignPoint> = None;
    let mut evaluated = Vec::new();
    let branch_enumeration;
    let search_started = std::time::Instant::now();
    let mut comparator_seconds = 0.0;
    match &search_spec.mode {
        SearchMode::EvaluateOnly { designs } => {
            branch_enumeration = "evaluate_only".into();
            for d in designs {
                let point = space.point_of(d)?;
                evaluated.push(describe(problem, &space, &point, &d.id, &[], false));
            }
        }
        SearchMode::Optimize => {
            let (branches, enumeration) = match space.branches(search_spec.branches.max_branches) {
                Some(b) => {
                    let n = b.len();
                    (b, format!("exhaustive: {n} admissible branches"))
                }
                None => (
                    Vec::new(),
                    format!(
                        "greedy exchange over optional samples: more than {} branches",
                        search_spec.branches.max_branches
                    ),
                ),
            };
            branch_enumeration = enumeration;
            let mut results = Vec::new();
            let mut best: Option<(f64, DesignPoint, String)> = None;
            let mut consider =
                |result: search::BranchResult,
                 point: Option<DesignPoint>,
                 results: &mut Vec<search::BranchResult>| {
                    if let (Some(v), Some(p)) = (result.best_value, point) {
                        if best.as_ref().is_none_or(|b| v > b.0) {
                            best = Some((v, p, result.branch.id.clone()));
                        }
                    }
                    results.push(result);
                };
            if branches.is_empty() {
                // Greedy: from every optional sample taken, drop the one whose removal improves
                // the criterion most, while any does.
                let mut current = default_branch.clone();
                let (r, p) = search::search_branch(
                    problem,
                    hessian_problem.as_ref(),
                    &space,
                    &current,
                    Some(&baseline),
                    search_spec,
                    false,
                    None,
                );
                let mut current_value = r.best_value;
                consider(r, p, &mut results);
                loop {
                    let mut improved: Option<(space::Branch, f64)> = None;
                    for (gi, g) in space.groups.iter().enumerate() {
                        for (si, s) in g.samples.iter().enumerate() {
                            if s.role != SampleRole::Optional || !current.included[gi][si] {
                                continue;
                            }
                            let mut next = current.clone();
                            next.included[gi][si] = false;
                            if !space.branch_admissible(&next) {
                                continue;
                            }
                            next.id = space.branch_id(&next);
                            let (r, p) = search::search_branch(
                                problem,
                                hessian_problem.as_ref(),
                                &space,
                                &next,
                                Some(&baseline),
                                search_spec,
                                false,
                                None,
                            );
                            let v = r.best_value;
                            consider(r, p, &mut results);
                            if let Some(v) = v {
                                if current_value.is_none_or(|c| v > c)
                                    && improved.as_ref().is_none_or(|i| v > i.1)
                                {
                                    improved = Some((next, v));
                                }
                            }
                        }
                    }
                    match improved {
                        Some((next, v)) => {
                            current = next;
                            current_value = Some(v);
                        }
                        None => break,
                    }
                }
            } else {
                for branch in &branches {
                    let (r, p) = search::search_branch(
                        problem,
                        hessian_problem.as_ref(),
                        &space,
                        branch,
                        Some(&baseline),
                        search_spec,
                        false,
                        None,
                    );
                    consider(r, p, &mut results);
                }
            }
            let not_evaluable = results
                .iter()
                .flat_map(|r| &r.starts)
                .flat_map(|s| &s.trace)
                .filter(|i| i.note.is_some() && i.rho.is_none())
                .count();
            let Some((_, relaxed, branch_id)) = best else {
                return Err(MantraError::Numerical(format!(
                    "no branch produced an evaluable design ({} branches; baseline: {:?})",
                    results.len(),
                    baseline_eval.message
                )));
            };
            let branch = results
                .iter()
                .find(|r| r.branch.id == branch_id)
                .unwrap()
                .branch
                .clone();
            let chart = space.chart(&branch)?;
            relaxed_eval = Some(describe(
                problem,
                &space,
                &relaxed,
                "relaxed",
                &chart.searched_times(),
                true,
            ));
            // The exact design.
            let mut exact = relaxed.clone();
            let mut exact_times = None;
            if let Some(spec) = &space.allocation {
                let report = allocation::exact_allocation(problem, &space, spec, &relaxed);
                for (g, s) in exact.groups.iter_mut().zip(&report.selected.sizes) {
                    g.size = *s as f64;
                }
                // Re-search the times at the exact sizes, from the relaxed times.
                let (r, p) = search::search_branch(
                    problem,
                    hessian_problem.as_ref(),
                    &space,
                    &branch,
                    Some(&exact),
                    search_spec,
                    true,
                    Some(&exact),
                );
                if let (Some(p), Some(v)) = (p, r.best_value) {
                    if problem
                        .evaluate(&exact, &[], false)
                        .value
                        .is_none_or(|e| v > e)
                    {
                        exact = p;
                    }
                }
                exact_times = Some(r);
                allocation_report = Some(report);
            }
            if let Some(grid) = &space.grid {
                let (stage, point) = grid_search(problem, &space, &branch, &exact, grid);
                grid_stage = Some(stage);
                exact = point;
            }
            let comparator_started = std::time::Instant::now();
            let euclidean = search_spec
                .comparators
                .euclidean
                .then(|| {
                    search::euclidean_comparator(
                        problem,
                        &space,
                        &branch,
                        Some(&baseline),
                        search_spec,
                    )
                })
                .flatten();
            let mut grid_comparator = (search_spec.comparators.grid_points > 0).then(|| {
                search::grid_comparator(
                    problem,
                    &space,
                    &branch,
                    &exact,
                    search_spec.comparators.grid_points,
                    search_spec.comparators.grid_limit,
                    search_spec.comparators.retain_grid,
                )
            });
            comparator_seconds = comparator_started.elapsed().as_secs_f64();
            let exact_value = problem.evaluate(&exact, &[], false).value;
            if let Some(g) = grid_comparator.as_mut() {
                g.selected_minus_best = exact_value.zip(g.best_value).map(|(s, b)| s - b);
            }
            let exact_searched = space
                .chart(&branch)
                .map(|c| c.searched_times())
                .unwrap_or_default();
            selected_eval = Some(describe(
                problem,
                &space,
                &exact,
                "selected",
                &exact_searched,
                true,
            ));
            selected_point = Some(exact);
            report_search = Some(SearchReport {
                branches: results,
                selected_branch: branch_id,
                euclidean,
                grid_comparator,
                exact_times,
                not_evaluable_evaluations: not_evaluable,
            });
        }
    }
    let search_seconds = search_started.elapsed().as_secs_f64();

    // References, comparator operators, fresh draws.
    let selected_value = selected_eval.as_ref().and_then(|e| e.value);
    let mut references = Vec::new();
    for reference in &request.references {
        let point = space.point_of(&reference.design)?;
        let evaluation = describe(problem, &space, &point, &reference.design.id, &[], false);
        let max_abs = selected_point.as_ref().map(|s| {
            s.groups
                .iter()
                .zip(&point.groups)
                .flat_map(|(a, b)| {
                    a.times
                        .iter()
                        .zip(&b.times)
                        .filter_map(|(x, y)| Some((x.as_ref()? - y.as_ref()?).abs()))
                })
                .fold(0.0, f64::max)
        });
        references.push(ReferenceComparison {
            kind: reference.kind,
            source: reference.source.clone(),
            declared_value: reference.criterion_value,
            gap_to_declared: evaluation
                .value
                .zip(reference.criterion_value)
                .map(|(m, d)| m - d),
            selected_minus_reference: selected_value.zip(evaluation.value).map(|(s, r)| s - r),
            max_abs_time_difference: max_abs,
            evaluation,
        });
    }
    let mut at_designs: Vec<(String, DesignPoint)> = vec![("baseline".into(), baseline.clone())];
    if let Some(p) = &selected_point {
        at_designs.push(("selected".into(), p.clone()));
    }
    for r in &request.references {
        at_designs.push((r.design.id.clone(), space.point_of(&r.design)?));
    }
    // The efficient rounding of the relaxed allocation, where the integer search moved from it.
    let rounded_point = match (&allocation_report, &selected_point) {
        (Some(a), Some(selected)) if a.rounded.sizes != a.selected.sizes => {
            let mut p = selected.clone();
            for (g, size) in p.groups.iter_mut().zip(&a.rounded.sizes) {
                g.size = *size as f64;
            }
            Some(p)
        }
        _ => None,
    };
    if let Some(p) = &rounded_point {
        at_designs.push(("rounded".into(), p.clone()));
    }
    // Each comparator operator's prediction at each of those designs, for the simulation.
    let recovery = request
        .simulation_estimation
        .as_ref()
        .map(|s| s.parameters)
        .unwrap_or_default();
    let mut comparator_predictions: Vec<(String, simest::Prediction)> = Vec::new();
    let mut operator_comparisons = Vec::new();
    // Under declared limits the same operator with every value reported is always compared.
    let mut comparators: Vec<Operator> = request
        .information
        .comparators
        .iter()
        .map(Operator::from_spec)
        .collect::<Result<_>>()?;
    let mut every_value_reported = None;
    if operator.under_limits() {
        let reference = operator.with_every_value_reported();
        every_value_reported = Some(reference.name());
        comparators.retain(|c| *c != reference);
        comparators.insert(0, reference);
    }
    for op in comparators {
        reads_limits(&op)?;
        let comparator_source = InformationSource::new(
            &space,
            &plans,
            None,
            op.clone(),
            TimeDerivativeSpec::CentralDifference {
                step_fraction: 1e-4,
            },
            policy,
        );
        let comparator_chart = criteria::criterion_coordinates(
            request.parameters.chart,
            &plans[0],
            &op.coordinates(&plans[0]),
        )?;
        let at = match resolve_terms(request, &comparator_chart, &estimand) {
            Ok((mut cterms, _, _)) => {
                for (c, t) in cterms.iter_mut().zip(&terms) {
                    c.references = t.references.clone();
                }
                let mut cp = build_problem(
                    &comparator_source,
                    request,
                    &world_ids,
                    &weights,
                    cterms,
                    rule.clone(),
                )?;
                cp.problem.robust_references = problem.robust_references.clone();
                at_designs
                    .iter()
                    .map(|(id, p)| {
                        let e = cp.problem.evaluate(p, &[], false);
                        if let Some(pr) = prediction(op.name(), &e, &plans[0], recovery) {
                            comparator_predictions.push((id.clone(), pr));
                        }
                        (id.clone(), e.value)
                    })
                    .collect()
            }
            Err(e) => vec![(format!("not comparable: {e}"), None)],
        };
        operator_comparisons.push(OperatorComparison {
            operator: op.name(),
            at,
        });
    }
    let reporting_limits = match (&operator, every_value_reported) {
        (Operator::Laplace { draws, .. }, Some(every_value_reported_operator)) => {
            let values = operator_comparisons
                .first()
                .map(|c: &OperatorComparison| c.at.clone())
                .unwrap_or_default();
            let mut designs = Vec::new();
            let mut score_shifts = Vec::new();
            let coordinates = operator.labels(&plans[0]);
            for (id, point) in &at_designs {
                for (w, world) in world_ids.iter().enumerate() {
                    let largest = design_score_shift(&source, w, point, draws, &coordinates);
                    score_shifts.push(report::DesignScoreShift {
                        design: id.clone(),
                        world: world.clone(),
                        material: largest.as_ref().is_some_and(|s| s.is_material()),
                        largest,
                    });
                }
                let reported = problem.evaluate(point, &[], false).value;
                let criterion_loss = values
                    .iter()
                    .find(|(other, _)| other == id)
                    .and_then(|(_, value)| *value)
                    .zip(reported)
                    .map(|(every, reported)| every - reported);
                for (w, world) in world_ids.iter().enumerate() {
                    for (g, group) in space.groups.iter().enumerate() {
                        let (mut document, _) = space.materialize_groups(point, Some(g))?;
                        space.carry_limits(&mut document, None);
                        designs.push(report::LimitedDesign {
                            design: id.clone(),
                            world: world.clone(),
                            group: group.id.clone(),
                            below_limit: mantra_information::expected_below_limit(
                                &plans[w],
                                &compile_event_document(&document)?,
                                draws,
                                policy,
                            )?,
                            criterion_loss,
                        });
                    }
                }
            }
            Some(report::ReportingLimitsReport {
                rule: "Y is drawn from the endpoint's law; it is reported as its value where \
                       Y >= lloq and as the event Y < lloq otherwise, scored by the likelihood's \
                       left-censored branch, with no value substituted"
                    .into(),
                samples: space
                    .groups
                    .iter()
                    .flat_map(|g| {
                        g.samples.iter().filter_map(|s| {
                            s.lloq.as_ref().map(|limit| report::LimitedSample {
                                sample: s.id.clone(),
                                group: g.id.clone(),
                                endpoint: s.endpoint.clone(),
                                lloq: limit.value,
                                unit: limit.unit.clone(),
                            })
                        })
                    })
                    .collect(),
                designs,
                every_value_reported_operator,
                score_shifts,
            })
        }
        _ => None,
    };
    let fresh_draws = match (&request.information.operator, &selected_point) {
        (
            OperatorSpec::LaplaceExpected {
                fresh_draws: Some(fresh),
                form,
                conditional_hessian_flag_below,
                ..
            }
            | OperatorSpec::LaplaceExpectedUnderDeclaredLimits {
                fresh_draws: Some(fresh),
                form,
                conditional_hessian_flag_below,
                ..
            }
            | OperatorSpec::AdaptiveGaussHermiteExpectedUnderDeclaredLimits {
                fresh_draws: Some(fresh),
                form,
                conditional_hessian_flag_below,
                ..
            },
            Some(point),
        ) => {
            let op = Operator::Laplace {
                form: *form,
                draws: fresh.clone(),
                flag_below: *conditional_hessian_flag_below,
                under_limits: operator.under_limits(),
                nodes: operator.nodes(),
            };
            let fresh_source = InformationSource::new(
                &space,
                &plans,
                None,
                op,
                TimeDerivativeSpec::CentralDifference {
                    step_fraction: 1e-4,
                },
                policy,
            );
            let mut fp = build_problem(
                &fresh_source,
                request,
                &world_ids,
                &weights,
                terms.clone(),
                rule.clone(),
            )?;
            fp.problem.robust_references = problem.robust_references.clone();
            Some(FreshDrawEvaluation {
                draws: fresh.clone(),
                search_draws_value: selected_value,
                fresh_draws_value: fp.problem.evaluate(point, &[], false).value,
                baseline_fresh_draws_value: fp.problem.evaluate(&baseline, &[], false).value,
            })
        }
        _ => None,
    };

    // The exact design's document.
    let selected_events = match &selected_point {
        Some(point) => {
            let (document, lineage, removed) = space.materialize_exact(point)?;
            compile_event_document(&document)?;
            Some(SelectedEvents {
                document,
                lineage,
                removed,
            })
        }
        None => None,
    };

    // Simulation-estimation.
    let simest_started = std::time::Instant::now();
    let simulation_estimation = match &request.simulation_estimation {
        None => None,
        Some(spec) => {
            // (label, the id the comparators were evaluated under, point)
            let mut designs = vec![(
                "baseline".to_string(),
                "baseline".to_string(),
                baseline.clone(),
            )];
            if let Some(p) = &rounded_point {
                designs.push(("rounded".into(), "rounded".into(), p.clone()));
            }
            if let Some(p) = &selected_point {
                designs.push(("selected".into(), "selected".into(), p.clone()));
            }
            for r in &request.references {
                designs.push((
                    format!("reference:{}", r.design.id),
                    r.design.id.clone(),
                    space.point_of(&r.design)?,
                ));
            }
            let mut to_simulate = Vec::new();
            for (label, id, point) in designs {
                let (mut document, lineage, _) = space.materialize_exact(&point)?;
                if operator.under_limits() {
                    // The simulated study reports under the same limits, and its fits read them.
                    space.carry_limits(&mut document, Some(&lineage));
                }
                let e = problem.evaluate(&point, &[], false);
                let mut predictions: Vec<simest::Prediction> =
                    prediction(operator.name(), &e, &plans[0], spec.parameters)
                        .into_iter()
                        .collect();
                predictions.extend(comparator_predictions.iter().filter(|(d, _)| *d == id).map(
                    |(_, pr)| simest::Prediction {
                        operator: pr.operator.clone(),
                        se: pr.se.clone(),
                        log_det_covariance: pr.log_det_covariance,
                    },
                ));
                to_simulate.push(simest::DesignToSimulate {
                    label,
                    design: space.to_named(&point, "design"),
                    document,
                    criterion: e.value,
                    predictions,
                });
            }
            let (truth_plan, truth_source) = match &spec.truth {
                None => (local_plan.clone(), "local point".to_string()),
                Some(t) => {
                    let scenario = WorldScenario {
                        id: t.id.clone(),
                        weight: 1.0,
                        parameters: t.parameters.clone(),
                        omega: t.omega.clone(),
                    };
                    let generating = match t.structure.as_deref() {
                        None => package,
                        Some(structure) => {
                            same_parameters(package, structure)?;
                            structure
                        }
                    };
                    let truth_package = worlds::apply_scenario(generating, &scenario)?;
                    (bind(truth_package.compile()?)?, t.id.clone())
                }
            };
            Some(simest::simulate_and_estimate(
                package,
                &truth_plan,
                truth_source,
                space.horizon.end,
                &to_simulate,
                spec,
                request.analysis_prior.as_deref(),
                template,
                policy,
            )?)
        }
    };
    let simulation_seconds = simest_started.elapsed().as_secs_f64();

    let analysis_prior = match &problem.prior {
        None => None,
        Some(prior) => Some(
            analysis_prior_report(
                prior,
                &source,
                request,
                &world_ids,
                &weights,
                &terms,
                &rule,
                problem,
                &built.labels,
                &baseline,
                selected_point.as_ref(),
            )
            .map(|mut report| {
                report.prior_split = prior_split;
                report
            })?,
        ),
    };

    let d_type = !compound && matches!(terms[0].base, Base::D);
    let baseline_efficiency = d_type
        .then(|| {
            let k = term_descriptions[0].interest.len();
            efficiency(baseline_eval.value, selected_value, k.max(1))
        })
        .flatten();
    let first = &terms[0];
    let identity = information_identity(
        &operator,
        &local_plan,
        &template_population,
        &request.information,
        &time_derivative,
        *source.evaluations.borrow(),
    );
    Ok(ExperimentalDesignReport {
        schema_version: EXPERIMENTAL_DESIGN_REPORT_SCHEMA.into(),
        model_hash,
        request_hash: canonical_hash(request)?,
        template_fingerprint: scenario_fingerprint(&template_population)?,
        information: identity,
        criterion: CriterionDescription {
            name: if compound { "compound".into() } else { first.base.name().into() },
            direction: "maximize".into(),
            chart: request.parameters.chart,
            chart_labels: built.chart_labels.clone(),
            treatment: first.treatment.kind,
            interest: first.treatment.interest.iter().map(|&i| built.chart_labels[i].clone()).collect(),
            nuisance: first.treatment.nuisance.iter().map(|&i| built.chart_labels[i].clone()).collect(),
            singularity: request.singularity.clone(),
            terms: term_descriptions,
            aggregation: rule.name(),
            surrogate: match &rule {
                Rule::Minimax { temperature } => Some(format!("soft minimum at temperature {temperature} (a search device; the reported value is the exact minimum)")),
                Rule::Cvar { alpha, temperature } => Some(format!("smoothed tail at temperature {temperature}, at most {} below (a search device; the reported value is the exact CVaR)", temperature * mantra_types::math::ln(2.0) / alpha)),
                _ => None,
            },
        },
        worlds: WorldsDescription {
            kind: rule.name(),
            worlds: worlds::describe(package, &worlds)?,
            reference_optima,
        },
        design_space: describe_space(&space, branch_enumeration),
        baseline: baseline_eval,
        relaxed: relaxed_eval,
        selected: selected_eval,
        search: report_search,
        allocation: allocation_report,
        grid: grid_stage,
        evaluated,
        references,
        operator_comparisons,
        reporting_limits,
        fresh_draws,
        time_derivative_check,
        baseline_efficiency,
        selected_events,
        simulation_estimation,
        analysis_prior,
        provenance: ReportProvenance::capture(),
        runtime: DesignRuntime {
            search_wall_seconds: search_seconds,
            comparator_wall_seconds: comparator_seconds,
            simulation_estimation_wall_seconds: simulation_seconds,
            total_wall_seconds: started.elapsed().as_secs_f64(),
        },
        notes: notes(&operator, &time_derivative, &built.labels),
    })
}

const ANALYSIS_PRIOR_DESCRIPTION: &str = "the criterion reads the approximate posterior \
    precision Q = I_L + P_A: the operator's likelihood information plus the analysis prior's \
    exact curvature at each world's point, in the operator's coordinates, assembled before any \
    nuisance is eliminated. It is not expected likelihood information; criterion_data_only is the \
    same criterion of I_L alone. A direction whose information share exceeds one half is held by \
    the prior more than the design's data identify it, and the subject-equivalent counts refer to \
    this design's subjects, not to an effective sample size";

/// The analysis prior's diagnostics at the baseline and the selected design.
#[allow(clippy::too_many_arguments)]
fn analysis_prior_report(
    prior: &problem::PriorCurvature,
    source: &InformationSource<'_>,
    request: &ExperimentalDesignRequest,
    world_ids: &[String],
    weights: &[f64],
    terms: &[Term],
    rule: &Rule,
    problem: &Problem<'_>,
    labels: &[String],
    baseline: &DesignPoint,
    selected: Option<&DesignPoint>,
) -> Result<report::AnalysisPriorReport> {
    let mut data_only = build_problem(
        source,
        request,
        world_ids,
        weights,
        terms.to_vec(),
        rule.clone(),
    )?;
    data_only.problem.prior = None;
    data_only.problem.robust_references = problem.robust_references.clone();
    let mut at = vec![("baseline".to_string(), baseline)];
    if let Some(point) = selected {
        at.push(("selected".to_string(), point));
    }
    let designs = at
        .into_iter()
        .map(|(design, point)| {
            let with = problem.evaluate(point, &[], false);
            let without = data_only.problem.evaluate(point, &[], false);
            let subjects = point.groups.iter().map(|g| g.size).sum::<f64>().round() as usize;
            let worlds = with
                .worlds
                .iter()
                .map(|world| {
                    let share = match (&world.information, &world.approximate_posterior_precision) {
                        (Some(i), Some(q)) => {
                            let p: Matrix = q
                                .iter()
                                .zip(i)
                                .map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect())
                                .collect();
                            mantra_fit::population_prior::information_share(i, &p, labels, subjects)
                                .map_err(|e| e.to_string())
                        }
                        _ => Err(world
                            .message
                            .clone()
                            .unwrap_or_else(|| "the world was not evaluable".into())),
                    };
                    match share {
                        Ok(share) => report::PriorShareAtWorld {
                            world: world.world.clone(),
                            information_share: Some(share),
                            message: None,
                        },
                        Err(message) => report::PriorShareAtWorld {
                            world: world.world.clone(),
                            information_share: None,
                            message: Some(message),
                        },
                    }
                })
                .collect();
            report::PriorDiagnosticsAtDesign {
                design,
                criterion_data_only: without.value,
                criterion_with_prior: with.value,
                subjects,
                worlds,
            }
        })
        .collect();
    Ok(report::AnalysisPriorReport {
        prior_split: Vec::new(),
        description: ANALYSIS_PRIOR_DESCRIPTION.into(),
        population_prior_digest: prior.digest.clone(),
        labels: labels.to_vec(),
        worlds: prior
            .per_world
            .iter()
            .zip(world_ids)
            .map(|(p, id)| match p {
                Ok(m) => report::PriorCurvatureAtWorld {
                    world: id.clone(),
                    curvature: Some(m.clone()),
                    unavailable: None,
                },
                Err(e) => report::PriorCurvatureAtWorld {
                    world: id.clone(),
                    curvature: None,
                    unavailable: Some(e.clone()),
                },
            })
            .collect(),
        designs,
    })
}

/// The coordinate the operator's mean score moves furthest at `point`, over all its groups;
/// `None` where a group has no information or the total has no inverse.
fn design_score_shift(
    source: &InformationSource,
    w: usize,
    point: &DesignPoint,
    draws: &mantra_information::LaplaceDraws,
    labels: &[String],
) -> Option<mantra_information::ScoreShift> {
    let d = labels.len();
    let mut information = vec![vec![0.0; d]; d];
    let mut covariance = vec![vec![0.0; d]; d];
    let mut gradient = vec![0.0; d];
    for (g, group) in point.groups.iter().enumerate() {
        let value = source.group_matrix(w, g, &group.times).ok()?;
        let information::GroupMatrix::Laplace {
            score,
            mean_gradient,
            ..
        } = &value.0
        else {
            return None;
        };
        let simulated = (source.space.groups[g].subjects.len() * draws.virtual_subjects) as f64;
        for i in 0..d {
            gradient[i] += group.size * mean_gradient[i];
            for j in 0..d {
                information[i][j] += group.size * score[i][j];
                covariance[i][j] += group.size * group.size * score[i][j] / simulated;
            }
        }
    }
    mantra_information::largest_score_shift(labels, &information, &gradient, &covariance).ok()
}

fn notes(operator: &Operator, derivative: &TimeDerivativeSpec, _labels: &[String]) -> Vec<String> {
    let mut out = vec![
        "Optimality is local per start; agreement across starts, branches and the comparators is the evidence of a global optimum, not a proof.".to_string(),
        "A pressing active constraint (boundary diagnostics) means the value is a supremum on the open design space, approached but not attained.".to_string(),
    ];
    match operator {
        Operator::EtaZero { .. } => out.push("The eta-zero individual FIM does not marginalize the random effects: a conditional design approximation.".into()),
        Operator::FirstOrder(_) => out.push("The first-order Fisher-Rao information is the Fisher information of the FO-linearized Gaussian marginal law, a named approximation of the Laplace marginal a fit uses.".into()),
        Operator::Laplace { nodes: Some(n), .. } => out.push(format!("The expected information is a sample-average over virtual subjects on draws common to every candidate, each one's marginal likelihood by adaptive Gauss-Hermite quadrature at {n} nodes for each random effect.")),
        Operator::Laplace { .. } => out.push("The Laplace expected information is a sample-average over virtual subjects on draws common to every candidate; its Monte Carlo standard errors are reported with every total, and a fresh-draw re-evaluation (when declared) estimates the search's optimism.".into()),
    }
    if operator.under_limits() {
        out.push("Under declared limits the sample-average criterion jumps where a moved record of a virtual subject crosses its limit, so its central differences carry Monte Carlo error that falls with the step and the draws: read the step ladder in time_derivative_check, and prefer a declared clinical grid, which needs no derivative, where the ladder disagrees.".into());
    }
    match derivative {
        TimeDerivativeSpec::Exact => out.push("Time derivatives are exact: the observed quantity's derivative from the system's right-hand side on its jets, and the information formula on dual numbers; the criterion's matrix calculus is exact.".into()),
        TimeDerivativeSpec::CentralDifference { step_fraction } => out.push(format!("Time derivatives are central differences of the information over moved designs at {step_fraction} of the horizon (a named approximation; time_derivative_check holds the step ladder).")),
    }
    out
}

fn information_identity(
    operator: &Operator,
    plan: &ExecutableModelPlan,
    _population: &mantra_data::SegmentedPopulation,
    spec: &InformationSpec,
    derivative: &TimeDerivativeSpec,
    evaluations: usize,
) -> InformationIdentity {
    let (expectation, random, censoring, form, draws, variant) = match operator {
        Operator::EtaZero { .. } => (
            mantra_information::worded(plan, "continuous observation model at eta = 0"),
            mantra_information::worded(plan, "conditional point eta = 0; no marginalization"),
            "uncensored design records only".to_string(),
            None,
            None,
            None,
        ),
        Operator::FirstOrder(v) => (
            format!("Fisher information of each subject's first-order Gaussian marginal law ({} variant)", v.name()),
            "marginalized to first order: linearized in eta at eta = 0, V = J Omega J^T + diag(Var(y | mu))".to_string(),
            "censored records refused (no Gaussian-law treatment)".to_string(),
            None,
            None,
            Some(*v),
        ),
        Operator::Laplace {
            form,
            draws,
            flag_below,
            under_limits,
            nodes,
        } => (
            format!(
                "Monte Carlo over {} virtual subjects per template subject with record-keyed draws (seed {}): E[s s^T] and E[H] of the {} score and observed Hessian; a draw whose prior-whitened conditional Hessian has its smallest eigenvalue below {flag_below} is a failed draw (issue #271's audit)",
                draws.virtual_subjects,
                draws.seed,
                nodes.map_or("exact laplace_nll".to_string(), |n| format!("adaptive Gauss-Hermite ({n} nodes for each random effect)"))
            ),
            match nodes {
                None => "marginalized via the Laplace approximation per virtual subject; conditional mode differentiated exactly (implicit function theorem)".to_string(),
                Some(n) => format!("marginalized by adaptive Gauss-Hermite quadrature per virtual subject at {n} nodes for each random effect"),
            },
            if *under_limits {
                "a record of a sample with a declared lloq is reported as its value at or above \
                 the limit and as the event below it otherwise, the branch drawn with the value at \
                 every candidate design, and scored by the likelihood's left-censored branch \
                 within its subject's joint reported history"
                    .to_string()
            } else {
                "uncensored design records only".to_string()
            },
            Some(*form),
            Some(draws.clone()),
            None,
        ),
    };
    let provenance = match derivative {
        TimeDerivativeSpec::Exact => "exact: observation-rate plan (the readout with its state replaced by the right-hand side, mantra_information::observation_rate_package) and forward-mode dual numbers through the information formula".to_string(),
        TimeDerivativeSpec::CentralDifference { step_fraction } => format!("central difference in each time at {step_fraction} of the horizon, shrunk to a quarter of the nearest constraint"),
    };
    InformationIdentity {
        operator: operator.name(),
        parameters: operator.labels(plan),
        chart: match operator {
            Operator::EtaZero { .. } => plan.free_fixed_chart_description(),
            _ => format!("{}; residual: {}; omega: log-cholesky", plan.free_fixed_chart_description(), plan.free_residual_coordinate_labels().join(", ")),
        },
        expectation,
        random_effect_treatment: random,
        observation_model: plan.model.endpoints.iter().map(|e| format!("{}: {}", e.id.0, serde_json::to_value(&e.likelihood).ok().and_then(|v| v.get("kind").and_then(|k| k.as_str().map(str::to_string))).unwrap_or_default())).collect::<Vec<_>>().join(", "),
        censoring_treatment: censoring,
        missing_treatment: "a left-out optional sample's record is removed (listed); missing and excluded template records are refused as design samples".into(),
        laplace_form: form,
        draws,
        first_order_variant: variant,
        time_derivative: derivative.clone(),
        time_derivative_provenance: provenance,
        local_point: spec.local_point.clone(),
        evaluations,
    }
}

fn describe_space(space: &DesignSpace, branch_enumeration: String) -> DesignSpaceDescription {
    DesignSpaceDescription {
        horizon: [space.horizon.start, space.horizon.end],
        groups: space
            .groups
            .iter()
            .map(|g| GroupDescription {
                id: g.id.clone(),
                subjects: g.subjects.iter().map(|s| s.0.clone()).collect(),
                size: g.size,
                min_spacing: g.min_spacing,
                samples: g
                    .samples
                    .iter()
                    .enumerate()
                    .map(|(si, s)| SampleDescription {
                        id: s.id.clone(),
                        endpoint: s.endpoint.clone(),
                        role: format!("{:?}", s.role).to_lowercase(),
                        baseline: s.baseline,
                        windows: s.windows.iter().map(|w| [w.0, w.1]).collect(),
                        cost: s.cost,
                        lloq: s.lloq.clone(),
                        lineage: g
                            .subjects
                            .iter()
                            .zip(&g.rows)
                            .map(|(subject, rows)| {
                                (
                                    subject.0.clone(),
                                    space.template.records[rows[si]].source_row,
                                )
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect(),
        budget: space.budget.map(|b| b.total),
        grid: space.grid.as_ref().map(|g| g.times.clone()),
        branch_enumeration,
    }
}

/// A design's full evaluation, as reported.
fn describe(
    problem: &Problem<'_>,
    space: &DesignSpace,
    point: &DesignPoint,
    id: &str,
    searched: &[(usize, usize)],
    gradient: bool,
) -> DesignEvaluation {
    let design = space.to_named(point, id);
    if let Err(e) = space.check(point, false) {
        return DesignEvaluation {
            design,
            status: EvaluationStatus::Infeasible,
            message: Some(e.to_string()),
            value: None,
            search_value: None,
            cost: None,
            fingerprint: None,
            worlds: Vec::new(),
            gradient: Vec::new(),
            boundary: None,
        };
    }
    let e = problem.evaluate(point, searched, gradient);
    let fingerprint = space
        .materialize(point)
        .ok()
        .and_then(|d| compile_event_document(&d).ok())
        .and_then(|p| scenario_fingerprint(&p).ok());
    let mut gradient_list = Vec::new();
    if e.has_gradient {
        for &(g, s) in searched {
            gradient_list.push((
                format!("{}:{}", space.groups[g].id, space.groups[g].samples[s].id),
                e.d_times[g][s],
            ));
        }
        if space.allocation.is_some() {
            for (g, d) in e.d_sizes.iter().enumerate() {
                gradient_list.push((format!("{}:size", space.groups[g].id), *d));
            }
        }
    }
    let boundary = (e.has_gradient && !searched.is_empty())
        .then(|| search::boundary(space, point, Some(&e.d_times)));
    DesignEvaluation {
        design,
        status: if e.value.is_some() {
            EvaluationStatus::Evaluable
        } else {
            EvaluationStatus::NotEvaluable
        },
        message: e.message.clone(),
        value: e.value,
        search_value: e.search_value.filter(|s| Some(*s) != e.value),
        cost: Some(space.cost(point)),
        fingerprint,
        worlds: e.worlds,
        gradient: gradient_list,
        boundary,
    }
}

/// The declared derivative of the criterion in each searched time against central differences of
/// the criterion itself.
fn derivative_check(
    problem: &Problem<'_>,
    space: &DesignSpace,
    point: &DesignPoint,
    searched: &[(usize, usize)],
    at: &str,
) -> Vec<TimeDerivativeCheck> {
    let e = problem.evaluate(point, searched, true);
    let span = space.horizon.end - space.horizon.start;
    searched
        .iter()
        .map(|&(g, s)| {
            let declared = e.has_gradient.then(|| e.d_times[g][s]);
            let central = [1e-2, 1e-3, 1e-4, 1e-5]
                .iter()
                .map(|&fraction| {
                    let h = fraction * span;
                    let shifted = |dt: f64| {
                        let mut p = point.clone();
                        p.groups[g].times[s] = p.groups[g].times[s].map(|t| t + dt);
                        space.check(&p, false).ok()?;
                        problem.evaluate(&p, &[], false).search_value
                    };
                    (
                        fraction,
                        shifted(h)
                            .zip(shifted(-h))
                            .map(|(a, b)| (a - b) / (2.0 * h)),
                    )
                })
                .collect();
            TimeDerivativeCheck {
                at: at.into(),
                coordinate: format!("{}:{}", space.groups[g].id, space.groups[g].samples[s].id),
                declared,
                central_differences: central,
            }
        })
        .collect()
}

/// The best design over every branch for a sub-problem (a reference optimum).
fn best_over_branches(
    problem: &Problem<'_>,
    hessian: Option<&Problem<'_>>,
    space: &DesignSpace,
    baseline: &DesignPoint,
    spec: &SearchSpec,
) -> (Option<f64>, Option<DesignPoint>) {
    let branches = space
        .branches(spec.branches.max_branches)
        .unwrap_or_else(|| vec![space.default_branch()]);
    let mut best: Option<(f64, DesignPoint)> = None;
    for branch in &branches {
        let (r, p) = search::search_branch(
            problem,
            hessian,
            space,
            branch,
            Some(baseline),
            spec,
            false,
            None,
        );
        if let (Some(v), Some(p)) = (r.best_value, p) {
            if best.as_ref().is_none_or(|b| v > b.0) {
                best = Some((v, p));
            }
        }
    }
    match best {
        Some((v, p)) => (Some(v), Some(p)),
        None => (None, None),
    }
}

/// The discrete grid stage: the nearest grid design, then a coordinate-wise search over each
/// searched time's neighbouring grid points while the criterion improves.
fn grid_search(
    problem: &Problem<'_>,
    space: &DesignSpace,
    branch: &Branch,
    continuous: &DesignPoint,
    grid: &GridSpec,
) -> (GridStage, DesignPoint) {
    let searched = space
        .chart(branch)
        .map(|c| c.searched_times())
        .unwrap_or_default();
    let nearest_index = |t: f64| {
        grid.times
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - t).abs().partial_cmp(&(b.1 - t).abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    };
    let mut nearest = continuous.clone();
    for &(g, s) in &searched {
        let t = continuous.groups[g].times[s].unwrap();
        nearest.groups[g].times[s] = Some(grid.times[nearest_index(t)]);
    }
    let mut evaluations = 0;
    let mut value_of = |p: &DesignPoint| -> Option<f64> {
        evaluations += 1;
        space.check(p, true).ok()?;
        problem.evaluate(p, &[], false).value
    };
    let continuous_value = problem.evaluate(continuous, &[], false).value;
    let nearest_value = value_of(&nearest);
    let mut current = nearest.clone();
    let mut current_value = nearest_value;
    loop {
        let mut improved = false;
        for &(g, s) in &searched {
            let i = nearest_index(current.groups[g].times[s].unwrap());
            let lo = i.saturating_sub(grid.neighbours);
            let hi = (i + grid.neighbours).min(grid.times.len() - 1);
            for j in lo..=hi {
                if j == i {
                    continue;
                }
                let mut candidate = current.clone();
                candidate.groups[g].times[s] = Some(grid.times[j]);
                if let Some(v) = value_of(&candidate) {
                    if current_value.is_none_or(|c| v > c + 1e-12 * (1.0 + c.abs())) {
                        current = candidate;
                        current_value = Some(v);
                        improved = true;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    (
        GridStage {
            continuous: space.to_named(continuous, "continuous"),
            continuous_value,
            nearest: space.to_named(&nearest, "nearest_grid"),
            nearest_value,
            selected: space.to_named(&current, "grid_selected"),
            selected_value: current_value,
            evaluations,
        },
        current,
    )
}

/// `sqrt(diag(G^-1))` on the recovery scale from the local world's information at a design.
fn prediction(
    operator: String,
    evaluation: &problem::Evaluation,
    plan: &ExecutableModelPlan,
    which: RecoveryParameters,
) -> Option<simest::Prediction> {
    let world = evaluation.worlds.first()?;
    // Under an analysis prior the prediction is the approximate posterior precision's, named so.
    let (operator, information) = match &world.approximate_posterior_precision {
        Some(q) => (format!("approximate_posterior_precision({operator})"), q),
        None => (operator, world.information.as_ref()?),
    };
    let n = information.len();
    let g = nalgebra::DMatrix::from_fn(n, n, |i, j| information[i][j]);
    let inverse = mantra_engine::dense::Factor::of(&g)?.inverse();
    let count = match which {
        RecoveryParameters::FixedEffects => plan.free_fixed_coordinates().len(),
        RecoveryParameters::All => n,
    };
    if count > n {
        return None;
    }
    let block = inverse.view((0, 0), (count, count)).into_owned();
    let log_det_covariance = mantra_engine::dense::Factor::of(&block)?.log_determinant();
    Some(simest::Prediction {
        operator,
        se: (0..count)
            .map(|i| inverse[(i, i)].max(0.0).sqrt())
            .collect(),
        log_det_covariance,
    })
}

/// A c-criterion's contrast from a named estimand, in the criterion chart.
fn estimand_contrast(
    estimand: &EstimandSpec,
    reduced: &[ChartCoordinate],
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    chart: &CriterionChart,
) -> Result<ResolvedContrast> {
    match estimand {
        EstimandSpec::Parameter { target } => {
            let i = criteria::of_interest("the estimand", reduced, target)?;
            let mut values = vec![0.0; reduced.len()];
            values[i] = 1.0;
            Ok(ResolvedContrast {
                values,
                provenance: format!("the unit contrast of {target} in the {chart:?} chart"),
            })
        }
        EstimandSpec::DerivedMetric {
            request,
            metric,
            subject,
            unit,
            step,
        } => derived_metric_contrast(
            request, metric, subject, unit, *step, reduced, plan, template, chart,
        ),
    }
}

/// The metric's value (or time) of a typical trajectory under `plan`.
pub(crate) fn metric_value(
    plan: &ExecutableModelPlan,
    population: &mantra_data::SegmentedPopulation,
    request: &mantra_engine::derived_metrics::DerivedMetricRequest,
    metric: &str,
) -> Result<f64> {
    let report = mantra_engine::derived_metrics::compute_derived_metrics(
        plan,
        population,
        request,
        &RuntimePolicy::default(),
        "design-estimand",
    )?;
    let result = report
        .results
        .first()
        .and_then(|r| r.metrics.iter().find(|m| m.id == metric))
        .ok_or_else(|| {
            MantraError::Validation(format!("the derived-metric request has no metric {metric}"))
        })?;
    // Issue #255: only a real-valued output is an estimand; an indicator, count or event time is
    // not a contrast of an information criterion (refused when the contrast is resolved).
    result
        .output
        .as_ref()
        .and_then(|output| output.real())
        .filter(|v| v.is_finite())
        .ok_or_else(|| {
            MantraError::Numerical(format!(
                "the estimand metric {metric} has no value ({:?})",
                result.status
            ))
        })
}

#[allow(clippy::too_many_arguments)]
fn derived_metric_contrast(
    request: &mantra_engine::derived_metrics::DerivedMetricRequest,
    metric: &str,
    subject: &str,
    unit: &str,
    step: f64,
    reduced: &[ChartCoordinate],
    plan: &ExecutableModelPlan,
    template: &CanonicalEventDocument,
    chart: &CriterionChart,
) -> Result<ResolvedContrast> {
    if !(step.is_finite() && step > 0.0) {
        return Err(MantraError::Validation(
            "an estimand's step must be positive".into(),
        ));
    }
    if !matches!(
        request.population,
        mantra_engine::derived_metrics::PopulationSpec::Typical
    ) {
        return Err(MantraError::Validation(
            "an estimand is a typical-subject metric: its request's population must be `typical`"
                .into(),
        ));
    }
    if let Some(spec) = request.metrics.iter().find(|m| m.id == metric) {
        use mantra_engine::derived_metrics::OutputKind;
        if !matches!(
            spec.kind.output_kind(),
            OutputKind::Scalar | OutputKind::Time | OutputKind::Fraction
        ) {
            return Err(MantraError::Validation(format!(
                "estimand metric {metric} is a {} output: a responder indicator, count or censored \
                 event time is not a smooth scalar estimand, so it is no c-criterion contrast (a \
                 design for detecting an event declares its own visit-censoring criterion)",
                spec.kind.output_kind().quantity()
            )));
        }
    }
    let mut document = template.clone();
    document.records.retain(|r| r.subject.0 == subject);
    if document.records.is_empty() {
        return Err(MantraError::Validation(format!(
            "the estimand's subject {subject} is not in the template"
        )));
    }
    let population = compile_event_document(&document)?;
    let value = metric_value(plan, &population, request, metric)?;
    let coordinates = plan.free_fixed_coordinates();
    let natural = match chart {
        CriterionChart::Operator => None,
        CriterionChart::Natural => {
            let labels = plan.free_fixed_coordinate_labels();
            Some(criteria::natural_chart(plan, &labels)?)
        }
    };
    let mut values = vec![0.0; reduced.len()];
    for (i, id) in plan.free_fixed_parameter_ids().iter().enumerate() {
        let own = CoordinateTarget::Parameter { id: id.clone() };
        let Some(position) = reduced.iter().position(|c| c.target == own) else {
            continue;
        };
        let at = |delta: f64| -> Result<f64> {
            let mut c = coordinates.clone();
            c[i] += delta;
            metric_value(
                &plan.with_free_fixed_coordinates(&c)?,
                &population,
                request,
                metric,
            )
        };
        let derivative = (at(step)? - at(-step)?) / (2.0 * step);
        // In the natural chart the contrast is d m / d natural = (d m / d c) / (d natural / d c).
        values[position] = match &natural {
            None => derivative,
            Some((_, jacobian)) => derivative / jacobian[i][i],
        };
    }
    Ok(ResolvedContrast {
        values,
        provenance: format!(
            "gradient of {metric} ({unit}) of subject {subject}'s typical trajectory, value \
             {value} at the local point: central difference in each fixed-effect chart coordinate \
             at step {step}"
        ),
    })
}
