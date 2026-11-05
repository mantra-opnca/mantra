//! The saddle-audit controller over a single-level population fit (issue #286): the fit's run,
//! its optimizer as an episode driver, and the declared metric.

use super::controller::{AnchorCurvature, FrozenMetric, SaddleProblem};
use super::{MetricCoordinate, MetricProvenance, ObjectiveAllowance, SaddleMetric};
use crate::chart_units::{chart_units_in, ChartBlock, ChartUnit};
use crate::episode::{EpisodeDriver, EpisodeEnd};
use crate::metric_spectrum::{MetricOutcome, REFERENCE_ETA_TOLERANCE_FACTOR};
use crate::run_context::{FitRunContext, Trial};
use crate::{read_coordinates, rejection_detail};
use mantra_engine::eval_counts::EvalCounts;
use mantra_model::{ExecutableModelPlan, LogDetHessianModel, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use std::marker::PhantomData;

/// Refuses a saddle audit on a fit it does not cover, by name, before the fit runs: a mixture, a
/// FREM plan, an adaptive Gauss-Hermite objective, an information metric read by Monte Carlo,
/// and a unit-reference metric missing a scale it needs (or naming a coordinate it does not).
pub(crate) fn require_supported(
    model: &ExecutableModelPlan,
    config: &crate::FitConfig,
) -> Result<()> {
    let refuse = |what: &str| {
        Err(MantraError::Unsupported(format!(
            "saddle_audit does not cover {what} (issue #286): the audit reads the exact observed \
             Hessian of the single-level LaplaceContinuous objective"
        )))
    };
    if model.population_mixture.is_some() {
        return refuse("a population_mixture plan");
    }
    if model.frem().is_some() {
        return refuse("a FREM plan");
    }
    match config.marginal_approximation.kind() {
        mantra_model::ApproximationKind::Laplace => {}
        mantra_model::ApproximationKind::AdaptiveGaussHermite(_) => {
            return refuse(
                "an AdaptiveGaussHermiteContinuous objective, which has not been validated end to \
                 end with its node grid; it is never audited with Laplace derivatives",
            );
        }
        mantra_model::ApproximationKind::ExpectedCurvature => {
            return refuse(
                "a LaplaceExpectedCurvatureContinuous objective (issue #222), which has not been \
                 validated end to end with the audit; it is never audited with Laplace \
                 derivatives",
            );
        }
    }
    if model.occasion_block.is_some() || !model.group_chain.is_empty() {
        return refuse("an occasion or group plan");
    }
    match &config.saddle_audit.resolved_metric() {
        SaddleMetric::Information if model.uses_monte_carlo_information() => refuse(
            "an information metric read by Monte Carlo (a seeded, noisy estimate); declare \
             unit_reference",
        ),
        SaddleMetric::UnitReference { scales } => unit_reference_scales(model, scales).map(|_| ()),
        SaddleMetric::Information => Ok(()),
    }
}

/// The chart's coordinate labels, in the fit chart's order `[fixed; omega; frem; residual]`.
pub(crate) fn chart_labels(model: &ExecutableModelPlan) -> Vec<String> {
    let mut labels = model.free_fixed_coordinate_labels();
    for (a, b) in model.omega_free_coordinate_entries() {
        labels.push(format!("omega_log_cholesky_{a}_{b}"));
    }
    labels.extend(model.frem_coordinate_labels());
    labels.extend(model.free_residual_coordinate_labels());
    labels
}

/// The unit-reference metric's coordinate scales: the chart's own unit where it has one, the
/// declared scale where it has none.
pub(crate) fn unit_reference_scales(
    model: &ExecutableModelPlan,
    scales: &std::collections::BTreeMap<String, f64>,
) -> Result<Vec<MetricCoordinate>> {
    let units = chart_units_in(
        model,
        &[
            ChartBlock::Fixed,
            ChartBlock::Omega,
            ChartBlock::Frem,
            ChartBlock::Residual,
        ],
    )?;
    let labels = chart_labels(model);
    let fixed_ids = model.free_fixed_parameter_ids();
    let domain = |id: &mantra_types::SemanticId| {
        model
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .map(|parameter| parameter.domain)
    };
    for name in scales.keys() {
        let Some(id) = fixed_ids.iter().find(|id| id.0 == *name) else {
            return Err(MantraError::Validation(format!(
                "saddle_audit unit-reference scale names {name}, which is not a free fixed \
                 effect of this model (issue #286)"
            )));
        };
        if !matches!(
            domain(id),
            Some(ParameterDomain::Real | ParameterDomain::Nonnegative)
        ) {
            return Err(MantraError::Validation(format!(
                "saddle_audit unit-reference scale names {name}, whose chart coordinate has a unit \
                 of its own; only a real-domain or nonnegative fixed effect takes a declared scale \
                 (issue #286)"
            )));
        }
    }
    let mut coordinates = Vec::with_capacity(units.len());
    for (index, (unit, label)) in units.iter().zip(&labels).enumerate() {
        let fixed = fixed_ids.get(index);
        let needs_scale = fixed.is_some_and(|id| {
            matches!(
                domain(id),
                Some(ParameterDomain::Real | ParameterDomain::Nonnegative)
            )
        });
        let coordinate = if needs_scale {
            let id = fixed.expect("a fixed coordinate");
            let Some(scale) = scales.get(&id.0) else {
                return Err(MantraError::Validation(format!(
                    "saddle_audit unit-reference metric needs a declared scale for {} (a {} \
                     fixed effect, whose chart coordinate has no unit of its own): declare it in \
                     scales, e.g. --saddle-scale {}=<length> (issue #286)",
                    id.0,
                    match domain(id) {
                        Some(ParameterDomain::Nonnegative) => "nonnegative",
                        _ => "real-domain",
                    },
                    id.0
                )));
            };
            MetricCoordinate {
                coordinate: label.clone(),
                scale: *scale,
                source: "declared".into(),
            }
        } else {
            let (scale, source) = match unit {
                ChartUnit::Scale { squared } if *squared == 1.0 => {
                    (1.0, "unit-free chart coordinate".to_string())
                }
                ChartUnit::Scale { squared } => (
                    squared.sqrt(),
                    "the row effect's prior standard deviation (strict-lower log-Cholesky)"
                        .to_string(),
                ),
                ChartUnit::OwnEntry => {
                    return Err(MantraError::Validation(format!(
                        "saddle_audit unit-reference metric: {label} has no unit of its own \
                         (issue #286)"
                    )))
                }
            };
            MetricCoordinate {
                coordinate: label.clone(),
                scale,
                source,
            }
        };
        coordinates.push(coordinate);
    }
    Ok(coordinates)
}

/// A population fit, as the controller drives it.
pub(crate) struct PopulationSaddleProblem<'d, 'a, D: EpisodeDriver<'a>> {
    driver: &'d mut D,
    lifetime: PhantomData<&'a ()>,
}

impl<'d, 'a, D: EpisodeDriver<'a>> PopulationSaddleProblem<'d, 'a, D> {
    pub(crate) fn new(driver: &'d mut D) -> Self {
        Self {
            driver,
            lifetime: PhantomData,
        }
    }

    fn run(&self) -> &FitRunContext<'a> {
        self.driver.run()
    }
}

/// A gradient, a Hessian, and the reasons they cannot be trusted.
type Observed = (Vec<f64>, Vec<Vec<f64>>, Vec<String>);

/// The observed gradient and Hessian of the objective at `model` in the fit chart's order, with
/// the subjects whose conditional-mode search did not converge, was damped or failed.
fn observed(
    model: &ExecutableModelPlan,
    run: &FitRunContext<'_>,
    policy: &RuntimePolicy,
) -> Result<Observed> {
    mantra_engine::eval_counts::bump_gradient();
    let coordinates = read_coordinates(model)?;
    let (gradient, hessian, _, unconverged, damped) =
        mantra_information::population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            model,
            &run.active_population,
            policy,
            Some(&run.cache),
        )?;
    let (mut chart_gradient, mut chart_hessian) = crate::rtr::chart_gradient_and_hessian(
        coordinates.layout(),
        &gradient.gradient.values,
        &hessian.information.values,
        None,
    );
    // The fit's population prior (issue #202): `K` is the curvature of the objective the fit
    // minimized, likelihood and prior together.
    if let Some(prior) = &run.prior {
        let term = prior.bound.term(&coordinates.to_vec())?;
        for (value, add) in chart_gradient.iter_mut().zip(&term.gradient) {
            *value += add;
        }
        for (row, add_row) in chart_hessian.iter_mut().zip(&term.hessian) {
            for (value, add) in row.iter_mut().zip(add_row) {
                *value += add;
            }
        }
    }
    let mut unreliable = Vec::new();
    let names = |subjects: &[mantra_types::SubjectId]| {
        subjects
            .iter()
            .map(|subject| subject.0.clone())
            .collect::<Vec<_>>()
            .join(", ")
    };
    if !unconverged.is_empty() {
        unreliable.push(format!(
            "the conditional-mode search did not converge for {}",
            names(&unconverged)
        ));
    }
    if !damped.is_empty() {
        unreliable.push(format!(
            "the latent vector of {} was eliminated through a shifted factor",
            names(&damped)
        ));
    }
    if !hessian.failed_subjects.is_empty() {
        unreliable.push(format!(
            "the Hessian could not be computed for {}",
            names(&hessian.failed_subjects)
        ));
    }
    Ok((chart_gradient, chart_hessian, unreliable))
}

impl<'a, D: EpisodeDriver<'a>> SaddleProblem for PopulationSaddleProblem<'_, 'a, D> {
    type Candidate = Trial;

    fn labels(&self) -> Vec<String> {
        chart_labels(&self.run().model)
    }

    fn objective(&self) -> f64 {
        self.run().objective
    }

    fn iterations_recorded(&self) -> usize {
        self.run().iterations_recorded()
    }

    fn anchor(&mut self) -> Result<AnchorCurvature> {
        let run = self.run();
        let model = &run.model;
        // The exact Hessian, whatever curvature model the caller's policy gives its optimizer.
        let nominal_policy = RuntimePolicy {
            logdet_hessian: LogDetHessianModel::Exact,
            ..run.policy.clone()
        };
        let polished_policy = RuntimePolicy {
            eta_tolerance: run.policy.eta_tolerance * REFERENCE_ETA_TOLERANCE_FACTOR,
            ..nominal_policy.clone()
        };
        let (gradient, hessian, mut unreliable) = observed(model, run, &nominal_policy)?;
        // What the objective cannot resolve through its conditional modes, as the uncertainty
        // reference measures it (`geometric_uncertainty::stationary_reference`): fresh searches
        // to the fit's tolerance against fresh searches solved tighter; and, as the trust
        // region's stop at the objective's resolution does (issue #34), the warm evaluation the
        // fit holds against a fresh one.
        let cold = |policy: &RuntimePolicy| -> Result<f64> {
            mantra_engine::evaluate_population_with_predicted_seed(
                model,
                &run.active_population,
                policy,
                None,
                None,
                None,
            )?
            .objective_value()
            .and_then(|likelihood| Ok(likelihood + run.prior_at(model)?))
        };
        let cold_nominal = cold(&nominal_policy)?;
        let cold_polished = cold(&polished_policy)?;
        let order = run.policy.execution.reduction();
        let rounding = 8.0
            * f64::EPSILON
            * mantra_exec::reduce::sum(
                order,
                run.evaluation
                    .subjects
                    .iter()
                    .map(|s| s.laplace_nll.abs().max(1.0)),
            );
        let solver = mantra_engine::population_objective_noise_floor(
            model,
            run.policy,
            run.likelihood_objective(),
        );
        let mode_tolerance = (cold_nominal - cold_polished)
            .abs()
            .max((run.objective - cold_nominal).abs());
        let objective_allowance = ObjectiveAllowance {
            solver,
            mode_tolerance,
            rounding,
            total: solver.max(mode_tolerance).max(rounding),
        };
        // The reference the curvature is classified by (issue #297), as an uncertainty report's
        // observed Hessian is: modes solved tighter, at the stationary point Newton corrections
        // the fit could not have resolved reach (`metric_spectrum::stationary_reference`).
        let coordinates = read_coordinates(model)?;
        let units = chart_units_in(
            model,
            &[
                ChartBlock::Fixed,
                ChartBlock::Omega,
                ChartBlock::Frem,
                ChartBlock::Residual,
            ],
        )?;
        let scale = crate::metric_spectrum::unit_scale(&hessian, &units);
        let reference_unreliable = std::cell::RefCell::new(Vec::new());
        let reference = crate::metric_spectrum::stationary_reference(
            |point| {
                let moved = crate::apply_coordinates(model, &coordinates.with_vec(point))?;
                let (gradient, hessian, reasons) = observed(&moved, run, &polished_policy)?;
                *reference_unreliable.borrow_mut() = reasons;
                Ok((gradient, hessian))
            },
            &coordinates.to_vec(),
            &scale,
            polished_policy.eta_tolerance,
            mode_tolerance,
        )?;
        for reason in reference_unreliable.into_inner() {
            unreliable.push(format!("in the reference (modes solved tighter), {reason}"));
        }
        if !run.evaluation.failures.is_empty() {
            unreliable.push(format!(
                "{} subjects failed to evaluate at the anchor",
                run.evaluation.failures.len()
            ));
        }
        let flag_below = run.config.conditional_hessian_flag_below()?;
        for block in run.block_curvatures() {
            match &block.outcome {
                Err(error) => unreliable.push(format!(
                    "the conditional Hessian of {} could not be audited ({error})",
                    block.block
                )),
                Ok(curvature) if curvature.hessian_log_determinant.is_none() => {
                    unreliable.push(format!(
                        "the conditional Hessian of {} is not positive definite: no Laplace term",
                        block.block
                    ))
                }
                Ok(curvature) if curvature.curvature.smallest() < flag_below => {
                    unreliable.push(format!(
                        "the conditional Hessian of {} is nearly singular against its prior \
                         (smallest prior-whitened eigenvalue {:.3e} < {flag_below}): the \
                         observed Hessian there is not the objective's curvature",
                        block.block,
                        curvature.curvature.smallest()
                    ))
                }
                Ok(_) => {}
            }
        }
        Ok(AnchorCurvature {
            gradient,
            hessian,
            reference_hessian: Some(reference.values),
            reference: Some(reference.accuracy),
            objective_allowance,
            unreliable,
        })
    }

    fn metric(&mut self, declared: &SaddleMetric) -> Result<FrozenMetric> {
        let run = self.run();
        let model = &run.model;
        match declared {
            SaddleMetric::UnitReference { scales } => {
                let coordinates = unit_reference_scales(model, scales)?;
                let n = coordinates.len();
                let mut lower = vec![vec![0.0; n]; n];
                for (i, coordinate) in coordinates.iter().enumerate() {
                    lower[i][i] = 1.0 / coordinate.scale;
                }
                Ok(FrozenMetric {
                    lower: Some(lower),
                    provenance: MetricProvenance {
                        kind: declared.label().into(),
                        description: "G = D^-2, D the chart coordinates' own units (a declared \
                                      optimization length; no statistical information)"
                            .into(),
                        coordinates,
                        spectrum: None,
                        assembly: Vec::new(),
                        usable: true,
                    },
                    unusable: None,
                })
            }
            SaddleMetric::Information => {
                let records = crate::metric_blocks::MetricAssemblyRecords::take();
                let assembled = crate::rbfgs::assemble_metric_values(
                    model,
                    &run.active_population,
                    run.policy,
                    run.config,
                    Some(&run.cache),
                    Some(&run.evaluation),
                    run.prior.as_ref().map(|prior| &prior.bound),
                );
                let assembly = records.restore();
                let (values, units) = assembled?;
                let spectrum = crate::metric_spectrum::spectrum_without_ridge(
                    "saddle-audit information metric",
                    chart_labels(model),
                    &values,
                    &units,
                )?;
                let mut provenance = MetricProvenance {
                    kind: declared.label().into(),
                    description: format!(
                        "the fit's Fisher-type search metric at the anchor, no ridge: fixed \
                         effects by fixed_effect_metric = {}, Omega and residual blocks by \
                         expected information under LaplaceContinuous at the conditional modes, \
                         cross blocks dropped{}",
                        run.config.fixed_effect_metric.description(),
                        if run.prior.is_some() {
                            crate::population_prior::METRIC_NOTE
                        } else {
                            ""
                        }
                    ),
                    coordinates: Vec::new(),
                    spectrum: Some(spectrum.clone()),
                    assembly,
                    usable: false,
                };
                if spectrum.outcome != MetricOutcome::PositiveDefinite {
                    return Ok(FrozenMetric {
                        lower: None,
                        unusable: Some(format!(
                            "metric_singular: the declared information metric is {} with no \
                             ridge; no ridge is invented for it. Declare the unit_reference \
                             metric for a new audit",
                            serde_json::to_value(spectrum.outcome)
                                .ok()
                                .and_then(|value| value.as_str().map(str::to_string))
                                .unwrap_or_default()
                        )),
                        provenance,
                    });
                }
                let lower = mantra_model::cholesky(&values).map_err(|error| {
                    MantraError::Numerical(format!(
                        "the information metric does not factor: {error}"
                    ))
                })?;
                provenance.usable = true;
                Ok(FrozenMetric {
                    lower: Some(lower),
                    provenance,
                    unusable: None,
                })
            }
        }
    }

    fn try_step(&mut self, step: &[f64]) -> std::result::Result<(Trial, f64, f64), String> {
        let run = self.run();
        let coordinates = read_coordinates(&run.model).map_err(|e| rejection_detail(&e))?;
        let mut point: Vec<f64> = coordinates
            .to_vec()
            .iter()
            .zip(step)
            .map(|(x, s)| x + s)
            .collect();
        crate::canonicalize_fixed_coordinates(&run.model, &mut point);
        let residual = coordinates
            .layout()
            .range(crate::ParameterBlockKind::Residual);
        crate::chart::canonicalize_residual_coordinates(&run.model, &mut point[residual]);
        let candidate = coordinates.with_vec(&point);
        let trial = run
            .try_trial(&candidate, None)
            .map_err(|error| format!("candidate_evaluation_error: {}", rejection_detail(&error)))?;
        let decrease = run.reduction_on_surviving_subjects(&trial).ok_or_else(|| {
            "subject_evaluation_dropout: a subject the anchor holds did not evaluate at the \
                 candidate"
                .to_string()
        })?;
        let objective = trial.objective;
        Ok((trial, decrease, objective))
    }

    fn accept(&mut self, candidate: Trial) -> Result<()> {
        self.driver
            .run_mut()
            .decompositions
            .next_is(crate::objective_trace::AcceptanceCause::SaddleEscape);
        let previous = self.driver.run_mut().adopt(candidate);
        match self.driver.adopted() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.driver.run_mut().restore(previous);
                Err(error)
            }
        }
    }

    fn resume(&mut self, budget: usize) -> Result<EpisodeEnd> {
        self.driver.run_mut().resume_episode();
        self.driver.episode(budget)
    }

    fn take_work(&mut self) -> EvalCounts {
        mantra_engine::eval_counts::take_delta()
    }
}
