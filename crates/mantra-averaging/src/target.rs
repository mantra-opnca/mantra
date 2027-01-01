//! The one quantity every candidate answers (issue #322): each model's own plan is run in every
//! scenario on virtual subjects it draws from its own random effects. No parameter crosses models.
//!
//! A virtual subject's effects are `KeyedRng(seed, "model-averaging-v1/<candidate>", draw,
//! "virtual/<j>", purpose)`, the same in every scenario of a draw, so a contrast is paired.

use mantra_data::{
    compile_event_document, CanonicalEventDocument, EventKind, SegmentedPopulation, SeriesValue,
};
use mantra_engine::derived_metrics::report::MetricStatus;
use mantra_engine::derived_metrics::request::{
    DerivedMetricRequest, EndpointTarget, PopulationSpec, DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_engine::derived_metrics::{evaluate_subject_metrics, SubjectLatent};
use mantra_engine::occasions::{build_subject_schedules_with_period, SubjectPeriodSchedule};
use mantra_engine::simulate::sample_eta;
use mantra_engine::KeyedRng;
use mantra_evidence::mie_be::request::SimulationTarget;
use mantra_exec::Axis;
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy, SemanticId};
use mantra_types::quantile::{quantile, QuantileType};
use mantra_types::{math, MantraError, Result};

use crate::request::{ContrastKind, MetricTarget, ScenarioSpec, SubjectStatistic};

/// The run id every stream is keyed under, before the candidate.
pub const STREAM_RUN: &str = "model-averaging-v1";

/// One parameter draw's answer: a value per output, or why there is none.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawAnswer {
    pub statistics: Vec<std::result::Result<f64, String>>,
    /// Each output's virtual subjects, where all of them have a value.
    pub subjects: Vec<Vec<f64>>,
}

impl DrawAnswer {
    pub fn failed(outputs: usize, reason: &str) -> Self {
        Self {
            statistics: vec![Err(reason.into()); outputs],
            subjects: vec![Vec::new(); outputs],
        }
    }
}

/// `template` as `scenario` states it. Doses set to zero are removed; a covariate the template
/// does not declare for every subject is refused.
pub fn scenario_events(
    template: &CanonicalEventDocument,
    scenario: &ScenarioSpec,
) -> Result<SegmentedPopulation> {
    let invalid =
        |what: String| MantraError::Validation(format!("scenario `{}`: {what}", scenario.id));
    let mut document = template.clone();
    let subjects: std::collections::BTreeSet<_> =
        template.records.iter().map(|r| r.subject.clone()).collect();
    if let Some(dose) = scenario.dose {
        mantra_data::refuse_dose_change_at_steady_state(
            &template.records,
            &format!("scenario `{}`", scenario.id),
        )?;
        let mut doses = 0;
        for record in &mut document.records {
            if let EventKind::Dose { amount, .. } = &mut record.event {
                if amount.is_none() {
                    return Err(invalid(
                        "a dose record gives a rate and no amount, so `dose` cannot set it".into(),
                    ));
                }
                *amount = Some(dose);
                doses += 1;
            }
        }
        if doses == 0 {
            return Err(invalid("the template has no dose record to set".into()));
        }
        if dose == 0.0 {
            document
                .records
                .retain(|record| !matches!(record.event, EventKind::Dose { .. }));
        }
    }
    for (name, number) in &scenario.covariates {
        let mut set = 0;
        for record in &mut document.records {
            if let EventKind::CovariateValue {
                covariate,
                value,
                missing,
            } = &mut record.event
            {
                if covariate == name {
                    *value = Some(SeriesValue::Number(*number));
                    *missing = None;
                    set += 1;
                }
            }
        }
        if set != subjects.len() {
            return Err(invalid(format!(
                "covariate `{name}` is given for {set} of the template's {} subjects",
                subjects.len()
            )));
        }
    }
    let population = compile_event_document(&document)?;
    if population.subjects.len() != subjects.len() {
        return Err(invalid("a subject has no record left".into()));
    }
    Ok(population)
}

/// The target resolved against its scenarios.
pub struct Target<'a> {
    pub spec: &'a MetricTarget,
    pub scenarios: Vec<SegmentedPopulation>,
    request: DerivedMetricRequest,
}

impl<'a> Target<'a> {
    pub fn new(spec: &'a MetricTarget, template: &CanonicalEventDocument) -> Result<Self> {
        let scenarios = spec
            .scenarios
            .iter()
            .map(|scenario| scenario_events(template, scenario))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            request: DerivedMetricRequest {
                frem_experiment: None,
                schema_version: DERIVED_METRIC_REQUEST_SCHEMA.into(),
                target: EndpointTarget {
                    endpoint: SemanticId(spec.endpoint.clone()),
                    scale: None,
                }
                .into(),
                trajectory: spec.trajectory.clone(),
                series: Vec::new(),
                metrics: vec![spec.metric.clone()],
                population: PopulationSpec::Typical,
                numerics: spec.numerics,
                summary: None,
                regimen: None,
            },
            spec,
            scenarios,
        })
    }

    pub fn outputs(&self) -> usize {
        self.spec.scenarios.len()
    }

    /// Whether `package`, compiled as `plan`, can answer the target at all, by name. `true` where
    /// the model declares the endpoint's unit, which then is the target's.
    pub fn check(&self, package: &ModelPackage, plan: &ExecutableModelPlan) -> Result<bool> {
        let endpoint = package
            .scientific_model
            .endpoints
            .iter()
            .find(|endpoint| endpoint.id.0 == self.spec.endpoint)
            .ok_or_else(|| {
                MantraError::Unsupported(format!(
                    "the model has no endpoint `{}`",
                    self.spec.endpoint
                ))
            })?;
        if let Some(unit) = endpoint
            .unit
            .as_ref()
            .filter(|u| u.symbol != self.spec.unit)
        {
            return Err(MantraError::Unsupported(format!(
                "endpoint `{}` is in `{}`, not `{}`; units are never converted",
                self.spec.endpoint, unit.symbol, self.spec.unit
            )));
        }
        if plan.population_mixture.is_some() {
            return Err(MantraError::Unsupported(
                "a population mixture's virtual subjects have no declared class; averaging reads \
                 plans of one class"
                    .into(),
            ));
        }
        if !plan.group_chain.is_empty() {
            return Err(MantraError::Unsupported(
                "a target over virtual subjects is not defined for group-level effects".into(),
            ));
        }
        Ok(endpoint.unit.is_some())
    }

    fn latent(
        &self,
        plan: &ExecutableModelPlan,
        scenario: &mantra_data::SubjectEvents,
        stream: &dyn Fn(&str) -> KeyedRng,
    ) -> Result<SubjectLatent> {
        let (occasions, periods) = if plan.occasion_block.is_some() {
            let (schedule, period) = build_subject_schedules_with_period(plan, scenario)?;
            (
                schedule.group_count(),
                period
                    .as_ref()
                    .map_or(0, SubjectPeriodSchedule::group_count),
            )
        } else {
            (0, 0)
        };
        if matches!(self.spec.population, SimulationTarget::Typical) {
            return Ok(SubjectLatent {
                eta: vec![0.0; plan.eta_dimension()],
                occasion: vec![vec![0.0; plan.kappa_dimension()]; occasions],
                period: vec![vec![0.0; plan.period_dimension()]; periods],
                ..SubjectLatent::default()
            });
        }
        let eta = if plan.eta_dimension() > 0 {
            sample_eta(plan.omega_lower()?, &mut stream("averaging/iiv"))
        } else {
            Vec::new()
        };
        let tier = |lower: Option<&Vec<Vec<f64>>>, count: usize, label: &str| {
            (0..count)
                .map(|k| {
                    lower.map_or_else(Vec::new, |lower| {
                        sample_eta(lower, &mut stream(&format!("averaging/{label}:{k}")))
                    })
                })
                .collect::<Vec<_>>()
        };
        let pi = if occasions > 0 && plan.kappa_dimension() > 0 {
            Some(plan.pi_lower()?.to_vec())
        } else {
            None
        };
        let rho = if periods > 0 && plan.period_dimension() > 0 {
            Some(plan.rho_lower()?.to_vec())
        } else {
            None
        };
        Ok(SubjectLatent {
            eta,
            occasion: tier(pi.as_ref(), occasions, "occasion"),
            period: tier(rho.as_ref(), periods, "period"),
            ..SubjectLatent::default()
        })
    }

    /// The answer of `plan` at draw `draw` of `candidate`.
    pub fn answer(
        &self,
        plan: &ExecutableModelPlan,
        candidate: &str,
        seed: u64,
        draw: usize,
        policy: &RuntimePolicy,
    ) -> DrawAnswer {
        let count = match self.spec.population {
            SimulationTarget::Typical => 1,
            SimulationTarget::Population { virtual_subjects } => virtual_subjects,
        };
        let run = format!("{STREAM_RUN}/{candidate}");
        // Each virtual subject's metric in every scenario.
        let subjects: Vec<Vec<std::result::Result<f64, String>>> =
            mantra_exec::map_indexed(Axis::Subject, count, |j| {
                let key = format!("virtual/{j}");
                let stream =
                    |purpose: &str| KeyedRng::new(seed, Some(run.as_str()), draw, &key, purpose);
                let raw: Vec<std::result::Result<f64, String>> = self
                    .scenarios
                    .iter()
                    .map(|scenario| {
                        let events = &scenario.subjects[j % scenario.subjects.len()];
                        let latent = self
                            .latent(plan, events, &stream)
                            .map_err(|error| error.to_string())?;
                        let result =
                            evaluate_subject_metrics(plan, events, &latent, &self.request, policy)
                                .map_err(|error| error.to_string())?
                                .remove(0);
                        match (result.status, result.value) {
                            (MetricStatus::Ok, Some(value)) if value.is_finite() => Ok(value),
                            (status, value) => {
                                Err(format!("the metric is {value:?} with status {status:?}"))
                            }
                        }
                    })
                    .collect();
                self.contrasted(raw)
            });
        let mut out = DrawAnswer::failed(self.outputs(), "");
        for s in 0..self.outputs() {
            let values: std::result::Result<Vec<f64>, String> = subjects
                .iter()
                .enumerate()
                .map(|(j, row)| {
                    row[s]
                        .clone()
                        .map_err(|reason| format!("virtual subject {j}: {reason}"))
                })
                .collect();
            match values {
                Ok(values) => {
                    out.statistics[s] = self.reduce(&values);
                    out.subjects[s] = values;
                }
                Err(reason) => out.statistics[s] = Err(reason),
            }
        }
        out
    }

    fn contrasted(
        &self,
        raw: Vec<std::result::Result<f64, String>>,
    ) -> Vec<std::result::Result<f64, String>> {
        let Some(contrast) = &self.spec.contrast else {
            return raw;
        };
        let at = self
            .spec
            .scenarios
            .iter()
            .position(|s| s.id == contrast.reference)
            .expect("validated");
        let reference = raw[at].clone();
        raw.into_iter()
            .map(|value| {
                let reference = reference
                    .clone()
                    .map_err(|reason| format!("reference scenario: {reason}"))?;
                let value = value?;
                let out = match contrast.kind {
                    ContrastKind::Difference => value - reference,
                    ContrastKind::Ratio => value / reference,
                };
                if out.is_finite() {
                    Ok(out)
                } else {
                    Err(format!(
                        "{value} over a reference of {reference} is not finite"
                    ))
                }
            })
            .collect()
    }

    fn reduce(&self, values: &[f64]) -> std::result::Result<f64, String> {
        let n = values.len() as f64;
        Ok(match self.spec.statistic {
            SubjectStatistic::Mean => values.iter().sum::<f64>() / n,
            SubjectStatistic::GeometricMean => {
                if let Some(value) = values.iter().find(|v| **v <= 0.0) {
                    return Err(format!("{value} has no logarithm for a geometric mean"));
                }
                math::exp(values.iter().map(|v| math::ln(*v)).sum::<f64>() / n)
            }
            SubjectStatistic::Quantile { probability } => {
                quantile(values, probability, QuantileType::Type7)
                    .0
                    .ok_or("the virtual subjects have no quantile")?
            }
            SubjectStatistic::Fraction {
                threshold,
                direction,
            } => {
                values
                    .iter()
                    .filter(|v| direction.holds(**v, threshold))
                    .count() as f64
                    / n
            }
        })
    }
}
