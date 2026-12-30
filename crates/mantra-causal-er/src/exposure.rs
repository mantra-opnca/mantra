//! Interval exposure from the fitted popPK model: each followed interval's time-weighted average of
//! the endpoint prediction, at the subject's conditional mode.
//!
//! The integral is `mantra_engine::derived_metrics::endpoint_window_integral`, the one `mantra
//! metrics` and the output traces run (segments cut at every dose, reset and series-covariate
//! boundary; the window reads `after` at its start and `before` at its end), on the compiled plan.
//! No PK field is read by name.

use crate::table::Table;
use mantra_data::SegmentedPopulation;
use mantra_engine::derived_metrics::endpoint_window_integral;
use mantra_engine::PopulationEvaluation;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Result, SemanticId};
use std::collections::BTreeMap;

/// Per subject id: the fit's conditional mode and whether its search converged.
pub fn modes_of(evaluation: &PopulationEvaluation) -> BTreeMap<String, (Vec<f64>, bool)> {
    evaluation
        .subjects
        .iter()
        .map(|s| (s.subject.0.clone(), (s.eta.clone(), s.converged)))
        .collect()
}

/// What the exposure of every subject is computed from.
pub struct ExposureModel<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub policy: &'a RuntimePolicy,
    pub endpoint: SemanticId,
    endpoint_index: usize,
    /// Per subject id: its conditional mode and whether that search converged.
    modes: BTreeMap<String, (Vec<f64>, bool)>,
}

impl<'a> ExposureModel<'a> {
    pub fn new(
        plan: &'a ExecutableModelPlan,
        policy: &'a RuntimePolicy,
        endpoint: &SemanticId,
        modes: BTreeMap<String, (Vec<f64>, bool)>,
    ) -> Result<Self> {
        let endpoint_index = plan.endpoint_index(Some(endpoint))?;
        Ok(Self {
            plan,
            policy,
            endpoint: endpoint.clone(),
            endpoint_index,
            modes,
        })
    }

    pub fn endpoint_index(&self) -> usize {
        self.endpoint_index
    }

    pub fn modes(&self) -> &BTreeMap<String, (Vec<f64>, bool)> {
        &self.modes
    }

    /// Subjects whose mode search stopped short (their exposure is still computed at it).
    pub fn unconverged_modes(&self, table: &Table) -> usize {
        table
            .subjects
            .iter()
            .filter(|s| matches!(self.modes.get(&s.id), Some((_, false))))
            .count()
    }

    /// Fills every row's exposure of `table`; a failed one keeps its reason.
    pub fn fill(&self, population: &SegmentedPopulation, table: &mut Table) {
        let computed = mantra_exec::map(mantra_exec::Axis::Subject, &table.subjects, |subject| {
            let events = &population.subjects[subject.index];
            let Some((eta, _)) = self.modes.get(&subject.id) else {
                let reason = "the fit holds no conditional mode for the subject".to_string();
                return vec![Err(reason); subject.rows.len()];
            };
            subject
                .rows
                .iter()
                .map(|row| {
                    let length = row.end - row.start;
                    endpoint_window_integral(
                        self.plan,
                        events,
                        eta,
                        self.policy,
                        &self.endpoint,
                        self.endpoint_index,
                        row.start,
                        row.end,
                    )
                    .map_err(|e| e.to_string())
                    .and_then(|metric| match metric.value {
                        Some(v) if v.is_finite() => Ok(v / length),
                        _ => Err(format!(
                            "the interval integral's status is {:?}",
                            metric.status
                        )),
                    })
                })
                .collect::<Vec<_>>()
        });
        for (subject, exposures) in table.subjects.iter_mut().zip(computed) {
            for (row, exposure) in subject.rows.iter_mut().zip(exposures) {
                row.exposure = exposure;
            }
        }
    }
}
