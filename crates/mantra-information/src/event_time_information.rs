//! The exact expected information of an event time, given the random effects (issue #57).
//!
//! A `time_to_event` endpoint has no per-record Fisher weight: its record's time is the outcome, so
//! what a design informs is an expectation over when the event comes. With `h` the hazard along the
//! solve, `G` the hazard accumulated at risk and `S = exp(-G)`, all at one value of the random
//! effects,
//!
//! | process | expected information |
//! | --- | --- |
//! | one exact event | `int S h (d ln h)(d ln h)'` |
//! | competing causes | `sum_k int S h_k (d ln h_k)(d ln h_k)'` |
//! | exact repeated events, total clock | `int h (d ln h)(d ln h)'` |
//! | an event found at an assessment | `sum_j (dP_j)(dP_j)' / P_j` over the cells the visits cut |
//!
//! each integral over the spans the subject is at risk in, up to its end of follow-up. The first
//! three are the expected quadratic variation of the counting process's score; the last is a
//! multinomial's. None needs a second derivative, and none reads what the record happened to show:
//! two subjects of one design inform alike whether or not their events were seen.
//!
//! The integrals are composite Gauss-Legendre along the solve, a panel split where its halves
//! disagree with it. A repeated event on the gap clock has a hazard that reads the subject's own
//! past events, so its expectation is over histories, not times: it is refused by name.

use crate::{
    add_matrix, factorization_status, subject_sensitivities, zero_matrix, InformationDecomposition,
    InformationKind, InformationMatrix, RecordInformationContribution,
    SubjectInformationContribution,
};
use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_engine::time_to_event::{event_design, EventDesign};
use mantra_engine::{CarriedState, PredictionSensitivity};
use mantra_model::time_to_event::{EventProcess, RecurrenceClock};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{math, MantraError, Result};

/// The part of a coordinate's information its quadrature may be off by.
pub const QUADRATURE_TOLERANCE: f64 = 1e-7;

/// How often a panel may be halved. A hazard that is singular where risk starts (a Weibull shape
/// below one) needs many halvings of one panel and few of any other.
const MAX_HALVINGS: usize = 60;

/// The eight-point Gauss-Legendre rule's positive nodes and their weights on `[-1, 1]`.
const NODES: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// One subject's expected information about `[fixed; eta]` from one `time_to_event` endpoint at
/// `eta`, in the coordinates of [`PredictionSensitivity`]; `None` where the subject has no record
/// of the endpoint. `plan` has the subject's covariates bound.
pub fn subject_event_time_information(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
    eta: &[f64],
    policy: &RuntimePolicy,
) -> Result<Option<Vec<Vec<f64>>>> {
    let Some(design) = event_design(plan, subject, index)? else {
        return Ok(None);
    };
    let endpoint = &plan.endpoints[index];
    let compiled = endpoint
        .time_to_event
        .as_ref()
        .expect("a design is only of a time_to_event endpoint");
    let accumulated = endpoint
        .state_reads
        .iter()
        .position(|&state| state == compiled.cumulative_index)
        .ok_or_else(|| {
            MantraError::Validation(format!(
                "time_to_event endpoint {} reads no accumulated hazard",
                endpoint.id.0
            ))
        })?;
    let reader = Reader {
        plan,
        subject,
        design: &design,
        eta,
        policy,
        accumulated,
    };
    if let Some(visits) = &design.assessments {
        return reader.assessed(visits).map(Some);
    }
    let survives = match &compiled.process {
        EventProcess::Single => true,
        EventProcess::Recurrent {
            clock: RecurrenceClock::Total,
            ..
        } => false,
        EventProcess::Recurrent {
            clock: RecurrenceClock::Gap,
            ..
        } => {
            return Err(MantraError::Unsupported(format!(
                "time_to_event endpoint {}: a repeated event's hazard on the gap clock reads the \
                 subject's own past events, so its expected information is over histories and is \
                 not an integral over time; `monte_carlo_expected_fim` simulates them (issue #57)",
                endpoint.id.0
            )))
        }
    };
    let causes: Vec<Option<(&mantra_types::SemanticId, i64)>> = match &compiled.causes {
        None => vec![None],
        Some(causes) => causes
            .causes
            .iter()
            .map(|cause| Some((&causes.record_value, cause.code)))
            .collect(),
    };
    reader.integrated(&causes, survives).map(Some)
}

/// A hazard, the hazard accumulated to it, and both gradients in `[fixed; eta]`.
struct Reading {
    hazard: f64,
    hazard_gradient: Vec<f64>,
    accumulated: f64,
    accumulated_gradient: Vec<f64>,
}

struct Reader<'a> {
    plan: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    design: &'a EventDesign,
    eta: &'a [f64],
    policy: &'a RuntimePolicy,
    accumulated: usize,
}

struct Panel {
    start: f64,
    end: f64,
    value: Vec<Vec<f64>>,
}

impl Reader<'_> {
    fn dimension(&self) -> usize {
        self.plan.fixed_parameter_ids.len() + self.plan.eta_dimension()
    }

    fn numerical(&self, what: impl std::fmt::Display) -> MantraError {
        MantraError::Numerical(format!(
            "subject {}: the expected information of its event time {what} (issue #57)",
            self.subject.subject.0
        ))
    }

    /// The hazard of `cause` (the total where there is none) at each of `times`.
    fn read(
        &self,
        times: &[f64],
        cause: Option<(&mantra_types::SemanticId, i64)>,
    ) -> Result<Vec<Reading>> {
        let (reading, first) = self.design.reading_at(times, cause);
        let rows = subject_sensitivities(
            self.plan,
            &reading,
            self.eta,
            self.policy.generic_ode_solver,
        )?;
        let mut found: Vec<Option<Reading>> = times.iter().map(|_| None).collect();
        for row in rows {
            let Some(position) = row.prediction.source_row.checked_sub(first) else {
                continue;
            };
            if let Some(slot) = found.get_mut(position) {
                *slot = Some(self.reading(row)?);
            }
        }
        found
            .into_iter()
            .zip(times)
            .map(|(reading, time)| {
                reading.ok_or_else(|| self.numerical(format!("has no hazard at time {time}")))
            })
            .collect()
    }

    fn reading(&self, row: PredictionSensitivity) -> Result<Reading> {
        let time = row.prediction.time;
        let state = row.prediction.state.as_ref();
        let Some(CarriedState::First(state)) = state.map(|state| &state.carried) else {
            return Err(self.numerical(format!(
                "has no accumulated hazard's sensitivity at time {time}"
            )));
        };
        let state = &state[self.accumulated];
        let hazard = row.prediction.prediction;
        if !(hazard.is_finite() && hazard >= 0.0 && state.value.is_finite()) {
            return Err(self.numerical(format!("meets a hazard of {hazard} at time {time}")));
        }
        let mut hazard_gradient = row.fixed_log_derivatives;
        hazard_gradient.extend(row.eta_derivatives);
        Ok(Reading {
            hazard,
            hazard_gradient,
            accumulated: state.value,
            accumulated_gradient: state.derivatives.clone(),
        })
    }

    /// The integral over each of `panels`, by one solve a cause.
    fn panels(
        &self,
        panels: &[(f64, f64)],
        causes: &[Option<(&mantra_types::SemanticId, i64)>],
        survives: bool,
    ) -> Result<Vec<Panel>> {
        let nodes: Vec<(f64, f64)> = panels
            .iter()
            .flat_map(|&(start, end)| {
                let (middle, half) = (0.5 * (start + end), 0.5 * (end - start));
                NODES.iter().flat_map(move |&(node, weight)| {
                    [
                        (middle - half * node, half * weight),
                        (middle + half * node, half * weight),
                    ]
                })
            })
            .collect();
        let times: Vec<f64> = nodes.iter().map(|node| node.0).collect();
        let per_panel = 2 * NODES.len();
        let mut out: Vec<Panel> = panels
            .iter()
            .map(|&(start, end)| Panel {
                start,
                end,
                value: zero_matrix(self.dimension()),
            })
            .collect();
        for &cause in causes {
            for (position, reading) in self.read(&times, cause)?.iter().enumerate() {
                let at = nodes[position];
                let survival = if survives {
                    math::exp(-reading.accumulated)
                } else {
                    1.0
                };
                if reading.hazard == 0.0 {
                    // No event can come here, and none tells anything, unless the hazard moves
                    // off zero with a parameter: an event there would settle its sign.
                    if reading.hazard_gradient.iter().any(|g| *g != 0.0) {
                        return Err(self.numerical(format!(
                            "is unbounded: the hazard at time {} is zero and moves with a \
                             parameter",
                            at.0
                        )));
                    }
                    continue;
                }
                add_outer(
                    &mut out[position / per_panel].value,
                    at.1 * survival / reading.hazard,
                    &reading.hazard_gradient,
                );
            }
        }
        Ok(out)
    }

    fn integrated(
        &self,
        causes: &[Option<(&mantra_types::SemanticId, i64)>],
        survives: bool,
    ) -> Result<Vec<Vec<f64>>> {
        // A hazard may break where a record is (a dose, a covariate, a marker), never inside a
        // panel that starts and ends there.
        let mut starts = Vec::new();
        for &(start, end) in &self.design.at_risk {
            let mut edges: Vec<f64> = self
                .design
                .record_times()
                .filter(|time| *time > start && *time < end)
                .chain([start, end])
                .collect();
            edges.sort_by(f64::total_cmp);
            edges.dedup();
            starts.extend(edges.windows(2).map(|pair| (pair[0], pair[1])));
        }
        let mut total = zero_matrix(self.dimension());
        if starts.is_empty() {
            return Ok(total);
        }
        let mut open = self.panels(&starts, causes, survives)?;
        for _ in 0..MAX_HALVINGS {
            let halves: Vec<(f64, f64)> = open
                .iter()
                .flat_map(|panel| {
                    let middle = 0.5 * (panel.start + panel.end);
                    [(panel.start, middle), (middle, panel.end)]
                })
                .collect();
            let mut refined = self.panels(&halves, causes, survives)?.into_iter();
            // The integral as it now stands scales what a panel may be off by.
            let mut standing: Vec<f64> = diagonal(&total);
            let mut pairs = Vec::with_capacity(open.len());
            for panel in open {
                let (Some(left), Some(right)) = (refined.next(), refined.next()) else {
                    unreachable!("each panel was halved");
                };
                for (i, slot) in standing.iter_mut().enumerate() {
                    *slot += left.value[i][i] + right.value[i][i];
                }
                pairs.push((panel, left, right));
            }
            let allowed = QUADRATURE_TOLERANCE / pairs.len() as f64;
            open = Vec::new();
            for (panel, left, right) in pairs {
                // Every term is a positive semidefinite outer product, so the diagonal bounds
                // the rest.
                let settled = standing.iter().enumerate().all(|(i, scale)| {
                    let halved = left.value[i][i] + right.value[i][i];
                    (halved - panel.value[i][i]).abs() <= allowed * scale
                });
                if settled {
                    add_matrix(&mut total, &left.value);
                    add_matrix(&mut total, &right.value);
                } else {
                    open.extend([left, right]);
                }
            }
            if open.is_empty() {
                return Ok(total);
            }
        }
        Err(self.numerical(format!(
            "did not settle to {QUADRATURE_TOLERANCE:e} in {MAX_HALVINGS} halvings of time near {}",
            open[0].start
        )))
    }

    /// The information of which cell of `visits` the event falls in, the last being after them all.
    fn assessed(&self, visits: &[f64]) -> Result<Vec<Vec<f64>>> {
        let mut total = zero_matrix(self.dimension());
        let mut before: Option<Reading> = None;
        for after in self.read(visits, None)? {
            // The cell's probability `S(l) (1 - exp(-I))`, `I` the hazard in it. Its log's
            // gradient is formed without the difference of two survivals.
            let (reached, reached_gradient) = match &before {
                Some(reading) => (reading.accumulated, reading.accumulated_gradient.clone()),
                None => (0.0, vec![0.0; self.dimension()]),
            };
            let inside = after.accumulated - reached;
            if inside > 0.0 {
                let found = -math::exp_m1(-inside);
                let odds = math::exp(-inside) / found;
                let gradient: Vec<f64> = after
                    .accumulated_gradient
                    .iter()
                    .zip(&reached_gradient)
                    .map(|(later, earlier)| odds * (later - earlier) - earlier)
                    .collect();
                add_outer(&mut total, math::exp(-reached) * found, &gradient);
            }
            before = Some(after);
        }
        if let Some(last) = before {
            add_outer(
                &mut total,
                math::exp(-last.accumulated),
                &last.accumulated_gradient,
            );
        }
        Ok(total)
    }
}

fn diagonal(values: &[Vec<f64>]) -> Vec<f64> {
    values.iter().enumerate().map(|(i, row)| row[i]).collect()
}

fn add_outer(total: &mut [Vec<f64>], weight: f64, gradient: &[f64]) {
    for (row, left) in total.iter_mut().zip(gradient) {
        for (cell, right) in row.iter_mut().zip(gradient) {
            *cell += weight * left * right;
        }
    }
}

/// Refuses a model with no `time_to_event` endpoint: it has no event time to inform.
pub(crate) fn require_event_time(model: &ExecutableModelPlan) -> Result<()> {
    if mantra_engine::time_to_event::has_time_to_event(model) {
        return Ok(());
    }
    Err(MantraError::Unsupported(
        "event_time_expected_information_at_eta_zero is the information of an event time \
         along a solve, and this model has no time_to_event endpoint; \
         `individual_expected_fim_at_eta_zero` reads the records' Fisher weights (issue #57)"
            .into(),
    ))
}

/// [`InformationKind::EventTimeExpectedInformationAtEtaZero`]: the free fixed effects' expected
/// information at a zero random effect, every `time_to_event` endpoint by
/// [`subject_event_time_information`] and every other endpoint's records by their own Fisher
/// weights.
pub fn event_time_expected_information_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<InformationDecomposition> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "event_time_expected_information",
    )?;
    require_event_time(model)?;
    let name = "event_time_expected_information_at_eta_zero";
    mantra_engine::reject_occasion_level_random_effects(model, name)?;
    mantra_engine::reject_group_level_random_effects(model, name)?;
    let free = model.free_fixed_indices();
    let p = free.len();
    let eta = vec![0.0; model.eta_dimension()];
    let per_subject = |subject: &SubjectEvents| -> Result<_> {
        let bound;
        let plan = match mantra_engine::covariates::bind_subject_covariates(model, subject)? {
            Some(plan) => {
                bound = plan;
                &bound
            }
            None => model,
        };
        let mut values = zero_matrix(p);
        let mut entries = Vec::with_capacity(subject.events.len());
        let mut events = Vec::with_capacity(plan.endpoints.len());
        for index in 0..plan.endpoints.len() {
            let full = subject_event_time_information(plan, subject, index, &eta, policy)?;
            events.push(full.map(|full| -> Vec<Vec<f64>> {
                free.iter()
                    .map(|&i| free.iter().map(|&j| full[i][j]).collect())
                    .collect()
            }));
        }
        let rows = subject_sensitivities(plan, subject, &eta, policy.generic_ode_solver)?;
        for record in &subject.events {
            let (record_state, scored) = crate::classify_record_state(&record.event);
            let mut contribution = zero_matrix(p);
            let mut included = false;
            let mut treatment = "zero direct contribution; affects downstream predictions";
            if matches!(record.event, EventKind::MissingObservation) {
                treatment = "missing observation; explicit zero direct contribution";
            } else if matches!(record.event, EventKind::ExcludedObservation { .. }) {
                treatment = "excluded by declared source reason; explicit zero direct contribution";
            } else if scored {
                let index = plan.endpoint_index(record.endpoint.as_ref())?;
                included = true;
                if plan.endpoints[index].time_to_event.is_some() {
                    // One matrix a subject and endpoint, on the first of a recurrent process's
                    // records: the expectation is over the process, never one of its records.
                    treatment = "the endpoint's expected information over its at-risk time, \
                                 whatever this record shows";
                    if let Some(values) = events[index].take() {
                        contribution = values;
                    }
                } else {
                    let row = rows
                        .iter()
                        .find(|row| {
                            mantra_engine::is_record_at(
                                plan,
                                record,
                                row.prediction.source_row,
                                row.prediction.endpoint,
                            )
                        })
                        .ok_or_else(|| {
                            MantraError::Numerical(format!(
                                "missing prediction for included source row {}",
                                record.source_row
                            ))
                        })?;
                    plan.require_endpoint_expected_information(index, name)?;
                    let weight = crate::fisher_weight(
                        plan.resolved_endpoint_residual(index, &eta, &[])?.as_ref(),
                        row.prediction.prediction,
                        &row.prediction.record_data(),
                    )?;
                    let gradient: Vec<f64> =
                        free.iter().map(|&i| row.fixed_log_derivatives[i]).collect();
                    add_outer(&mut contribution, weight, &gradient);
                    treatment = "expected information of the record's own likelihood";
                }
                add_matrix(&mut values, &contribution);
            }
            entries.push(RecordInformationContribution {
                subject: subject.subject.clone(),
                source_row: record.source_row,
                time: record.time,
                endpoint: record.endpoint.as_ref().map(|id| id.0.clone()),
                record_state: record_state.into(),
                included,
                treatment: treatment.into(),
                values: contribution,
            });
        }
        Ok((values, entries))
    };
    let computed =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
            mantra_exec::try_map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                per_subject,
            )
        })??;
    let mut values = zero_matrix(p);
    let mut subjects = Vec::with_capacity(computed.len());
    let mut records = Vec::with_capacity(population.total_records);
    for (subject, (matrix, entries)) in population.subjects.iter().zip(computed) {
        add_matrix(&mut values, &matrix);
        subjects.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: matrix,
            damping: 0.0,
        });
        records.extend(entries);
    }
    Ok(InformationDecomposition {
        information: InformationMatrix {
            kind: InformationKind::EventTimeExpectedInformationAtEtaZero,
            parameters: model.free_fixed_coordinate_labels(),
            chart: model.free_fixed_chart_description(),
            expectation: format!(
                "over each subject's event times, given its design (doses, covariates, entry, \
                 gaps, assessments and end of follow-up), at eta=0; by quadrature along the solve \
                 to {QUADRATURE_TOLERANCE:e} of a coordinate's information"
            ),
            random_effect_treatment: format!("conditional point eta=0; {}", crate::UNMARGINALIZED),
            observation_model: crate::observation_model_label(model),
            censoring_treatment: "an event time is censored at the end of follow-up, in the \
                                  expectation; another endpoint's censored record is weighted as \
                                  reported"
                .into(),
            missing_treatment: "excluded with explicit zero contribution".into(),
            regularization: 0.0,
            factorization_status: factorization_status(&values),
            values,
        },
        subjects,
        records,
        failed_subjects: Vec::new(),
    })
}
