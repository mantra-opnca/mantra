//! Observation-schedule materialization and the D-criterion (issue #45).
//!
//! A schedule is `K` times. It binds into an event document by rewriting the `time` of the k-th
//! ordinary observation of every subject and nothing else; the result is compiled by
//! `compile_event_document` like any other document, so the criterion is evaluated on exactly the
//! artifact a fit or simulation would consume.

use mantra_data::{
    compile_event_document, scenario_fingerprint, CanonicalEventDocument, EventKind,
};
use mantra_information::{information_decomposition, InformationKind};
use mantra_model::{cholesky, ExecutableModelPlan, RuntimePolicy};
use mantra_types::math;
use mantra_types::{MantraError, Result};
use nalgebra::DMatrix;

use super::report::{
    BoundaryConstraint, BoundaryDiagnostics, EvaluationStatus, ScheduleEvaluation, SlotIdentity,
    SlotLineage, ACTIVE_GAP_FRACTION,
};
use super::request::{InformationSpec, ObservationTimeSpec, SingularityPolicy};

/// Where the movable observations of a template are, per subject.
pub struct Materializer {
    template: CanonicalEventDocument,
    /// For each subject (first-appearance order), the record indices of its movable observations
    /// in record order.
    slots: Vec<Vec<usize>>,
    slot_ids: Vec<String>,
    max_time: f64,
}

impl Materializer {
    pub fn new(template: &CanonicalEventDocument, spec: &ObservationTimeSpec) -> Result<Self> {
        if !spec.max_time.is_finite() || spec.max_time <= 0.0 {
            return Err(MantraError::Validation(
                "observation_times.max_time must be finite and positive".into(),
            ));
        }
        let endpoints: std::collections::BTreeSet<Option<&str>> = template
            .records
            .iter()
            .filter(|r| r.event.is_observation())
            .map(|r| r.endpoint.as_ref().map(|e| e.0.as_str()))
            .collect();
        if spec.endpoint.is_none() && endpoints.len() > 1 {
            return Err(MantraError::Validation(
                "the template observes several endpoints; observation_times.endpoint must name the one whose times move"
                    .into(),
            ));
        }
        let selected = |endpoint: &Option<mantra_types::SemanticId>| match &spec.endpoint {
            None => true,
            Some(name) => endpoint.as_ref().map(|e| e.0.as_str()) == Some(name.as_str()),
        };
        let mut order: Vec<&str> = Vec::new();
        let mut per_subject: std::collections::BTreeMap<&str, Vec<usize>> = Default::default();
        for (index, record) in template.records.iter().enumerate() {
            let subject = record.subject.0.as_str();
            if !order.contains(&subject) {
                order.push(subject);
                per_subject.entry(subject).or_default();
            }
            if !record.event.is_observation() || !selected(&record.endpoint) {
                continue;
            }
            match record.event {
                EventKind::Observation { .. } => per_subject.get_mut(subject).unwrap().push(index),
                _ => {
                    return Err(MantraError::Unsupported(format!(
                        "subject {subject} source row {} is a non-ordinary observation record; movable design slots must be ordinary observations (censored, missing, excluded and aggregate records are distinct states and are not silently moved or dropped)",
                        record.source_row
                    )))
                }
            }
        }
        let slots: Vec<Vec<usize>> = order.iter().map(|s| per_subject[s].clone()).collect();
        let k = spec.baseline.len();
        if k == 0 {
            return Err(MantraError::Validation(
                "observation_times.baseline must name at least one time".into(),
            ));
        }
        let slot_ids: Vec<String> = if spec.slots.is_empty() {
            (1..=k).map(|i| format!("slot_{i}")).collect()
        } else {
            spec.slots.clone()
        };
        let distinct: std::collections::BTreeSet<&String> = slot_ids.iter().collect();
        if slot_ids.len() != k
            || distinct.len() != k
            || slot_ids.iter().any(|s| s.trim().is_empty())
        {
            return Err(MantraError::Validation(format!(
                "observation_times.slots must name {k} distinct non-empty slot ids"
            )));
        }
        for (subject, indices) in order.iter().zip(&slots) {
            if indices.len() != k {
                return Err(MantraError::Validation(format!(
                    "subject {subject} has {} ordinary observations but the baseline has {k}; a single-group design needs the same K for every subject",
                    indices.len()
                )));
            }
            for (slot, &index) in indices.iter().enumerate() {
                let time = template.records[index].time;
                if (time - spec.baseline[slot]).abs() > 1e-12 {
                    return Err(MantraError::Validation(format!(
                        "subject {subject} observation {slot} is at {time}, not the declared baseline {}",
                        spec.baseline[slot]
                    )));
                }
            }
        }
        Ok(Self {
            template: template.clone(),
            slots,
            slot_ids,
            max_time: spec.max_time,
        })
    }

    pub fn count(&self) -> usize {
        self.slots.first().map_or(0, Vec::len)
    }

    pub fn subjects(&self) -> usize {
        self.slots.len()
    }

    /// The slots with the per-subject template rows each one rewrites.
    pub fn slot_identities(&self) -> Vec<SlotIdentity> {
        self.slot_ids
            .iter()
            .enumerate()
            .map(|(k, id)| SlotIdentity {
                id: id.clone(),
                lineage: self
                    .slots
                    .iter()
                    .map(|indices| {
                        let record = &self.template.records[indices[k]];
                        SlotLineage {
                            subject: record.subject.0.clone(),
                            source_row: record.source_row,
                        }
                    })
                    .collect(),
            })
            .collect()
    }

    pub fn max_time(&self) -> f64 {
        self.max_time
    }

    /// Rewrites only the selected observation times. Times must be strictly ascending inside
    /// `(0, T_max)`; a moved time may not coincide with any retained record of its subject.
    pub fn materialize(&self, times: &[f64]) -> Result<CanonicalEventDocument> {
        if times.len() != self.count() {
            return Err(MantraError::Validation(format!(
                "schedule has {} times, the design has {} movable observations",
                times.len(),
                self.count()
            )));
        }
        let mut previous = 0.0;
        for &t in times {
            if !t.is_finite() || t <= previous || t >= self.max_time {
                return Err(MantraError::Validation(format!(
                    "schedule times must be finite, strictly ascending and inside (0, {}); got {times:?}",
                    self.max_time
                )));
            }
            previous = t;
        }
        let mut document = self.template.clone();
        for indices in &self.slots {
            for (&index, &t) in indices.iter().zip(times) {
                document.records[index].time = t;
            }
            let subject = &self.template.records[indices[0]].subject;
            for (index, record) in self.template.records.iter().enumerate() {
                if &record.subject == subject
                    && !indices.contains(&index)
                    && times.iter().any(|&t| (t - record.time).abs() < 1e-12)
                {
                    return Err(MantraError::Validation(format!(
                        "a moved observation collides with retained record at time {} of subject {}",
                        record.time, subject.0
                    )));
                }
            }
        }
        Ok(document)
    }
}

/// The D-criterion on a materialized schedule.
pub struct Evaluator<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub materializer: &'a Materializer,
    pub policy: &'a RuntimePolicy,
    pub information: &'a InformationSpec,
    pub singularity: &'a SingularityPolicy,
}

impl Evaluator<'_> {
    pub fn check_supported(spec: &InformationSpec) -> Result<()> {
        if spec.kind != InformationKind::IndividualExpectedFimAtEtaZero {
            return Err(MantraError::Unsupported(format!(
                "sampling-design optimization supports only IndividualExpectedFimAtEtaZero; {:?} has no declared expected-information contract over observation times here",
                spec.kind
            )));
        }
        Ok(())
    }

    /// Fingerprint of the compiled event scenario a schedule materializes into, without solving
    /// the information. `None` when the schedule cannot be materialized or compiled.
    pub fn fingerprint(&self, times: &[f64]) -> Option<String> {
        let document = self.materializer.materialize(times).ok()?;
        let population = compile_event_document(&document).ok()?;
        scenario_fingerprint(&population).ok()
    }

    /// `log det G` (or of `G + ridge I` under an explicit ridge policy) of the schedule's
    /// information, with the full information object. A schedule that cannot be evaluated is a
    /// structured status, never `-inf` and never silently regularized.
    pub fn evaluate(&self, times: &[f64]) -> ScheduleEvaluation {
        let failed = |status, message: String| ScheduleEvaluation {
            times: times.to_vec(),
            status,
            message: Some(message),
            log_det: None,
            fingerprint: None,
            information: None,
            predicted_se: None,
            ridge_applied: None,
        };
        let document = match self.materializer.materialize(times) {
            Ok(document) => document,
            Err(error) => return failed(EvaluationStatus::ComputationFailed, error.to_string()),
        };
        let population = match compile_event_document(&document) {
            Ok(population) => population,
            Err(error) => return failed(EvaluationStatus::ComputationFailed, error.to_string()),
        };
        let fingerprint = scenario_fingerprint(&population).ok();
        let decomposition = match information_decomposition(
            self.information.kind,
            self.plan,
            &population,
            self.policy,
            self.information.step,
        ) {
            Ok(decomposition) => decomposition,
            Err(error) => return failed(EvaluationStatus::ComputationFailed, error.to_string()),
        };
        let information = decomposition.information;
        let (ridge, floor) = match self.singularity {
            SingularityPolicy::NonEvaluable {
                reciprocal_condition_floor,
            } => (None, Some(*reciprocal_condition_floor)),
            SingularityPolicy::Ridge { ridge } => (Some(*ridge), None),
        };
        let mut matrix = information.values.clone();
        if let Some(ridge) = ridge {
            for (i, row) in matrix.iter_mut().enumerate() {
                row[i] += ridge;
            }
        }
        if let Some(floor) = floor {
            let n = matrix.len();
            let dense = DMatrix::from_fn(n, n, |i, j| 0.5 * (matrix[i][j] + matrix[j][i]));
            let eigenvalues = mantra_engine::dense::eigenvalues(&dense)?;
            let (lo, hi) = (eigenvalues[eigenvalues.len() - 1], eigenvalues[0]);
            if !(lo > 0.0 && lo / hi >= floor) {
                return ScheduleEvaluation {
                    times: times.to_vec(),
                    status: EvaluationStatus::NotPositiveDefinite,
                    message: Some(format!(
                        "information matrix is numerically rank deficient: lambda_min/lambda_max = {:e} < floor {floor:e}",
                        lo / hi
                    )),
                    log_det: None,
                    fingerprint,
                    information: Some(information),
                    predicted_se: None,
                    ridge_applied: None,
                };
            }
        }
        match cholesky(&matrix) {
            Ok(factor) => {
                let log_det = 2.0
                    * factor
                        .iter()
                        .enumerate()
                        .map(|(i, r)| math::ln(r[i]))
                        .sum::<f64>();
                let predicted_se =
                    inverse_diagonal(&matrix).map(|d| d.iter().map(|v| v.sqrt()).collect());
                ScheduleEvaluation {
                    times: times.to_vec(),
                    status: EvaluationStatus::Evaluable,
                    message: None,
                    log_det: Some(log_det),
                    fingerprint,
                    information: Some(information),
                    predicted_se,
                    ridge_applied: ridge,
                }
            }
            Err(error) => ScheduleEvaluation {
                times: times.to_vec(),
                status: EvaluationStatus::NotPositiveDefinite,
                message: Some(format!(
                    "information matrix is not positive definite: {error}"
                )),
                log_det: None,
                fingerprint,
                information: Some(information),
                predicted_se: None,
                ridge_applied: ridge,
            },
        }
    }

    pub fn value(&self, times: &[f64]) -> Option<f64> {
        self.evaluate(times).log_det
    }
}

fn inverse_diagonal(matrix: &[Vec<f64>]) -> Option<Vec<f64>> {
    let n = matrix.len();
    let dense = DMatrix::from_fn(n, n, |i, j| matrix[i][j]);
    let inverse = dense.try_inverse()?;
    Some((0..n).map(|i| inverse[(i, i)]).collect())
}

/// Active-boundary diagnostics at `times` from the central-difference gradient at `step`.
pub fn boundary_diagnostics(
    eval: &Evaluator<'_>,
    times: &[f64],
    step: f64,
) -> Option<BoundaryDiagnostics> {
    let max_time = eval.materializer.max_time();
    let k = times.len();
    if k == 0 {
        return None;
    }
    let ids: Vec<String> = eval
        .materializer
        .slot_identities()
        .into_iter()
        .map(|s| s.id)
        .collect();
    let g = fd_gradient(eval, times, step);
    let mut constraints = Vec::with_capacity(k + 1);
    for i in 0..=k {
        let (label, gap, closing) = if i == 0 {
            (
                "lower_bound".to_string(),
                times[0],
                g.as_ref().map(|g| -g[0]),
            )
        } else if i == k {
            (
                "upper_bound".to_string(),
                max_time - times[k - 1],
                g.as_ref().map(|g| g[k - 1]),
            )
        } else {
            (
                format!("spacing:{}..{}", ids[i - 1], ids[i]),
                times[i] - times[i - 1],
                g.as_ref().map(|g| 0.5 * (g[i - 1] - g[i])),
            )
        };
        let fraction = gap / max_time;
        constraints.push(BoundaryConstraint {
            label,
            gap,
            gap_fraction_of_max_time: fraction,
            active: fraction < ACTIVE_GAP_FRACTION,
            closing_derivative: closing,
        });
    }
    let labels = |pressing_only: bool| -> Vec<String> {
        constraints
            .iter()
            .filter(|c| {
                c.active && (!pressing_only || c.closing_derivative.is_some_and(|d| d > 0.0))
            })
            .map(|c| c.label.clone())
            .collect()
    };
    Some(BoundaryDiagnostics {
        active_gap_fraction: ACTIVE_GAP_FRACTION,
        active: labels(false),
        pressing: labels(true),
        constraints,
    })
}

/// The step actually usable at `times`: at most `fraction * T_max`, and at most a quarter of the
/// smallest gap (to `0`, to `T_max`, or between neighbours), so that a central stencil of
/// half-width `2 h` stays ordered.
pub fn safe_step(times: &[f64], max_time: f64, fraction: f64) -> f64 {
    let mut gap = f64::INFINITY;
    let mut previous = 0.0;
    for &t in times {
        gap = gap.min(t - previous);
        previous = t;
    }
    gap = gap.min(max_time - previous);
    (fraction * max_time).min(gap / 4.0)
}

/// Central-difference gradient of the criterion in time. `None` when any stencil point is not
/// evaluable (the criterion is then reported not differentiable there, never smoothed).
pub fn fd_gradient(eval: &Evaluator<'_>, times: &[f64], step: f64) -> Option<Vec<f64>> {
    let mut gradient = Vec::with_capacity(times.len());
    for j in 0..times.len() {
        let mut plus = times.to_vec();
        let mut minus = times.to_vec();
        plus[j] += step;
        minus[j] -= step;
        gradient.push((eval.value(&plus)? - eval.value(&minus)?) / (2.0 * step));
    }
    Some(gradient)
}

#[allow(clippy::needless_range_loop)]
/// Second-difference Hessian model of the criterion in time (symmetric).
pub fn fd_hessian(
    eval: &Evaluator<'_>,
    times: &[f64],
    step: f64,
    center: f64,
) -> Option<Vec<Vec<f64>>> {
    let k = times.len();
    let shifted = |shifts: &[(usize, f64)]| {
        let mut t = times.to_vec();
        for &(j, d) in shifts {
            t[j] += d;
        }
        eval.value(&t)
    };
    let mut hessian = vec![vec![0.0; k]; k];
    for j in 0..k {
        hessian[j][j] =
            (shifted(&[(j, step)])? - 2.0 * center + shifted(&[(j, -step)])?) / (step * step);
        for l in 0..j {
            let value = (shifted(&[(j, step), (l, step)])?
                - shifted(&[(j, step), (l, -step)])?
                - shifted(&[(j, -step), (l, step)])?
                + shifted(&[(j, -step), (l, -step)])?)
                / (4.0 * step * step);
            hessian[j][l] = value;
            hessian[l][j] = value;
        }
    }
    Some(hessian)
}
