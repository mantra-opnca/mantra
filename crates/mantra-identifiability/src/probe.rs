//! The bounded alternative-solution probe (issue #61, stage 2).
//!
//! A full-rank local screen cannot see a second, separated solution: a flip-flop pair is locally
//! regular at each solution. The probe therefore compares the *observable prediction map* induced
//! by the same event design. For a reference `phi_0` it minimizes the RMS standardized discrepancy
//!
//! `D(phi) = sqrt( mean_r ((P_r(phi) - P_r(phi_0)) / s_r)^2 )`,
//!
//! over the design's observation-class records, where `s_r` is the endpoint's declared residual SD
//! at the reference prediction, from seeded Sobol' starts that are at least `min_separation` from
//! the reference. Converged points are clustered, each cluster is re-evaluated on a dense time grid
//! the search never saw, and the straight chart segment back to the reference is checked so a
//! discrete alternative is told apart from a continuous null valley. It is numerical evidence for
//! the alternatives it finds and says nothing about ones it did not.

use std::collections::BTreeMap;

use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::{simulate_subject_predictions, PredictionRecordState};
use mantra_explore::{least_squares, minimize, MinimizeResult, MinimizeSettings, ScrambledSobol};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::report::{
    AlternativeCandidate, AmbiguityProbeReport, CandidateKind, NamedValue, StartOutcome,
    StartOutcomeKind,
};
use crate::request::{AmbiguityProbeSpec, ProbeSolver};

const GRADIENT_TOLERANCE: f64 = 1e-11;
const FINITE_DIFFERENCE_STEP: f64 = 1e-6;
/// The residual Jacobian is a forward difference, so its step is smaller than the central one.
const RESIDUAL_FINITE_DIFFERENCE_STEP: f64 = 1e-7;
/// Samples along the segment from the anchor to a candidate.
const SEGMENT_SAMPLES: usize = 33;
/// A start that stops outside the equivalence region without meeting `GRADIENT_TOLERANCE` is a
/// stationary non-equivalent point (a local minimum of the discrepancy) when its max-norm gradient
/// is at most this times `max(1, D^2)`. The strict tolerance is below the finite-difference noise
/// of a non-zero-residual minimum, so without this such a start would be counted as an
/// iteration-limited stall. A calibration choice, reported per start.
const STATIONARY_GRADIENT: f64 = 1e-6;
/// A converged start is "at the reference" when it lands within this fraction of `min_separation`.
const COLLAPSE_FRACTION: f64 = 0.5;

/// One representative subject per distinct event stream, with its multiplicity.
struct Design {
    subjects: Vec<(SubjectEvents, usize)>,
}

fn design_key(subject: &SubjectEvents) -> Result<String> {
    let mut stripped: Vec<serde_json::Value> = Vec::with_capacity(subject.events.len());
    for record in &subject.events {
        let mut value =
            serde_json::to_value(record).map_err(|e| MantraError::Serialization(e.to_string()))?;
        if let Some(object) = value.as_object_mut() {
            object.remove("subject");
            object.remove("source_row");
            if matches!(
                object.get("kind").and_then(|k| k.as_str()),
                Some("observation" | "excluded_observation")
            ) {
                object.remove("value");
            }
        }
        stripped.push(value);
    }
    serde_json::to_string(&stripped).map_err(|e| MantraError::Serialization(e.to_string()))
}

impl Design {
    fn from_population(population: &SegmentedPopulation) -> Result<Self> {
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        let mut subjects: Vec<(SubjectEvents, usize)> = Vec::new();
        for subject in &population.subjects {
            let key = design_key(subject)?;
            match seen.get(&key) {
                Some(&index) => subjects[index].1 += 1,
                None => {
                    seen.insert(key, subjects.len());
                    subjects.push((subject.clone(), 1));
                }
            }
        }
        Ok(Self { subjects })
    }

    /// The same design plus `points` extra observation-class records per distinct endpoint per
    /// representative subject, spread over the observed window at times that coincide with no
    /// existing event.
    fn densified(&self, points: usize) -> Design {
        let subjects = self
            .subjects
            .iter()
            .map(|(subject, weight)| {
                let mut events = subject.events.clone();
                let times: Vec<f64> = subject
                    .events
                    .iter()
                    .filter(|r| matches!(r.event, EventKind::Observation { .. }))
                    .map(|r| r.time)
                    .collect();
                let (Some(&first), Some(&last)) = (
                    times.iter().min_by(|a, b| a.total_cmp(b)),
                    times.iter().max_by(|a, b| a.total_cmp(b)),
                ) else {
                    return (subject.clone(), *weight);
                };
                let mut endpoints: Vec<Option<mantra_types::SemanticId>> = subject
                    .events
                    .iter()
                    .filter(|r| matches!(r.event, EventKind::Observation { .. }))
                    .map(|r| r.endpoint.clone())
                    .collect();
                endpoints.sort();
                endpoints.dedup();
                let next_row = subject
                    .events
                    .iter()
                    .map(|r| r.source_row)
                    .max()
                    .unwrap_or(0)
                    + 1;
                let mut row = next_row;
                for endpoint in &endpoints {
                    for k in 0..points {
                        // an irrational-ish stride avoids landing on dose or sampling times
                        let fraction = (k as f64 + 0.37) / points as f64;
                        let time = first + (last - first) * fraction;
                        if subject.events.iter().any(|r| (r.time - time).abs() < 1e-9) {
                            continue;
                        }
                        events.push(EventRecord {
                            record_values: Default::default(),
                            nominal_time: None,
                            subject: subject.subject.clone(),
                            time,
                            order: None,
                            source_row: row,
                            endpoint: endpoint.clone(),
                            event: EventKind::Observation { value: 0.0 },
                        });
                        row += 1;
                    }
                }
                events.sort_by(mantra_data::execution_order);
                (
                    SubjectEvents {
                        subject: subject.subject.clone(),
                        events,
                    },
                    *weight,
                )
            })
            .collect();
        Design { subjects }
    }
}

/// Predictions at every observation-class record, in a fixed order, at the zero random effect.
fn prediction_map(
    plan: &ExecutableModelPlan,
    design: &Design,
    policy: &RuntimePolicy,
) -> Result<Vec<(f64, usize, usize, f64)>> {
    let zero = vec![0.0; plan.eta_dimension()];
    let mut out = Vec::new();
    for (subject, weight) in &design.subjects {
        for p in simulate_subject_predictions(plan, subject, &zero, policy.generic_ode_solver)? {
            if matches!(
                p.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            ) {
                // The declared residual variance at the record, read with its own data (its time
                // and clocks, which a declared Fisher weight may read; issue #303).
                let variance = plan
                    .endpoint_residual(p.endpoint)
                    .variance_for_record(p.prediction, &p.likelihood_record());
                out.push((p.prediction, p.endpoint, *weight, variance));
            }
        }
    }
    Ok(out)
}

struct Reference {
    predictions: Vec<(f64, usize, usize, f64)>,
    /// Declared residual SD at the reference prediction, per record.
    scale: Vec<f64>,
}

fn reference_of(
    plan: &ExecutableModelPlan,
    design: &Design,
    policy: &RuntimePolicy,
) -> Result<Reference> {
    let predictions = prediction_map(plan, design, policy)?;
    let mut scale = Vec::with_capacity(predictions.len());
    for &(prediction, _, row, variance) in &predictions {
        if !variance.is_finite() || variance <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "zero_residual_variance: the declared residual variance at the reference \
                 prediction {prediction} of design record {row:?} is {variance}; the standardized \
                 discrepancy is undefined there (issue #312)"
            )));
        }
        scale.push(variance.sqrt());
    }
    if predictions.is_empty() {
        return Err(MantraError::Validation(
            "the design has no observation-class records to compare predictions on".into(),
        ));
    }
    Ok(Reference { predictions, scale })
}

/// `(z_r, weight_r)` per observation-class record: the standardized prediction difference of the
/// plan at `coordinates` from the reference, and the multiplicity of the record's design.
fn standardized_differences(
    plan: &ExecutableModelPlan,
    design: &Design,
    reference: &Reference,
    coordinates: &[f64],
    policy: &RuntimePolicy,
) -> Result<Vec<(f64, f64)>> {
    let candidate = plan.with_free_fixed_coordinates(coordinates)?;
    let predictions = prediction_map(&candidate, design, policy)?;
    if predictions.len() != reference.predictions.len() {
        return Err(MantraError::Numerical(
            "candidate and reference prediction maps differ in length".into(),
        ));
    }
    predictions
        .iter()
        .zip(reference.predictions.iter().zip(&reference.scale))
        .map(|((p, _, weight, _), ((p0, _, _, _), scale))| {
            let z = (p - p0) / scale;
            if !z.is_finite() {
                return Err(MantraError::Numerical(
                    "non-finite prediction while comparing observable maps".into(),
                ));
            }
            Ok((z, *weight as f64))
        })
        .collect()
}

/// `(rms, max)` standardized discrepancy of the plan at `coordinates` from the reference.
fn discrepancy(
    plan: &ExecutableModelPlan,
    design: &Design,
    reference: &Reference,
    coordinates: &[f64],
    policy: &RuntimePolicy,
) -> Result<(f64, f64)> {
    let mut sum = 0.0;
    let mut weight_total = 0.0;
    let mut largest = 0.0_f64;
    for (z, weight) in standardized_differences(plan, design, reference, coordinates, policy)? {
        sum += weight * z * z;
        weight_total += weight;
        largest = largest.max(z.abs());
    }
    Ok(((sum / weight_total).sqrt(), largest))
}

/// The residual vector `sqrt(w_r / W) z_r` whose sum of squares is exactly `D^2` (the squared RMS
/// standardized discrepancy [`discrepancy`] reports), for the Levenberg-Marquardt inner solver.
fn residual_vector(
    plan: &ExecutableModelPlan,
    design: &Design,
    reference: &Reference,
    coordinates: &[f64],
    policy: &RuntimePolicy,
) -> Result<Vec<f64>> {
    let differences = standardized_differences(plan, design, reference, coordinates, policy)?;
    let weight_total: f64 = differences.iter().map(|(_, w)| w).sum();
    Ok(differences
        .iter()
        .map(|(z, w)| (w / weight_total).sqrt() * z)
        .collect())
}

fn max_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

struct Cluster {
    coordinates: Vec<f64>,
    discrepancy: f64,
    count: usize,
    at_boundary: bool,
}

pub fn run_probe(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    spec: &AmbiguityProbeSpec,
    policy: &RuntimePolicy,
) -> Result<AmbiguityProbeReport> {
    if plan.occasion_block.is_some() || !plan.group_chain.is_empty() {
        return Err(MantraError::Unsupported(
            "the alternative-solution probe compares eta-zero predictions of an eta-only plan; \
             occasion- and group-aware plans are not supported"
                .into(),
        ));
    }
    if plan.eta_dimension() == 0 && !plan.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(
            "the alternative-solution probe does not support lumped-eta IOV plans".into(),
        ));
    }
    let labels = plan.free_fixed_coordinate_labels();
    let anchor = plan.free_fixed_coordinates();
    let n = anchor.len();
    let design = Design::from_population(population)?;
    let reference = reference_of(plan, &design, policy)?;

    let bounds: Vec<(f64, f64)> = anchor
        .iter()
        .map(|c| (c - spec.chart_radius, c + spec.chart_radius))
        .collect();
    let free = vec![true; n];
    let settings = MinimizeSettings {
        max_iterations: spec.max_iterations,
        gradient_tolerance: GRADIENT_TOLERANCE,
        finite_difference_step: FINITE_DIFFERENCE_STEP,
    };
    let objective = |x: &[f64]| -> std::result::Result<f64, String> {
        discrepancy(plan, &design, &reference, x, policy)
            .map(|(rms, _)| rms * rms)
            .map_err(|e| e.to_string())
    };
    let residuals = |x: &[f64]| -> std::result::Result<Vec<f64>, String> {
        residual_vector(plan, &design, &reference, x, policy).map_err(|e| e.to_string())
    };
    let residual_settings = MinimizeSettings {
        finite_difference_step: RESIDUAL_FINITE_DIFFERENCE_STEP,
        ..settings
    };
    let solve = |start: &[f64]| -> std::result::Result<MinimizeResult, String> {
        match spec.inner_solver {
            ProbeSolver::Bfgs => minimize(&objective, start, &free, &bounds, &settings),
            ProbeSolver::LevenbergMarquardt => {
                least_squares(&residuals, start, &bounds, &residual_settings)
            }
        }
    };

    let sobol = ScrambledSobol::new(n, spec.seed, 0, true).map_err(MantraError::Validation)?;
    let mut report = AmbiguityProbeReport {
        reference: named(&labels, &anchor),
        starts_requested: spec.starts,
        starts_too_close: 0,
        starts_run: 0,
        converged_to_reference: 0,
        converged_elsewhere_not_equivalent: 0,
        stationary_non_equivalent: 0,
        not_converged: 0,
        failed: 0,
        not_converged_by_reason: BTreeMap::new(),
        solver: spec.inner_solver,
        starts: Vec::new(),
        candidates: Vec::new(),
        discrepancy_tolerance: spec.discrepancy_tolerance,
        interpretation: String::new(),
    };

    let mut clusters: Vec<Cluster> = Vec::new();
    let mut index = 0u64;
    let mut drawn = 0usize;
    // Rejected (too close) draws still consume Sobol' indices, so the sequence is the same
    // whatever `min_separation` is, but they are counted instead of silently skipped.
    while drawn < spec.starts {
        let sobol_index = index;
        let u = sobol.point(index);
        index += 1;
        drawn += 1;
        let start: Vec<f64> = u
            .iter()
            .zip(&bounds)
            .map(|(u, (lo, hi))| lo + (hi - lo) * u)
            .collect();
        let mut record = |outcome: StartOutcomeKind, result: Option<&MinimizeResult>| {
            report.starts.push(StartOutcome {
                sobol_index,
                outcome,
                stall_reason: result.and_then(|r| r.stall).map(|s| s.label().to_string()),
                final_rms: result.map(|r| r.value.max(0.0).sqrt()),
                final_gradient_max_norm: result.map(|r| r.gradient_max_norm),
                iterations: result.map(|r| r.iterations),
                evaluations: result.map(|r| r.evaluations),
            });
        };
        if max_distance(&start, &anchor) < spec.min_separation {
            report.starts_too_close += 1;
            record(StartOutcomeKind::TooClose, None);
            continue;
        }
        report.starts_run += 1;
        let result = match solve(&start) {
            Ok(result) => result,
            Err(_) => {
                report.failed += 1;
                record(StartOutcomeKind::Failed, None);
                continue;
            }
        };
        let rms = result.value.max(0.0).sqrt();
        // A start that stalls inside the equivalence region (the objective is ~1e-20 there, below
        // what a gradient tolerance can resolve) has met the criterion the probe is looking for;
        // only a stall outside it is a non-converged start.
        if !result.converged
            && rms > spec.discrepancy_tolerance
            && result.gradient_max_norm <= STATIONARY_GRADIENT * result.value.max(1.0)
        {
            report.stationary_non_equivalent += 1;
            record(StartOutcomeKind::StationaryNonEquivalent, Some(&result));
            continue;
        }
        if !result.converged && rms > spec.discrepancy_tolerance {
            report.not_converged += 1;
            let reason = result.stall.map_or("unknown", |s| s.label());
            *report
                .not_converged_by_reason
                .entry(reason.to_string())
                .or_insert(0) += 1;
            record(StartOutcomeKind::NotConverged, Some(&result));
            continue;
        }
        let distance = max_distance(&result.x, &anchor);
        if distance < COLLAPSE_FRACTION * spec.min_separation {
            report.converged_to_reference += 1;
            record(StartOutcomeKind::ConvergedToReference, Some(&result));
            continue;
        }
        if rms > spec.discrepancy_tolerance {
            report.converged_elsewhere_not_equivalent += 1;
            record(StartOutcomeKind::ConvergedNonEquivalent, Some(&result));
            continue;
        }
        record(StartOutcomeKind::EquivalentAlternative, Some(&result));
        let at_boundary = result
            .x
            .iter()
            .zip(&bounds)
            .any(|(x, (lo, hi))| (x - lo).abs() < 1e-8 || (hi - x).abs() < 1e-8);
        match clusters
            .iter_mut()
            .find(|c| max_distance(&c.coordinates, &result.x) <= spec.cluster_radius)
        {
            Some(cluster) => {
                cluster.count += 1;
                if rms < cluster.discrepancy {
                    cluster.coordinates = result.x.clone();
                    cluster.discrepancy = rms;
                    cluster.at_boundary = at_boundary;
                }
            }
            None => clusters.push(Cluster {
                coordinates: result.x.clone(),
                discrepancy: rms,
                count: 1,
                at_boundary,
            }),
        }
    }

    // Verification: an independent dense grid, and the segment back to the reference.
    let dense = design.densified(spec.verification_points);
    let dense_reference = reference_of(plan, &dense, policy)?;
    for cluster in clusters {
        let (design_rms, _) = discrepancy(plan, &design, &reference, &cluster.coordinates, policy)?;
        let (_, dense_max) =
            discrepancy(plan, &dense, &dense_reference, &cluster.coordinates, policy)?;
        let mut barrier = 0.0_f64;
        for k in 1..SEGMENT_SAMPLES {
            let t = k as f64 / SEGMENT_SAMPLES as f64;
            let point: Vec<f64> = anchor
                .iter()
                .zip(&cluster.coordinates)
                .map(|(a, c)| a + t * (c - a))
                .collect();
            let (rms, _) = discrepancy(plan, &design, &reference, &point, policy)?;
            barrier = barrier.max(rms);
        }
        let kind = if design_rms <= spec.discrepancy_tolerance
            && barrier > spec.barrier_ratio * spec.discrepancy_tolerance
        {
            CandidateKind::SeparatedAlternative
        } else {
            CandidateKind::ConnectedContinuum
        };
        let candidate_plan = plan.with_free_fixed_coordinates(&cluster.coordinates)?;
        report.candidates.push(AlternativeCandidate {
            kind,
            coordinate_labels: labels.clone(),
            coordinates: cluster.coordinates.clone(),
            natural_values: candidate_plan
                .fixed_parameter_values()
                .into_iter()
                .map(|(name, value)| NamedValue { name, value })
                .collect(),
            separation: max_distance(&cluster.coordinates, &anchor),
            design_discrepancy: design_rms,
            dense_max_discrepancy: dense_max,
            segment_barrier: barrier,
            starts_converging_here: cluster.count,
            at_search_box_boundary: cluster.at_boundary,
        });
    }
    report.candidates.sort_by(|a, b| {
        a.separation
            .total_cmp(&b.separation)
            .then(a.design_discrepancy.total_cmp(&b.design_discrepancy))
    });
    report.interpretation = interpretation(&report, spec);
    Ok(report)
}

fn named(labels: &[String], values: &[f64]) -> Vec<NamedValue> {
    labels
        .iter()
        .zip(values)
        .map(|(name, value)| NamedValue {
            name: name.clone(),
            value: *value,
        })
        .collect()
}

fn interpretation(report: &AmbiguityProbeReport, spec: &AmbiguityProbeSpec) -> String {
    let separated = report
        .candidates
        .iter()
        .filter(|c| c.kind == CandidateKind::SeparatedAlternative)
        .count();
    let connected = report.candidates.len() - separated;
    format!(
        "{} of {} requested starts were run ({} too close to the reference) with the {} inner \
         solver; {} converged back to the reference, {} converged to a non-equivalent point, {} \
         stopped at a stationary non-equivalent point, {} did not converge, {} failed. \
         {separated} separated alternative(s) and {connected} connected continuum candidate(s) \
         were found within an RMS discrepancy of {} residual SD. A found alternative is numerical \
         evidence; the absence of one is not evidence that none exists outside the search box \
         (+/- {} in chart units) or among the starts that were run.",
        report.starts_run,
        report.starts_requested,
        report.starts_too_close,
        match spec.inner_solver {
            ProbeSolver::Bfgs => "bfgs",
            ProbeSolver::LevenbergMarquardt => "levenberg_marquardt",
        },
        report.converged_to_reference,
        report.converged_elsewhere_not_equivalent,
        report.stationary_non_equivalent,
        report.not_converged,
        report.failed,
        spec.discrepancy_tolerance,
        spec.chart_radius
    )
}
