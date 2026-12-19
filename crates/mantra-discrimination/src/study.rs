//! The simulate-and-refit reference of a model-discrimination analysis (issue #238): per design,
//! scenario, truth point and replicate, one dataset simulated from the generating model, both
//! candidates fitted to it by their frozen specifications, and the statistic. Thresholds are then
//! resolved per design (an empirical one from the calibration replicates of the scenario it
//! names) and every evaluation replicate is judged. Every failure is an outcome in its place;
//! nothing is redrawn.
//!
//! # Parallel invariance
//!
//! A dataset's streams are keyed by `(seed, "model-discrimination-v1/<phase>", replicate, subject,
//! purpose)`: the calibration and evaluation phases never share a stream, and the key omits the
//! design, the scenario and the truth point, so the cells of a study share random numbers (a
//! design whose subjects are among another's shares those subjects' draws). The simulator and
//! every fitter are bitwise invariant to the thread count, replicates run under
//! `mantra_exec::map_outer` in index order, and the report is built from the outcomes alone, so
//! it is the same at any thread count and whether or not a run was resumed. A precision stop
//! reads whole batches in index order, so where it stops does not depend on the thread count.

use std::collections::BTreeMap;

use mantra_data::replication::replicate_subjects;
use mantra_data::{compile_event_document, CanonicalEventDocument, SegmentedPopulation};
use mantra_exec::Axis;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::dataset::{
    analyse_dataset, status_of, with_values, without_endpoints, DatasetStatus, FitSummary, Pair,
    RawStatus,
};
use crate::decision::{empirical, without_calibration, CalibrationSample, ResolvedRule};
use crate::report::{
    cell, decision_counts, rate, scenario_summaries, Cell, CellInputs, DesignReport,
    DiscriminationReport,
};
use crate::request::{
    DesignSpec, DiscriminationRequest, Generator, ScenarioSpec, Side, ThresholdSpec, TruthPoint,
};

/// The run id every stream of a study is keyed under, before its phase.
pub const STUDY_RUN: &str = "model-discrimination-v1";

pub const COUPLING: &str = "a replicate's streams are keyed by (seed, run and phase, replicate, \
                            subject, purpose): the calibration and the evaluation never share a \
                            stream; designs, scenarios and truth points share their random \
                            numbers, subject by subject";

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Calibration,
    Evaluation,
}

impl Phase {
    pub fn word(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::Evaluation => "evaluation",
        }
    }
}

/// One replicate of one cell. (Not `deny_unknown_fields`: serde cannot combine it with the
/// flattened status; the status itself denies unknown fields.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicateOutcome {
    pub phase: Phase,
    pub design: String,
    pub scenario: String,
    pub point: String,
    pub replicate: usize,
    #[serde(flatten)]
    pub status: DatasetStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a: Option<FitSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<FitSummary>,
}

/// One replicate of one cell as a checkpoint holds it: the fits and their evidence, before any
/// statistic or rule. A checkpoint therefore serves every request over the same fits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredOutcome {
    pub phase: Phase,
    pub design: String,
    pub scenario: String,
    pub point: String,
    pub replicate: usize,
    #[serde(flatten)]
    pub raw: RawStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub a: Option<FitSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<FitSummary>,
}

impl StoredOutcome {
    /// The outcome under `pair`'s request.
    pub fn judged_for(self, pair: &Pair<'_>) -> ReplicateOutcome {
        ReplicateOutcome {
            status: status_of(
                &self.raw,
                self.a.as_ref(),
                self.b.as_ref(),
                pair.request,
                &pair.context,
            ),
            phase: self.phase,
            design: self.design,
            scenario: self.scenario,
            point: self.point,
            replicate: self.replicate,
            a: self.a,
            b: self.b,
        }
    }
}

/// What the stored outcomes of a study are computed from, beside the files read: the two fit
/// specifications, the scenarios, the designs and the seed. The statistic, the rule, the gates
/// and the replicate counts are not part of it.
pub fn fits_identity(request: &DiscriminationRequest) -> Result<String> {
    mantra_project::identity::canonical_sha256(&serde_json::json!({
        "models": request.models,
        "scenarios": request
            .scenarios
            .iter()
            .map(|scenario| serde_json::json!({
                "id": scenario.id,
                "generator": scenario.generator,
                "truths": scenario.points(),
            }))
            .collect::<Vec<_>>(),
        "designs": request.designs(),
        "leave_out_endpoints": request.leave_out_endpoints,
        "seed": request.seed,
    }))
    .map_err(invalid)
}

/// The key of one replicate of one cell.
pub fn outcome_key(
    phase: Phase,
    design: &str,
    scenario: &str,
    point: &str,
    replicate: usize,
) -> String {
    serde_json::json!([phase.word(), design, scenario, point, replicate]).to_string()
}

/// Where outcomes already computed are read from and new ones written to.
pub trait OutcomeStore: Sync {
    fn completed(&self, key: &str) -> Option<StoredOutcome>;
    fn record(&self, outcome: &StoredOutcome) -> Result<()>;
}

/// No checkpoint.
pub struct NoStore;

impl OutcomeStore for NoStore {
    fn completed(&self, _: &str) -> Option<StoredOutcome> {
        None
    }
    fn record(&self, _: &StoredOutcome) -> Result<()> {
        Ok(())
    }
}

/// An NDJSON checkpoint of the inputs a fingerprint names (`mantra_interop::checkpoint`).
pub struct CheckpointFile {
    inner: mantra_interop::checkpoint::Checkpoint<StoredOutcome>,
}

impl CheckpointFile {
    pub fn open(path: &std::path::Path, fingerprint: &str) -> Result<Self> {
        mantra_interop::checkpoint::Checkpoint::open(
            path,
            Some(fingerprint),
            |outcome: &StoredOutcome| {
                outcome_key(
                    outcome.phase,
                    &outcome.design,
                    &outcome.scenario,
                    &outcome.point,
                    outcome.replicate,
                )
            },
        )
        .map(|inner| Self { inner })
    }
}

impl OutcomeStore for CheckpointFile {
    fn completed(&self, key: &str) -> Option<StoredOutcome> {
        self.inner.completed(key)
    }
    fn record(&self, outcome: &StoredOutcome) -> Result<()> {
        self.inner.record(outcome)
    }
}

/// What a study reads.
pub struct StudyInputs<'a> {
    pub a: &'a ModelPackage,
    pub b: &'a ModelPackage,
    /// The external generators, by the path the request names each by.
    pub externals: &'a BTreeMap<String, ModelPackage>,
    /// The events the command was given.
    pub template: &'a CanonicalEventDocument,
    /// The event documents the designs name, by path.
    pub design_events: &'a BTreeMap<String, CanonicalEventDocument>,
    pub request: &'a DiscriminationRequest,
    pub policy: &'a RuntimePolicy,
    pub store: &'a dyn OutcomeStore,
}

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// A design as an event document.
pub fn materialize(
    design: &DesignSpec,
    template: &CanonicalEventDocument,
    design_events: &BTreeMap<String, CanonicalEventDocument>,
) -> Result<CanonicalEventDocument> {
    match design {
        DesignSpec::Template { .. } => Ok(template.clone()),
        DesignSpec::Subjects { subjects, .. } => Ok(replicate_subjects(template, *subjects)?.0),
        DesignSpec::Events { id, events } => design_events.get(events).cloned().ok_or_else(|| {
            invalid(format!(
                "design `{id}`: the events `{events}` were not read"
            ))
        }),
    }
}

/// The generating package of a scenario at a truth point, and which candidate it is.
pub fn truth_package(
    inputs: &StudyInputs<'_>,
    scenario: &ScenarioSpec,
    point: &TruthPoint,
) -> Result<(ModelPackage, Option<Side>)> {
    let (package, side) = match &scenario.generator {
        Generator::A => (inputs.a, Some(Side::A)),
        Generator::B => (inputs.b, Some(Side::B)),
        Generator::External { model } => (
            inputs.externals.get(model).ok_or_else(|| {
                invalid(format!(
                    "scenario `{}`: the generator `{model}` was not read",
                    scenario.id
                ))
            })?,
            None,
        ),
    };
    let package = with_values(package, &point.values).map_err(|error| {
        invalid(format!(
            "scenario `{}`, truth `{}`: {error}",
            scenario.id, point.id
        ))
    })?;
    Ok((package, side))
}

/// One cell as the loop runs it.
struct CellSetting<'a> {
    design: &'a str,
    scenario: &'a str,
    point: &'a str,
    truth: &'a mantra_model::ExecutableModelPlan,
    truth_hash: &'a str,
    document: &'a CanonicalEventDocument,
    population: &'a SegmentedPopulation,
}

fn replicate(
    inputs: &StudyInputs<'_>,
    pair: &Pair<'_>,
    setting: &CellSetting<'_>,
    phase: Phase,
    index: usize,
) -> StoredOutcome {
    let outcome = |raw, a, b| StoredOutcome {
        phase,
        design: setting.design.into(),
        scenario: setting.scenario.into(),
        point: setting.point.into(),
        replicate: index,
        raw,
        a,
        b,
    };
    // Replicate `index` of `index + 1`: the dataset does not depend on how many are requested,
    // so a longer run extends a shorter one's checkpoint.
    let data = match mantra_information::monte_carlo::simulate_keyed_replicate(
        setting.truth,
        setting.truth_hash,
        setting.population,
        &format!("{STUDY_RUN}/{}", phase.word()),
        inputs.request.seed,
        index,
        index + 1,
        inputs.policy,
    ) {
        Ok(data) => data,
        Err(error) => {
            return outcome(
                RawStatus::SimulationFailed {
                    reason: error.to_string(),
                },
                None,
                None,
            )
        }
    };
    let mut document = setting.document.with_population_records(&data);
    let mut data = data;
    if !inputs.request.leave_out_endpoints.is_empty() {
        document = without_endpoints(&document, &inputs.request.leave_out_endpoints);
        data = match compile_event_document(&document) {
            Ok(data) => data,
            Err(error) => {
                return outcome(
                    RawStatus::SimulationFailed {
                        reason: format!("without the left-out endpoints: {error}"),
                    },
                    None,
                    None,
                )
            }
        };
    }
    let analysis = analyse_dataset(pair, &document, &data);
    outcome(analysis.raw, analysis.a, analysis.b)
}

/// Replicates `range` of one cell and phase, in index order: stored ones read back, the others
/// computed and recorded.
fn run_replicates(
    inputs: &StudyInputs<'_>,
    pair: &Pair<'_>,
    setting: &CellSetting<'_>,
    phase: Phase,
    range: std::ops::Range<usize>,
) -> Result<Vec<ReplicateOutcome>> {
    let start = range.start;
    mantra_exec::map_outer(
        Axis::Replicate,
        inputs.policy.num_threads,
        range.len(),
        |offset| -> Result<ReplicateOutcome> {
            let index = start + offset;
            let key = outcome_key(
                phase,
                setting.design,
                setting.scenario,
                setting.point,
                index,
            );
            if let Some(stored) = inputs.store.completed(&key) {
                return Ok(stored.judged_for(pair));
            }
            let outcome = replicate(inputs, pair, setting, phase, index);
            inputs.store.record(&outcome)?;
            Ok(outcome.judged_for(pair))
        },
    )?
    .into_iter()
    .collect()
}

/// The evaluation replicates of one cell: all of them, or batches until every decision rate's
/// interval is as narrow as the stopping rule asks. Returns why it stopped.
fn evaluate_cell(
    inputs: &StudyInputs<'_>,
    pair: &Pair<'_>,
    setting: &CellSetting<'_>,
    rule: &ResolvedRule,
) -> Result<(Vec<ReplicateOutcome>, &'static str)> {
    let request = inputs.request;
    let most = request.replicates.evaluation;
    let Some(stop) = request.replicates.stopping else {
        let outcomes = run_replicates(inputs, pair, setting, Phase::Evaluation, 0..most)?;
        return Ok((outcomes, "count"));
    };
    let mut outcomes = Vec::new();
    while outcomes.len() < most {
        let from = outcomes.len();
        let to = (from + stop.batch).min(most);
        outcomes.extend(run_replicates(
            inputs,
            pair,
            setting,
            Phase::Evaluation,
            from..to,
        )?);
        let run = outcomes.len();
        let narrow = decision_counts(rule, &outcomes).iter().all(|count| {
            rate(*count, run, request.interval_level)
                .interval
                .is_some_and(|interval| {
                    interval.upper - interval.lower <= 2.0 * stop.max_half_width
                })
        });
        if narrow {
            return Ok((outcomes, "precision"));
        }
    }
    Ok((outcomes, "count"))
}

/// The statistic a threshold is calibrated on.
fn calibrated_value(name: &str, outcome: &ReplicateOutcome) -> Option<f64> {
    let statistic = outcome.status.statistic()?;
    if name == "distinguishable_above" {
        statistic.units.as_ref()?.variance_statistic
    } else {
        Some(statistic.value)
    }
}

/// The definition of the statistic in words.
pub fn statistic_definition(request: &DiscriminationRequest) -> String {
    use crate::request::StatisticSpec;
    match &request.statistic {
        StatisticSpec::LikelihoodRatio { restricted, .. } => format!(
            "T = 2 (NLL_A - NLL_B) of the two fits' minimized objectives; model {} is declared \
             restricted, so the likelihood-ratio statistic is {}; larger T is evidence for B",
            restricted.word(),
            match restricted {
                Side::A => "T",
                Side::B => "-T",
            }
        ),
        StatisticSpec::LogScoreDifference {
            standardized: false,
        } => "T = sum over independent units of (l_B,u - l_A,u) = NLL_A - NLL_B, each term the \
              unit's term of its model's objective at that model's fit; larger T is evidence for B"
            .into(),
        StatisticSpec::LogScoreDifference { standardized: true } => {
            "T = sqrt(n) mean(d) / omega, d_u = l_B,u - l_A,u over the n independent units and \
             omega their standard deviation with divisor n (Vuong's standardized form); larger T \
             is evidence for B"
                .into()
        }
        StatisticSpec::AicDifference => {
            "T = AIC_A - AIC_B, AIC = 2 NLL + 2 k; a named policy, not a test; larger T favours B"
                .into()
        }
        StatisticSpec::BicDifference { .. } => {
            "T = BIC_A - BIC_B, BIC = 2 NLL + k ln n; a named policy, not a test; larger T \
             favours B"
                .into()
        }
        StatisticSpec::WeightedEndpointUtility { .. } => {
            "T = sum over endpoints of w_e (D_A,e - D_B,e) + w_shared (S_A - S_B), D the \
             endpoint's conditional data NLL at its model's joint mode and S the shared terms; a \
             composite decision utility, not a likelihood ratio; larger T favours B"
                .into()
        }
        StatisticSpec::MapObjectiveDifference => {
            "T = MAP_A - MAP_B, each the minimized -log L~(D | psi) - log pi(psi) of its model \
             fitted under its own declared population prior; a difference of unnormalized log \
             posterior densities at two modes, never a likelihood ratio or a Bayes factor; \
             larger T favours B"
                .into()
        }
    }
}

pub const RULE: &str = "A is rejected where T exceeds reject_a_above and B where T lies below \
                        reject_b_below; the decision is prefer_b where only A is rejected, \
                        prefer_a where only B is, and indeterminate where neither or both are, \
                        where the pair is not distinguishable, where an endpoint constraint is \
                        broken, or where a nominal threshold's regularity check fails";

/// The report's head: the two models, the statistic and the provenance.
pub fn report_head(
    pair: &Pair<'_>,
    request: &DiscriminationRequest,
) -> Result<DiscriminationReport> {
    let model = |side: Side| -> Result<crate::report::ModelSummary> {
        let index = usize::from(side == Side::B);
        Ok(crate::report::ModelSummary {
            label: request.models.of(side).label.clone(),
            model_hash: pair.packages[index].package_hash()?,
            coordinates: pair.context.coordinates[index],
        })
    };
    let degrees_of_freedom = match &request.statistic {
        crate::request::StatisticSpec::LikelihoodRatio { restricted, .. } => Some(
            pair.context
                .degrees_of_freedom(*restricted)
                .map_err(invalid)?,
        ),
        _ => None,
    };
    Ok(DiscriminationReport {
        schema_version: crate::report::MODEL_DISCRIMINATION_REPORT_SCHEMA.into(),
        a: model(Side::A)?,
        b: model(Side::B)?,
        statistic: crate::report::StatisticDeclaration {
            kind: request.statistic.word().into(),
            definition: statistic_definition(request),
            degrees_of_freedom,
        },
        rule: RULE.into(),
        observed: None,
        designs: Vec::new(),
        provenance: crate::report::Provenance {
            seed: request.seed,
            request_digest: mantra_project::identity::canonical_sha256(request).map_err(invalid)?,
            interval_level: request.interval_level,
            coupling: COUPLING.into(),
        },
        notes: Vec::new(),
    })
}

/// The thresholds that need no calibration, and `None` in the place of each empirical one.
pub fn fixed_thresholds(
    pair: &Pair<'_>,
    request: &DiscriminationRequest,
) -> Result<Vec<(&'static str, Option<crate::decision::ResolvedThreshold>)>> {
    request
        .decision
        .thresholds()
        .into_iter()
        .map(|(name, spec)| {
            without_calibration(name, spec, &request.statistic, &pair.context)
                .map(|resolved| (name, resolved))
                .map_err(invalid)
        })
        .collect()
}

/// The rule from its thresholds in declaration order.
pub fn rule_of(
    request: &DiscriminationRequest,
    mut thresholds: Vec<crate::decision::ResolvedThreshold>,
) -> ResolvedRule {
    let distinguishable = (thresholds.len() == 3).then(|| thresholds.remove(2));
    let below = thresholds.remove(1);
    let above = thresholds.remove(0);
    ResolvedRule::new(&request.decision, above, below, distinguishable)
}

/// Runs the study.
pub fn run_study(inputs: &StudyInputs<'_>) -> Result<DiscriminationReport> {
    let request = inputs.request;
    request.validate_for_study()?;
    let pair = Pair::new(inputs.a, inputs.b, request, inputs.policy)?;
    let mut report = report_head(&pair, request)?;
    let calibrated = request.calibration_scenarios();
    let weights: BTreeMap<(String, String), f64> = request
        .scenarios
        .iter()
        .flat_map(|scenario| {
            scenario.points().into_iter().map(|point| {
                (
                    (scenario.id.clone(), point.id.clone()),
                    point.weight.unwrap_or(1.0),
                )
            })
        })
        .collect();
    for design in request.designs() {
        let document = materialize(&design, inputs.template, inputs.design_events)?;
        let population = compile_event_document(&document)?;
        let counts = mantra_project::comparison::event_counts(&document);
        // Every cell's truth, compiled against this design once.
        struct Truth {
            scenario: usize,
            point: TruthPoint,
            side: Option<Side>,
            plan: mantra_model::ExecutableModelPlan,
            hash: String,
            values: BTreeMap<String, f64>,
        }
        let mut truths = Vec::new();
        for (index, scenario) in request.scenarios.iter().enumerate() {
            for point in scenario.points() {
                let (package, side) = truth_package(inputs, scenario, &point)?;
                let plan = mantra_fit::compile_with_held(&package, None, &population)?;
                truths.push(Truth {
                    scenario: index,
                    side,
                    hash: package.package_hash()?,
                    values: package
                        .scientific_model
                        .parameters
                        .iter()
                        .map(|parameter| (parameter.id.0.clone(), parameter.value))
                        .collect(),
                    plan,
                    point,
                });
            }
        }
        fn setting<'s>(
            design: &'s DesignSpec,
            request: &'s DiscriminationRequest,
            truth: &'s Truth,
            document: &'s CanonicalEventDocument,
            population: &'s SegmentedPopulation,
        ) -> CellSetting<'s> {
            CellSetting {
                design: design.id(),
                scenario: &request.scenarios[truth.scenario].id,
                point: &truth.point.id,
                truth: &truth.plan,
                truth_hash: &truth.hash,
                document,
                population,
            }
        }
        let setting = |truth| setting(&design, request, truth, &document, &population);
        // The calibration replicates of every scenario an empirical threshold names.
        let mut calibration: BTreeMap<(String, String), Vec<ReplicateOutcome>> = BTreeMap::new();
        for truth in &truths {
            let scenario = &request.scenarios[truth.scenario];
            if !calibrated.contains(&scenario.id) {
                continue;
            }
            let n = request.replicates.calibration;
            let outcomes =
                run_replicates(inputs, &pair, &setting(truth), Phase::Calibration, 0..n)?;
            calibration.insert((scenario.id.clone(), truth.point.id.clone()), outcomes);
        }
        let mut thresholds = Vec::new();
        for ((name, resolved), (_, spec)) in fixed_thresholds(&pair, request)?
            .into_iter()
            .zip(request.decision.thresholds())
        {
            thresholds.push(match (resolved, spec) {
                (Some(resolved), _) => resolved,
                (
                    None,
                    ThresholdSpec::Empirical {
                        scenario,
                        level,
                        composite,
                    },
                ) => {
                    let samples: Vec<CalibrationSample> = truths
                        .iter()
                        .filter(|truth| &request.scenarios[truth.scenario].id == scenario)
                        .map(|truth| {
                            let outcomes =
                                &calibration[&(scenario.clone(), truth.point.id.clone())];
                            CalibrationSample {
                                point: truth.point.id.clone(),
                                weight: truth.point.weight.unwrap_or(1.0),
                                requested: outcomes.len(),
                                values: outcomes
                                    .iter()
                                    .filter_map(|outcome| calibrated_value(name, outcome))
                                    .collect(),
                            }
                        })
                        .collect();
                    empirical(
                        name,
                        scenario,
                        *level,
                        *composite,
                        &samples,
                        request.interval_level,
                    )
                }
                (None, _) => unreachable!("only an empirical threshold needs calibration"),
            });
        }
        let rule = rule_of(request, thresholds.clone());
        let mut cells: Vec<Cell> = Vec::new();
        for truth in &truths {
            let scenario = &request.scenarios[truth.scenario];
            let (outcomes, stopped_by) = evaluate_cell(inputs, &pair, &setting(truth), &rule)?;
            cells.push(cell(&CellInputs {
                scenario: &scenario.id,
                point: &truth.point.id,
                generator: scenario.generator.word(),
                generating_side: truth.side,
                truth: &truth.values,
                hypothesis: scenario.hypothesis,
                requested: request.replicates.evaluation,
                stopped_by,
                outcomes: &outcomes,
                rule: &rule,
                gates: &request.gates,
                level: request.interval_level,
            }));
        }
        report.designs.push(DesignReport {
            design: design.id().into(),
            subjects: counts.subjects.len(),
            informative_records: counts.observed + counts.censored + counts.aggregate,
            thresholds,
            scenarios: scenario_summaries(&cells, &weights),
            cells,
        });
    }
    left_out_note(&pair, &mut report);
    if request
        .scenarios
        .iter()
        .any(|scenario| matches!(scenario.generator, Generator::External { .. }))
    {
        report.notes.push(
            "a scenario generated by neither candidate reports which candidate the procedure \
             selects under the declared statistic, never the recovery of a true model"
                .into(),
        );
    }
    Ok(report)
}

/// Says which endpoints were left out and which parameters that held.
pub fn left_out_note(pair: &Pair<'_>, report: &mut DiscriminationReport) {
    let left_out = &pair.request.leave_out_endpoints;
    if left_out.is_empty() {
        return;
    }
    report.notes.push(format!(
        "the records of {} were removed from every dataset before the fits; held at the \
         packages' values for it: model a {}; model b {}",
        left_out.join(", "),
        list(&pair.held_for_left_out[0]),
        list(&pair.held_for_left_out[1]),
    ));
}

fn list(ids: &[String]) -> String {
    if ids.is_empty() {
        "nothing".into()
    } else {
        ids.join(", ")
    }
}

/// Every threshold of the rule outside a study: the ones that need no calibration, and each
/// empirical one from `calibrated`, one design of a study report of the same request. An
/// empirical threshold with nothing to read it from has no value, and says so.
pub fn thresholds_with(
    pair: &Pair<'_>,
    request: &DiscriminationRequest,
    head: &DiscriminationReport,
    calibrated: Option<(&DiscriminationReport, &str)>,
) -> Result<Vec<crate::decision::ResolvedThreshold>> {
    let from_study = match calibrated {
        Some((study, design)) => {
            if study.provenance.request_digest != head.provenance.request_digest {
                return Err(invalid(
                    "the calibrating report was computed for another request",
                ));
            }
            Some(
                study
                    .designs
                    .iter()
                    .find(|found| found.design == design)
                    .ok_or_else(|| {
                        invalid(format!("the calibrating report has no design `{design}`"))
                    })?,
            )
        }
        None => None,
    };
    Ok(fixed_thresholds(pair, request)?
        .into_iter()
        .map(|(name, resolved)| {
            resolved
                .or_else(|| {
                    from_study?
                        .thresholds
                        .iter()
                        .find(|threshold| threshold.name == name)
                        .cloned()
                })
                .unwrap_or_else(|| {
                    let mut missing = crate::decision::ResolvedThreshold::bare(name, "empirical");
                    missing.note = Some(
                        "an empirical threshold is calibrated by a study; none was supplied".into(),
                    );
                    missing
                })
        })
        .collect())
}

/// The evaluation replicates `range` of one cell, read from the store or computed and recorded:
/// the same keyed replicates a study of the request runs.
#[allow(clippy::too_many_arguments)]
pub fn evaluation_outcomes(
    inputs: &StudyInputs<'_>,
    pair: &Pair<'_>,
    design: &DesignSpec,
    document: &CanonicalEventDocument,
    population: &SegmentedPopulation,
    scenario: &ScenarioSpec,
    point: &TruthPoint,
    range: std::ops::Range<usize>,
) -> Result<Vec<ReplicateOutcome>> {
    let (package, _) = truth_package(inputs, scenario, point)?;
    let truth = mantra_fit::compile_with_held(&package, None, population)?;
    let hash = package.package_hash()?;
    run_replicates(
        inputs,
        pair,
        &CellSetting {
            design: design.id(),
            scenario: &scenario.id,
            point: &point.id,
            truth: &truth,
            truth_hash: &hash,
            document,
            population,
        },
        Phase::Evaluation,
        range,
    )
}
