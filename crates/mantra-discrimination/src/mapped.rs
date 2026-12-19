//! Mapped power (issue #238, Stage 3; after Vong, Bergstrand, Nyberg and Karlsson's Monte Carlo
//! mapped power): per design, scenario and truth point, one large dataset simulated from the
//! generator, both models fitted to it once, and the units' paired terms resampled at the
//! design's size. An accelerator, never the reference: no model is refitted at the design's
//! size, so what it resamples is the statistic at the large fits' estimates.
//!
//! What it does not do is refused by name, per cell: a null scenario (the null law of a
//! statistic comes from refitting, which this does not do), a unit that is not the subject (the
//! large dataset replicates the design's subjects, never its groups), an objective that is not
//! additive over the units, and a statistic that reads endpoint terms.
//!
//! # Parallel invariance
//!
//! The large dataset's streams are keyed under `model-discrimination-v1/mapped`, and each
//! resample's draws by `(seed, that run, resample, pool, "units")`. The fits are bitwise
//! thread-invariant and the resampling runs in index order, so the report is the same at any
//! thread count.

use std::collections::BTreeMap;

use mantra_data::replication::replicate_subjects;
use mantra_data::{compile_event_document, CanonicalEventDocument};
use mantra_engine::rng::KeyedRng;
use mantra_model::{ModelPackage, RuntimePolicy};
use mantra_project::comparison::paired_units;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::dataset::{analyse_dataset, DatasetStatus, FitSummary, Pair};
use crate::decision::{ResolvedRule, ResolvedThreshold};
use crate::report::{DiscriminationReport, ModelSummary, Provenance, StatisticDeclaration};
use crate::request::{Decision, DiscriminationRequest, Role, Side, StatisticSpec};
use crate::statistic::{statistic, Evidence, UnitSummary};
use crate::study::{self, STUDY_RUN};

pub const MAPPED_REPORT_SCHEMA: &str = "mantra.model-discrimination-mapped-report/v1alpha1";

/// How a mapped analysis spends its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappedSpec {
    /// Units of the large dataset, at least; rounded up to whole copies of the design.
    #[serde(default = "default_units")]
    pub units: usize,
    /// Resamples of the whole pool, and of each sub-pool.
    #[serde(default = "default_resamples")]
    pub resamples: usize,
    /// Disjoint sub-pools the large dataset is split into to read the error of its finite size.
    #[serde(default = "default_pools")]
    pub pools: usize,
}

fn default_units() -> usize {
    1000
}
fn default_resamples() -> usize {
    10_000
}
fn default_pools() -> usize {
    5
}

impl Default for MappedSpec {
    fn default() -> Self {
        Self {
            units: default_units(),
            resamples: default_resamples(),
            pools: default_pools(),
        }
    }
}

/// One decision's rate over the resamples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappedRate {
    pub rate: f64,
    /// The standard error from the large dataset's finite size: the standard deviation of the
    /// sub-pools' rates over the square root of their number. Absent with fewer than two
    /// sub-pools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool_standard_error: Option<f64>,
    /// The binomial standard error of the resampling alone, which the pool's does not include.
    pub resampling_standard_error: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappedRates {
    pub prefer_a: MappedRate,
    pub prefer_b: MappedRate,
    pub indeterminate: MappedRate,
}

/// The large dataset's two fits and what their units say.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LargeFit {
    pub units: usize,
    /// Copies of each of the design's subjects in the pool.
    pub copies: usize,
    pub a: FitSummary,
    pub b: FitSummary,
    /// The mean and standard deviation (divisor `n`) of `l_B,u - l_A,u` over the pool: each
    /// model's fit here is its pseudo-true value under the generator, so the mean estimates the
    /// expected per-unit log-score gap.
    pub mean_difference: f64,
    pub sd_difference: f64,
    /// Outer iterations of the two fits.
    pub iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappedCell {
    pub scenario: String,
    pub point: String,
    pub generator: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub large: Option<LargeFit>,
    /// Why the cell has no rates, where it has none: a refusal or a failure, named.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_assessed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rates: Option<MappedRates>,
    /// The rate of the scenario's declared rejection, named `power`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power: Option<MappedRate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappedDesign {
    pub design: String,
    pub subjects: usize,
    pub thresholds: Vec<ResolvedThreshold>,
    pub cells: Vec<MappedCell>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MappedReport {
    pub schema_version: String,
    pub a: ModelSummary,
    pub b: ModelSummary,
    pub statistic: StatisticDeclaration,
    pub method: String,
    pub budget: MappedSpec,
    pub designs: Vec<MappedDesign>,
    /// Model fits run: two per assessed cell.
    pub fits: usize,
    pub provenance: Provenance,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

pub const METHOD: &str = "mapped power: per cell one large dataset, both models fitted to it \
                          once, and the units' paired terms resampled at the design's size within \
                          the design's subjects; no model is refitted at the design's size";

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// One unit of the pool: both fits' terms.
#[derive(Clone, Copy)]
struct Unit {
    a: f64,
    b: f64,
}

/// The pool by the design's subject: `strata[i]` holds the copies of subject `i`.
struct Pool {
    strata: Vec<Vec<Unit>>,
    informative_records: u64,
}

/// The decision of one resample of `pool` restricted to the copies `keep` selects.
fn resample(
    pool: &Pool,
    keep: &dyn Fn(usize) -> bool,
    rng: &mut KeyedRng,
    pair: &Pair<'_>,
    rule: &ResolvedRule,
) -> std::result::Result<Decision, String> {
    let request = pair.request;
    let n = pool.strata.len();
    let (mut sum_a, mut sum_b) = (0.0, 0.0);
    let mut differences = Vec::with_capacity(n);
    for stratum in &pool.strata {
        let copies: Vec<&Unit> = stratum
            .iter()
            .enumerate()
            .filter(|(copy, _)| keep(*copy))
            .map(|(_, unit)| unit)
            .collect();
        let drawn = ((rng.sample_uniform() * copies.len() as f64) as usize).min(copies.len() - 1);
        let unit = copies[drawn];
        sum_a += unit.a;
        sum_b += unit.b;
        differences.push(unit.a - unit.b);
    }
    let mean = differences.iter().sum::<f64>() / n as f64;
    let variance = differences.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n as f64;
    let evidence = Evidence {
        nll_a: sum_a,
        nll_b: sum_b,
        subjects: n as u64,
        informative_records: pool.informative_records,
        units: UnitSummary {
            partition: "subjects".into(),
            per_subject: true,
            units: n,
            compared: n,
            additive: true,
            mean: Some(mean),
            sd: Some(variance.sqrt()),
            variance_statistic: Some(n as f64 * variance),
            unavailable: None,
        },
        endpoints: Vec::new(),
        shared_delta: None,
        endpoints_unavailable: Some("a resample carries no endpoint terms".into()),
        map_parts: None,
    };
    // A resample's sum may fall below zero where a refit's likelihood ratio cannot: nothing is
    // refitted, so that is a value of the resampled statistic and no failed fit.
    let spec = match &request.statistic {
        StatisticSpec::LikelihoodRatio { restricted, .. } => StatisticSpec::LikelihoodRatio {
            restricted: *restricted,
            negative_tolerance: f64::INFINITY,
        },
        other => other.clone(),
    };
    let value = statistic(
        &spec,
        &pair.context,
        &evidence,
        request.decision.reads_units(),
        false,
    )?;
    Ok(rule.decide(&value, false)?.decision)
}

/// The three decisions' shares over `resamples` resamples of the copies `keep` selects.
fn shares(
    pool: &Pool,
    keep: &dyn Fn(usize) -> bool,
    stream: usize,
    budget: &MappedSpec,
    pair: &Pair<'_>,
    rule: &ResolvedRule,
) -> std::result::Result<[f64; 3], String> {
    let mut counts = [0usize; 3];
    for index in 0..budget.resamples {
        let mut rng = KeyedRng::new(
            pair.request.seed,
            Some(&format!("{STUDY_RUN}/mapped")),
            index,
            &format!("pool-{stream}"),
            "units",
        );
        match resample(pool, keep, &mut rng, pair, rule)? {
            Decision::PreferA => counts[0] += 1,
            Decision::PreferB => counts[1] += 1,
            Decision::Indeterminate => counts[2] += 1,
        }
    }
    Ok(counts.map(|count| count as f64 / budget.resamples as f64))
}

fn mapped_rate(whole: f64, parts: &[f64], resamples: usize) -> MappedRate {
    let pool_standard_error = (parts.len() >= 2).then(|| {
        let k = parts.len() as f64;
        let mean = parts.iter().sum::<f64>() / k;
        let variance = parts.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (k - 1.0);
        (variance / k).sqrt()
    });
    MappedRate {
        rate: whole,
        pool_standard_error,
        resampling_standard_error: (whole * (1.0 - whole) / resamples as f64).sqrt(),
    }
}

/// What a mapped analysis reads.
pub struct MappedInputs<'a> {
    pub a: &'a ModelPackage,
    pub b: &'a ModelPackage,
    pub externals: &'a BTreeMap<String, ModelPackage>,
    pub template: &'a CanonicalEventDocument,
    pub design_events: &'a BTreeMap<String, CanonicalEventDocument>,
    pub request: &'a DiscriminationRequest,
    pub policy: &'a RuntimePolicy,
    /// A study report of the same request and the design whose empirical thresholds apply.
    pub calibrated: Option<(&'a DiscriminationReport, &'a str)>,
}

/// Runs the mapped analysis of every design and cell of the request.
pub fn run_mapped(inputs: &MappedInputs<'_>) -> Result<MappedReport> {
    let request = inputs.request;
    request.validate()?;
    if request.scenarios.is_empty() {
        return Err(invalid(
            "a mapped analysis needs a data-generating scenario",
        ));
    }
    if request.statistic.reads_endpoints() || request.decision.reads_endpoints() {
        return Err(invalid(
            "a mapped analysis resamples unit terms: a statistic or rule that reads endpoint \
             terms is not defined on a resample",
        ));
    }
    crate::refuse_population_priors(request, "a mapped analysis")?;
    if !request.leave_out_endpoints.is_empty() {
        return Err(invalid(
            "a mapped analysis is not defined with endpoints left out",
        ));
    }
    let budget = request.mapped.unwrap_or_default();
    if budget.units == 0 || budget.resamples == 0 || budget.pools == 0 {
        return Err(invalid("mapped: units, resamples and pools are positive"));
    }
    let pair = Pair::new(inputs.a, inputs.b, request, inputs.policy)?;
    let head = study::report_head(&pair, request)?;
    let thresholds = study::thresholds_with(&pair, request, &head, inputs.calibrated)?;
    let rule = study::rule_of(request, thresholds.clone());
    if let Some(unresolved) = rule.unresolved() {
        return Err(invalid(format!(
            "the threshold `{}` has no value: a mapped analysis calibrates none, so an empirical \
             threshold is read from a study report (--calibration)",
            unresolved.name
        )));
    }
    let study_inputs = study::StudyInputs {
        a: inputs.a,
        b: inputs.b,
        externals: inputs.externals,
        template: inputs.template,
        design_events: inputs.design_events,
        request,
        policy: inputs.policy,
        store: &study::NoStore,
    };
    let mut designs = Vec::new();
    let mut fits = 0;
    for design in request.designs() {
        let document = study::materialize(&design, inputs.template, inputs.design_events)?;
        let counts = mantra_project::comparison::event_counts(&document);
        let subjects = counts.subjects.len();
        let copies = budget.units.div_ceil(subjects).max(budget.pools);
        let (large, lineage) = replicate_subjects(&document, subjects * copies)?;
        let population = compile_event_document(&large)?;
        // Each replica's place: the design's subject it copies and which copy it is.
        let mut templates: Vec<&str> = lineage
            .iter()
            .map(|replica| replica.template_subject.0.as_str())
            .collect();
        templates.sort_unstable();
        templates.dedup();
        let place: BTreeMap<&str, (usize, usize)> = lineage
            .iter()
            .map(|replica| {
                let stratum = templates
                    .binary_search(&replica.template_subject.0.as_str())
                    .expect("a template subject");
                (replica.subject.0.as_str(), (stratum, replica.pass - 1))
            })
            .collect();
        // Known from the plans, before a dataset is simulated or a model fitted: a group tier
        // makes the group the independent unit.
        let grouped = [Side::A, Side::B].into_iter().find_map(|side| {
            let plan = mantra_fit::compile_with_held(pair.package(side), None, &population).ok()?;
            (!plan.group_chain.is_empty()).then(|| {
                format!(
                    "the independent unit is not the subject (model {} has a group-level random \
                     effect): the large dataset replicates the design's subjects, never its \
                     groups, and resampling subjects would treat dependent terms as independent",
                    side.word()
                )
            })
        });
        let mut cells = Vec::new();
        for scenario in &request.scenarios {
            for point in scenario.points() {
                let mut cell = MappedCell {
                    scenario: scenario.id.clone(),
                    point: point.id.clone(),
                    generator: scenario.generator.word().into(),
                    large: None,
                    not_assessed: None,
                    rates: None,
                    power: None,
                };
                if scenario
                    .hypothesis
                    .is_some_and(|hypothesis| hypothesis.role == Role::Null)
                {
                    cell.not_assessed = Some(
                        "a null scenario: the statistic's null law comes from refitting at the \
                         design's size, which a mapped analysis does not do"
                            .into(),
                    );
                    cells.push(cell);
                    continue;
                }
                if let Some(reason) = &grouped {
                    cell.not_assessed = Some(reason.clone());
                    cells.push(cell);
                    continue;
                }
                let (package, _) = study::truth_package(&study_inputs, scenario, &point)?;
                let truth = mantra_fit::compile_with_held(&package, None, &population)?;
                let assessed = (|| -> std::result::Result<(LargeFit, MappedRates), String> {
                    let data = mantra_information::monte_carlo::simulate_keyed_replicate(
                        &truth,
                        &package.package_hash().map_err(|error| error.to_string())?,
                        &population,
                        &format!("{STUDY_RUN}/mapped"),
                        request.seed,
                        0,
                        1,
                        inputs.policy,
                    )
                    .map_err(|error| format!("the large dataset was not simulated: {error}"))?;
                    let simulated = large.with_population_records(&data);
                    let analysis = analyse_dataset(&pair, &simulated, &data);
                    if !matches!(analysis.status, DatasetStatus::Computed { .. }) {
                        return Err(format!(
                            "the large dataset's analysis ended as {}{}",
                            analysis.status.key(),
                            analysis
                                .status
                                .reason()
                                .map(|reason| format!(": {reason}"))
                                .unwrap_or_default()
                        ));
                    }
                    let [fit_a, fit_b] = analysis.fits.as_ref().expect("both fits");
                    let summary = crate::statistic::unit_summary(fit_a, fit_b);
                    if let Some(reason) = summary.unavailable {
                        return Err(reason);
                    }
                    let paired = paired_units(fit_a, fit_b);
                    if !paired.per_subject {
                        return Err(format!(
                            "the independent unit is not the subject ({}): the large dataset \
                             replicates the design's subjects, never its groups, and resampling \
                             subjects would treat dependent terms as independent",
                            paired.partition
                        ));
                    }
                    let mut strata = vec![Vec::new(); subjects];
                    for row in &paired.rows {
                        let (Some(a), Some(b)) = (row.reference_term, row.candidate_term) else {
                            continue;
                        };
                        let Some(&(stratum, copy)) = place.get(row.unit.as_str()) else {
                            return Err(format!("unit {} is no replica of the design", row.unit));
                        };
                        if strata[stratum].len() <= copy {
                            strata[stratum].resize(copy + 1, None);
                        }
                        strata[stratum][copy] = Some(Unit { a, b });
                    }
                    let strata: Vec<Vec<Unit>> = strata
                        .into_iter()
                        .map(|stratum| stratum.into_iter().flatten().collect::<Vec<_>>())
                        .collect();
                    if strata.iter().any(|stratum| stratum.len() != copies) {
                        return Err(
                            "a subject of the design has copies with no term in both fits".into(),
                        );
                    }
                    let pool = Pool {
                        strata,
                        informative_records: counts.observed + counts.censored + counts.aggregate,
                    };
                    let whole = shares(&pool, &|_| true, 0, &budget, &pair, &rule)?;
                    let mut parts = Vec::new();
                    if budget.pools >= 2 {
                        for part in 0..budget.pools {
                            parts.push(shares(
                                &pool,
                                &|copy| copy % budget.pools == part,
                                part + 1,
                                &budget,
                                &pair,
                                &rule,
                            )?);
                        }
                    }
                    let rate = |index: usize| {
                        let of_parts: Vec<f64> = parts.iter().map(|part| part[index]).collect();
                        mapped_rate(whole[index], &of_parts, budget.resamples)
                    };
                    let (a, b) = (
                        analysis.a.clone().expect("fit a"),
                        analysis.b.clone().expect("fit b"),
                    );
                    Ok((
                        LargeFit {
                            units: subjects * copies,
                            copies,
                            iterations: a.iterations + b.iterations,
                            a,
                            b,
                            mean_difference: summary.mean.unwrap_or(f64::NAN),
                            sd_difference: summary.sd.unwrap_or(f64::NAN),
                        },
                        MappedRates {
                            prefer_a: rate(0),
                            prefer_b: rate(1),
                            indeterminate: rate(2),
                        },
                    ))
                })();
                fits += 2;
                match assessed {
                    Ok((large, rates)) => {
                        cell.power =
                            scenario
                                .hypothesis
                                .and_then(|hypothesis| match hypothesis.rejection {
                                    Decision::PreferA => Some(rates.prefer_a.clone()),
                                    Decision::PreferB => Some(rates.prefer_b.clone()),
                                    Decision::Indeterminate => None,
                                });
                        cell.large = Some(large);
                        cell.rates = Some(rates);
                    }
                    Err(reason) => cell.not_assessed = Some(reason),
                }
                cells.push(cell);
            }
        }
        designs.push(MappedDesign {
            design: design.id().into(),
            subjects,
            thresholds: thresholds.clone(),
            cells,
        });
    }
    Ok(MappedReport {
        schema_version: MAPPED_REPORT_SCHEMA.into(),
        a: head.a,
        b: head.b,
        statistic: head.statistic,
        method: METHOD.into(),
        budget,
        designs,
        fits,
        provenance: Provenance {
            coupling: "the large dataset's streams are keyed under the mapped run, apart from a \
                       study's; each resample's draws by (seed, run, resample, pool)"
                .into(),
            ..head.provenance
        },
        notes: vec![
            "a mapped rate is the statistic at the large fits' estimates resampled at the \
             design's size: an approximation of the refitted statistic's law, to be read beside \
             a study's"
                .into(),
        ],
    })
}
