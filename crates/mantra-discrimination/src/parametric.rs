//! Parametric accelerators of a nested likelihood-ratio test's power (issue #238, Stage 3). Both
//! read the statistic as noncentral chi-square with the test's degrees of freedom, which is a
//! regular-theory claim: a non-nested pair, a statistic that is not the likelihood ratio and a
//! null scenario are refused by name, and neither is the reference.
//!
//! - **Estimated** (after Ueckert, Karlsson and Hooker's parametric power estimation): the
//!   noncentrality fitted by maximum likelihood to the likelihood-ratio statistics of a study's
//!   first few evaluation replicates, with a bootstrap interval. It reads the same keyed
//!   replicates a study runs, through the same checkpoint.
//! - **Local**: the noncentrality `delta' I_eff delta` of the tested parameters' shift `delta`,
//!   `I_eff` their efficient information in the full model's reduced (block-diagonal) first-order
//!   Fisher-Rao information at the null over the design; the full variant's dependence of the
//!   covariance on the fixed effects overstated it about fourfold on the nested fixture. No dataset is simulated and no model is fitted.
//!
//! # Parallel invariance
//!
//! The replicates are a study's (bitwise thread-invariant), the bootstrap draws are keyed by
//! `(seed, "model-discrimination-v1/parametric", resample, cell)` and run in index order, and the
//! information is `mantra-information`'s, itself thread-invariant.

use mantra_engine::rng::KeyedRng;
use mantra_information::efficient_information::efficient_information;
use mantra_information::first_order_marginal::{
    first_order_fisher_rao_information, FirstOrderInformationVariant,
};
use mantra_model::chi_square::{noncentral_ln_pdf, noncentral_sf};
use mantra_types::quantile::{quantile_sorted, QuantileType};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::dataset::Pair;
use crate::decision::ResolvedThreshold;
use crate::report::{DiscriminationReport, ModelSummary, Provenance, StatisticDeclaration};
use crate::request::{
    DesignSpec, DiscriminationRequest, Generator, Role, ScenarioSpec, Side, StatisticSpec,
    TruthPoint,
};
use crate::study::{self, StudyInputs, STUDY_RUN};

pub const PARAMETRIC_REPORT_SCHEMA: &str = "mantra.model-discrimination-parametric-report/v1alpha1";

/// How a parametric analysis spends its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParametricSpec {
    /// Evaluation replicates of each alternative cell the noncentrality is fitted to: a study's
    /// first this many.
    #[serde(default = "default_replicates")]
    pub replicates: usize,
    /// Bootstrap resamples of those statistics for the power's interval.
    #[serde(default = "default_bootstrap")]
    pub bootstrap: usize,
}

fn default_replicates() -> usize {
    100
}
fn default_bootstrap() -> usize {
    1000
}

impl Default for ParametricSpec {
    fn default() -> Self {
        Self {
            replicates: default_replicates(),
            bootstrap: default_bootstrap(),
        }
    }
}

/// The power from a noncentrality fitted to simulated statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EstimatedPower {
    pub replicates: usize,
    /// Replicates that gave a statistic; the fit reads these alone, and says so.
    pub valid: usize,
    pub noncentrality: f64,
    pub power: f64,
    /// The percentile interval of the power over bootstrap resamples of the statistics.
    pub lower: f64,
    pub upper: f64,
    pub interval_level: f64,
    /// Model fits behind it: two per replicate.
    pub fits: usize,
}

/// The power from the local noncentrality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalPower {
    pub noncentrality: f64,
    pub power: f64,
    /// The tested parameters and their shift from the null.
    pub tested: Vec<String>,
    pub shift: Vec<f64>,
    pub information: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParametricCell {
    pub scenario: String,
    pub point: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated: Option<EstimatedPower>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_not_assessed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local: Option<LocalPower>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_not_assessed: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParametricDesign {
    pub design: String,
    pub subjects: usize,
    /// The threshold the powers are read at: the one that rejects the restricted model.
    pub threshold: ResolvedThreshold,
    pub cells: Vec<ParametricCell>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParametricReport {
    pub schema_version: String,
    pub a: ModelSummary,
    pub b: ModelSummary,
    pub statistic: StatisticDeclaration,
    pub method: String,
    pub budget: ParametricSpec,
    pub degrees_of_freedom: usize,
    pub designs: Vec<ParametricDesign>,
    pub provenance: Provenance,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

pub const METHOD: &str = "the likelihood-ratio statistic under an alternative read as noncentral \
                          chi-square with the test's degrees of freedom: its noncentrality fitted \
                          by maximum likelihood to a study's first replicates (estimated), or \
                          computed as delta' I_eff delta from the full model's first-order \
                          Fisher-Rao information at the null (local)";

fn invalid(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// The maximum-likelihood noncentrality of `values` under a noncentral chi-square with `df`
/// degrees of freedom: a golden-section search of the log-likelihood on `[0, upper]`, `upper`
/// doubled until the maximum is inside. Values at or below zero are read at `1e-12`.
pub fn fit_noncentrality(values: &[f64], df: usize) -> f64 {
    let values: Vec<f64> = values.iter().map(|value| value.max(1e-12)).collect();
    let likelihood = |lambda: f64| -> f64 {
        values
            .iter()
            .map(|value| noncentral_ln_pdf(*value, df, lambda))
            .sum()
    };
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    // The moment estimate is `mean - df`; the maximum is within a few of it.
    let mut upper = 2.0 * (mean - df as f64).max(0.0) + 10.0;
    while likelihood(upper) > likelihood(0.5 * upper) && upper < 1e6 {
        upper *= 2.0;
    }
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut low, mut high) = (0.0, upper);
    let mut inner = (high - ratio * (high - low), low + ratio * (high - low));
    let mut at = (likelihood(inner.0), likelihood(inner.1));
    for _ in 0..80 {
        if at.0 > at.1 {
            high = inner.1;
            inner = (high - ratio * (high - low), inner.0);
            at = (likelihood(inner.0), at.0);
        } else {
            low = inner.0;
            inner = (inner.1, low + ratio * (high - low));
            at = (at.1, likelihood(inner.1));
        }
    }
    let best = 0.5 * (low + high);
    // The boundary: no noncentrality fits better than a tiny one.
    if likelihood(0.0) >= likelihood(best) {
        0.0
    } else {
        best
    }
}

fn estimated(
    values: &[f64],
    replicates: usize,
    df: usize,
    critical: f64,
    budget: &ParametricSpec,
    request: &DiscriminationRequest,
    cell: &str,
) -> std::result::Result<EstimatedPower, String> {
    if values.len() < 10 {
        return Err(format!(
            "{} of {replicates} replicates gave a statistic: too few to fit a noncentrality",
            values.len()
        ));
    }
    let noncentrality = fit_noncentrality(values, df);
    let mut powers = Vec::with_capacity(budget.bootstrap);
    for index in 0..budget.bootstrap {
        let mut rng = KeyedRng::new(
            request.seed,
            Some(&format!("{STUDY_RUN}/parametric")),
            index,
            cell,
            "bootstrap",
        );
        let resample: Vec<f64> = (0..values.len())
            .map(|_| {
                let drawn = (rng.sample_uniform() * values.len() as f64) as usize;
                values[drawn.min(values.len() - 1)]
            })
            .collect();
        powers.push(noncentral_sf(
            critical,
            df,
            fit_noncentrality(&resample, df),
        ));
    }
    powers.sort_by(f64::total_cmp);
    let tail = 0.5 * (1.0 - request.interval_level);
    Ok(EstimatedPower {
        replicates,
        valid: values.len(),
        noncentrality,
        power: noncentral_sf(critical, df, noncentrality),
        lower: quantile_sorted(&powers, tail, QuantileType::Type7).unwrap_or(f64::NAN),
        upper: quantile_sorted(&powers, 1.0 - tail, QuantileType::Type7).unwrap_or(f64::NAN),
        interval_level: request.interval_level,
        fits: 2 * replicates,
    })
}

/// The parameters the full model `full` has and the restricted one lacks, each with `point`'s
/// shift from the full package's value (the null). Refused where the point moves a parameter
/// both models have, or a tested parameter is not on the identity chart.
pub fn tested_shift(
    pair: &Pair<'_>,
    full: Side,
    point: &TruthPoint,
) -> std::result::Result<Vec<(String, f64)>, String> {
    let restricted: std::collections::BTreeSet<&str> = pair
        .package(full.other())
        .scientific_model
        .parameters
        .iter()
        .map(|parameter| parameter.id.0.as_str())
        .collect();
    let mut shift = Vec::new();
    for parameter in &pair.package(full).scientific_model.parameters {
        let id = parameter.id.0.as_str();
        let moved = point.values.get(id).copied();
        if restricted.contains(id) {
            if moved.is_some_and(|value| value != parameter.value) {
                return Err(format!(
                    "the truth point moves `{id}`, which the restricted model also has: the \
                     local noncentrality shifts the tested parameters alone"
                ));
            }
            continue;
        }
        if parameter.domain != mantra_model::ParameterDomain::Real {
            return Err(format!(
                "the tested parameter `{id}` is not on the identity chart: the local \
                 noncentrality is implemented for real-domain tested parameters"
            ));
        }
        shift.push((
            id.to_string(),
            moved.unwrap_or(parameter.value) - parameter.value,
        ));
    }
    Ok(shift)
}

/// The efficient information of `tested` within `matrix`, read on the block of coordinates that
/// share information with them (directly or through others). The reduced first-order information
/// has no fixed-effect by variance cross block, so the variance coordinates are no nuisance of a
/// tested fixed effect: where a design leaves them numerically singular the tested direction's
/// information still exists, and where the whole matrix is positive definite the result is the
/// same as on all of it.
pub fn tested_efficient_information(
    matrix: &[Vec<f64>],
    tested: &[usize],
) -> std::result::Result<mantra_information::efficient_information::EfficientInformation, String> {
    let mut block: Vec<usize> = tested.to_vec();
    let mut next = 0;
    while next < block.len() {
        let row = block[next];
        for (column, other) in matrix.iter().enumerate() {
            if (matrix[row][column] != 0.0 || other[row] != 0.0) && !block.contains(&column) {
                block.push(column);
            }
        }
        next += 1;
    }
    block.sort_unstable();
    let restricted: Vec<Vec<f64>> = block
        .iter()
        .map(|&i| block.iter().map(|&j| matrix[i][j]).collect())
        .collect();
    let within: Vec<usize> = tested
        .iter()
        .map(|index| block.binary_search(index).expect("a tested coordinate"))
        .collect();
    efficient_information(&restricted, &within).map_err(|error| error.to_string())
}

/// The local noncentrality of `point` in `scenario`, over the design `population`.
fn local(
    pair: &Pair<'_>,
    full: Side,
    scenario: &ScenarioSpec,
    point: &TruthPoint,
    population: &mantra_data::SegmentedPopulation,
    df: usize,
    critical: f64,
) -> std::result::Result<LocalPower, String> {
    let generator = match (&scenario.generator, full) {
        (Generator::A, Side::A) | (Generator::B, Side::B) => pair.package(full),
        _ => {
            return Err(
                "the scenario's generator is not the full model: a local noncentrality is the \
                 full model's parameters shifted from the null"
                    .into(),
            )
        }
    };
    let (tested, shift): (Vec<String>, Vec<f64>) =
        tested_shift(pair, full, point)?.into_iter().unzip();
    if tested.len() != df {
        return Err(format!(
            "the full model has {} parameters the restricted one lacks against {df} degrees of \
             freedom: the nesting is not by fixed parameters alone",
            tested.len()
        ));
    }
    // The full model at the null: its package's values.
    let plan = mantra_fit::compile_with_held(
        generator,
        pair.fits[usize::from(full == Side::B)].held.as_ref(),
        population,
    )
    .map_err(|error| error.to_string())?;
    let information = first_order_fisher_rao_information(
        &plan,
        population,
        FirstOrderInformationVariant::BlockDiagonal,
        pair.policy,
    )
    .map_err(|error| error.to_string())?;
    if !information.failed_subjects.is_empty() {
        return Err(format!(
            "{} subjects have no first-order information at the null",
            information.failed_subjects.len()
        ));
    }
    let names = &information.information.parameters;
    let indices: Vec<usize> = tested
        .iter()
        .map(|id| {
            names
                .iter()
                .position(|name| name == id)
                .ok_or_else(|| format!("`{id}` is no coordinate of the information"))
        })
        .collect::<std::result::Result<_, _>>()?;
    let efficient = tested_efficient_information(&information.information.values, &indices)?;
    let noncentrality: f64 = (0..df)
        .map(|i| {
            (0..df)
                .map(|j| shift[i] * efficient.schur[i][j] * shift[j])
                .sum::<f64>()
        })
        .sum();
    Ok(LocalPower {
        noncentrality,
        power: noncentral_sf(critical, df, noncentrality),
        tested,
        shift,
        information:
            "the full model's first-order Fisher-Rao information (block-diagonal, reduced \
                      variant) at the null over the design, the tested parameters' Schur complement"
                .into(),
    })
}

/// Runs both parametric accelerators over every design and non-null cell of the request.
pub fn run_parametric(
    inputs: &StudyInputs<'_>,
    calibrated: Option<(&DiscriminationReport, &str)>,
) -> Result<ParametricReport> {
    let request = inputs.request;
    request.validate()?;
    crate::refuse_population_priors(request, "a parametric accelerator")?;
    let StatisticSpec::LikelihoodRatio { restricted, .. } = &request.statistic else {
        return Err(invalid(
            "the parametric accelerators read a likelihood-ratio statistic of a nested pair as \
             noncentral chi-square: no other statistic has that law",
        ));
    };
    let restricted = *restricted;
    let budget = request.parametric.unwrap_or_default();
    if budget.replicates == 0 || budget.bootstrap == 0 {
        return Err(invalid("parametric: replicates and bootstrap are positive"));
    }
    let pair = Pair::new(inputs.a, inputs.b, request, inputs.policy)?;
    let head = study::report_head(&pair, request)?;
    let df = pair
        .context
        .degrees_of_freedom(restricted)
        .map_err(invalid)?;
    let thresholds = study::thresholds_with(&pair, request, &head, calibrated)?;
    // The threshold that rejects the restricted model, on the likelihood ratio's own scale.
    let (name, sign) = match restricted {
        Side::A => ("reject_a_above", 1.0),
        Side::B => ("reject_b_below", -1.0),
    };
    let threshold = thresholds
        .iter()
        .find(|threshold| threshold.name == name)
        .cloned()
        .expect("both sides are thresholds");
    let critical = sign
        * threshold.value.ok_or_else(|| {
            invalid(format!(
                "the threshold `{name}` has no value: read an empirical one from a study report \
                 (--calibration)"
            ))
        })?;
    let mut designs = Vec::new();
    for design in request.designs() {
        let document = study::materialize(&design, inputs.template, inputs.design_events)?;
        let population = mantra_data::compile_event_document(&document)?;
        let subjects = mantra_project::comparison::event_counts(&document)
            .subjects
            .len();
        let mut cells = Vec::new();
        for scenario in &request.scenarios {
            if scenario
                .hypothesis
                .is_some_and(|hypothesis| hypothesis.role == Role::Null)
            {
                continue;
            }
            for point in scenario.points() {
                let mut cell = ParametricCell {
                    scenario: scenario.id.clone(),
                    point: point.id.clone(),
                    estimated: None,
                    estimated_not_assessed: None,
                    local: None,
                    local_not_assessed: None,
                };
                let outcomes = study::evaluation_outcomes(
                    inputs,
                    &pair,
                    &design,
                    &document,
                    &population,
                    scenario,
                    &point,
                    0..budget.replicates,
                )?;
                let values: Vec<f64> = outcomes
                    .iter()
                    .filter_map(|outcome| outcome.status.statistic())
                    .map(|statistic| sign * statistic.value)
                    .collect();
                match estimated(
                    &values,
                    budget.replicates,
                    df,
                    critical,
                    &budget,
                    request,
                    &format!("{}/{}/{}", design.id(), scenario.id, point.id),
                ) {
                    Ok(power) => cell.estimated = Some(power),
                    Err(reason) => cell.estimated_not_assessed = Some(reason),
                }
                match local(
                    &pair,
                    restricted.other(),
                    scenario,
                    &point,
                    &population,
                    df,
                    critical,
                ) {
                    Ok(power) => cell.local = Some(power),
                    Err(reason) => cell.local_not_assessed = Some(reason),
                }
                cells.push(cell);
            }
        }
        designs.push(ParametricDesign {
            design: design_id(&design),
            subjects,
            threshold: threshold.clone(),
            cells,
        });
    }
    Ok(ParametricReport {
        schema_version: PARAMETRIC_REPORT_SCHEMA.into(),
        a: head.a,
        b: head.b,
        statistic: head.statistic,
        method: METHOD.into(),
        budget,
        degrees_of_freedom: df,
        designs,
        provenance: head.provenance,
        notes: vec![
            "both powers assume the regular theory of a nested test; a study at the same \
             threshold is the reference"
                .into(),
        ],
    })
}

fn design_id(design: &DesignSpec) -> String {
    design.id().into()
}
