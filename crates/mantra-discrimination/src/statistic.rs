//! The statistic of one dataset from the two candidates' fits (issue #238).
//!
//! Every statistic is oriented alike: a larger value is more evidence for B over A. It reads each
//! fit's minimized objective by that objective's own name, and never a value of one objective
//! against another's: the two fits must have minimized the same named objective.
//!
//! The independent unit is the one the comparison's factor partitions give (issue #316): a
//! subject where both objectives are sums over subjects, a block of the join of the two
//! partitions where either is summed over groups. A unit's term is its model's term of the named
//! marginal approximation; an occasion-level effect stays inside its subject's term, so IOV does
//! not change the unit.

use std::collections::BTreeMap;

use mantra_engine::objective_decomposition::PopulationObjectiveDecomposition;
use mantra_fit::objective_trace::compare_populations;
use mantra_fit::population_prior::PopulationPriorComponents;
use mantra_project::comparison::{paired_units, LoadedFit, SubjectStatus};
use mantra_project::information_criteria::{aic, bic};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::{SampleSize, Side, StatisticSpec};

/// How far the sum of a fit's unit terms may lie from its objective, relative to the objective,
/// for the objective to be called additive over the units.
pub const ADDITIVITY_TOLERANCE: f64 = 1e-8;

/// The units' paired terms, summarized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitSummary {
    /// The partition the units are the blocks of.
    pub partition: String,
    pub per_subject: bool,
    /// Units with an informative record.
    pub units: usize,
    /// Units with a term in both fits.
    pub compared: usize,
    /// Whether each fit's objective is the sum of its units' terms (within
    /// [`ADDITIVITY_TOLERANCE`]).
    pub additive: bool,
    /// The mean of `l_B,u - l_A,u` over the compared units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    /// Their standard deviation with divisor `n` (Vuong's `omega`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd: Option<f64>,
    /// `n omega^2`: the distinguishability statistic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_statistic: Option<f64>,
    /// Why a unit-reading statistic is not defined, where it is not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

/// One endpoint's evidence: the two fits' conditional data NLL at their own joint modes (issue
/// #225), never a marginal likelihood of the endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointEvidence {
    /// The endpoint's id in model A, and in model B where it differs.
    pub endpoint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_in_b: Option<String>,
    pub a_data_nll: f64,
    pub b_data_nll: f64,
    /// `a_data_nll - b_data_nll`: positive where B's term is lower.
    pub delta: f64,
}

/// What two fits of one dataset give any statistic: every statistic of the request vocabulary is
/// a function of this, so a study's outcomes are judged again under another statistic or rule
/// without a refit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub nll_a: f64,
    pub nll_b: f64,
    /// Subjects with an informative record, and the informative records (observed, censored and
    /// aggregate): the sample sizes BIC may count.
    pub subjects: u64,
    pub informative_records: u64,
    pub units: UnitSummary,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<EndpointEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints_unavailable: Option<String>,
    /// Where both fits are posterior modes under population priors (issue #383): each one's
    /// minimized objective split into its likelihood and prior parts, A then B.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub map_parts: Option<Box<[PopulationPriorComponents; 2]>>,
}

/// The statistic of one dataset with what it was computed from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StatisticValue {
    pub value: f64,
    pub nll_a: f64,
    pub nll_b: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<UnitSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<EndpointEvidence>,
    /// `S_A - S_B`, the two fits' shared terms summed (prior, Laplace correction, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_delta: Option<f64>,
    /// Why there is no endpoint evidence, where there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints_unavailable: Option<String>,
    /// The likelihood and prior parts of each MAP objective, A then B, where the statistic is
    /// `map_objective_difference`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub map_parts: Option<Box<[PopulationPriorComponents; 2]>>,
}

impl StatisticValue {
    /// Whether one endpoint's term favours A while another's favours B, each by more than
    /// `margin` nats.
    pub fn endpoint_conflict(&self, margin: f64) -> bool {
        self.endpoints.iter().any(|e| e.delta > margin)
            && self.endpoints.iter().any(|e| e.delta < -margin)
    }
}

/// What does not change from one dataset of a study to the next.
#[derive(Debug, Clone, PartialEq)]
pub struct PairContext {
    /// Each model's estimated coordinates (`information_criteria::estimated_coordinates`).
    pub coordinates: [usize; 2],
}

impl PairContext {
    /// The degrees of freedom of the likelihood-ratio statistic: the full model's coordinates
    /// beyond the restricted one's.
    pub fn degrees_of_freedom(&self, restricted: Side) -> Result<usize, String> {
        let [a, b] = self.coordinates;
        let (inner, outer) = match restricted {
            Side::A => (a, b),
            Side::B => (b, a),
        };
        if outer <= inner {
            return Err(format!(
                "model {} is declared restricted but estimates {inner} coordinates against the \
                 other's {outer}: a nested model estimates fewer",
                restricted.word()
            ));
        }
        Ok(outer - inner)
    }
}

/// The two fits' units, summarized.
pub fn unit_summary(a: &LoadedFit, b: &LoadedFit) -> UnitSummary {
    let paired = paired_units(a, b);
    let mut differences = Vec::new();
    let mut units = 0;
    let (mut sum_a, mut sum_b) = (0.0, 0.0);
    let mut unavailable = None;
    for row in &paired.rows {
        if row.reference_status == SubjectStatus::NoObservations
            && row.candidate_status == SubjectStatus::NoObservations
        {
            continue;
        }
        units += 1;
        match (row.reference_term, row.candidate_term) {
            (Some(term_a), Some(term_b)) => {
                sum_a += term_a;
                sum_b += term_b;
                // l = -NLL, so l_B - l_A = NLL_A - NLL_B.
                differences.push(term_a - term_b);
            }
            (term_a, _) => {
                let (model, status) = if term_a.is_none() {
                    ("a", &row.reference_status)
                } else {
                    ("b", &row.candidate_status)
                };
                unavailable.get_or_insert_with(|| {
                    format!(
                        "unit {} has no term in model {model}'s fit ({})",
                        row.unit,
                        status.word()
                    )
                });
            }
        }
    }
    let close = |sum: f64, objective: f64| {
        (sum - objective).abs() <= ADDITIVITY_TOLERANCE * objective.abs().max(1.0)
    };
    let additive = unavailable.is_none()
        && close(sum_a, a.result.objective())
        && close(sum_b, b.result.objective());
    if unavailable.is_none() && !additive {
        unavailable = Some(
            "a fit's objective is not the sum of its units' terms, so it has no additive \
             contribution at this unit"
                .into(),
        );
    }
    let n = differences.len();
    let (mean, sd, variance_statistic) = if n >= 2 {
        let mean = differences.iter().sum::<f64>() / n as f64;
        let variance = differences.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n as f64;
        (Some(mean), Some(variance.sqrt()), Some(n as f64 * variance))
    } else {
        (None, None, None)
    };
    UnitSummary {
        partition: paired.partition,
        per_subject: paired.per_subject,
        units,
        compared: n,
        additive,
        mean,
        sd,
        variance_statistic,
        unavailable,
    }
}

/// The compared units' differences `l_B,u - l_A,u`, with each unit's label, where every unit has a
/// term in both fits and both objectives are additive over them; the reason otherwise. What a
/// mapped resampling (issue #238, Stage 3) draws from.
pub fn unit_differences(a: &LoadedFit, b: &LoadedFit) -> Result<Vec<(String, f64)>, String> {
    let summary = unit_summary(a, b);
    if let Some(reason) = summary.unavailable {
        return Err(reason);
    }
    Ok(paired_units(a, b)
        .rows
        .into_iter()
        .filter_map(|row| Some((row.unit, row.reference_term? - row.candidate_term?)))
        .collect())
}

/// The endpoint evidence of two final-point decompositions on the same records, A against B.
pub fn endpoint_evidence(
    a: &PopulationObjectiveDecomposition,
    b: &PopulationObjectiveDecomposition,
) -> Result<(Vec<EndpointEvidence>, f64), String> {
    let compared = compare_populations(a, b, "model b's fit")?;
    let endpoints = compared
        .endpoints
        .iter()
        .map(|endpoint| EndpointEvidence {
            endpoint: endpoint.endpoint.clone(),
            endpoint_in_b: (endpoint.against_endpoint != endpoint.endpoint)
                .then(|| endpoint.against_endpoint.clone()),
            a_data_nll: endpoint.data_nll,
            b_data_nll: endpoint.against_data_nll,
            delta: endpoint.delta_nll,
        })
        .collect();
    let shared = |terms: &[mantra_engine::objective_decomposition::SharedTerm]| {
        terms.iter().map(|term| term.nll).sum::<f64>()
    };
    Ok((endpoints, shared(&a.shared) - shared(&b.shared)))
}

/// The evidence of the dataset both `a` and `b` were fitted to. `endpoints` is the two fits'
/// final-point decompositions, fingerprinted, where the caller has them. An `Err` is a pair of
/// fits no statistic is defined on, named.
pub fn evidence(
    a: &LoadedFit,
    b: &LoadedFit,
    endpoints: Option<(
        &PopulationObjectiveDecomposition,
        &PopulationObjectiveDecomposition,
    )>,
) -> Result<Evidence, String> {
    // A fit under a population prior is a posterior mode: its parts are kept for
    // `map_objective_difference`, and every other statistic refuses it (`statistic`).
    for (side, fit) in [(Side::A, a), (Side::B, b)] {
        if fit.result.population_prior().is_some() {
            continue;
        }
        if let Some(refusal) = mantra_project::information_criteria::refusal(&fit.result) {
            return Err(format!("model {}: {refusal}", side.word()));
        }
    }
    let (name_a, name_b) = (a.result.objective_name(), b.result.objective_name());
    if name_a != name_b {
        return Err(format!(
            "the two fits minimized different objectives ({name_a} and {name_b}): their values \
             are not compared"
        ));
    }
    let map_parts = match (a.result.population_prior(), b.result.population_prior()) {
        (Some(prior_a), Some(prior_b)) => Some(Box::new([prior_a.components, prior_b.components])),
        // The objective names agree, so either both fits are under a prior or neither is.
        _ => None,
    };
    let (nll_a, nll_b) = (a.result.objective(), b.result.objective());
    if !(nll_a.is_finite() && nll_b.is_finite()) {
        return Err("a fit's objective is not finite".into());
    }
    let (endpoints, shared_delta, endpoints_unavailable) = match endpoints
        .ok_or_else(|| "a fit carries no objective decomposition at its final point".to_string())
        .and_then(|(a, b)| endpoint_evidence(a, b))
    {
        Ok((evidence, shared)) => (evidence, Some(shared), None),
        Err(reason) => (Vec::new(), None, Some(reason)),
    };
    let counts = mantra_project::comparison::event_counts(&a.events);
    Ok(Evidence {
        nll_a,
        nll_b,
        subjects: counts.with_observations.len() as u64,
        informative_records: counts.observed + counts.censored + counts.aggregate,
        units: unit_summary(a, b),
        endpoints,
        shared_delta,
        endpoints_unavailable,
        map_parts,
    })
}

/// The statistic `spec` names, from a dataset's evidence. `needs_units` and `needs_endpoints`
/// say whether the decision rule reads them. An `Err` is a failed statistic, named.
pub fn statistic(
    spec: &StatisticSpec,
    context: &PairContext,
    found: &Evidence,
    needs_units: bool,
    needs_endpoints: bool,
) -> Result<StatisticValue, String> {
    let (nll_a, nll_b) = (found.nll_a, found.nll_b);
    let units = &found.units;
    let map = matches!(spec, StatisticSpec::MapObjectiveDifference);
    match (map, &found.map_parts) {
        (true, None) => {
            return Err(
                "map_objective_difference reads two posterior modes, and neither fit is under a \
                 population prior"
                    .into(),
            )
        }
        (false, Some(_)) => {
            return Err(format!(
                "the fits are posterior modes under population priors, not marginal \
                 likelihoods: `{}` reads a likelihood",
                spec.word()
            ))
        }
        (true, Some(_)) | (false, None) => {}
    }
    if needs_units || spec.reads_units() {
        if let Some(reason) = &units.unavailable {
            return Err(reason.clone());
        }
    }
    if needs_endpoints || spec.reads_endpoints() {
        if let Some(reason) = &found.endpoints_unavailable {
            return Err(format!("no endpoint evidence: {reason}"));
        }
    }
    let evidence = &found.endpoints;
    let shared_delta = found.shared_delta;
    let [k_a, k_b] = context.coordinates;
    let value = match spec {
        StatisticSpec::LikelihoodRatio {
            restricted,
            negative_tolerance,
        } => {
            let value = 2.0 * (nll_a - nll_b);
            // Oriented to the restricted model the statistic is 2 (NLL_restricted - NLL_full).
            let likelihood_ratio = match restricted {
                Side::A => value,
                Side::B => -value,
            };
            if likelihood_ratio < -negative_tolerance {
                return Err(format!(
                    "the full model's fit lies above the restricted model's by {} in \
                     2 NLL: the full fit stopped at a local optimum, and the statistic is not \
                     the likelihood ratio",
                    -likelihood_ratio
                ));
            }
            value
        }
        StatisticSpec::LogScoreDifference {
            standardized: false,
        } => nll_a - nll_b,
        StatisticSpec::LogScoreDifference { standardized: true } => {
            let (Some(mean), Some(sd)) = (units.mean, units.sd) else {
                return Err("fewer than two units have a term in both fits".into());
            };
            if sd <= 0.0 || !sd.is_finite() {
                return Err(
                    "every unit's log-score difference is the same: the standardized \
                     difference is not defined"
                        .into(),
                );
            }
            (units.compared as f64).sqrt() * mean / sd
        }
        StatisticSpec::AicDifference => aic(nll_a, k_a) - aic(nll_b, k_b),
        StatisticSpec::BicDifference { sample_size: size } => {
            let n = match size {
                SampleSize::InformativeRecords => found.informative_records,
                SampleSize::Subjects => found.subjects,
            };
            bic(nll_a, k_a, n)? - bic(nll_b, k_b, n)?
        }
        StatisticSpec::WeightedEndpointUtility { weights, shared } => {
            let mut used: BTreeMap<&str, bool> =
                weights.keys().map(|id| (id.as_str(), false)).collect();
            let mut value = shared * shared_delta.unwrap_or(0.0);
            for endpoint in evidence {
                let Some(weight) = weights.get(&endpoint.endpoint) else {
                    return Err(format!(
                        "endpoint {} has no weight in the utility",
                        endpoint.endpoint
                    ));
                };
                used.insert(endpoint.endpoint.as_str(), true);
                value += weight * endpoint.delta;
            }
            if let Some((id, _)) = used.iter().find(|(_, used)| !**used) {
                return Err(format!("the utility weights `{id}`, which is no endpoint"));
            }
            value
        }
        StatisticSpec::MapObjectiveDifference => nll_a - nll_b,
    };
    if !value.is_finite() {
        return Err("the statistic is not finite".into());
    }
    Ok(StatisticValue {
        value,
        nll_a,
        nll_b,
        units: Some(units.clone()),
        endpoints: evidence.clone(),
        shared_delta,
        endpoints_unavailable: found.endpoints_unavailable.clone(),
        map_parts: found.map_parts.clone().filter(|_| map),
    })
}
