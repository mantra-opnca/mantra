//! One dataset analysed by the frozen procedure (issue #238): both candidates fitted under their
//! declared fit specifications, then the statistic. A failure at any step is that dataset's
//! status, named; nothing is retried beyond the declared starts.

use std::collections::BTreeMap;

use mantra_data::{CanonicalEventDocument, SegmentedPopulation};
use mantra_engine::objective_decomposition::{
    endpoint_fingerprints, PopulationObjectiveDecomposition,
};
use mantra_fit::{AnyFitResult, FitConfig, LatentStructureSettings};
use mantra_model::estimate_transfer::{transfer_estimates, EstimateTransferRequest, Unmatched};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_project::comparison::LoadedFit;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::{DiscriminationRequest, FitSpec, Side, StartSpec};
use crate::statistic::{Evidence, PairContext, StatisticValue};

/// One declared start of one fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartOutcome {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The fit of one candidate that the procedure kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitSummary {
    pub objective: f64,
    pub converged: bool,
    /// Outer iterations of every declared start together.
    pub iterations: usize,
    /// How many boundary diagnostics the kept fit carries.
    pub boundary: usize,
    /// The start the kept fit ran from.
    pub start: String,
    /// Every declared start, where there is more than one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<StartOutcome>,
    /// The fitted population parameters, by id.
    pub estimates: BTreeMap<String, f64>,
}

/// Where a dataset's simulation and fits ended, before any statistic or rule is read: what a
/// checkpoint stores, so its outcomes serve every statistic and rule over the same fits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "raw", rename_all = "snake_case", deny_unknown_fields)]
// One per replicate, and nearly every one is `Fitted`.
#[allow(clippy::large_enum_variant)]
pub enum RawStatus {
    SimulationFailed {
        reason: String,
    },
    FitFailed {
        model: Side,
        reason: String,
    },
    /// Both models fitted: their evidence, or why the pair of fits has none.
    Fitted {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        evidence: Option<Evidence>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        no_evidence: Option<String>,
    },
}

/// The status of a dataset under `request`: its convergence requirement, statistic and what its
/// rule reads.
pub fn status_of(
    raw: &RawStatus,
    a: Option<&FitSummary>,
    b: Option<&FitSummary>,
    request: &DiscriminationRequest,
    context: &PairContext,
) -> DatasetStatus {
    match raw {
        RawStatus::SimulationFailed { reason } => DatasetStatus::SimulationFailed {
            reason: reason.clone(),
        },
        RawStatus::FitFailed { model, reason } => DatasetStatus::FitFailed {
            model: *model,
            reason: reason.clone(),
        },
        RawStatus::Fitted {
            evidence,
            no_evidence,
        } => {
            if request.decision.require_convergence {
                for (side, fit) in [(Side::A, a), (Side::B, b)] {
                    if !fit.is_some_and(|fit| fit.converged) {
                        return DatasetStatus::FitNotConverged { model: side };
                    }
                }
            }
            let Some(evidence) = evidence else {
                return DatasetStatus::StatisticFailed {
                    reason: no_evidence
                        .clone()
                        .unwrap_or_else(|| "the fits gave no evidence".into()),
                };
            };
            match crate::statistic::statistic(
                &request.statistic,
                context,
                evidence,
                request.decision.reads_units(),
                request.decision.reads_endpoints(),
            ) {
                Ok(statistic) => DatasetStatus::Computed { statistic },
                Err(reason) => DatasetStatus::StatisticFailed { reason },
            }
        }
    }
}

/// Where a dataset's analysis ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum DatasetStatus {
    Computed { statistic: StatisticValue },
    SimulationFailed { reason: String },
    FitFailed { model: Side, reason: String },
    FitNotConverged { model: Side },
    StatisticFailed { reason: String },
}

impl DatasetStatus {
    pub fn key(&self) -> String {
        match self {
            Self::Computed { .. } => "computed".into(),
            Self::SimulationFailed { .. } => "simulation_failed".into(),
            Self::FitFailed { model, .. } => format!("fit_failed_{}", model.word()),
            Self::FitNotConverged { model } => format!("fit_not_converged_{}", model.word()),
            Self::StatisticFailed { .. } => "statistic_failed".into(),
        }
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::SimulationFailed { reason }
            | Self::FitFailed { reason, .. }
            | Self::StatisticFailed { reason } => Some(reason),
            Self::Computed { .. } | Self::FitNotConverged { .. } => None,
        }
    }

    pub fn statistic(&self) -> Option<&StatisticValue> {
        match self {
            Self::Computed { statistic } => Some(statistic),
            _ => None,
        }
    }
}

/// A model's fit specification with the residual parameters of the request's left-out endpoints,
/// and of a hidden chain all of whose members are left out, held at the package's values: with no
/// record of an endpoint, nothing informs them. Returns the ids it held.
fn fit_without_endpoints(
    package: &ModelPackage,
    side: Side,
    request: &DiscriminationRequest,
) -> mantra_types::Result<(FitSpec, Vec<String>)> {
    let mut spec = request.models.of(side).fit.clone();
    if request.leave_out_endpoints.is_empty() {
        return Ok((spec, Vec::new()));
    }
    let refuse = |message: String| {
        mantra_types::MantraError::Validation(format!("model {}: {message}", side.word()))
    };
    let plan = package.compile()?;
    let residual = plan.residual_parameter_ids();
    let mut held = spec.held.take().map(|held| held.held).unwrap_or_default();
    let mut added = Vec::new();
    for endpoint in &request.leave_out_endpoints {
        let compiled = plan
            .endpoints
            .iter()
            .find(|compiled| &compiled.id.0 == endpoint)
            .ok_or_else(|| refuse(format!("it has no endpoint `{endpoint}` to leave out")))?;
        for id in &residual[compiled.residual_range.clone()] {
            let target = mantra_model::held::HeldTarget::Parameter { id: id.clone() };
            if !held.contains(&target) {
                held.push(target);
                added.push(id.0.clone());
            }
        }
    }
    // A hidden chain every member of which is left out (issue #386) has no record either.
    for chain in &plan.hidden_markov_chains {
        if chain.members.iter().all(|member| {
            request
                .leave_out_endpoints
                .contains(&plan.endpoints[member.endpoint].id.0)
        }) {
            for id in &residual[chain.residual_range.clone()] {
                let target = mantra_model::held::HeldTarget::Parameter { id: id.clone() };
                if !held.contains(&target) {
                    held.push(target);
                    added.push(id.0.clone());
                }
            }
        }
    }
    if plan
        .endpoints
        .iter()
        .all(|compiled| request.leave_out_endpoints.contains(&compiled.id.0))
    {
        return Err(refuse("every endpoint is left out".into()));
    }
    spec.held = Some(mantra_model::held::HeldParameterRequest::new(held));
    Ok((spec, added))
}

/// `document` without the observation-class records of the request's left-out endpoints.
pub fn without_endpoints(
    document: &CanonicalEventDocument,
    leave_out: &[String],
) -> CanonicalEventDocument {
    let mut kept = document.clone();
    kept.records.retain(|record| {
        !(record.event.is_observation()
            && record
                .endpoint
                .as_ref()
                .is_some_and(|endpoint| leave_out.contains(&endpoint.0)))
    });
    kept
}

/// The pair as every dataset is analysed.
pub struct Pair<'a> {
    pub packages: [&'a ModelPackage; 2],
    pub request: &'a DiscriminationRequest,
    /// Each model's fit specification as it runs: the request's, with the residual parameters
    /// of every left-out endpoint held (`held_for_left_out` names them).
    pub fits: [FitSpec; 2],
    pub held_for_left_out: [Vec<String>; 2],
    pub context: PairContext,
    pub policy: &'a RuntimePolicy,
}

impl<'a> Pair<'a> {
    /// The pair with each model's estimated coordinates counted; refused where the statistic is a
    /// likelihood ratio and the declared restricted model estimates no fewer than the other.
    pub fn new(
        a: &'a ModelPackage,
        b: &'a ModelPackage,
        request: &'a DiscriminationRequest,
        policy: &'a RuntimePolicy,
    ) -> mantra_types::Result<Self> {
        let (fit_a, held_a) = fit_without_endpoints(a, Side::A, request)?;
        let (fit_b, held_b) = fit_without_endpoints(b, Side::B, request)?;
        let fits = [fit_a, fit_b];
        let count = |side: Side, package: &ModelPackage| {
            mantra_project::information_criteria::estimated_coordinates(
                package,
                fits[usize::from(side == Side::B)].held.as_ref(),
            )
            .map(|coordinates| coordinates.len())
            .map_err(|error| {
                mantra_types::MantraError::Validation(format!("model {}: {error}", side.word()))
            })
        };
        let context = PairContext {
            coordinates: [count(Side::A, a)?, count(Side::B, b)?],
        };
        // A declared prior is resolved against its model before any dataset is simulated, so
        // a prior naming no parameter of the model fails the request, not every fit.
        for (side, package) in [(Side::A, a), (Side::B, b)] {
            let fit = &fits[usize::from(side == Side::B)];
            if let Some(document) = &fit.population_prior {
                package
                    .compile()
                    .and_then(|plan| match &fit.held {
                        Some(request) => mantra_model::held::resolve_held_parameters(
                            &package.scientific_model,
                            request,
                        )
                        .and_then(|held| plan.with_held_parameters(&held)),
                        None => Ok(plan),
                    })
                    .and_then(|plan| {
                        mantra_fit::population_prior::check_population_prior(document, &plan)
                    })
                    .map_err(|error| {
                        mantra_types::MantraError::Validation(format!(
                            "model {}: population_prior: {error}",
                            side.word()
                        ))
                    })?;
            }
        }
        if let crate::request::StatisticSpec::LikelihoodRatio { restricted, .. } =
            &request.statistic
        {
            context
                .degrees_of_freedom(*restricted)
                .map_err(mantra_types::MantraError::Validation)?;
        }
        Ok(Self {
            packages: [a, b],
            request,
            fits,
            held_for_left_out: [held_a, held_b],
            context,
            policy,
        })
    }

    pub fn package(&self, side: Side) -> &'a ModelPackage {
        match side {
            Side::A => self.packages[0],
            Side::B => self.packages[1],
        }
    }
}

/// `package` with the population parameters `values` names replaced; an id the package does not
/// declare is refused.
pub fn with_values(
    package: &ModelPackage,
    values: &BTreeMap<String, f64>,
) -> Result<ModelPackage, String> {
    let mut package = package.clone();
    for (id, value) in values {
        let parameter = package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|parameter| &parameter.id.0 == id)
            .ok_or_else(|| format!("`{id}` is no population parameter of the model"))?;
        parameter.value = *value;
    }
    package.compile().map_err(|error| error.to_string())?;
    Ok(package)
}

/// A kept fit with what the statistic reads of it.
pub struct Fitted {
    pub result: AnyFitResult,
    pub plan: ExecutableModelPlan,
    pub summary: FitSummary,
}

fn start_package(
    package: &ModelPackage,
    start: &StartSpec,
    other: Option<&AnyFitResult>,
) -> Result<ModelPackage, String> {
    match start {
        StartSpec::Package => Ok(package.clone()),
        StartSpec::Values { values, .. } => with_values(package, values),
        StartSpec::FromFitOfOther { mappings } => {
            let other = other.ok_or("the other model has no fit to start from")?;
            let source = serde_json::to_value(other.model()).map_err(|e| e.to_string())?;
            let document = serde_json::to_value(package).map_err(|e| e.to_string())?;
            let outcome = transfer_estimates(
                &source,
                document,
                &EstimateTransferRequest {
                    mappings: mappings.clone(),
                    only: None,
                    unmatched: Unmatched::KeepDeclared,
                },
            )
            .map_err(|error| format!("{error:?}"))?;
            mantra_model::load_model_package(&outcome.bytes)
                .map(|loaded| loaded.package)
                .map_err(|error| error.to_string())
        }
    }
}

/// One candidate fitted from each of its declared starts; the converged fit of lowest objective
/// is kept, the lowest of all where none converged.
pub fn fit_model(
    package: &ModelPackage,
    spec: &FitSpec,
    data: &SegmentedPopulation,
    policy: &RuntimePolicy,
    other: Option<&AnyFitResult>,
) -> Result<Fitted, String> {
    let declared = [StartSpec::Package];
    let starts: &[StartSpec] = if spec.starts.is_empty() {
        &declared
    } else {
        &spec.starts
    };
    let config = FitConfig {
        max_iterations: spec.max_iterations,
        population_prior: spec.population_prior.clone(),
        ..FitConfig::default()
    };
    let mut outcomes = Vec::new();
    let mut kept: Option<(AnyFitResult, ExecutableModelPlan, String)> = None;
    let mut iterations = 0;
    for start in starts {
        let fitted = start_package(package, start, other).and_then(|package| {
            let plan = mantra_fit::compile_with_held(&package, spec.held.as_ref(), data)
                .map_err(|error| error.to_string())?;
            // A simple hypothesis (every coordinate held) has nothing to step: every optimizer
            // reports its "fit" as the objective at the package's values (issue #382).
            let result = mantra_fit::fit_any(
                spec.optimizer,
                &plan,
                data,
                policy,
                &config,
                &LatentStructureSettings::default(),
            )
            .map_err(|error| error.to_string())?;
            Ok((result, plan))
        });
        match fitted {
            Ok((result, plan)) => {
                iterations += result.iterations().len();
                let objective = result.objective();
                outcomes.push(StartOutcome {
                    id: start.id().into(),
                    objective: Some(objective),
                    converged: result.converged(),
                    failure: None,
                });
                let better = match &kept {
                    None => true,
                    Some((best, _, _)) => {
                        (result.converged(), -objective) > (best.converged(), -best.objective())
                    }
                };
                if better && objective.is_finite() {
                    kept = Some((result, plan, start.id().into()));
                }
            }
            Err(failure) => outcomes.push(StartOutcome {
                id: start.id().into(),
                objective: None,
                converged: false,
                failure: Some(failure),
            }),
        }
    }
    let Some((result, plan, start)) = kept else {
        return Err(outcomes
            .iter()
            .filter_map(|outcome| {
                outcome
                    .failure
                    .as_ref()
                    .map(|failure| format!("start `{}`: {failure}", outcome.id))
            })
            .collect::<Vec<_>>()
            .join("; "));
    };
    let summary = FitSummary {
        objective: result.objective(),
        converged: result.converged(),
        iterations,
        boundary: result.boundary_diagnostics().len(),
        start,
        starts: if outcomes.len() > 1 {
            outcomes
        } else {
            Vec::new()
        },
        estimates: result
            .model()
            .parameters
            .iter()
            .map(|parameter| (parameter.id.0.clone(), parameter.value))
            .collect(),
    };
    Ok(Fitted {
        result,
        plan,
        summary,
    })
}

/// A dataset's analysis: the status, each kept fit's summary and, where both models were fitted,
/// the fits themselves.
pub struct DatasetAnalysis {
    pub raw: RawStatus,
    pub status: DatasetStatus,
    pub a: Option<FitSummary>,
    pub b: Option<FitSummary>,
    pub fits: Option<[LoadedFit; 2]>,
}

fn final_population(
    fitted: &Fitted,
    data: &SegmentedPopulation,
) -> Option<PopulationObjectiveDecomposition> {
    let mut population = fitted
        .result
        .objective_decomposition()?
        .final_point
        .as_ref()?
        .population
        .clone();
    let fingerprints = endpoint_fingerprints(&fitted.plan, data).ok()?;
    population.stamp_fingerprints(&fingerprints);
    Some(population)
}

/// Fits both candidates to `data` (the records of `document`) and computes the statistic.
pub fn analyse_dataset(
    pair: &Pair<'_>,
    document: &CanonicalEventDocument,
    data: &SegmentedPopulation,
) -> DatasetAnalysis {
    let request = pair.request;
    let starts_from_other = |side: Side| {
        pair.fits[usize::from(side == Side::B)]
            .starts
            .iter()
            .any(|start| matches!(start, StartSpec::FromFitOfOther { .. }))
    };
    let order = if starts_from_other(Side::A) {
        [Side::B, Side::A]
    } else {
        [Side::A, Side::B]
    };
    let mut fitted: BTreeMap<Side, Fitted> = BTreeMap::new();
    for side in order {
        let other = fitted.get(&side.other()).map(|fitted| &fitted.result);
        match fit_model(
            pair.package(side),
            &pair.fits[usize::from(side == Side::B)],
            data,
            pair.policy,
            other,
        ) {
            Ok(fit) => {
                fitted.insert(side, fit);
            }
            Err(reason) => {
                let summary = |side: Side| fitted.get(&side).map(|fitted| fitted.summary.clone());
                return DatasetAnalysis {
                    raw: RawStatus::FitFailed {
                        model: side,
                        reason: reason.clone(),
                    },
                    status: DatasetStatus::FitFailed {
                        model: side,
                        reason,
                    },
                    a: summary(Side::A),
                    b: summary(Side::B),
                    fits: None,
                };
            }
        }
    }
    let (a, b) = (
        fitted.remove(&Side::A).expect("fitted"),
        fitted.remove(&Side::B).expect("fitted"),
    );
    let summaries = (Some(a.summary.clone()), Some(b.summary.clone()));
    let endpoints = (final_population(&a, data), final_population(&b, data));
    let digest = mantra_project::identity::canonical_sha256(document).unwrap_or_default();
    let loaded = |side: Side, fitted: Fitted| LoadedFit {
        result: fitted.result,
        config: Some(FitConfig {
            max_iterations: pair.fits[usize::from(side == Side::B)].max_iterations,
            population_prior: pair.fits[usize::from(side == Side::B)]
                .population_prior
                .clone(),
            ..FitConfig::default()
        }),
        policy: pair.policy.clone(),
        events: document.clone(),
        model: pair.package(side).scientific_model.clone(),
        effective_digest: digest.clone(),
    };
    let fits = [loaded(Side::A, a), loaded(Side::B, b)];
    let raw = match crate::statistic::evidence(
        &fits[0],
        &fits[1],
        endpoints.0.as_ref().zip(endpoints.1.as_ref()),
    ) {
        Ok(evidence) => RawStatus::Fitted {
            evidence: Some(evidence),
            no_evidence: None,
        },
        Err(reason) => RawStatus::Fitted {
            evidence: None,
            no_evidence: Some(reason),
        },
    };
    let status = status_of(
        &raw,
        summaries.0.as_ref(),
        summaries.1.as_ref(),
        request,
        &pair.context,
    );
    DatasetAnalysis {
        raw,
        status,
        a: summaries.0,
        b: summaries.1,
        fits: Some(fits),
    }
}
