//! Predictive checks (issue #87, slice 3; `docs/vpc.md`): the visual predictive check and its
//! prediction- and reference-corrected forms as typed summaries, computed once from a fitted plan,
//! the observed events and simulation replicates of the same design. The figures are drawn from
//! the summaries by `mantra-plot`; nothing here depends on a plot.

pub mod binless;
pub mod nca;
pub mod opnca;
pub mod records;
pub mod vpc;

use mantra_data::SegmentedPopulation;
use mantra_engine::SimulationReport;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use nca::{NcaCheckRequest, NcaCheckSummary, Provider};
use records::{dose_times, observed_records, simulated_values, simulated_values_of, RecordKey};
use std::collections::BTreeMap;
use vpc::{Stratify, VpcInputs, VpcRequest, VpcSummary, XVariable};

/// A reference dataset for a reference-corrected check: its events (record-matched to the
/// analysis dataset) and, for the variability correction, its simulations.
pub struct Reference<'a> {
    pub population: &'a SegmentedPopulation,
    pub simulation: Option<&'a SimulationReport>,
}

fn stratum_of(stratify: &Stratify, subject: &mantra_data::SubjectEvents) -> Result<String, String> {
    let levels = mantra_engine::covariates::resolve_subject_categorical_covariates(subject);
    if let Some(level) = levels
        .iter()
        .find(|(k, _)| k.0 == stratify.covariate)
        .map(|(_, v)| v)
    {
        if stratify.breaks.is_some() {
            return Err(format!(
                "`{}` is a categorical covariate: it takes no breaks",
                stratify.covariate
            ));
        }
        return Ok(format!("{} = {level}", stratify.covariate));
    }
    let values = mantra_engine::covariates::resolve_subject_covariates(subject);
    let Some(value) = values
        .iter()
        .find(|(k, _)| k.0 == stratify.covariate)
        .map(|(_, v)| *v)
    else {
        return Err(format!(
            "subject {} has no baseline value of `{}`: a stratum is read from a declared covariate, never inferred",
            subject.subject.0, stratify.covariate
        ));
    };
    let Some(breaks) = &stratify.breaks else {
        return Err(format!(
            "`{}` is numeric: declare its breaks",
            stratify.covariate
        ));
    };
    let i = breaks.partition_point(|b| *b <= value);
    Ok(match i {
        0 => format!("{} < {}", stratify.covariate, breaks[0]),
        i if i == breaks.len() => format!("{} >= {}", stratify.covariate, breaks[i - 1]),
        i => format!(
            "{} in [{}, {})",
            stratify.covariate,
            breaks[i - 1],
            breaks[i]
        ),
    })
}

/// What a VPC is computed from: the fitted plan and its package's semantic hash, the observed
/// events, and the simulation of them.
pub struct VpcSources<'a> {
    /// The fitted model the simulation was made from; its population predictions correct the
    /// check where it is corrected.
    pub plan: &'a ExecutableModelPlan,
    /// The fitted package's semantic hash; the simulation must carry the same.
    pub model_hash: &'a str,
    pub population: &'a SegmentedPopulation,
    /// The events' time unit, where they declare one.
    pub time_unit: Option<String>,
    pub simulation: &'a SimulationReport,
    pub reference: Option<Reference<'a>>,
}

/// The endpoint a check names, or the model's only one.
fn resolve_endpoint(requested: Option<&String>, endpoints: &[String]) -> Result<String, String> {
    match (requested, endpoints) {
        (Some(e), _) if endpoints.contains(e) => Ok(e.clone()),
        (Some(e), _) => Err(format!(
            "the model has no endpoint `{e}` (it has {})",
            endpoints.join(", ")
        )),
        (None, [only]) => Ok(only.clone()),
        (None, _) => Err(format!(
            "the model has {} endpoints: name one ({})",
            endpoints.len(),
            endpoints.join(", ")
        )),
    }
}

/// Whether endpoint `index` of `plan` has a continuous predictive distribution, which a VPC of
/// quantiles compares; a discrete, time-to-event or state-space endpoint is refused by name. A
/// user-written `custom` likelihood is taken as continuous, and the note says so.
fn continuous_endpoint(plan: &ExecutableModelPlan, index: usize) -> Result<Option<String>, String> {
    use mantra_model::{LikelihoodFamily as F, ResidualError};
    let endpoint = &plan.endpoints[index];
    let ResidualError::Custom(custom) = &endpoint.residual else {
        return Ok(None);
    };
    let refused = |what: &str| {
        Err(format!(
            "endpoint `{}` has a {} likelihood ({what}): a VPC of quantiles compares a continuous \
             variable, and the check this endpoint needs ({}) is not built yet",
            endpoint.id.0,
            custom.family.name(),
            match custom.family {
                F::ExponentialTte => "a Kaplan-Meier check of the event times",
                F::HiddenMarkovLikelihood => "a check of the decoded states",
                _ => "the probability of each category or count per bin",
            }
        ))
    };
    match custom.family {
        F::Poisson | F::NegativeBinomial | F::BernoulliLogit => refused("discrete"),
        F::Distribution(d) if d.is_discrete() => refused("discrete"),
        F::ExponentialTte => refused("time to event"),
        F::MixedLikelihood => refused("a mixture with point masses"),
        F::ObservedLagLikelihood => refused("conditional on the previous observation"),
        F::HiddenMarkovLikelihood => refused("a latent state chain"),
        F::Distribution(_) => Ok(None),
        F::UserDefined => Ok(Some(format!(
            "endpoint `{}` has a custom likelihood, compared as a continuous variable",
            endpoint.id.0
        ))),
    }
}

/// The VPC of `sources` under `request`.
pub fn vpc(
    sources: VpcSources,
    request: &VpcRequest,
    policy: &RuntimePolicy,
) -> Result<VpcSummary, String> {
    let VpcSources {
        plan,
        model_hash,
        population,
        time_unit,
        simulation,
        reference,
    } = sources;
    if simulation.model_hash != model_hash {
        return Err(format!(
            "the simulation is of the model with semantic hash {}, not the fitted model ({model_hash}): \
             simulate the fitted model (`mantra simulate --fit`)",
            simulation.model_hash
        ));
    }
    if let Some(reference) = reference.as_ref().and_then(|r| r.simulation) {
        if reference.model_hash != model_hash {
            return Err(format!(
                "the reference simulation is of the model with semantic hash {}, not the fitted model ({model_hash})",
                reference.model_hash
            ));
        }
    }
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let endpoint = resolve_endpoint(request.endpoint.as_ref(), &endpoints)?;
    let index = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == endpoint)
        .expect("resolved above");
    let custom_note = continuous_endpoint(plan, index)?;
    let records = observed_records(plan, population, policy)?;
    let mut x: BTreeMap<RecordKey, f64> = BTreeMap::new();
    let mut strata: BTreeMap<RecordKey, String> = BTreeMap::new();
    for subject in &population.subjects {
        let doses = dose_times(subject);
        let stratum = request
            .stratify
            .as_ref()
            .map(|s| stratum_of(s, subject))
            .transpose()?;
        for r in records.iter().filter(|r| r.subject == subject.subject.0) {
            let value = match request.x {
                XVariable::Time => Some(r.time),
                XVariable::TimeAfterDose => doses
                    .iter()
                    .rev()
                    .find(|d| **d <= r.time)
                    .map(|d| r.time - d),
            };
            if let Some(v) = value {
                x.insert(r.key(), v);
            }
            if let Some(s) = &stratum {
                strata.insert(r.key(), s.clone());
            }
        }
    }
    let read = simulated_values(simulation, &records, &endpoints[0])?;
    let (simulated, replicates) = (read.values, read.replicates);
    if replicates < 2 {
        return Err(format!(
            "a VPC needs at least two simulated replicates ({replicates} given)"
        ));
    }
    // A reference dataset matched record by record.
    let mut reference_pred = None;
    let mut reference_simulated = None;
    if let Some(reference) = &reference {
        let reference_records = observed_records(plan, reference.population, policy)?;
        let mut map = BTreeMap::new();
        for r in &reference_records {
            map.insert(r.key(), r.pred);
        }
        let missing: Vec<String> = records
            .iter()
            .filter(|r| !map.contains_key(&r.key()))
            .take(5)
            .map(|r| format!("subject {} row {}", r.subject, r.source_row))
            .collect();
        if !missing.is_empty() || map.len() != records.len() {
            return Err(format!(
                "the reference dataset is not record-matched to the analysis dataset ({} records against {}; unmatched: {})",
                map.len(),
                records.len(),
                missing.join(", ")
            ));
        }
        reference_pred = Some(map);
        if let Some(sim) = reference.simulation {
            reference_simulated =
                Some(simulated_values(sim, &reference_records, &endpoints[0])?.values);
        }
    }
    let inputs = VpcInputs {
        records: &records,
        x: &x,
        strata: &strata,
        simulated: &simulated,
        replicates,
        reference_pred: reference_pred.as_ref(),
        reference_simulated: reference_simulated.as_ref(),
    };
    let mut summary = vpc::summarize(request, &endpoint, &inputs)?;
    summary.time_unit = time_unit;
    summary.notes.extend(custom_note);
    if read.grid_records > 0 {
        summary.notes.push(format!(
            "{} time-grid records of the simulation are not compared: a VPC compares the design's records",
            read.grid_records
        ));
    }
    if let Some(fitted) = &simulation.provenance.fitted_estimates {
        summary
            .sources
            .insert("fitted_estimates".into(), fitted.digest.clone());
        if let Some(bundle) = &fitted.bundle_id {
            summary.sources.insert("fit_bundle".into(), bundle.clone());
        }
    }
    summary
        .sources
        .insert("model_hash".into(), simulation.model_hash.clone());
    summary.sources.insert(
        "events_fingerprint".into(),
        mantra_data::scenario_fingerprint(population).unwrap_or_default(),
    );
    summary.sources.insert(
        "simulation_seed".into(),
        simulation.provenance.seed.to_string(),
    );
    if !simulation.failures.is_empty() {
        summary.notes.push(format!(
            "{} subject-replicate simulations failed: {}",
            simulation.failures.len(),
            simulation
                .failures
                .iter()
                .take(5)
                .map(|f| format!(
                    "subject {} replicate {} ({})",
                    f.subject.0, f.replicate, f.message
                ))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    Ok(summary)
}

/// What an NCA check is computed from: the model's endpoints and semantic hash (the fitted one
/// where the check is of a fit), the observed events and the simulation of them.
pub struct NcaSources<'a> {
    pub endpoints: &'a [String],
    pub model_hash: &'a str,
    pub population: &'a SegmentedPopulation,
    /// The events' time unit, where they declare one.
    pub time_unit: Option<String>,
    pub simulation: &'a SimulationReport,
}

/// Every observation-class record of `population`, keyed as a simulation keys it.
fn observation_keys(population: &SegmentedPopulation, first_endpoint: &str) -> Vec<RecordKey> {
    use mantra_data::EventKind as E;
    let mut keys = Vec::new();
    for subject in &population.subjects {
        for r in &subject.events {
            if matches!(
                r.event,
                E::Observation { .. }
                    | E::CensoredObservation { .. }
                    | E::MissingObservation
                    | E::ExcludedObservation { .. }
                    | E::AggregateObservation { .. }
            ) {
                keys.push((
                    subject.subject.0.clone(),
                    r.source_row,
                    r.endpoint
                        .as_ref()
                        .map_or_else(|| first_endpoint.to_string(), |e| e.0.clone()),
                ));
            }
        }
    }
    keys
}

/// The NCA check of `sources` under `request`; `opnca` runs the metrics the request gives to
/// opnca, and is required where it names any.
pub fn nca_check(
    sources: NcaSources,
    request: &NcaCheckRequest,
    opnca: Option<&opnca::Opnca>,
) -> Result<NcaCheckSummary, String> {
    let NcaSources {
        endpoints,
        model_hash,
        population,
        time_unit,
        simulation,
    } = sources;
    if simulation.model_hash != model_hash {
        return Err(format!(
            "the simulation is of the model with semantic hash {}, not the checked model ({model_hash})",
            simulation.model_hash
        ));
    }
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the NCA check request is invalid: {}",
            problems.join("; ")
        ));
    }
    let endpoint = resolve_endpoint(request.endpoint.as_ref(), endpoints)?;
    let first = &endpoints[0];
    let profiles = nca::profiles(population, &endpoint, first, request)?;
    if profiles.is_empty() {
        return Err(format!(
            "no subject has a record of `{endpoint}` after a dose: there is no profile to check"
        ));
    }
    let read = simulated_values_of(simulation, observation_keys(population, first), first)?;
    if read.replicates < 2 {
        return Err(format!(
            "an NCA check needs at least two simulated replicates ({} given)",
            read.replicates
        ));
    }
    let (instances, observed_blq, absent) =
        nca::instances(&profiles, &read.values, read.replicates, request)?;
    let mut providers = vec![nca::ProviderRecord {
        provider: Provider::Mantra,
        version: format!("mantra {}", env!("CARGO_PKG_VERSION")),
        arguments: Vec::new(),
        input_digest: None,
        reported: BTreeMap::new(),
    }];
    let opnca_metrics: Vec<nca::NcaMetric> = request
        .metrics
        .iter()
        .filter(|m| m.provider == Provider::Opnca)
        .map(|m| m.metric)
        .collect();
    let mut opnca_values = BTreeMap::new();
    if !opnca_metrics.is_empty() {
        let Some(opnca) = opnca else {
            return Err(
                "the request names opnca as a provider and no opnca binary was given".into(),
            );
        };
        let (values, record) = opnca::run(opnca, request, &profiles, &instances, &opnca_metrics)?;
        for (metric, column) in opnca_metrics.iter().zip(values) {
            opnca_values.insert(*metric, column);
        }
        providers.push(record);
    }
    let mut metrics = Vec::new();
    for m in &request.metrics {
        let values: Vec<nca::MetricValue> = match m.provider {
            Provider::Mantra => instances
                .iter()
                .map(|instance| match &instance.samples {
                    Err(reason) => nca::MetricValue::not_estimable(reason.clone()),
                    Ok(samples) => nca::mantra_metric(
                        m.metric,
                        samples,
                        profiles[instance.profile].route,
                        request.integration,
                    ),
                })
                .collect(),
            Provider::Opnca => opnca_values
                .get(&m.metric)
                .cloned()
                .expect("every opnca metric was run"),
        };
        metrics.push(nca::metric_check(
            *m,
            &profiles,
            read.replicates,
            &values,
            request,
        ));
    }
    let mut notes = Vec::new();
    if read.grid_records > 0 {
        notes.push(format!(
            "{} time-grid records of the simulation are not profiled: the check profiles the design's records",
            read.grid_records
        ));
    }
    if absent > 0 {
        notes.push(format!(
            "{absent} simulated profiles have no value at some record (a failed subject simulation) and stay              in the denominators as `simulation_absent`"
        ));
    }
    let mut sources = BTreeMap::new();
    sources.insert("model_hash".into(), simulation.model_hash.clone());
    sources.insert(
        "events_fingerprint".into(),
        mantra_data::scenario_fingerprint(population).unwrap_or_default(),
    );
    sources.insert(
        "simulation_seed".into(),
        simulation.provenance.seed.to_string(),
    );
    if let Some(fitted) = &simulation.provenance.fitted_estimates {
        sources.insert("fitted_estimates".into(), fitted.digest.clone());
        if let Some(bundle) = &fitted.bundle_id {
            sources.insert("fit_bundle".into(), bundle.clone());
        }
    }
    Ok(NcaCheckSummary {
        schema_version: nca::NCA_SUMMARY_SCHEMA.into(),
        request: request.clone(),
        request_digest: vpc::digest(request),
        endpoint,
        time_unit,
        replicates: read.replicates,
        profiles: profiles
            .iter()
            .zip(observed_blq)
            .map(|(p, blq)| nca::ProfileSummary {
                id: p.id.clone(),
                subject: p.subject.clone(),
                dose_index: p.dose_index,
                dose_time: p.dose_time,
                dose_amount: p.dose_amount,
                route: p.route,
                records: p.records.len(),
                blq,
                missing: p.missing,
                excluded: p.excluded,
            })
            .collect(),
        absent_simulated_profiles: absent,
        metrics,
        providers,
        notes,
        sources,
    })
}
