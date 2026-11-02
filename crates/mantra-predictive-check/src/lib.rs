//! Predictive checks (issue #87, slice 3; `docs/vpc.md`): the visual predictive check and its
//! prediction- and reference-corrected forms as typed summaries, computed once from a fitted plan,
//! the observed events and simulation replicates of the same design. The figures are drawn from
//! the summaries by `mantra-plot`; nothing here depends on a plot.

pub mod binless;
pub mod records;
pub mod vpc;

use mantra_data::SegmentedPopulation;
use mantra_engine::SimulationReport;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use records::{dose_times, observed_records, simulated_values, RecordKey};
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
    let endpoint = match (&request.endpoint, endpoints.as_slice()) {
        (Some(e), _) if endpoints.contains(e) => e.clone(),
        (Some(e), _) => {
            return Err(format!(
                "the model has no endpoint `{e}` (it has {})",
                endpoints.join(", ")
            ))
        }
        (None, [only]) => only.clone(),
        (None, _) => {
            return Err(format!(
                "the model has {} endpoints: name one ({})",
                endpoints.len(),
                endpoints.join(", ")
            ))
        }
    };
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
