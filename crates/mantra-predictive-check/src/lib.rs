//! Predictive checks (issue #87, slice 3; `docs/vpc.md`): the visual predictive check and its
//! prediction- and reference-corrected forms as typed summaries, computed once from a fitted plan,
//! the observed events and simulation replicates of the same design. The figures are drawn from
//! the summaries by `mantra-plot`; nothing here depends on a plot.

pub mod binless;
pub mod categorical;
pub mod comparison;
mod composite;
pub mod derived;
pub mod event_process;
pub mod frem;
pub mod incidence;
pub mod multinomial_spline;
pub mod nca;
pub mod opnca;
pub mod records;
pub mod selection;
pub mod state_occupancy;
pub mod survival;
pub mod vpc;

use mantra_data::SegmentedPopulation;
use mantra_engine::SimulationReport;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use nca::{NcaCheckRequest, NcaCheckSummary, Provider};
use records::{
    dose_times, has_model_events, observed_records, response_records, simulated_values,
    simulated_values_of, with_reference_predictions, RecordKey,
};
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
        if let Some(declared) = &stratify.levels {
            if !declared.iter().any(|l| l == &level.to_string()) {
                return Err(format!(
                    "subject {} is at level `{level}` of `{}`, which stratify.levels does not list ({})",
                    subject.subject.0,
                    stratify.covariate,
                    declared.join(", ")
                ));
            }
        }
        return Ok(stratify.level_name(&level.to_string()));
    }
    let values = mantra_engine::covariates::resolve_subject_covariates(subject);
    let Some(value) = values
        .iter()
        .find(|(k, _)| k.0 == stratify.covariate)
        .map(|(_, v)| *v)
    else {
        if stratify.missing == vpc::MissingStratum::Stratum {
            return Ok(stratify.missing_name());
        }
        return Err(format!(
            "subject {} has no baseline value of `{}`: a stratum is read from a declared covariate, never inferred (`stratify.missing: stratum` makes these subjects a stratum of their own)",
            subject.subject.0, stratify.covariate
        ));
    };
    if stratify.levels.is_some() {
        return Err(format!(
            "`{}` is numeric: it takes breaks, not levels",
            stratify.covariate
        ));
    }
    let Some(breaks) = &stratify.breaks else {
        return Err(format!(
            "`{}` is numeric: declare its breaks",
            stratify.covariate
        ));
    };
    Ok(stratify.interval_name(breaks, breaks.partition_point(|b| *b <= value)))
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
    /// A FREM simulation's experiment and drawn covariates (issue #405): required of a FREM
    /// plan, refused of any other.
    pub frem: Option<frem::FremContext<'a>>,
}

/// The records a check compares: a FREM plan's response records only with its simulation's
/// experiment (issue #405), every other plan's observation-class records.
fn check_records(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    frem_context: Option<&frem::FremContext<'_>>,
) -> Result<Vec<records::CheckRecord>, String> {
    match (frem_context, plan.frem()) {
        (Some(_), Some(_)) => records::response_records(plan, population),
        (Some(_), None) => Err(
            "a FREM simulation was given for a model with no FREM covariate block: simulate it \
             with `mantra simulate`"
                .into(),
        ),
        (None, _) => observed_records(plan, population),
    }
}

/// The FREM section of a check of `sources`, after refusing a stratum or selection on a covariate
/// the joint experiment draws; `None` for any other plan.
fn frem_section(
    sources: &VpcSources,
    stratify: Option<&Stratify>,
    selection: Option<&selection::RecordSelection>,
    quantiles: &[f64],
    kind: mantra_types::quantile::QuantileType,
    interval: f64,
) -> Result<Option<frem::FremCheck>, String> {
    let Some(context) = &sources.frem else {
        return Ok(None);
    };
    frem::refuse_drawn_covariates(
        sources.plan,
        context,
        frem::read_covariates(stratify, selection),
    )?;
    frem::frem_check(
        sources.plan,
        sources.population,
        context,
        sources.simulation.provenance.replicates,
        quantiles,
        kind,
        interval,
    )
    .map(Some)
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

/// The families that exist only for event times (docs/likelihood-library.md); `exponential`,
/// `weibull` and `lognormal` also model a continuous variable and stay one (issue #324).
fn event_time_only(d: mantra_model::DistributionFamily) -> bool {
    use mantra_model::DistributionFamily as D;
    matches!(d, D::WeibullPh | D::Gompertz | D::LogLogistic)
}

/// The emission of each latent state of hidden-Markov endpoint `index`: its own chain's states
/// for a `hidden_markov_likelihood`, its member's for a shared chain (issue #386). Empty for any
/// other endpoint.
fn hidden_emissions(
    plan: &ExecutableModelPlan,
    index: usize,
) -> Vec<&mantra_model::CompiledHiddenState> {
    use mantra_model::ResidualError;
    if let ResidualError::Custom(custom) = &plan.endpoints[index].residual {
        if let Some(chain) = &custom.hidden_markov {
            return chain.states.iter().collect();
        }
    }
    plan.hidden_markov_chains
        .iter()
        .flat_map(|chain| &chain.members)
        .filter(|member| member.endpoint == index)
        .flat_map(|member| &member.states)
        .collect()
}

/// Whether an emission (or any compiled likelihood) is a law of a discrete variable: a count,
/// binary or discrete library family, or a mixture of point masses and discrete distributions.
fn discrete_law(custom: &mantra_model::CompiledCustomLikelihood) -> bool {
    use mantra_model::LikelihoodFamily as F;
    match custom.family {
        F::Poisson | F::NegativeBinomial | F::BernoulliLogit => true,
        F::Distribution(d) => d.is_discrete(),
        F::MixedLikelihood => discrete_mixture(custom),
        _ => false,
    }
}

/// The first latent state of hidden-Markov endpoint `index` whose emission is not discrete, if
/// any; `None` where every state emits a discrete law (issue #405), which a categorical check
/// compares.
fn non_discrete_emission(plan: &ExecutableModelPlan, index: usize) -> Option<String> {
    hidden_emissions(plan, index)
        .into_iter()
        .find(|state| !discrete_law(&state.emission))
        .map(|state| state.id.0.clone())
}

/// The first latent state of hidden-Markov endpoint `index` whose emission is not a continuous
/// library distribution (a discrete or event-time-only family, or a mixture), if any.
fn non_continuous_emission(plan: &ExecutableModelPlan, index: usize) -> Option<String> {
    use mantra_model::LikelihoodFamily as F;
    hidden_emissions(plan, index)
        .into_iter()
        .find(|state| {
            !matches!(state.emission.family,
                F::Distribution(d) if !d.is_discrete() && !event_time_only(d))
        })
        .map(|state| state.id.0.clone())
}

/// Whether endpoint `index` of `plan` has a continuous predictive distribution, which a VPC of
/// quantiles compares; a discrete, time-to-event or state-space endpoint is refused by name. A
/// hidden-Markov endpoint every state of which emits a continuous library distribution is one:
/// its records' predictive distribution is a mixture over the chain's paths, which the simulation
/// draws, path first. A user-written `custom` likelihood is taken as continuous, and the note says
/// so.
fn continuous_endpoint(plan: &ExecutableModelPlan, index: usize) -> Result<Option<String>, String> {
    use mantra_model::{LikelihoodFamily as F, ResidualError};
    let endpoint = &plan.endpoints[index];
    let ResidualError::Custom(custom) = &endpoint.residual else {
        return Ok(None);
    };
    let refused = |what: &str| {
        Err(format!(
            "endpoint `{}` has a {} likelihood ({what}): a VPC of quantiles compares a continuous \
             variable, and this endpoint needs {}",
            endpoint.id.0,
            custom.family.name(),
            match custom.family {
                F::TimeToEvent if declares_event_process(endpoint) => {
                    "a check of its event process, `mantra.event-process-vpc-request/v1alpha1`"
                }
                F::ExponentialTte | F::TimeToEvent => {
                    "a Kaplan-Meier check, `mantra.survival-vpc-request/v1alpha1`"
                }
                F::Distribution(d) if event_time_only(d) => {
                    "a Kaplan-Meier check, `mantra.survival-vpc-request/v1alpha1`"
                }
                F::HiddenMarkovLikelihood | F::HiddenMarkovMember
                    if non_discrete_emission(plan, index).is_none() =>
                {
                    "a categorical check, `mantra.categorical-vpc-request/v1alpha1` (every state \
                     emits a discrete law); its states are checked by \
                     `mantra.state-occupancy-vpc-request/v1alpha1`"
                }
                F::HiddenMarkovLikelihood | F::HiddenMarkovMember => {
                    "a check of each state's records apart: a chain whose every state emits a \
                     continuous distribution is compared as continuous, one whose every state \
                     emits a discrete law by a categorical check, and its states by \
                     `mantra.state-occupancy-vpc-request/v1alpha1`"
                }
                F::Poisson | F::NegativeBinomial | F::BernoulliLogit => {
                    "a categorical check, `mantra.categorical-vpc-request/v1alpha1`"
                }
                F::Distribution(d) if d.is_discrete() => {
                    "a categorical check, `mantra.categorical-vpc-request/v1alpha1`"
                }
                F::MixedLikelihood if discrete_mixture(custom) => {
                    "a categorical check, `mantra.categorical-vpc-request/v1alpha1`"
                }
                F::ObservedLagLikelihood if discrete_transitions(custom) => {
                    "a categorical check, `mantra.categorical-vpc-request/v1alpha1`"
                }
                _ => "a check of its own, not built yet",
            }
        ))
    };
    match custom.family {
        F::Poisson | F::NegativeBinomial | F::BernoulliLogit => refused("discrete"),
        F::Distribution(d) if d.is_discrete() => refused("discrete"),
        F::ExponentialTte | F::TimeToEvent => refused("time to event"),
        F::Distribution(d) if event_time_only(d) => refused("time to event"),
        F::MixedLikelihood if discrete_mixture(custom) => {
            refused("a mixture of point masses and discrete distributions")
        }
        // A mixture with a continuous component (issue #405): its values are compared by
        // quantiles, which a point mass's ties leave defined, and each bin reports the fraction at
        // each point mass, which the quantiles alone hide.
        F::MixedLikelihood => Ok(Some(format!(
            "endpoint `{}` is a mixture with a continuous component ({}): its values are compared \
             by quantiles, and each bin gives the fraction of values at each point mass{}",
            endpoint.id.0,
            continuous_component(custom).unwrap_or("its components not compiled"),
            if mixture_atoms(custom).is_empty() {
                " (it has none)"
            } else {
                ""
            }
        ))),
        F::ObservedLagLikelihood => refused("conditional on the previous observation"),
        F::HiddenMarkovLikelihood | F::HiddenMarkovMember => {
            match non_continuous_emission(plan, index) {
                None => Ok(None),
                Some(state) => refused(&format!(
                    "a latent state chain whose state `{state}` emits a discrete, event-time or \
                     mixture distribution"
                )),
            }
        }
        F::Distribution(_) => Ok(None),
        // Issue #22: a measurement of a state with process noise, continuous; its replicates are
        // the Euler-Maruyama simulator's.
        F::KalmanInnovation => Ok(Some(format!(
            "endpoint `{}` observes a state with process noise, compared as a continuous variable",
            endpoint.id.0
        ))),
        // Issue #501: each replicate's records are drawn from the law around its own curve.
        F::GeometricDistance => Ok(Some(format!(
            "endpoint `{}` is scored by its distance to the curve, compared as a continuous \
             variable at its recorded times",
            endpoint.id.0
        ))),
        F::UserDefined => Ok(Some(format!(
            "endpoint `{}` has a custom likelihood, compared as a continuous variable",
            endpoint.id.0
        ))),
    }
}

/// A plan with model-triggered events (issue #194) is checked only where the check reads no dose
/// time of the design (issue #393): the doses its rules generate are not in the observed events and
/// fall at another time in each replicate, so a time after dose or a dose number read from the
/// design would not be the one the simulated value followed. `x: time`, covariate selections and
/// strata read no dose.
fn design_doses_are_complete(
    plan: &ExecutableModelPlan,
    x: XVariable,
    selection: Option<&selection::RecordSelection>,
) -> Result<(), String> {
    if !has_model_events(plan) {
        return Ok(());
    }
    let reads = if x == XVariable::TimeAfterDose {
        Some("`x: time_after_dose`")
    } else if selection.is_some_and(|s| s.doses.is_some()) {
        Some("a selection by dose number (`select.doses`)")
    } else if selection
        .and_then(|s| s.time)
        .is_some_and(|w| w.on == XVariable::TimeAfterDose)
    {
        Some("a time window after dose (`select.time.on: time_after_dose`)")
    } else {
        None
    };
    match reads {
        None => Ok(()),
        Some(what) => Err(format!(
            "{what} reads the dose times of the observed design, and this model's `model_events` \
             rules generate doses that are not in it and fall at another time in each replicate; \
             check it against `x: time`, selecting records by time or by covariates"
        )),
    }
}

/// What a continuous check decides from its request and the model alone: the request's own
/// problems, the endpoint, its family (with the note a custom likelihood adds), whether a
/// correction can divide by PRED there, and whether the design's doses are complete.
fn continuous_head(
    plan: &ExecutableModelPlan,
    request: &VpcRequest,
) -> Result<(String, Option<String>), String> {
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
    let chain = !hidden_emissions(plan, index).is_empty();
    let reads_chain = request
        .reference_prediction
        .as_ref()
        .is_some_and(vpc::ReferencePrediction::reads_chain);
    if request.correction != vpc::Correction::None && chain && !reads_chain {
        return Err(format!(
            "endpoint `{endpoint}` has a hidden-Markov likelihood: a corrected check divides by \
             PRED, and a record's typical value under a latent state chain depends on the state it \
             is in; declare `reference_prediction` `hidden_state` (one state's mean emission) or \
             `chain_marginal` (the mean over the chain's state probabilities with no record read), \
             or compare its records uncorrected (`correction: none`)"
        ));
    }
    if reads_chain && !chain {
        return Err(format!(
            "reference_prediction `{}` reads a hidden-Markov chain, and endpoint `{endpoint}` has \
             none",
            if matches!(
                request.reference_prediction,
                Some(vpc::ReferencePrediction::ChainMarginal)
            ) {
                "chain_marginal"
            } else {
                "hidden_state"
            }
        ));
    }
    design_doses_are_complete(plan, request.x, request.select.as_ref())?;
    Ok((endpoint, custom_note))
}

/// What a categorical or Kaplan-Meier check decides from the model alone: the endpoint, its
/// family and whether the design's doses are complete.
fn prepared_head(
    plan: &ExecutableModelPlan,
    requested: Option<&String>,
    x_variable: XVariable,
    selection: Option<&selection::RecordSelection>,
    family: fn(&ExecutableModelPlan, usize) -> Result<(), String>,
) -> Result<String, String> {
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let endpoint = resolve_endpoint(requested, &endpoints)?;
    let index = plan
        .endpoints
        .iter()
        .position(|e| e.id.0 == endpoint)
        .expect("resolved above");
    family(plan, index)?;
    design_doses_are_complete(plan, x_variable, selection)?;
    Ok(endpoint)
}

/// What a derived-metric check decides from its request and the model alone: the request's own
/// problems, each endpoint its rules read and its family, and that no rule generates doses.
fn derived_head(
    plan: &ExecutableModelPlan,
    request: &derived::DerivedMetricVpcRequest,
) -> Result<(), String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the derived-metric VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    composite::compile(plan, &request.scores)?;
    for (endpoint, as_time) in &request.endpoints() {
        if request.scores.iter().any(|s| s.id.0 == *endpoint) {
            if *as_time {
                return Err(format!(
                    "`{endpoint}` is a composite score, which has assessments, not an event time"
                ));
            }
            continue;
        }
        let index = endpoints
            .iter()
            .position(|e| e == endpoint)
            .ok_or_else(|| {
                format!(
                    "the model has no endpoint `{endpoint}` (it has {})",
                    endpoints.join(", ")
                )
            })?;
        if *as_time {
            event_time_endpoint(plan, index)?;
        } else {
            valued_endpoint(plan, index)?;
        }
    }
    if has_model_events(plan) {
        return Err(
            "a derived-metric check reads the observed design's dose times (each metric's \
             interpolation breaks at them), and this model's `model_events` rules generate doses \
             that are not in it and fall at another time in each replicate; a continuous, \
             categorical or Kaplan-Meier check against `x: time` reads no dose"
                .into(),
        );
    }
    Ok(())
}

/// A request of one of the six check families, for [`check_design`].
#[derive(Debug, Clone, Copy)]
pub enum DesignRequest<'a> {
    Continuous(&'a VpcRequest),
    Categorical(&'a categorical::CategoricalVpcRequest),
    Survival(&'a survival::SurvivalVpcRequest),
    EventProcess(&'a event_process::EventProcessVpcRequest),
    Derived(&'a derived::DerivedMetricVpcRequest),
    StateOccupancy(&'a state_occupancy::StateOccupancyVpcRequest),
}

/// Every check a predictive check makes of its request against the model and the observed events
/// before it reads a simulation (issue #384, `mantra document check --context`): the same
/// functions the check calls, so a request that passes here fails a check only on its
/// simulation. Returns the endpoints the check reads.
pub fn check_design(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: DesignRequest<'_>,
) -> Result<Vec<String>, String> {
    let (endpoints, stratify, selection) = match request {
        DesignRequest::Continuous(r) => (
            vec![continuous_head(plan, r)?.0],
            r.stratify.as_ref(),
            r.select.as_ref(),
        ),
        DesignRequest::Categorical(r) => {
            let problems = r.problems();
            if !problems.is_empty() {
                return Err(format!(
                    "the categorical VPC request is invalid: {}",
                    problems.join("; ")
                ));
            }
            (
                vec![prepared_head(
                    plan,
                    r.endpoint.as_ref(),
                    r.x,
                    r.select.as_ref(),
                    discrete_endpoint,
                )?],
                r.stratify.as_ref(),
                r.select.as_ref(),
            )
        }
        DesignRequest::Survival(r) => {
            let problems = r.problems();
            if !problems.is_empty() {
                return Err(format!(
                    "the Kaplan-Meier VPC request is invalid: {}",
                    problems.join("; ")
                ));
            }
            (
                vec![prepared_head(
                    plan,
                    r.endpoint.as_ref(),
                    XVariable::Time,
                    r.select.as_ref(),
                    event_time_endpoint,
                )?],
                r.stratify.as_ref(),
                r.select.as_ref(),
            )
        }
        DesignRequest::EventProcess(r) => (
            vec![event_process_head(plan, r)?.0],
            r.stratify.as_ref(),
            r.select.as_ref(),
        ),
        DesignRequest::StateOccupancy(r) => {
            let problems = r.problems();
            if !problems.is_empty() {
                return Err(format!(
                    "the state-occupancy VPC request is invalid: {}",
                    problems.join("; ")
                ));
            }
            if plan.frem().is_some() {
                return Err(
                    "a state-occupancy check decodes a chain at the response effects' conditional \
                     mode; a FREM model's decoding is not built"
                        .into(),
                );
            }
            (
                resolve_chain(plan, r.chain.as_ref())?.members,
                r.stratify.as_ref(),
                None,
            )
        }
        DesignRequest::Derived(r) => {
            derived_head(plan, r)?;
            (
                r.endpoints().into_iter().map(|(e, _)| e).collect(),
                r.stratify.as_ref(),
                r.select.as_ref(),
            )
        }
    };
    if let Some(stratify) = stratify {
        for subject in &population.subjects {
            stratum_of(stratify, subject)?;
        }
    }
    if let Some(selection) = selection {
        let records = records::response_records(plan, population)?;
        selection::apply_to(selection, population, &endpoints, records)?;
    }
    Ok(endpoints)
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
        frem: frem_context,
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
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let (endpoint, custom_note) = continuous_head(plan, request)?;
    let frem_check = frem_section(
        &VpcSources {
            plan,
            model_hash,
            population,
            time_unit: None,
            simulation,
            reference: None,
            frem: frem_context,
        },
        request.stratify.as_ref(),
        request.select.as_ref(),
        &request.quantiles,
        request.quantile_type,
        request.interval,
    )?;
    let mut records = check_records(plan, population, frem_context.as_ref())?;
    if request.correction != vpc::Correction::None {
        with_reference_predictions(
            plan,
            population,
            policy,
            request.reference_prediction.as_ref(),
            &endpoint,
            &mut records,
        )?;
    }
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
        let mut reference_records =
            check_records(plan, reference.population, frem_context.as_ref())?;
        with_reference_predictions(
            plan,
            reference.population,
            policy,
            request.reference_prediction.as_ref(),
            &endpoint,
            &mut reference_records,
        )?;
        let mut map = BTreeMap::new();
        for r in &reference_records {
            map.insert(r.key(), r.pred.expect("filled above"));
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
    let (records, selection) = select(request.select.as_ref(), population, &endpoint, records)?;
    let atoms = endpoint_atoms(
        plan,
        endpoints
            .iter()
            .position(|e| *e == endpoint)
            .expect("resolved"),
    );
    let inputs = VpcInputs {
        records: &records,
        x: &x,
        strata: &strata,
        simulated: &simulated,
        replicates,
        reference_pred: reference_pred.as_ref(),
        reference_simulated: reference_simulated.as_ref(),
        atoms: &atoms,
    };
    let mut summary = vpc::summarize(request, &endpoint, &inputs)?;
    if !atoms.is_empty()
        && matches!(
            request.binning,
            vpc::Binning::Binless {
                method: vpc::BinlessMethod::AdditiveQuantileRegression { .. },
                ..
            }
        )
    {
        summary.notes.push(
            "the fraction at each point mass is reported by bins or by kernel quantiles; an \
             additive quantile regression gives the quantiles only"
                .into(),
        );
    }
    summary.time_unit = time_unit;
    if let Some(s) = &selection {
        summary.notes.push(s.note());
    }
    summary.selection = selection;
    summary.frem = frem_check;
    summary.notes.extend(custom_note);
    if let Some(reference) = &request.reference_prediction {
        summary
            .notes
            .push(format!("reference prediction: {}", reference.description()));
    }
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
        )?);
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
            "{absent} simulated profiles have no value at some record (a failed subject simulation) and stay \
             in the denominators as `simulation_absent`"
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

/// Whether an endpoint declares an event process of its own (issue #401): its records alone do not
/// say who was at risk, how many events a subject may have or which cause each had.
fn declares_event_process(endpoint: &mantra_model::CompiledEndpoint) -> bool {
    endpoint
        .time_to_event
        .as_ref()
        .is_some_and(|t| t.reads_records() || t.causes.is_some())
}

/// The time-to-event families a Kaplan–Meier check reads event times from.
fn event_time_endpoint(plan: &ExecutableModelPlan, index: usize) -> Result<(), String> {
    use mantra_model::{DistributionFamily as D, LikelihoodFamily as F, ResidualError};
    let endpoint = &plan.endpoints[index];
    if declares_event_process(endpoint) {
        return Err(format!(
            "endpoint `{}` declares an event process (a delayed entry, risk gaps, recurrence, \
             assessments or competing causes), which one event time per subject does not \
             describe: check it by `{}`",
            endpoint.id.0,
            event_process::EVENT_PROCESS_VPC_REQUEST_SCHEMA
        ));
    }
    let family = match &endpoint.residual {
        ResidualError::Custom(custom) => custom.family,
        _ => {
            return Err(format!(
                "endpoint `{}` has a continuous residual error, not an event time: a Kaplan-Meier check \
                 reads event times (exponential_tte or a time-to-event distribution)",
                endpoint.id.0
            ))
        }
    };
    match family {
        // A trajectory-driven endpoint's record sits at its event or censoring time, its value
        // the time and a censored record's limit its time (issue #387), so it reads as the others.
        F::ExponentialTte
        | F::TimeToEvent
        | F::Distribution(
            D::Exponential | D::Weibull | D::WeibullPh | D::Gompertz | D::LogLogistic | D::Lognormal,
        ) => Ok(()),
        other => Err(format!(
            "endpoint `{}` has a {} likelihood, not one of the time-to-event families a Kaplan-Meier \
             check reads (exponential_tte, time_to_event, exponential, weibull, weibull_ph, gompertz, log_logistic, lognormal)",
            endpoint.id.0,
            other.name()
        )),
    }
}

/// The first component of a `mixed_likelihood` that is not discrete (a continuous library
/// distribution), by its family's name; `None` where every component is a point mass or a discrete
/// library distribution, so the mixture is a law of a discrete variable (issue #394).
fn continuous_component(custom: &mantra_model::CompiledCustomLikelihood) -> Option<&'static str> {
    use mantra_model::CompiledMixedSource as S;
    let mixed = custom.mixed.as_ref()?;
    mixed.components.iter().find_map(|c| match c.source {
        S::PointMass(_) => None,
        S::Distribution { family, .. } if family.is_discrete() => None,
        S::Distribution { family, .. } => Some(family.name()),
    })
}

/// The point masses of a `mixed_likelihood`, in declaration order; empty for any other likelihood.
fn mixture_atoms(custom: &mantra_model::CompiledCustomLikelihood) -> Vec<f64> {
    use mantra_model::CompiledMixedSource as S;
    let mut atoms = Vec::new();
    for c in custom.mixed.iter().flat_map(|m| &m.components) {
        if let S::PointMass(v) = c.source {
            if !atoms.contains(&v) {
                atoms.push(v);
            }
        }
    }
    atoms
}

/// The point masses whose fractions a continuous check of endpoint `index` reports: a mixture
/// with a continuous component's (issue #405), none otherwise.
fn endpoint_atoms(plan: &ExecutableModelPlan, index: usize) -> Vec<f64> {
    match &plan.endpoints[index].residual {
        mantra_model::ResidualError::Custom(custom)
            if custom.family == mantra_model::LikelihoodFamily::MixedLikelihood
                && !discrete_mixture(custom) =>
        {
            mixture_atoms(custom)
        }
        _ => Vec::new(),
    }
}

/// Whether `custom` is a `mixed_likelihood` of point masses and discrete distributions alone.
fn discrete_mixture(custom: &mantra_model::CompiledCustomLikelihood) -> bool {
    custom.family == mantra_model::LikelihoodFamily::MixedLikelihood
        && custom.mixed.is_some()
        && continuous_component(custom).is_none()
}

/// Whether every branch of an `observed_lag_likelihood` is a discrete distribution.
fn discrete_transitions(custom: &mantra_model::CompiledCustomLikelihood) -> bool {
    custom.observed_lag.as_ref().is_some_and(|lag| {
        std::iter::once(&lag.initial)
            .chain(lag.transitions.iter().map(|(_, branch)| branch))
            .chain(&lag.otherwise)
            .all(|branch| branch.family.is_discrete())
    })
}

/// The discrete families a categorical check reads.
fn discrete_endpoint(plan: &ExecutableModelPlan, index: usize) -> Result<(), String> {
    use mantra_model::{LikelihoodFamily as F, ResidualError};
    let endpoint = &plan.endpoints[index];
    let (family, custom) = match &endpoint.residual {
        ResidualError::Custom(custom) => (custom.family, custom),
        _ => {
            return Err(format!(
                "endpoint `{}` is continuous: a categorical check compares a discrete endpoint's \
                 categories (an ordinary VPC compares a continuous one)",
                endpoint.id.0
            ))
        }
    };
    match family {
        F::Poisson | F::NegativeBinomial | F::BernoulliLogit => Ok(()),
        F::Distribution(d) if d.is_discrete() => Ok(()),
        F::MixedLikelihood if discrete_mixture(custom) => Ok(()),
        // A law given the previous record whose every branch is discrete (issue #512): the
        // simulation draws a subject's records in order, each from the branch its own draw selects.
        F::ObservedLagLikelihood if discrete_transitions(custom) => Ok(()),
        // A chain whose every state emits a discrete law (issue #405): its records' predictive
        // law is a mixture of discrete laws over the chain's paths, which the simulation draws
        // path first, so its categories are compared as any discrete endpoint's.
        F::HiddenMarkovLikelihood | F::HiddenMarkovMember => {
            match non_discrete_emission(plan, index) {
                None => Ok(()),
                Some(state) => Err(format!(
                    "endpoint `{}` has a latent state chain whose state `{state}` emits a law that \
                     is not discrete: a categorical check compares a chain whose every state emits \
                     a count, binary or ordinal law",
                    endpoint.id.0
                )),
            }
        }
        F::MixedLikelihood => Err(format!(
            "endpoint `{}` has a mixed_likelihood likelihood with a continuous component ({}), which \
             is not discrete: a categorical check compares the categories of a mixture of point \
             masses and discrete distributions",
            endpoint.id.0,
            continuous_component(custom).unwrap_or("its components not compiled"),
        )),
        other => Err(format!(
            "endpoint `{}` has a {} likelihood, which is not discrete: a categorical check compares \
             the categories of a count, binary or ordinal endpoint",
            endpoint.id.0,
            other.name()
        )),
    }
}

/// The records `selection` keeps of `endpoint`, and the record of it; every record where there is
/// no selection. Applied after the simulated values are read against the whole design, so a
/// simulation of the whole design is still checked as one.
fn select(
    selection: Option<&selection::RecordSelection>,
    population: &SegmentedPopulation,
    endpoint: &str,
    records: Vec<records::CheckRecord>,
) -> Result<
    (
        Vec<records::CheckRecord>,
        Option<selection::SelectionRecord>,
    ),
    String,
> {
    match selection {
        None => Ok((records, None)),
        Some(s) => {
            let (kept, record) = selection::apply(s, population, endpoint, records)?;
            Ok((kept, Some(record)))
        }
    }
}

/// What a non-continuous check reads, resolved once: the endpoint, its records with their x and
/// strata, and their simulated values.
struct Prepared {
    endpoint: String,
    records: Vec<records::CheckRecord>,
    selection: Option<selection::SelectionRecord>,
    x: BTreeMap<RecordKey, f64>,
    strata: BTreeMap<RecordKey, String>,
    read: records::SimulatedValues,
}

fn prepare(
    sources: &VpcSources,
    requested: Option<&String>,
    x_variable: XVariable,
    stratify: Option<&Stratify>,
    selection: Option<&selection::RecordSelection>,
    family: fn(&ExecutableModelPlan, usize) -> Result<(), String>,
) -> Result<Prepared, String> {
    if sources.simulation.model_hash != sources.model_hash {
        return Err(format!(
            "the simulation is of the model with semantic hash {}, not the fitted model ({}): \
             simulate the fitted model (`mantra simulate --fit`)",
            sources.simulation.model_hash, sources.model_hash
        ));
    }
    if sources.reference.is_some() {
        return Err("a reference dataset corrects a continuous VPC only".into());
    }
    let plan = sources.plan;
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let endpoint = prepared_head(plan, requested, x_variable, selection, family)?;
    let records = check_records(plan, sources.population, sources.frem.as_ref())?;
    let mut x = BTreeMap::new();
    let mut strata = BTreeMap::new();
    for subject in &sources.population.subjects {
        let doses = dose_times(subject);
        let stratum = stratify.map(|s| stratum_of(s, subject)).transpose()?;
        for r in records.iter().filter(|r| r.subject == subject.subject.0) {
            let value = match x_variable {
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
    let read = simulated_values(sources.simulation, &records, &endpoints[0])?;
    if read.replicates < 2 {
        return Err(format!(
            "a VPC needs at least two simulated replicates ({} given)",
            read.replicates
        ));
    }
    let (records, selection) = select(selection, sources.population, &endpoint, records)?;
    Ok(Prepared {
        endpoint,
        records,
        selection,
        x,
        strata,
        read,
    })
}

fn source_identities(sources: &VpcSources) -> BTreeMap<String, String> {
    let simulation = sources.simulation;
    let mut out = BTreeMap::new();
    if let Some(fitted) = &simulation.provenance.fitted_estimates {
        out.insert("fitted_estimates".into(), fitted.digest.clone());
        if let Some(bundle) = &fitted.bundle_id {
            out.insert("fit_bundle".into(), bundle.clone());
        }
    }
    out.insert("model_hash".into(), simulation.model_hash.clone());
    out.insert(
        "events_fingerprint".into(),
        mantra_data::scenario_fingerprint(sources.population).unwrap_or_default(),
    );
    out.insert(
        "simulation_seed".into(),
        simulation.provenance.seed.to_string(),
    );
    out
}

fn failure_notes(simulation: &SimulationReport, grid_records: usize) -> Vec<String> {
    let mut notes = Vec::new();
    if grid_records > 0 {
        notes.push(format!(
            "{grid_records} time-grid records of the simulation are not compared: a VPC compares the design's records"
        ));
    }
    if !simulation.failures.is_empty() {
        notes.push(format!(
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
    notes
}

/// The categorical VPC of `sources` under `request`.
pub fn categorical_vpc(
    sources: VpcSources,
    request: &categorical::CategoricalVpcRequest,
) -> Result<categorical::CategoricalVpcSummary, String> {
    let prepared = prepare(
        &sources,
        request.endpoint.as_ref(),
        request.x,
        request.stratify.as_ref(),
        request.select.as_ref(),
        discrete_endpoint,
    )?;
    let frem_check = frem_section(
        &sources,
        request.stratify.as_ref(),
        request.select.as_ref(),
        &frem::DEFAULT_COVARIATE_QUANTILES,
        request.quantile_type,
        request.interval,
    )?;
    let mut summary = categorical::summarize(
        request,
        &prepared.endpoint,
        &categorical::CategoricalInputs {
            records: &prepared.records,
            x: &prepared.x,
            strata: &prepared.strata,
            simulated: &prepared.read.values,
            replicates: prepared.read.replicates,
        },
    )?;
    summary.time_unit = sources.time_unit.clone();
    summary.notes.extend(failure_notes(
        sources.simulation,
        prepared.read.grid_records,
    ));
    if let Some(s) = &prepared.selection {
        summary.notes.push(s.note());
    }
    summary.selection = prepared.selection.clone();
    summary.sources = source_identities(&sources);
    summary.frem = frem_check;
    Ok(summary)
}

/// The Kaplan–Meier VPC of `sources` under `request`.
pub fn survival_vpc(
    sources: VpcSources,
    request: &survival::SurvivalVpcRequest,
) -> Result<survival::SurvivalVpcSummary, String> {
    let prepared = prepare(
        &sources,
        request.endpoint.as_ref(),
        XVariable::Time,
        request.stratify.as_ref(),
        request.select.as_ref(),
        event_time_endpoint,
    )?;
    let frem_check = frem_section(
        &sources,
        request.stratify.as_ref(),
        request.select.as_ref(),
        &frem::DEFAULT_COVARIATE_QUANTILES,
        request.quantile_type,
        request.interval,
    )?;
    let mut summary = survival::summarize(
        request,
        &prepared.endpoint,
        &survival::SurvivalInputs {
            records: &prepared.records,
            strata: &prepared.strata,
            simulated: &prepared.read.values,
            replicates: prepared.read.replicates,
        },
    )?;
    summary.time_unit = sources.time_unit.clone();
    summary.notes.extend(failure_notes(
        sources.simulation,
        prepared.read.grid_records,
    ));
    if let Some(s) = &prepared.selection {
        summary.notes.push(s.note());
    }
    summary.selection = prepared.selection.clone();
    summary.sources = source_identities(&sources);
    summary.frem = frem_check;
    Ok(summary)
}

/// What an event-process check decides from its request and the model alone: the endpoint, its
/// index and the quantity its histories estimate.
fn event_process_head(
    plan: &ExecutableModelPlan,
    request: &event_process::EventProcessVpcRequest,
) -> Result<(String, usize, event_process::EventQuantity), String> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the event-process VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    let endpoint = resolve_endpoint(request.endpoint.as_ref(), &endpoints)?;
    let index = endpoints
        .iter()
        .position(|e| *e == endpoint)
        .expect("resolved above");
    let Some(compiled) = &plan.endpoints[index].time_to_event else {
        return Err(format!(
            "endpoint `{endpoint}` is not a `time_to_event` endpoint: an event-process check reads \
             the histories one declares"
        ));
    };
    let quantity = event_process::EventQuantity::of(compiled)
        .map_err(|e| format!("endpoint `{endpoint}`: {e}"))?;
    Ok((endpoint, index, quantity))
}

/// The event-process VPC of `sources` under `request` (issue #401).
pub fn event_process_vpc(
    sources: VpcSources,
    request: &event_process::EventProcessVpcRequest,
) -> Result<event_process::EventProcessVpcSummary, String> {
    use mantra_engine::time_to_event::{event_history, with_simulated_events};
    let VpcSources {
        plan,
        population,
        simulation,
        ..
    } = sources;
    if simulation.model_hash != sources.model_hash {
        return Err(format!(
            "the simulation is of the model with semantic hash {}, not the fitted model ({}): \
             simulate the fitted model (`mantra simulate --fit`)",
            simulation.model_hash, sources.model_hash
        ));
    }
    let (endpoint, index, quantity) = event_process_head(plan, request)?;
    records::predictive(simulation)?;
    let replicates = simulation.provenance.replicates;
    if replicates < 2 {
        return Err(format!(
            "a VPC needs at least two simulated replicates ({replicates} given)"
        ));
    }
    // Each subject's drawn records by replicate; a subject of other events is refused.
    let mut drawn: BTreeMap<&str, Vec<Vec<&mantra_engine::SimulatedRecord>>> = population
        .subjects
        .iter()
        .map(|s| (s.subject.0.as_str(), vec![Vec::new(); replicates]))
        .collect();
    let mut grid_records = 0;
    for record in &simulation.records {
        if record.grid {
            grid_records += 1;
            continue;
        }
        drawn
            .get_mut(record.subject.0.as_str())
            .and_then(|by_replicate| by_replicate.get_mut(record.replicate))
            .ok_or_else(|| {
                format!(
                    "the simulation has a record of subject {}, replicate {}, which the design or \
                     the declared replicates do not: the simulation is not of these events",
                    record.subject.0, record.replicate
                )
            })?
            .push(record);
    }
    let (kept, selection) = select(
        request.select.as_ref(),
        population,
        &endpoint,
        observed_records(plan, population)?,
    )?;
    let kept: std::collections::BTreeSet<&str> = kept
        .iter()
        .filter(|r| r.endpoint == endpoint)
        .map(|r| r.subject.as_str())
        .collect();
    let mut subjects = Vec::new();
    let mut unscored = 0;
    for subject in &population.subjects {
        let Some(observed) = event_history(plan, subject, index).map_err(|e| e.to_string())? else {
            unscored += 1;
            continue;
        };
        if !kept.contains(subject.subject.0.as_str()) {
            continue;
        }
        let stratum = match &request.stratify {
            Some(stratify) => stratum_of(stratify, subject)?,
            None => "all".into(),
        };
        let simulated = drawn[subject.subject.0.as_str()]
            .iter()
            .map(
                |records| match with_simulated_events(plan, subject, index, records)? {
                    Some(replicate) => event_history(plan, &replicate, index),
                    None => Ok(None),
                },
            )
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("a simulated history: {e}"))?;
        subjects.push(event_process::ComparedSubject {
            stratum,
            observed,
            simulated,
        });
    }
    let causes: Vec<String> = plan
        .competing_causes(index)
        .map(|c| c.causes.iter().map(|cause| cause.id.0.clone()).collect())
        .unwrap_or_default();
    let mut summary =
        event_process::summarize(request, &endpoint, quantity, &causes, &subjects, replicates)?;
    summary.time_unit = sources.time_unit.clone();
    summary.simulated_under = simulation.provenance.event_processes.clone();
    summary.unscored_subjects = unscored;
    if unscored > 0 {
        summary.notes.push(format!(
            "{unscored} subjects have no scored record of the endpoint and are left out"
        ));
    }
    summary
        .notes
        .extend(failure_notes(simulation, grid_records));
    if let Some(s) = &selection {
        summary.notes.push(s.note());
    }
    summary.selection = selection;
    summary.sources = source_identities(&sources);
    Ok(summary)
}

/// Derived metrics read a continuous or discrete endpoint's values.
fn valued_endpoint(plan: &ExecutableModelPlan, index: usize) -> Result<(), String> {
    if event_time_endpoint(plan, index).is_ok() {
        return Err(format!(
            "endpoint `{}` is a time-to-event endpoint: its record is an event time, which an \
             incidence view reads (`endpoint_event_time`), not a value derived metrics reduce",
            plan.endpoints[index].id.0
        ));
    }
    // A latent state chain's records are values like any other (issue #405): a metric reduces each
    // subject's visits, and the simulation draws each replicate's visits path first, so the
    // replicates carry the chain's dependence between visits.
    if discrete_endpoint(plan, index).is_ok() {
        return Ok(());
    }
    continuous_endpoint(plan, index).map(|_| ()).map_err(|e| {
        format!("{e}; derived metrics read the values of a continuous or discrete endpoint")
    })
}

/// The derived-metric VPC of `sources` under `request` (`docs/vpc.md`, "Derived-metric checks").
pub fn derived_metric_vpc(
    sources: VpcSources,
    request: &derived::DerivedMetricVpcRequest,
) -> Result<derived::DerivedMetricVpcSummary, String> {
    if sources.simulation.model_hash != sources.model_hash {
        return Err(format!(
            "the simulation is of the model with semantic hash {}, not the fitted model ({}): \
             simulate the fitted model (`mantra simulate --fit`)",
            sources.simulation.model_hash, sources.model_hash
        ));
    }
    if sources.reference.is_some() {
        return Err("a reference dataset corrects a continuous VPC only".into());
    }
    let plan = sources.plan;
    let endpoints: Vec<String> = plan.endpoints.iter().map(|e| e.id.0.clone()).collect();
    derived_head(plan, request)?;
    let frem_check = frem_section(
        &sources,
        request.stratify.as_ref(),
        request.select.as_ref(),
        &frem::DEFAULT_COVARIATE_QUANTILES,
        request.quantile_type,
        request.interval,
    )?;
    let mut records = check_records(plan, sources.population, sources.frem.as_ref())?;
    records::predictive(sources.simulation)?;
    // Composite scores (issue #422): each one's assessments become visits of its id, observed
    // and in each replicate, from the categories already there.
    let scores = composite::compile(plan, &request.scores)?;
    let mut score_notes = Vec::new();
    let scored_simulation;
    let simulation = if scores.is_empty() {
        sources.simulation
    } else {
        let (observed, observed_counts) = composite::observed(&scores, &records)?;
        records.extend(observed);
        let (simulated, simulated_counts) =
            composite::simulated(&scores, sources.simulation, &endpoints[0])?;
        let mut owned = sources.simulation.clone();
        owned.records.extend(simulated);
        scored_simulation = owned;
        for ((score, o), s) in scores.iter().zip(&observed_counts).zip(&simulated_counts) {
            score_notes.push(format!(
                "composite score `{}` ({}): {} observed assessments, {} not evaluable; {} \
                 simulated, {} not evaluable (a non-evaluable assessment is not a visit)",
                score.definition.id.0,
                score.digest,
                o.evaluable + o.non_evaluable,
                o.non_evaluable,
                s.evaluable + s.non_evaluable,
                s.non_evaluable
            ));
        }
        &scored_simulation
    };
    let replicates = simulation.provenance.replicates;
    if replicates < 2 {
        return Err(format!(
            "a VPC needs at least two simulated replicates ({replicates} given)"
        ));
    }
    let grid_records = sources.simulation.records.iter().filter(|r| r.grid).count();
    let mut strata = BTreeMap::new();
    if let Some(stratify) = &request.stratify {
        for subject in &sources.population.subjects {
            strata.insert(subject.subject.0.clone(), stratum_of(stratify, subject)?);
        }
    }
    let names: Vec<String> = request.endpoints().into_iter().map(|(e, _)| e).collect();
    let (records, selection) = match &request.select {
        None => (records, None),
        Some(s) => {
            let (kept, record) = selection::apply_to(s, sources.population, &names, records)?;
            (kept, Some(record))
        }
    };
    let mut summary = derived::summarize(
        request,
        &derived::DerivedInputs {
            records: &records,
            population: sources.population,
            strata: &strata,
            simulation,
            first_endpoint: &endpoints[0],
        },
    )?;
    summary.notes.extend(score_notes);
    summary.time_unit = sources.time_unit.clone();
    for view in &mut summary.views {
        if let derived::ViewSummary::Series {
            summary: series, ..
        } = view
        {
            series.time_unit = sources.time_unit.clone();
        }
    }
    summary
        .notes
        .extend(failure_notes(sources.simulation, grid_records));
    if let Some(s) = &selection {
        summary.notes.push(s.note());
    }
    summary.selection = selection;
    summary.sources = source_identities(&sources);
    summary.frem = frem_check;
    Ok(summary)
}

/// The chain a state-occupancy check reads: its id, member endpoints, states and the key
/// `decode_subject` gives its decoding.
struct ChainUnit {
    id: String,
    members: Vec<String>,
    states: Vec<String>,
    key: usize,
}

fn chain_units(plan: &ExecutableModelPlan) -> Vec<ChainUnit> {
    use mantra_model::ResidualError;
    let mut out = Vec::new();
    for (index, endpoint) in plan.endpoints.iter().enumerate() {
        if let ResidualError::Custom(custom) = &endpoint.residual {
            if let Some(chain) = &custom.hidden_markov {
                out.push(ChainUnit {
                    id: endpoint.id.0.clone(),
                    members: vec![endpoint.id.0.clone()],
                    states: chain.states.iter().map(|s| s.id.0.clone()).collect(),
                    key: index,
                });
            }
        }
    }
    for (index, shared) in plan.hidden_markov_chains.iter().enumerate() {
        out.push(ChainUnit {
            id: shared.id.0.clone(),
            members: shared
                .members
                .iter()
                .map(|m| plan.endpoints[m.endpoint].id.0.clone())
                .collect(),
            states: shared
                .chain
                .hidden_markov
                .as_ref()
                .map(|c| c.states.iter().map(|s| s.id.0.clone()).collect())
                .unwrap_or_default(),
            key: plan.endpoints.len() + index,
        });
    }
    out
}

/// The chain a state-occupancy request names, or the model's only one.
fn resolve_chain(plan: &ExecutableModelPlan, chain: Option<&String>) -> Result<ChainUnit, String> {
    let mut units = chain_units(plan);
    let names = units
        .iter()
        .map(|u| u.id.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    match (chain, units.len()) {
        (_, 0) => {
            Err("the model has no hidden-Markov chain: a state-occupancy check decodes one".into())
        }
        (None, 1) => Ok(units.remove(0)),
        (None, n) => Err(format!(
            "the model has {n} hidden-Markov chains ({names}): declare `chain`"
        )),
        (Some(id), _) => match units.iter().position(|u| &u.id == id) {
            Some(at) => Ok(units.remove(at)),
            None => Err(format!(
                "`{id}` is not a hidden-Markov chain of the model ({names}): name an endpoint \
                 with its own chain or a shared chain"
            )),
        },
    }
}

/// Each subject's decoded visits, and the subjects that could not be decoded with the reason.
type DecodedChain = (
    BTreeMap<String, Vec<state_occupancy::Visit>>,
    Vec<(String, String)>,
);

/// Each subject's visits of `unit` decoded at the plan's parameters and its own conditional
/// mode, and the subjects that could not be decoded, with the reason.
fn decode_chain(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    unit: &ChainUnit,
    rule: state_occupancy::DecodedState,
) -> DecodedChain {
    let mut visits = BTreeMap::new();
    let mut failed = Vec::new();
    let evaluation = match mantra_engine::evaluate_population(plan, population, policy) {
        Ok(e) => e,
        Err(e) => {
            for s in &population.subjects {
                failed.push((
                    s.subject.0.clone(),
                    format!("the population evaluation failed: {e}"),
                ));
            }
            return (visits, failed);
        }
    };
    for f in &evaluation.failures {
        failed.push((
            f.subject.0.clone(),
            format!("its conditional mode search failed: {}", f.message),
        ));
    }
    for subject in &evaluation.subjects {
        let Some(events) = population
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
        else {
            continue;
        };
        let decoded = mantra_engine::hidden_markov_decoding::decode_subject(
            plan,
            events,
            &subject.eta,
            policy.generic_ode_solver,
            0,
        )
        .map_err(|e| e.to_string())
        .and_then(|units| {
            units
                .into_iter()
                .find(|(key, _)| *key == unit.key)
                .map(|(_, d)| d)
                .ok_or_else(|| format!("no decoding of the chain `{}`", unit.id))
        })
        .and_then(|d| {
            state_occupancy::visits_of(&subject.subject.0, &d, &unit.states, rule, &unit.members[0])
        });
        match decoded {
            Ok(v) => {
                visits.insert(subject.subject.0.clone(), v);
            }
            Err(e) => failed.push((
                subject.subject.0.clone(),
                format!("its decoding failed: {e}"),
            )),
        }
    }
    (visits, failed)
}

/// `population` with each observation-class record's value replaced by replicate `replicate`'s
/// draw of it (censored where the draw is), and the subjects with a record the replicate has no
/// value of, which are left out with the reason.
fn replicate_population(
    population: &SegmentedPopulation,
    simulated: &BTreeMap<RecordKey, Vec<records::SimulatedValue>>,
    replicate: usize,
    first_endpoint: &str,
) -> (SegmentedPopulation, Vec<(String, String)>) {
    use mantra_data::EventKind;
    use mantra_types::CensoringDirection;
    let mut subjects = Vec::new();
    let mut failed = Vec::new();
    'subjects: for subject in &population.subjects {
        let mut events = subject.clone();
        for record in &mut events.events {
            if !matches!(
                record.event,
                EventKind::Observation { .. } | EventKind::CensoredObservation { .. }
            ) {
                continue;
            }
            let endpoint = record
                .endpoint
                .as_ref()
                .map_or_else(|| first_endpoint.to_string(), |e| e.0.clone());
            let key = (subject.subject.0.clone(), record.source_row, endpoint);
            let value = simulated
                .get(&key)
                .and_then(|v| v.get(replicate))
                .copied()
                .unwrap_or(records::SimulatedValue::Absent);
            let (lloq, uloq) = match &record.event {
                EventKind::CensoredObservation { lloq, uloq, .. } => (*lloq, *uloq),
                _ => (None, None),
            };
            record.event = match value {
                records::SimulatedValue::Value(y) => EventKind::Observation { value: y },
                records::SimulatedValue::Censored => EventKind::CensoredObservation {
                    direction: CensoringDirection::Left,
                    lloq,
                    uloq: None,
                },
                records::SimulatedValue::CensoredAbove => EventKind::CensoredObservation {
                    direction: CensoringDirection::Right,
                    lloq: None,
                    uloq,
                },
                records::SimulatedValue::CensoredAt(v) => EventKind::CensoredObservation {
                    direction: CensoringDirection::Right,
                    lloq: None,
                    uloq: Some(v),
                },
                records::SimulatedValue::Absent
                | records::SimulatedValue::Unfollowed
                | records::SimulatedValue::Undefined => {
                    failed.push((
                        subject.subject.0.clone(),
                        format!(
                            "the replicate has no value of its row {}",
                            record.source_row
                        ),
                    ));
                    continue 'subjects;
                }
            };
        }
        subjects.push(events);
    }
    (
        SegmentedPopulation {
            subjects,
            total_records: population.total_records,
            declarations: population.declarations.clone(),
        },
        failed,
    )
}

/// The state-occupancy check of a hidden-Markov chain (issue #405): the observed records decoded at
/// the fitted parameters against each replicate's states, decoded alike or drawn, as the request
/// declares.
pub fn state_occupancy_vpc(
    sources: VpcSources,
    request: &state_occupancy::StateOccupancyVpcRequest,
    policy: &RuntimePolicy,
) -> Result<state_occupancy::StateOccupancyVpcSummary, String> {
    use state_occupancy::{OccupancyComparison, ReplicateVisit};
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(format!(
            "the state-occupancy VPC request is invalid: {}",
            problems.join("; ")
        ));
    }
    if sources.simulation.model_hash != sources.model_hash {
        return Err(format!(
            "the simulation is of the model with semantic hash {}, not the fitted model ({}): \
             simulate the fitted model (`mantra simulate --fit`)",
            sources.simulation.model_hash, sources.model_hash
        ));
    }
    if sources.reference.is_some() {
        return Err("a reference dataset corrects a continuous VPC only".into());
    }
    let plan = sources.plan;
    if plan.frem().is_some() || sources.frem.is_some() {
        return Err(
            "a state-occupancy check decodes a chain at the response effects' conditional mode; \
             a FREM model's decoding is not built"
                .into(),
        );
    }
    records::predictive(sources.simulation)?;
    let replicates = sources.simulation.provenance.replicates;
    if replicates < 2 {
        return Err(format!(
            "a VPC needs at least two simulated replicates ({replicates} given)"
        ));
    }
    let unit = &resolve_chain(plan, request.chain.as_ref())?;
    let first_endpoint = plan.endpoints[0].id.0.clone();
    let (observed, failed) = decode_chain(plan, sources.population, policy, unit, request.decoding);
    if let Some((subject, reason)) = failed.first() {
        return Err(format!(
            "subject {subject}'s observed records cannot be decoded ({reason}); the observed side \
             of a state-occupancy check has no denominator to leave a subject out of"
        ));
    }
    let mut visits = Vec::new();
    let mut x = Vec::new();
    let mut strata = Vec::new();
    for subject in &sources.population.subjects {
        let Some(subject_visits) = observed.get(&subject.subject.0) else {
            continue;
        };
        let doses = dose_times(subject);
        let stratum = request
            .stratify
            .as_ref()
            .map(|s| stratum_of(s, subject))
            .transpose()?
            .unwrap_or_else(|| "all".into());
        for visit in subject_visits {
            x.push(match request.x {
                XVariable::Time => Some(visit.time),
                XVariable::TimeAfterDose => doses
                    .iter()
                    .rev()
                    .find(|d| **d <= visit.time)
                    .map(|d| visit.time - d),
            });
            strata.push(stratum.clone());
            visits.push(visit.clone());
        }
    }
    let mut replicate_visits: Vec<Vec<ReplicateVisit>> =
        vec![vec![ReplicateVisit::Absent; replicates]; visits.len()];
    let mut failures = Vec::new();
    match request.comparison {
        OccupancyComparison::DrawnPaths => {
            let mut drawn: BTreeMap<(usize, String, usize, String), &mantra_model::SemanticId> =
                BTreeMap::new();
            for r in &sources.simulation.records {
                if r.grid {
                    continue;
                }
                let endpoint = r
                    .endpoint
                    .as_ref()
                    .map_or_else(|| first_endpoint.clone(), |e| e.0.clone());
                if !unit.members.contains(&endpoint) {
                    continue;
                }
                let Some(state) = &r.hidden_state else {
                    return Err(format!(
                        "the simulation's record of subject {} row {} in replicate {} carries no \
                         drawn state: simulate the fitted model again (`mantra simulate --fit`)",
                        r.subject.0, r.source_row, r.replicate
                    ));
                };
                drawn.insert(
                    (r.replicate, r.subject.0.clone(), r.source_row, endpoint),
                    state,
                );
            }
            for (i, visit) in visits.iter().enumerate() {
                for (rep, slot) in replicate_visits[i].iter_mut().enumerate() {
                    let state = visit.records.iter().find_map(|(row, endpoint)| {
                        drawn.get(&(rep, visit.subject.clone(), *row, endpoint.clone()))
                    });
                    if let Some(state) = state {
                        let at =
                            unit.states
                                .iter()
                                .position(|s| *s == state.0)
                                .ok_or_else(|| {
                                    format!(
                                    "the simulation drew a state `{}` the chain does not declare",
                                    state.0
                                )
                                })?;
                        let mut o = vec![0.0; unit.states.len()];
                        o[at] = 1.0;
                        *slot = ReplicateVisit::Present(o);
                    }
                }
            }
            for f in &sources.simulation.failures {
                failures.push(state_occupancy::FailedReplicateSubject {
                    replicate: f.replicate,
                    subject: f.subject.0.clone(),
                    reason: format!("its simulation failed: {}", f.message),
                });
            }
        }
        OccupancyComparison::DecodedReplicates => {
            let read = simulated_values(
                sources.simulation,
                &response_records(plan, sources.population)?,
                &first_endpoint,
            )?;
            let per_replicate = mantra_exec::map_outer(
                mantra_exec::Axis::Replicate,
                policy.num_threads,
                replicates,
                |rep| {
                    let (population, mut failed) = replicate_population(
                        sources.population,
                        &read.values,
                        rep,
                        &first_endpoint,
                    );
                    let (decoded, decode_failed) =
                        decode_chain(plan, &population, policy, unit, request.decoding);
                    failed.extend(decode_failed);
                    (decoded, failed)
                },
            )
            .map_err(|e| e.to_string())?;
            for (rep, (decoded, failed)) in per_replicate.into_iter().enumerate() {
                for (i, visit) in visits.iter().enumerate() {
                    if let Some(v) = decoded
                        .get(&visit.subject)
                        .and_then(|vs| vs.iter().find(|v| v.time == visit.time))
                    {
                        replicate_visits[i][rep] = ReplicateVisit::Present(v.occupancy.clone());
                    }
                }
                for (subject, reason) in failed {
                    failures.push(state_occupancy::FailedReplicateSubject {
                        replicate: rep,
                        subject,
                        reason,
                    });
                }
            }
        }
    }
    let mut summary = state_occupancy::summarize(
        request,
        &unit.id,
        unit.members.clone(),
        &unit.states,
        &state_occupancy::OccupancyInputs {
            visits: &visits,
            x: &x,
            strata: &strata,
            replicate_visits: &replicate_visits,
            replicates,
        },
    )?;
    summary.time_unit = sources.time_unit.clone();
    summary.failed_replicate_subjects = failures;
    summary.notes.extend(failure_notes(sources.simulation, 0));
    summary.sources = source_identities(&sources);
    Ok(summary)
}
