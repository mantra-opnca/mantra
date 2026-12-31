//! What a check reads of the model's families and structure (issue #405, `docs/vpc.md`): a FREM
//! model checked against its simulation's experiment, the drawn covariates' level shares
//! recomputed here from the simulation's own draws; each family a continuous check refuses named
//! with the check it needs; the design checks' refusals; and the notes a check adds for a declared
//! reference, a point mass under a quantile regression and an x after dose.

mod support;

use mantra_data::SegmentedPopulation;
use mantra_engine::frem::{
    bind_frem_declarations, simulate_frem, FremSimulationExperiment, FremSimulationReport,
};
use mantra_model::RuntimePolicy;
use mantra_predictive_check::categorical::CategoricalVpcRequest;
use mantra_predictive_check::derived::DerivedMetricVpcRequest;
use mantra_predictive_check::frem::{modelled_covariates, FremContext};
use mantra_predictive_check::records::{
    observed_records, response_records, with_reference_predictions,
};
use mantra_predictive_check::survival::SurvivalVpcRequest;
use mantra_predictive_check::vpc::{ReferencePrediction, VpcRequest};
use mantra_predictive_check::{categorical_vpc, check_design, vpc, DesignRequest, VpcSources};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use support::{config, fitted, package, population, population_of, simulate, sources, type7};

const FREM: &[u8] = include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
const FREM_EVENTS: &[u8] =
    include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json");
const ORDINAL: &[u8] = include_bytes!("../../../fixtures/frem/linear_ordinal.model.json");
const ORDINAL_EVENTS: &[u8] = include_bytes!("../../../fixtures/frem/linear_ordinal.events.json");
const CATEGORICAL: &[u8] =
    include_bytes!("../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json");
const CATEGORICAL_EVENTS: &[u8] =
    include_bytes!("../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json");
const SEIZURE_CHAIN: &[u8] = include_bytes!(
    "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json"
);
const OBSERVED_LAG: &[u8] = include_bytes!(
    "../../../validation/observed_lag_likelihoods/fixtures/binary_markov.model.json"
);
const JOINT_TTE: &[u8] =
    include_bytes!("../../../examples/models/joint-pk-tte-alectinib/model.json");
const HMM: &[u8] = include_bytes!("../../../examples/models/hmm-fev1/model.json");
const ZIP: &[u8] = include_bytes!(
    "../../../validation/mixed_likelihoods/fixtures/zero_inflated_poisson.model.json"
);
const ZIP_EVENTS: &[u8] = include_bytes!(
    "../../../validation/mixed_likelihoods/fixtures/zero_inflated_poisson.events.json"
);
const RESCUE: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const SHARED: &[u8] = include_bytes!("../../../examples/models/hmm-fev1-pro-bivariate/model.json");
const SHARED_EVENTS: &[u8] =
    include_bytes!("../../../examples/models/hmm-fev1-pro-bivariate/events.json");

fn continuous_request(endpoint: Option<&str>) -> VpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.vpc-request/v1alpha1",
        "endpoint": endpoint,
        "x": {"kind": "time"},
        "binning": {"kind": "distinct_x", "maximum": 40},
        "quantiles": [0.05, 0.5, 0.95],
        "quantile_type": "type7",
        "interval": 0.9,
        "correction": {"kind": "none"},
        "minimum_records": 1,
        "design_assumptions": "dosing and sampling as recorded",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap()
}

fn categorical_request() -> CategoricalVpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.categorical-vpc-request/v1alpha1",
        "x": {"kind": "time"},
        "binning": {"kind": "distinct_x", "maximum": 20},
        "categories": {"kind": "counts", "maximum": 3},
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_records": 1,
        "design_assumptions": "doses and sampling as recorded",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap()
}

fn survival_request() -> SurvivalVpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.survival-vpc-request/v1alpha1",
        "times": [0.0, 1.0, 2.0],
        "quantile_type": "type7",
        "interval": 0.9,
        "design_assumptions": "follow-up as recorded",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap()
}

fn derived_request(endpoint: &str) -> DerivedMetricVpcRequest {
    serde_json::from_value(json!({
        "schema_version": "mantra.derived-metric-vpc-request/v1alpha1",
        "derived": [{"endpoint": endpoint, "interpolation": "linear_trapezoid",
                     "metrics": [{"id": "peak", "kind": "maximum"}]}],
        "views": [{"kind": "distribution", "name": "peak", "metric": "peak",
                   "quantiles": [0.5]}],
        "quantile_type": "type7",
        "interval": 0.5,
        "design_assumptions": "visits as recorded",
        "failure_policy": "keep_in_denominator",
    }))
    .unwrap()
}

/// A package compiled from `bytes` with `edit` applied to its JSON.
fn edited(bytes: &[u8], edit: impl FnOnce(&mut Value)) -> support::Fitted {
    let mut model: Value = serde_json::from_slice(bytes).unwrap();
    edit(&mut model);
    fitted(&serde_json::to_vec(&model).unwrap())
}

fn likelihood(model: &mut Value, endpoint: usize) -> &mut Value {
    &mut model["scientific_model"]["endpoints"][endpoint]["likelihood"]
}

/// The observed-lag fixture with every branch drawn from a continuous law.
fn fitted_with_continuous_branches() -> support::Fitted {
    edited(OBSERVED_LAG, |m| {
        let normal = json!({
            "kind": "distribution", "family": "normal",
            "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 0.5}}}
        });
        likelihood(m, 0)["initial"] = normal.clone();
        likelihood(m, 0)["transitions"][0]["to"] = normal.clone();
        likelihood(m, 0)["transitions"][1]["to"] = normal;
    })
}

fn events_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn close(a: Option<f64>, b: f64) -> bool {
    a.is_some_and(|a| (a - b).abs() <= 1e-9 * b.abs().max(1.0))
}

// --- FREM models -------------------------------------------------------------------------------

struct Frem {
    model: support::Fitted,
    population: SegmentedPopulation,
    report: FremSimulationReport,
}

/// The FREM plan bound to the events' declarations (the recorded scale of each covariate), and
/// its simulation under `experiment`.
fn frem(model: &[u8], events: &Value, experiment: FremSimulationExperiment) -> Frem {
    let mut model = fitted(model);
    let population = population_of(events);
    model.plan = bind_frem_declarations(model.plan, &population.declarations).unwrap();
    let report = simulate_frem(
        &model.plan,
        &population,
        &config(8),
        &RuntimePolicy::default(),
        &model.hash,
        experiment,
    )
    .unwrap();
    Frem {
        model,
        population,
        report,
    }
}

impl Frem {
    fn sources(&self) -> VpcSources<'_> {
        let mut s = sources(
            &self.model.plan,
            &self.model.hash,
            &self.population,
            &self.report.simulation,
        );
        s.frem = Some(FremContext {
            experiment: self.report.experiment,
            covariates: &self.report.covariates,
            cells: &self.report.cells,
        });
        s
    }
}

/// Each subject's recorded level of `covariate`.
fn recorded_levels(events: &Value, covariate: &str) -> Vec<String> {
    events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "covariate_value" && r["covariate"] == covariate)
        .filter_map(|r| r["value"].as_str().map(str::to_string))
        .collect()
}

fn share(values: &[String], level: &str) -> f64 {
    values.iter().filter(|v| *v == level).count() as f64 / values.len() as f64
}

/// An ordinal FREM covariate's level shares, observed from the events and simulated from each
/// replicate's drawn levels; a covariate the plan does not model may stratify the joint check.
#[test]
fn an_ordinal_frem_covariate_is_checked_by_its_level_shares() {
    let mut events = events_of(ORDINAL_EVENTS);
    // A baseline covariate the FREM block does not model, which the joint experiment keeps.
    events["covariates"].as_array_mut().unwrap().push(
        json!({"id": "SITE", "value": {"type": "numeric", "unit": "1"},
                     "missingness": {"policy": "forbidden"}}),
    );
    let mut subjects: Vec<String> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_string())
        .collect();
    subjects.sort();
    subjects.dedup();
    for (i, s) in subjects.iter().enumerate() {
        events["records"].as_array_mut().unwrap().push(json!({
            "subject": s, "time": 0.0, "order": null, "source_row": 9000 + i,
            "kind": "covariate_value", "covariate": "SITE", "value": (i % 2) as f64
        }));
    }
    let case = frem(ORDINAL, &events, FremSimulationExperiment::Joint);
    let mut request = continuous_request(Some("DV1"));
    request.stratify =
        Some(serde_json::from_value(json!({"covariate": "SITE", "breaks": [0.5]})).unwrap());
    let summary = vpc(case.sources(), &request, &RuntimePolicy::default()).unwrap();
    assert_eq!(summary.strata.len(), 2);
    let check = summary.frem.unwrap();
    assert_eq!(check.experiment, FremSimulationExperiment::Joint);
    let modelled = modelled_covariates(&case.model.plan);
    assert!(modelled.contains(&"WT".to_string()) && !modelled.contains(&"SITE".to_string()));
    assert!(!check.levels.is_empty());
    for level_check in &check.levels {
        let name = &level_check.covariate;
        let observed = recorded_levels(&events, name);
        assert_eq!(level_check.observed_subjects, observed.len(), "{name}");
        assert_eq!(
            level_check.missing_subjects,
            subjects.len() - observed.len(),
            "{name}"
        );
        for level in &level_check.levels {
            if observed.is_empty() {
                assert_eq!(level.observed, None);
            } else {
                assert!(
                    close(level.observed, share(&observed, &level.level)),
                    "{level:?}"
                );
            }
            let reps: Vec<f64> = (0..8)
                .map(|k| {
                    let drawn: Vec<String> = case
                        .report
                        .covariates
                        .iter()
                        .filter(|c| c.replicate == k && c.covariate.0 == *name)
                        .filter_map(|c| c.level.clone())
                        .collect();
                    share(&drawn, &level.level)
                })
                .collect();
            assert!(
                close(level.simulated_median, type7(&reps, 0.5)),
                "{level:?}"
            );
            assert!(
                close(level.simulated_lower, type7(&reps, 0.05)),
                "{level:?}"
            );
            assert!(
                close(level.simulated_upper, type7(&reps, 0.95)),
                "{level:?}"
            );
        }
    }
}

/// A categorical FREM covariate's level shares come from each replicate's drawn cells; a
/// stratum or a record selection on a drawn covariate is refused by name in the joint experiment.
#[test]
fn a_categorical_frem_covariate_is_checked_by_its_cells_and_a_drawn_one_never_selects() {
    let events = events_of(CATEGORICAL_EVENTS);
    let case = frem(CATEGORICAL, &events, FremSimulationExperiment::Joint);
    assert!(modelled_covariates(&case.model.plan).contains(&"RACE".to_string()));
    let summary = vpc(
        case.sources(),
        &continuous_request(None),
        &RuntimePolicy::default(),
    )
    .unwrap();
    let check = summary.frem.unwrap();
    let race = check.levels.iter().find(|l| l.covariate == "RACE").unwrap();
    let observed = recorded_levels(&events, "RACE");
    assert_eq!(race.observed_subjects, observed.len());
    assert_eq!(
        race.levels
            .iter()
            .map(|l| l.level.as_str())
            .collect::<Vec<_>>(),
        vec!["W", "B", "A"]
    );
    for level in &race.levels {
        assert!(
            close(level.observed, share(&observed, &level.level)),
            "{level:?}"
        );
        let reps: Vec<f64> = (0..8)
            .map(|k| {
                let drawn: Vec<String> = case
                    .report
                    .cells
                    .iter()
                    .filter(|c| c.replicate == k)
                    .filter_map(|c| c.levels.get("RACE").cloned())
                    .collect();
                share(&drawn, &level.level)
            })
            .collect();
        assert!(
            close(level.simulated_median, type7(&reps, 0.5)),
            "{level:?}"
        );
    }
    // A plan never bound to the events' declarations has no recorded scale to read them in.
    let unbound = fitted(CATEGORICAL);
    let mut unbound_sources = case.sources();
    unbound_sources.plan = &unbound.plan;
    assert_eq!(
        vpc(
            unbound_sources,
            &continuous_request(None),
            &RuntimePolicy::default()
        )
        .unwrap_err(),
        "the FREM covariate `WT` has no recorded scale: the plan was not checked against the \
         events' declarations"
    );
    let mut stratified = continuous_request(None);
    stratified.stratify = Some(serde_json::from_value(json!({"covariate": "RACE"})).unwrap());
    let error = vpc(case.sources(), &stratified, &RuntimePolicy::default()).unwrap_err();
    assert!(
        error.starts_with(
            "the stratification reads `RACE`, which the joint FREM experiment draws in each \
             replicate"
        ),
        "{error}"
    );
    let mut selected = continuous_request(None);
    selected.select = Some(
        serde_json::from_value(json!({"covariates": [
            {"kind": "range", "covariate": "WT", "from": 0.0}
        ]}))
        .unwrap(),
    );
    let error = vpc(case.sources(), &selected, &RuntimePolicy::default()).unwrap_err();
    assert!(
        error.starts_with(
            "the record selection reads `WT`, which the joint FREM experiment draws in each \
             replicate"
        ),
        "{error}"
    );
}

/// A FREM simulation given for a model with no FREM block is refused by name, a FREM model has
/// no declared reference prediction, and a plan with no FREM block models no covariate.
#[test]
fn a_frem_simulation_of_another_model_and_a_frem_reference_are_refused() {
    let case = frem(
        FREM,
        &events_of(FREM_EVENTS),
        FremSimulationExperiment::ConditionalOnRecordedCovariates,
    );
    let summary = vpc(
        case.sources(),
        &continuous_request(None),
        &RuntimePolicy::default(),
    )
    .unwrap();
    let check = summary.frem.unwrap();
    assert_eq!(
        check.experiment,
        FremSimulationExperiment::ConditionalOnRecordedCovariates
    );
    assert!(check.continuous.is_empty() && check.levels.is_empty());

    let count = fitted(support::POISSON);
    assert!(modelled_covariates(&count.plan).is_empty());
    let count_population = population(support::POISSON_EVENTS);
    let count_simulation = simulate(&count.plan, &count_population, config(2), &count.hash);
    let mut wrong = sources(
        &count.plan,
        &count.hash,
        &count_population,
        &count_simulation,
    );
    wrong.frem = case.sources().frem;
    assert_eq!(
        categorical_vpc(wrong, &categorical_request()).unwrap_err(),
        "a FREM simulation was given for a model with no FREM covariate block: simulate it with \
         `mantra simulate`"
    );

    let mut records = response_records(&case.model.plan, &case.population).unwrap();
    assert_eq!(
        with_reference_predictions(
            &case.model.plan,
            &case.population,
            &RuntimePolicy::default(),
            Some(&ReferencePrediction::Typical),
            "DV",
            &mut records,
        )
        .unwrap_err(),
        "reference_prediction `typical`: a FREM model's population prediction depends on its \
         covariate experiment; no reference of one is built"
    );
}

// --- What a continuous check refuses of the model ----------------------------------------------

/// Each family a continuous check does not compare is refused naming the check it needs.
#[test]
fn a_continuous_check_names_the_check_each_other_family_needs() {
    let population = population(support::EVENTS);
    let design = |model: &support::Fitted, endpoint: Option<&str>| {
        check_design(
            &model.plan,
            &population,
            DesignRequest::Continuous(&continuous_request(endpoint)),
        )
    };
    let error = design(&fitted(SEIZURE_CHAIN), None).unwrap_err();
    assert!(
        error.contains(
            "(a latent state chain whose state `calm` emits a discrete, event-time or mixture \
             distribution)"
        ) && error.ends_with(
            "needs a categorical check, `mantra.categorical-vpc-request/v1alpha1` (every \
                 state emits a discrete law); its states are checked by \
                 `mantra.state-occupancy-vpc-request/v1alpha1`"
        ),
        "{error}"
    );
    let error = design(&fitted(OBSERVED_LAG), None).unwrap_err();
    assert!(
        error.contains("(conditional on the previous observation)")
            && error
                .ends_with("needs a categorical check, `mantra.categorical-vpc-request/v1alpha1`"),
        "{error}"
    );
    let error = design(&fitted(JOINT_TTE), Some("PFS")).unwrap_err();
    assert!(
        error.starts_with("endpoint `PFS` has a ")
            && error.contains("(time to event)")
            && error
                .ends_with("needs a Kaplan-Meier check, `mantra.survival-vpc-request/v1alpha1`"),
        "{error}"
    );
    // A chain one of whose states emits an event-time-only law: neither every state a continuous
    // variable's law nor every one discrete.
    let mixed_chain = edited(HMM, |m| {
        likelihood(m, 0)["states"][1]["emission"] = json!({
            "kind": "distribution", "family": "weibull_ph",
            "parameters": {"lambda": {"prediction": {"link": "identity"}},
                           "k": {"residual": {"id": "SIGMA"}}}
        });
    });
    let error = design(&mixed_chain, None).unwrap_err();
    assert!(
        error.contains("state `exacerbation` emits a discrete, event-time or mixture distribution")
            && error.ends_with(
                "needs a check of each state's records apart: a chain whose every state emits a \
                 continuous distribution is compared as continuous, one whose every state emits \
                 a discrete law by a categorical check, and its states by \
                 `mantra.state-occupancy-vpc-request/v1alpha1`"
            ),
        "{error}"
    );
    // A discrete library distribution outside any mixture or chain.
    let count = edited(support::CONTINUOUS, |m| {
        *likelihood(m, 0) = json!({
            "kind": "distribution", "family": "poisson",
            "parameters": {"lambda": {"prediction": {}}}
        });
    });
    let error = design(&count, None).unwrap_err();
    assert!(
        error.contains("likelihood (discrete)")
            && error
                .ends_with("needs a categorical check, `mantra.categorical-vpc-request/v1alpha1`"),
        "{error}"
    );
    // Issue #512: a chain of observed values whose every transition is discrete is a check of its
    // categories, and one whose branches are continuous is not.
    let categorical = |model: &support::Fitted| {
        check_design(
            &model.plan,
            &population,
            DesignRequest::Categorical(&categorical_request()),
        )
    };
    let refused = |error: Result<_, String>| match error {
        Err(message) => message.contains("which is not discrete"),
        Ok(()) => false,
    };
    assert!(!refused(categorical(&fitted(OBSERVED_LAG)).map(drop)));
    assert!(refused(
        categorical(&fitted_with_continuous_branches()).map(drop)
    ));
    // A continuous library distribution is compared with no note.
    let normal = edited(support::CONTINUOUS, |m| {
        *likelihood(m, 0) = json!({
            "kind": "distribution", "family": "normal",
            "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 0.5}}}
        });
    });
    assert_eq!(design(&normal, None).unwrap(), vec!["DV".to_string()]);
    // A mixture with no point mass is compared by quantiles and says it has none.
    let no_atoms = edited(ZIP, |m| {
        likelihood(m, 0)["components"] = json!([
            {"kind": "distribution", "family": "lognormal",
             "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 0.5}}}},
            {"kind": "distribution", "family": "lognormal",
             "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 1.5}}},
             "weight": {"residual": {"id": "LOGIT_ZERO"}}}
        ]);
    });
    assert_eq!(design(&no_atoms, None).unwrap(), vec!["Y".to_string()]);
    let zip_population = support::population(ZIP_EVENTS);
    let simulation = simulate(&no_atoms.plan, &zip_population, config(2), &no_atoms.hash);
    let summary = vpc(
        sources(&no_atoms.plan, &no_atoms.hash, &zip_population, &simulation),
        &continuous_request(None),
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert!(
        summary.notes.contains(
            &"endpoint `Y` is a mixture with a continuous component (lognormal): its values are \
              compared by quantiles, and each bin gives the fraction of values at each point \
              mass (it has none)"
                .to_string()
        ),
        "{:?}",
        summary.notes
    );
    assert!(summary.strata[0]
        .bins
        .iter()
        .all(|b| b.atom_fractions.is_empty()));
}

/// A reference that reads a chain on an endpoint with none, a time window after dose on a model
/// whose rules generate doses, and invalid categorical and Kaplan-Meier requests are refused
/// before any simulation is read.
#[test]
fn the_design_check_refuses_what_the_request_cannot_read_of_the_model() {
    let population = population(support::EVENTS);
    let continuous = fitted(support::CONTINUOUS);
    for (reference, name) in [
        (ReferencePrediction::ChainMarginal, "chain_marginal"),
        (
            ReferencePrediction::HiddenState {
                state: "remission".into(),
            },
            "hidden_state",
        ),
    ] {
        let mut r = continuous_request(None);
        r.correction =
            serde_json::from_value(json!({"kind": "prediction", "lower_bound": 0.0})).unwrap();
        r.reference_prediction = Some(reference);
        assert_eq!(
            check_design(&continuous.plan, &population, DesignRequest::Continuous(&r)).unwrap_err(),
            format!(
                "reference_prediction `{name}` reads a hidden-Markov chain, and endpoint `DV` has \
                 none"
            )
        );
    }
    let rescue = fitted(RESCUE);
    let mut windowed = continuous_request(None);
    windowed.select = Some(
        serde_json::from_value(json!({"time": {"on": {"kind": "time_after_dose"}, "from": 0.0}}))
            .unwrap(),
    );
    let error = check_design(
        &rescue.plan,
        &population,
        DesignRequest::Continuous(&windowed),
    )
    .unwrap_err();
    assert!(
        error.starts_with(
            "a time window after dose (`select.time.on: time_after_dose`) reads the dose times of \
             the observed design"
        ),
        "{error}"
    );
    let error = check_design(
        &rescue.plan,
        &population,
        DesignRequest::Derived(&derived_request("DV")),
    )
    .unwrap_err();
    assert!(
        error.starts_with(
            "a derived-metric check reads the observed design's dose times (each metric's \
             interpolation breaks at them), and this model's `model_events` rules generate doses"
        ),
        "{error}"
    );
    let error = check_design(
        &fitted_with_continuous_branches().plan,
        &population,
        DesignRequest::Derived(&derived_request("Y")),
    )
    .unwrap_err();
    assert!(
        error.contains("needs a check of its own, not built yet")
            && error.ends_with(
                "; derived metrics read the values of a continuous or discrete endpoint"
            ),
        "{error}"
    );
    let mut categorical = categorical_request();
    categorical.interval = 2.0;
    let error = check_design(
        &fitted(support::POISSON).plan,
        &population,
        DesignRequest::Categorical(&categorical),
    )
    .unwrap_err();
    assert!(
        error.starts_with("the categorical VPC request is invalid: ") && error.contains("interval"),
        "{error}"
    );
    let mut survival = survival_request();
    survival.design_assumptions = String::new();
    let error = check_design(
        &fitted(support::WEIBULL).plan,
        &population,
        DesignRequest::Survival(&survival),
    )
    .unwrap_err();
    assert!(
        error.starts_with("the Kaplan-Meier VPC request is invalid: ")
            && error.contains("design_assumptions"),
        "{error}"
    );
    // A valid request of the wrong family of endpoint, and a chain on a plan with none (a
    // custom likelihood that is not a chain).
    assert_eq!(
        check_design(
            &continuous.plan,
            &population,
            DesignRequest::Categorical(&categorical_request())
        )
        .unwrap_err(),
        "endpoint `DV` is continuous: a categorical check compares a discrete endpoint's \
         categories (an ordinary VPC compares a continuous one)"
    );
    assert!(check_design(
        &continuous.plan,
        &population,
        DesignRequest::Survival(&survival_request())
    )
    .unwrap_err()
    .starts_with("endpoint `DV` has a continuous residual error, not an event time"));
    let occupancy = serde_json::from_value(json!({
        "schema_version": "mantra.state-occupancy-vpc-request/v1alpha1",
        "comparison": "drawn_paths",
        "decoding": "viterbi",
        "x": {"kind": "time"},
        "binning": {"kind": "equal_count", "bins": 2},
        "quantile_type": "type7",
        "interval": 0.9,
        "minimum_visits": 1,
        "design_assumptions": "visits as recorded",
        "failure_policy": "keep_in_denominator"
    }))
    .unwrap();
    assert_eq!(
        check_design(
            &fitted(support::POISSON).plan,
            &population,
            DesignRequest::StateOccupancy(&occupancy)
        )
        .unwrap_err(),
        "the model has no hidden-Markov chain: a state-occupancy check decodes one"
    );
    // A categorical check whose bins the records cannot fill is refused by its summary.
    let count = fitted(support::POISSON);
    let count_population = support::population(support::POISSON_EVENTS);
    let simulation = simulate(&count.plan, &count_population, config(2), &count.hash);
    let mut narrow = categorical_request();
    narrow.binning = serde_json::from_value(json!({"kind": "distinct_x", "maximum": 2})).unwrap();
    assert_eq!(
        categorical_vpc(
            sources(&count.plan, &count.hash, &count_population, &simulation),
            &narrow
        )
        .unwrap_err(),
        "6 distinct x values exceed the declared maximum of 2 bins: declare edges or equal-count \
         bins"
    );
}

// --- Notes a check adds -------------------------------------------------------------------------

/// A declared reference is named in the notes; `typical` is the plan's PRED.
#[test]
fn a_declared_reference_is_named_in_the_notes_and_typical_is_pred() {
    let model = fitted(support::CONTINUOUS);
    let population = population(support::EVENTS);
    let simulation = simulate(&model.plan, &population, config(2), &model.hash);
    let mut r = continuous_request(None);
    r.correction =
        serde_json::from_value(json!({"kind": "prediction", "lower_bound": 0.0})).unwrap();
    let plain = vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &r,
        &RuntimePolicy::default(),
    )
    .unwrap();
    r.reference_prediction = Some(ReferencePrediction::Typical);
    let declared = vpc(
        sources(&model.plan, &model.hash, &population, &simulation),
        &r,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(declared.strata, plain.strata);
    assert_eq!(
        declared.notes.last().unwrap(),
        "reference prediction: every subject-level random effect at zero"
    );
    assert!(!plain
        .notes
        .iter()
        .any(|n| n.starts_with("reference prediction")));
    // The same plan declares no mixture.
    let mut records = observed_records(&model.plan, &population).unwrap();
    assert_eq!(
        with_reference_predictions(
            &model.plan,
            &population,
            &RuntimePolicy::default(),
            Some(&ReferencePrediction::MixtureClass {
                class: "fast".into()
            }),
            "DV",
            &mut records,
        )
        .unwrap_err(),
        "reference_prediction `mixture_class`: the model declares no population mixture"
    );
}

/// A point mass's fraction is reported by bins and kernels; under an additive quantile
/// regression the notes say it is not.
#[test]
fn a_quantile_regression_of_a_hurdle_says_it_reports_no_point_mass_fraction() {
    let hurdle = edited(ZIP, |m| {
        likelihood(m, 0)["components"][0] = json!({
            "kind": "distribution", "family": "lognormal",
            "parameters": {"mu": {"prediction": {}}, "sigma": {"constant": {"value": 0.5}}}
        });
    });
    let mut events = events_of(ZIP_EVENTS);
    let mut ids: Vec<String> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_string())
        .collect();
    ids.sort();
    ids.dedup();
    ids.truncate(6);
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| ids.iter().any(|id| r["subject"] == json!(id)));
    let population = population_of(&events);
    let simulation = simulate(&hurdle.plan, &population, config(2), &hurdle.hash);
    let mut r = continuous_request(None);
    r.quantiles = vec![0.5];
    r.binning = serde_json::from_value(json!({
        "kind": "binless",
        "method": {"kind": "additive_quantile_regression",
                   "lambda": {"kind": "value", "lambda": 10.0}},
        "grid_points": 3
    }))
    .unwrap();
    let summary = vpc(
        sources(&hurdle.plan, &hurdle.hash, &population, &simulation),
        &r,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert!(
        summary.notes.contains(
            &"the fraction at each point mass is reported by bins or by kernel quantiles; an \
              additive quantile regression gives the quantiles only"
                .to_string()
        ),
        "{:?}",
        summary.notes
    );
}

/// A categorical check against time after dose reads each record's most recent dose.
#[test]
fn a_categorical_check_after_dose_reads_the_most_recent_dose() {
    let mut events = events_of(support::POISSON_EVENTS);
    let subject = events["records"][0]["subject"].clone();
    events["records"].as_array_mut().unwrap().push(json!({
        "subject": subject, "time": 1.5, "order": 0, "source_row": 900,
        "kind": "extravascular_dose", "amount": 100.0
    }));
    let doses = [0.0, 1.5];
    let mut expected: Vec<f64> = events["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "observation")
        .map(|r| {
            let t = r["time"].as_f64().unwrap();
            t - doses.iter().rev().find(|d| **d <= t).unwrap()
        })
        .collect();
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    expected.dedup();
    let count = fitted(support::POISSON);
    let population = population_of(&events);
    let simulation = simulate(&count.plan, &population, config(2), &count.hash);
    let mut r = categorical_request();
    r.x = mantra_predictive_check::vpc::XVariable::TimeAfterDose;
    let summary = categorical_vpc(
        sources(&count.plan, &count.hash, &population, &simulation),
        &r,
    )
    .unwrap();
    let xs: Vec<f64> = summary.strata[0].bins.iter().map(|b| b.x).collect();
    assert_eq!(xs, expected);
}

/// A shared chain's member reads its chain's states for a `hidden_state` reference; a record the
/// chain does not score has no reference and is refused by its identity.
#[test]
fn a_shared_chain_members_reference_reads_the_chains_states() {
    let plan = package(SHARED).compile().unwrap();
    let mut events = events_of(SHARED_EVENTS);
    let first = events["records"][0]["subject"].clone();
    events["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| r["subject"] == first);
    let population = population_of(&events);
    let mut records = observed_records(&plan, &population).unwrap();
    let policy = RuntimePolicy::default();
    with_reference_predictions(
        &plan,
        &population,
        &policy,
        Some(&ReferencePrediction::HiddenState {
            state: "remission".into(),
        }),
        "FEV1",
        &mut records,
    )
    .unwrap();
    // Remission emits the structural prediction itself (identity link): PRED at zero effects.
    let zero = vec![0.0; plan.eta_dimension()];
    let predictions = mantra_engine::simulate_subject_predictions(
        &plan,
        &population.subjects[0],
        &zero,
        policy.generic_ode_solver,
    )
    .unwrap();
    let by_row: BTreeMap<usize, f64> = predictions
        .iter()
        .filter(|p| plan.endpoints[p.endpoint].id.0 == "FEV1")
        .map(|p| (p.source_row, p.prediction))
        .collect();
    let fev1: Vec<_> = records
        .iter()
        .filter(|r| r.endpoint == "FEV1")
        .cloned()
        .collect();
    assert!(!fev1.is_empty());
    for r in &fev1 {
        assert!(close(r.pred, by_row[&r.source_row]), "{r:?}");
    }
    let error = with_reference_predictions(
        &plan,
        &population,
        &policy,
        Some(&ReferencePrediction::HiddenState {
            state: "flare".into(),
        }),
        "FEV1",
        &mut records,
    )
    .unwrap_err();
    assert_eq!(
        error,
        "reference_prediction `hidden_state`: `flare` is not a state of endpoint `FEV1`'s chain \
         (remission, exacerbation)"
    );
    let mut stray = records.clone();
    let mut extra = fev1[0].clone();
    extra.source_row = 99_999;
    stray.push(extra);
    let error = with_reference_predictions(
        &plan,
        &population,
        &policy,
        Some(&ReferencePrediction::ChainMarginal),
        "FEV1",
        &mut stray,
    )
    .unwrap_err();
    assert_eq!(
        error,
        format!(
            "no reference prediction of subject {} row 99999 (endpoint FEV1): a chain's \
             reference is defined at the records its chain scores",
            first.as_str().unwrap()
        )
    );
}

// --- The request's declared reference and the point masses -------------------------------------

/// Each declared reference says what it is, and the two chain references read a chain; an
/// uncorrected check declares none.
#[test]
fn each_reference_prediction_says_what_it_is() {
    let cases = [
        (
            ReferencePrediction::Typical,
            "every subject-level random effect at zero",
            false,
        ),
        (
            ReferencePrediction::AllEffectsZero,
            "every random effect at zero at every level, the doses as recorded",
            false,
        ),
        (
            ReferencePrediction::TypicalWithModelEvents,
            "every random effect at zero, with the doses the model's rules generate on that \
             typical trajectory",
            false,
        ),
        (
            ReferencePrediction::MixtureClass {
                class: "fast".into(),
            },
            "mixture class `fast`, every random effect at zero",
            false,
        ),
        (
            ReferencePrediction::MixtureExpected,
            "each mixture class's prediction at zero random effects, weighted by the class \
             weights",
            false,
        ),
        (
            ReferencePrediction::HiddenState {
                state: "remission".into(),
            },
            "the mean emission in state `remission`, every random effect at zero",
            true,
        ),
        (
            ReferencePrediction::ChainMarginal,
            "the mean emission over the chain's state probabilities with no record read, every \
             random effect at zero",
            true,
        ),
    ];
    for (reference, description, chain) in cases {
        assert_eq!(reference.description(), description);
        assert_eq!(reference.reads_chain(), chain, "{description}");
        let mut r = continuous_request(None);
        r.reference_prediction = Some(reference);
        assert_eq!(
            r.problems(),
            vec![
                "reference_prediction: an uncorrected check reads no population prediction; \
                 declare a correction or leave it out"
                    .to_string()
            ]
        );
    }
}

/// A point mass's simulated fraction counts a censored draw in its replicate's denominator and
/// leaves an absent one out; the refuse policy runs a check with no absent value.
#[test]
fn a_point_mass_fraction_counts_censored_draws_and_leaves_absent_ones_out() {
    use mantra_predictive_check::records::SimulatedValue as V;
    use mantra_predictive_check::vpc::{summarize, FailurePolicy, VpcInputs};
    let records: Vec<_> = [0.0, 1.5, 0.0, 2.0]
        .iter()
        .enumerate()
        .map(|(i, y)| support::observed(&format!("s{i}"), i, "Y", 1.0, *y))
        .collect();
    let x = support::x_of_time(&records);
    let replicates = vec![
        vec![V::Value(0.0), V::Censored, V::Absent, V::Value(3.0)],
        vec![
            V::CensoredAbove,
            V::CensoredAt(2.0),
            V::Value(0.0),
            V::Value(0.0),
        ],
        vec![V::Unfollowed, V::Undefined, V::Value(0.0), V::Value(1.0)],
    ];
    let simulated = support::simulated_by_replicate(&records, &replicates);
    let strata = BTreeMap::new();
    let inputs = VpcInputs {
        records: &records,
        x: &x,
        strata: &strata,
        simulated: &simulated,
        replicates: 3,
        reference_pred: None,
        reference_simulated: None,
        atoms: &[0.0],
    };
    let mut r = continuous_request(None);
    r.quantiles = vec![0.5];
    r.interval = 0.5;
    let summary = summarize(&r, "Y", &inputs).unwrap();
    let fraction = &summary.strata[0].bins[0].atom_fractions[0];
    assert_eq!(fraction.atom, 0.0);
    assert_eq!(fraction.observed, Some(0.5));
    // Replicate fractions: 1 of 3 (the absent draw out), 2 of 4, 1 of 2 (unfollowed and
    // undefined out).
    let reps = [1.0 / 3.0, 0.5, 0.5];
    assert!(close(fraction.simulated_median, type7(&reps, 0.5)));
    assert!(close(fraction.simulated_lower, type7(&reps, 0.25)));
    assert!(close(fraction.simulated_upper, type7(&reps, 0.75)));
    // The refuse policy refuses only an absent value: with none, the check runs.
    let present = support::simulated_by_replicate(&records, &replicates[1..2]);
    let mut refuse = r.clone();
    refuse.failure_policy = FailurePolicy::Refuse;
    let summary = summarize(
        &refuse,
        "Y",
        &VpcInputs {
            simulated: &present,
            replicates: 1,
            ..inputs
        },
    )
    .unwrap();
    assert_eq!(summary.strata[0].simulated_absent, 0);
    assert_eq!(
        summary.strata[0].bins[0].atom_fractions[0].simulated_median,
        Some(0.5)
    );
}
