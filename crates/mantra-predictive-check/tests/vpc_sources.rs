//! What a VPC reads (issue #87): a simulation of the fitted model on the same design, with
//! random effects and residual noise, its time-grid records left out and counted; anything else
//! is refused by name.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::simulate::{simulate_population_stochastic, SimulationConfig};
use mantra_engine::time_grid::{add_time_grid, TimeGrid};
use mantra_engine::SimulationReport;
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_predictive_check::vpc::{
    Binning, Correction, FailurePolicy, VpcRequest, XVariable, VPC_REQUEST_SCHEMA,
};
use mantra_predictive_check::{vpc, VpcSources};
use mantra_types::quantile::QuantileType;

const MODEL: &[u8] = include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json");
const TRUTH: &[u8] = include_bytes!("../../../validation/basic/fixtures/simple_truth.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/basic/fixtures/simple_population.events.json");
const POISSON: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
);
const POISSON_EVENTS: &[u8] = include_bytes!(
    "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
);

fn package(bytes: &[u8]) -> ModelPackage {
    load_model_package(bytes).unwrap().package
}

fn population(bytes: &[u8]) -> SegmentedPopulation {
    compile_event_document(&load_event_document(bytes).unwrap().document).unwrap()
}

fn request() -> VpcRequest {
    VpcRequest {
        schema_version: VPC_REQUEST_SCHEMA.into(),
        endpoint: None,
        x: XVariable::Time,
        binning: Binning::DistinctX { maximum: 20 },
        quantiles: vec![0.05, 0.5, 0.95],
        quantile_type: QuantileType::Type7,
        interval: 0.9,
        stratify: None,
        select: None,
        correction: Correction::None,
        reference_prediction: None,
        simulated_lloq: None,
        minimum_records: 3,
        design_assumptions: "dosing and sampling as recorded; no dropout".into(),
        failure_policy: FailurePolicy::KeepInDenominator,
    }
}

fn simulate(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: SimulationConfig,
    hash: &str,
) -> SimulationReport {
    simulate_population_stochastic(plan, population, &config, &RuntimePolicy::default(), hash)
        .unwrap()
}

fn config() -> SimulationConfig {
    SimulationConfig {
        seed: 87,
        replicates: 20,
        ..Default::default()
    }
}

fn sources<'a>(
    plan: &'a ExecutableModelPlan,
    hash: &'a str,
    population: &'a SegmentedPopulation,
    simulation: &'a SimulationReport,
) -> VpcSources<'a> {
    VpcSources {
        plan,
        model_hash: hash,
        population,
        time_unit: Some("h".into()),
        simulation,
        reference: None,
        frem: None,
    }
}

#[test]
fn a_simulation_of_another_model_is_refused_by_name() {
    let fitted = package(MODEL);
    let other = package(TRUTH);
    let (plan, other_plan) = (fitted.compile().unwrap(), other.compile().unwrap());
    let hash = fitted.semantic_hash().unwrap();
    let other_hash = other.semantic_hash().unwrap();
    let population = population(EVENTS);
    let simulation = simulate(&other_plan, &population, config(), &other_hash);
    let error = vpc(
        sources(&plan, &hash, &population, &simulation),
        &request(),
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(error.contains("not the fitted model"), "{error}");
    assert!(error.contains("mantra simulate --fit"), "{error}");
}

#[test]
fn a_gridded_simulation_gives_the_same_check_and_counts_its_grid_records() {
    let fitted = package(MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(EVENTS);
    let plain = simulate(&plan, &population, config(), &hash);
    let (gridded, _, rows) = add_time_grid(
        &population,
        &TimeGrid::parse("0:24:1").unwrap(),
        &["DV".to_string()],
    )
    .unwrap();
    let with_grid = simulate(
        &plan,
        &gridded,
        SimulationConfig {
            grid_rows: rows.clone(),
            ..config()
        },
        &hash,
    );
    let policy = RuntimePolicy::default();
    let a = vpc(
        sources(&plan, &hash, &population, &plain),
        &request(),
        &policy,
    )
    .unwrap();
    let b = vpc(
        sources(&plan, &hash, &population, &with_grid),
        &request(),
        &policy,
    )
    .unwrap();
    assert_eq!(a.strata, b.strata);
    let note = format!(
        "{} time-grid records of the simulation are not compared: a VPC compares the design's records",
        rows.len() * 20
    );
    assert!(b.notes.contains(&note), "{:?}", b.notes);
    assert!(!a.notes.iter().any(|n| n.contains("time-grid")));
    assert_eq!(a.kind, "vpc");
    assert_eq!(a.replicates, 20);
    assert_eq!(a.time_unit.as_deref(), Some("h"));
}

#[test]
fn a_simulation_without_random_effects_or_residual_noise_is_refused_by_name() {
    let fitted = package(MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(EVENTS);
    for (effects, noise, says) in [
        (false, true, "no random effects"),
        (true, false, "no residual noise"),
        (false, false, "neither random effects nor residual noise"),
    ] {
        let simulation = simulate(
            &plan,
            &population,
            SimulationConfig {
                with_random_effects: effects,
                with_residual_noise: noise,
                ..config()
            },
            &hash,
        );
        let error = vpc(
            sources(&plan, &hash, &population, &simulation),
            &request(),
            &RuntimePolicy::default(),
        )
        .unwrap_err();
        assert!(error.contains(says), "{error}");
    }
}

#[test]
fn a_discrete_endpoint_is_refused_by_name_with_the_check_it_needs() {
    let fitted = package(POISSON);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(POISSON_EVENTS);
    let simulation = simulate(&plan, &population, config(), &hash);
    let error = vpc(
        sources(&plan, &hash, &population, &simulation),
        &request(),
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(error.contains("poisson likelihood (discrete)"), "{error}");
    assert!(
        error.contains("mantra.categorical-vpc-request/v1alpha1"),
        "{error}"
    );
}

#[test]
fn prediction_correction_divides_by_the_population_prediction_at_zero_effects() {
    let fitted = package(MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(EVENTS);
    let simulation = simulate(&plan, &population, config(), &hash);
    let mut corrected = request();
    corrected.correction = Correction::Prediction { lower_bound: 0.0 };
    let summary = vpc(
        sources(&plan, &hash, &population, &simulation),
        &corrected,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_eq!(summary.kind, "pcvpc");
    // One dose for every subject and one time per bin: every record of a bin has the bin's
    // PRED, so the correction is the identity and the check equals the uncorrected one.
    let plain = vpc(
        sources(&plan, &hash, &population, &simulation),
        &request(),
        &RuntimePolicy::default(),
    )
    .unwrap();
    for (a, b) in summary.strata[0].bins.iter().zip(&plain.strata[0].bins) {
        for (p, q) in a.observed.iter().zip(&b.observed) {
            let (p, q) = (p.value.unwrap(), q.value.unwrap());
            assert!((p - q).abs() <= 1e-12 * q.abs(), "{p} {q}");
        }
    }
}

const COVARIATE_MODEL: &[u8] =
    include_bytes!("../../../validation/covariates/fixtures/initial_naive.model.json");
const COVARIATE_EVENTS: &[u8] =
    include_bytes!("../../../validation/covariates/fixtures/population.events.json");

/// The covariate events with the first subject's weight declared missing.
fn events_with_a_missing_weight() -> SegmentedPopulation {
    let mut document: serde_json::Value = serde_json::from_slice(COVARIATE_EVENTS).unwrap();
    document["covariates"][0]["missingness"] =
        serde_json::json!({"policy": "explicit_states", "states": ["not_recorded"]});
    let record = document["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|r| r["kind"] == "covariate_value" && r["subject"] == "cov-001")
        .unwrap();
    record.as_object_mut().unwrap().remove("value");
    record["missing"] = "not_recorded".into();
    population(&serde_json::to_vec(&document).unwrap())
}

#[test]
fn a_missing_stratifying_covariate_is_refused_or_a_declared_stratum_of_its_own() {
    use mantra_predictive_check::vpc::{MissingStratum, Stratify};
    let fitted = package(COVARIATE_MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = events_with_a_missing_weight();
    let simulation = simulate(&plan, &population, config(), &hash);
    let mut request = request();
    request.stratify = Some(Stratify {
        covariate: "WT".into(),
        breaks: Some(vec![70.0]),
        ..Default::default()
    });
    let run = |request: &VpcRequest| {
        vpc(
            sources(&plan, &hash, &population, &simulation),
            request,
            &RuntimePolicy::default(),
        )
    };
    let refused = run(&request).unwrap_err();
    assert!(
        refused.contains("subject cov-001 has no baseline value of `WT`")
            && refused.contains("stratify.missing: stratum"),
        "{refused}"
    );
    request.stratify.as_mut().unwrap().missing = MissingStratum::Stratum;
    let summary = run(&request).unwrap();
    let names: Vec<&str> = summary.strata.iter().map(|s| s.name.as_str()).collect();
    // cov-001 is the first subject of the records: its stratum is still reported last.
    assert_eq!(names, ["WT < 70", "WT >= 70", "WT missing"]);
    let missing = &summary.strata[2];
    assert!(!missing.points.is_empty());
    assert!(missing.points.iter().all(|p| p.subject == "cov-001"));
    // Nothing imputed: no other stratum holds the subject.
    assert!(summary.strata[..2]
        .iter()
        .all(|s| s.points.iter().all(|p| p.subject != "cov-001")));
}

/// The covariate events with a categorical covariate declared F, M, U and met, subject by
/// subject, as M, F, U, M, ...
fn events_with_a_categorical_covariate() -> SegmentedPopulation {
    let mut document: serde_json::Value = serde_json::from_slice(COVARIATE_EVENTS).unwrap();
    document["covariates"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "id": "SEX",
            "value": {"type": "categorical", "levels": ["F", "M", "U"]},
            "missingness": {"policy": "forbidden"},
        }));
    let records = document["records"].as_array_mut().unwrap();
    let mut subjects: Vec<String> = Vec::new();
    for record in records.iter() {
        let subject = record["subject"].as_str().unwrap().to_string();
        if !subjects.contains(&subject) {
            subjects.push(subject);
        }
    }
    for (index, subject) in subjects.iter().enumerate() {
        let level = ["M", "F", "U"][index % 3];
        records.push(serde_json::json!({
            "subject": subject,
            "time": 0.0,
            "order": null,
            "source_row": 100_000 + index,
            "kind": "covariate_value",
            "covariate": "SEX",
            "value": level,
        }));
    }
    population(&serde_json::to_vec(&document).unwrap())
}

#[test]
fn categorical_strata_take_the_declared_level_order_and_an_unlisted_level_is_refused() {
    use mantra_predictive_check::vpc::Stratify;
    let fitted = package(COVARIATE_MODEL);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = events_with_a_categorical_covariate();
    let simulation = simulate(&plan, &population, config(), &hash);
    let run = |stratify: Stratify| {
        let mut request = request();
        request.stratify = Some(stratify);
        vpc(
            sources(&plan, &hash, &population, &simulation),
            &request,
            &RuntimePolicy::default(),
        )
    };
    let by = |covariate: &str| Stratify {
        covariate: covariate.into(),
        ..Default::default()
    };
    let names = |summary: &mantra_predictive_check::vpc::VpcSummary| -> Vec<String> {
        summary.strata.iter().map(|s| s.name.clone()).collect()
    };
    // Undeclared: the order the levels are first met in the records.
    let met = run(by("SEX")).unwrap();
    assert_eq!(names(&met), ["SEX = M", "SEX = F", "SEX = U"]);
    // Declared: that order, whatever the records' order; the strata hold the same subjects.
    let declared = run(Stratify {
        levels: Some(vec!["U".into(), "F".into(), "M".into()]),
        ..by("SEX")
    })
    .unwrap();
    assert_eq!(names(&declared), ["SEX = U", "SEX = F", "SEX = M"]);
    let subjects = |summary: &mantra_predictive_check::vpc::VpcSummary, name: &str| {
        let mut subjects: Vec<String> = summary
            .strata
            .iter()
            .find(|s| s.name == name)
            .unwrap()
            .points
            .iter()
            .map(|p| p.subject.clone())
            .collect();
        subjects.sort();
        subjects.dedup();
        subjects
    };
    let males = subjects(&declared, "SEX = M");
    assert_eq!(males.len(), 20);
    assert_eq!(males[0], "cov-001");
    assert_eq!(males, subjects(&met, "SEX = M"));
    assert_eq!(subjects(&declared, "SEX = U")[0], "cov-003");

    let refused = run(Stratify {
        levels: Some(vec!["F".into(), "M".into()]),
        ..by("SEX")
    })
    .unwrap_err();
    assert!(
        refused.contains(
            "subject cov-003 is at level `U` of `SEX`, which stratify.levels does not list (F, M)"
        ),
        "{refused}"
    );
    let refused = run(Stratify {
        breaks: Some(vec![0.5]),
        ..by("SEX")
    })
    .unwrap_err();
    assert!(
        refused.contains("`SEX` is a categorical covariate: it takes no breaks"),
        "{refused}"
    );
    // A numeric covariate takes breaks, and nothing else.
    let refused = run(Stratify {
        levels: Some(vec!["light".into()]),
        ..by("WT")
    })
    .unwrap_err();
    assert!(
        refused.contains("`WT` is numeric: it takes breaks, not levels"),
        "{refused}"
    );
    let refused = run(by("WT")).unwrap_err();
    assert!(
        refused.contains("`WT` is numeric: declare its breaks"),
        "{refused}"
    );
}

const SHARED_CHAIN: &[u8] =
    include_bytes!("../../../fixtures/hidden_markov_shared_chain_bivariate.model.json");
const SHARED_CHAIN_EVENTS: &[u8] =
    include_bytes!("../../../fixtures/hidden_markov_shared_chain_bivariate.events.json");
const SEIZURES: &[u8] = include_bytes!(
    "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json"
);
const SEIZURE_EVENTS: &[u8] = include_bytes!(
    "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json"
);

/// The type-7 median, written out here apart from the crate's quantile routine.
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let h = (values.len() - 1) as f64 * 0.5;
    let (low, high) = (h.floor() as usize, h.ceil() as usize);
    values[low] + (h - low as f64) * (values[high] - values[low])
}

/// Each member of a shared chain whose states emit normal distributions is checked as a
/// continuous variable (issue #386): every weekly visit is a bin, its observed median is the
/// median of that member's own records at that visit, and its simulated median is the median over
/// replicates of each replicate's median of that member's draws there. Reading the other member's
/// records, or the records of every endpoint at a visit, fails both.
#[test]
fn a_hidden_markov_member_with_continuous_emissions_is_compared_as_continuous() {
    let fitted = package(SHARED_CHAIN);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(SHARED_CHAIN_EVENTS);
    let simulation = simulate(
        &plan,
        &population,
        SimulationConfig {
            seed: 386,
            replicates: 40,
            ..Default::default()
        },
        &hash,
    );
    let document = load_event_document(SHARED_CHAIN_EVENTS).unwrap().document;
    let records = serde_json::to_value(&document).unwrap()["records"].clone();
    for endpoint in ["FEV1", "PRO"] {
        let request = VpcRequest {
            endpoint: Some(endpoint.into()),
            binning: Binning::DistinctX { maximum: 40 },
            quantiles: vec![0.5],
            ..request()
        };
        let summary = vpc(
            sources(&plan, &hash, &population, &simulation),
            &request,
            &RuntimePolicy::default(),
        )
        .unwrap();
        assert_eq!(summary.kind, "vpc");
        let bins = &summary.strata[0].bins;
        assert_eq!(bins.len(), 30, "{endpoint}: one bin per weekly visit");
        for bin in bins {
            let mut observed: Vec<f64> = records
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| r["endpoint"] == endpoint && r["time"].as_f64() == Some(bin.x))
                .map(|r| r["value"].as_f64().unwrap())
                .collect();
            assert_eq!(observed.len(), 40);
            assert_eq!(bin.records, 40);
            let expected = median(&mut observed);
            let got = bin.observed[0].value.unwrap();
            assert!(
                (got - expected).abs() <= 1e-12,
                "{endpoint} at {}: {got} against {expected}",
                bin.x
            );
            let mut per_replicate: Vec<f64> = (0..40)
                .map(|replicate| {
                    let mut draws: Vec<f64> = simulation
                        .records
                        .iter()
                        .filter(|r| {
                            r.replicate == replicate
                                && r.time == bin.x
                                && r.endpoint.as_ref().is_some_and(|e| e.0 == endpoint)
                        })
                        .map(|r| r.simulated_observation.unwrap())
                        .collect();
                    assert_eq!(draws.len(), 40);
                    median(&mut draws)
                })
                .collect();
            let expected = median(&mut per_replicate);
            let got = bin.simulated[0].median.unwrap();
            assert!(
                (got - expected).abs() <= 1e-12,
                "{endpoint} at {}: {got} against {expected}",
                bin.x
            );
        }
    }
    // FEV1 sits near 2 L and the PRO near 2.5: the two members' checks are of different records.
    let first_visit_median = |endpoint: &str| {
        let request = VpcRequest {
            endpoint: Some(endpoint.into()),
            binning: Binning::DistinctX { maximum: 40 },
            ..request()
        };
        vpc(
            sources(&plan, &hash, &population, &simulation),
            &request,
            &RuntimePolicy::default(),
        )
        .unwrap()
        .strata[0]
            .bins[0]
            .observed[1]
            .value
            .unwrap()
    };
    assert!(first_visit_median("PRO") - first_visit_median("FEV1") > 0.2);
}

#[test]
fn a_corrected_check_of_a_hidden_markov_endpoint_is_refused_by_name() {
    let fitted = package(SHARED_CHAIN);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(SHARED_CHAIN_EVENTS);
    let simulation = simulate(&plan, &population, config(), &hash);
    let request = VpcRequest {
        endpoint: Some("FEV1".into()),
        correction: Correction::Prediction { lower_bound: 0.0 },
        ..request()
    };
    let error = vpc(
        sources(&plan, &hash, &population, &simulation),
        &request,
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(
        error.contains("endpoint `FEV1` has a hidden-Markov likelihood"),
        "{error}"
    );
    assert!(error.contains("`correction: none`"), "{error}");
}

/// A chain whose every state emits a discrete law (issue #405) is a categorical check of its
/// records: the continuous check refuses it and names the categorical one, which counts every
/// observed record once and compares it with the replicates' path-first draws.
#[test]
fn a_hidden_markov_endpoint_with_discrete_emissions_is_a_categorical_check() {
    let fitted = package(SEIZURES);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let population = population(SEIZURE_EVENTS);
    let simulation = simulate(&plan, &population, config(), &hash);
    let error = vpc(
        sources(&plan, &hash, &population, &simulation),
        &request(),
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(
        error.contains("a latent state chain whose state `"),
        "{error}"
    );
    assert!(
        error.contains(
            "`mantra.categorical-vpc-request/v1alpha1` (every state emits a discrete law)"
        ),
        "{error}"
    );
    let request: mantra_predictive_check::categorical::CategoricalVpcRequest =
        serde_json::from_value(serde_json::json!({
            "schema_version": "mantra.categorical-vpc-request/v1alpha1",
            "x": {"kind": "time"},
            "binning": {"kind": "distinct_x", "maximum": 40},
            "categories": {"kind": "counts", "maximum": 4},
            "statistic": "proportion",
            "quantile_type": "type7",
            "interval": 0.9,
            "minimum_records": 1,
            "design_assumptions": "sampling as recorded",
            "failure_policy": "keep_in_denominator"
        }))
        .unwrap();
    let summary = mantra_predictive_check::categorical_vpc(
        sources(&plan, &hash, &population, &simulation),
        &request,
    )
    .unwrap();
    let observed_records = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .filter(|r| matches!(r.event, mantra_data::EventKind::Observation { .. }))
        .count();
    let counted: usize = summary
        .strata
        .iter()
        .flat_map(|s| &s.bins)
        .map(|b| b.observed_counts.iter().sum::<usize>())
        .sum();
    assert_eq!(counted, observed_records);
    for bin in summary.strata.iter().flat_map(|s| &s.bins) {
        assert_eq!(bin.simulated_absent, 0);
        assert_eq!(bin.simulated_expected, bin.records * 20);
    }
}

/// Derived metrics of a chain's records (issue #405) reduce its visits as any endpoint's: the
/// refusal is gone, for continuous and discrete emissions alike.
#[test]
fn derived_metrics_of_a_hidden_markov_endpoint_are_computed() {
    for (model, events, endpoint) in [
        (SEIZURES, SEIZURE_EVENTS, None),
        (SHARED_CHAIN, SHARED_CHAIN_EVENTS, Some("FEV1")),
    ] {
        let fitted = package(model);
        let plan = fitted.compile().unwrap();
        let hash = fitted.semantic_hash().unwrap();
        let population = population(events);
        let simulation = simulate(&plan, &population, config(), &hash);
        let endpoint = endpoint.map_or_else(|| plan.endpoints[0].id.0.clone(), String::from);
        let request: mantra_predictive_check::derived::DerivedMetricVpcRequest =
            serde_json::from_value(serde_json::json!({
                "schema_version": "mantra.derived-metric-vpc-request/v1alpha1",
                "derived": [{"endpoint": endpoint, "interpolation": "linear_trapezoid",
                             "metrics": [{"id": "peak", "kind": "maximum"}]}],
                "views": [{"kind": "distribution", "name": "peak", "metric": "peak",
                           "quantiles": [0.1, 0.5, 0.9]}],
                "quantile_type": "type7",
                "interval": 0.9,
                "design_assumptions": "sampling as recorded",
                "failure_policy": "keep_in_denominator"
            }))
            .unwrap();
        let summary = mantra_predictive_check::derived_metric_vpc(
            sources(&plan, &hash, &population, &simulation),
            &request,
        )
        .unwrap_or_else(|e| panic!("{endpoint}: {e}"));
        assert_eq!(summary.views.len(), 1);
    }
}

/// An observed record naming an endpoint the fitted model does not have is refused with its
/// subject and row, never dropped from the observed side of the check.
#[test]
fn an_observed_record_of_an_undeclared_endpoint_is_refused_with_its_row() {
    let fitted = package(SHARED_CHAIN);
    let plan = fitted.compile().unwrap();
    let hash = fitted.semantic_hash().unwrap();
    let mut population = population(SHARED_CHAIN_EVENTS);
    let simulation = simulate(&plan, &population, config(), &hash);
    let subject = population.subjects[0].subject.0.clone();
    let record = population.subjects[0]
        .events
        .iter_mut()
        .find(|record| record.endpoint.is_some())
        .unwrap();
    record.endpoint = Some(mantra_types::SemanticId("NOPE".into()));
    let row = record.source_row;
    let request = VpcRequest {
        endpoint: Some("FEV1".into()),
        ..request()
    };
    let error = vpc(
        sources(&plan, &hash, &population, &simulation),
        &request,
        &RuntimePolicy::default(),
    )
    .unwrap_err();
    assert!(
        error.starts_with(&format!("subject {subject} row {row}: ")),
        "{error}"
    );
    assert!(error.contains("NOPE"), "{error}");
}
