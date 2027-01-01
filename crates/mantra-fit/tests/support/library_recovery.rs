//! Shared scenarios for the library-distribution parameter-recovery study (issue #82, stage 3).
//!
//! Each scenario simulates a population from a one-compartment IV-bolus model whose endpoint has a
//! `distribution` likelihood, then refits it from a perturbed start with a real population
//! optimizer. The simulation is independent of the fit: draws come from the exact family samplers
//! at the true parameters. Used by `tests/likelihood_library_recovery.rs` (assertions) and
//! `examples/likelihood_library_evidence.rs` (the README table).

#![allow(dead_code)]

use std::collections::BTreeMap;

use mantra_data::{
    compile_event_document, compile_events, CanonicalEventDocument, DeclaredValueType,
    DoseAdministration, EventKind, EventRecord, MissingnessDeclaration, SegmentedPopulation,
    SummaryStatisticDeclaration, SummaryStatisticValue, EVENTS_SCHEMA,
};
use mantra_engine::{simulate_subject_stochastic, SimulationConfig};
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

pub const SUBJECTS: usize = 60;
pub const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
pub const OMEGA: f64 = 0.09;

/// One recovery scenario.
pub struct Scenario {
    pub label: &'static str,
    pub family: &'static str,
    pub optimizer: OptimizerKind,
    pub dose: f64,
    /// Structural truth `(CL, V)`.
    pub structural: (f64, f64),
    /// The likelihood's `parameters` map, each residual binding naming a parameter in `residuals`.
    pub parameters: Value,
    /// `(id, true value, declared domain JSON, perturbed start)` for each residual parameter.
    pub residuals: Vec<(&'static str, f64, Value, f64)>,
    /// For a `mixed_likelihood` endpoint: its `components`, in place of `family`/`parameters` (issue #82,
    /// stage 5). `family` is then only the scenario's label.
    pub mixed: Option<Value>,
    /// A complete endpoint `likelihood` document (an `observed_lag_likelihood`, issue #82, stage 6),
    /// in place of everything above; `family` is then only the scenario's label.
    pub likelihood: Option<Value>,
    /// Observation times per subject; `TIMES` when `None`.
    pub times: Option<&'static [f64]>,
    /// For an aggregate (MBMA) endpoint (issue #206): the per-record sample sizes, cycled over the
    /// scenario's times, which every record reports as a declared summary statistic `n`. Each
    /// record then becomes an `aggregate_observation` rather than an `observation`, because that
    /// is what an aggregate likelihood scores. `None` for every per-observation scenario, which
    /// keeps their generated populations byte-for-byte what they were.
    pub aggregate_sample_sizes: Option<&'static [f64]>,
}

pub fn scenarios() -> Vec<Scenario> {
    vec![
        // Constant-CV positive continuous: gamma with mean = prediction, shape estimated.
        Scenario {
            label: "gamma_mean (constant-CV concentrations)",
            family: "gamma_mean",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: json!({"mu": {"prediction": {}}, "alpha": {"residual": {"id": "SHAPE"}}}),
            residuals: vec![("SHAPE", 25.0, json!("positive"), 12.0)],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        // Heavy-tailed continuous: Student-t with both degrees of freedom and scale estimated.
        Scenario {
            label: "student_t (heavy-tailed residuals)",
            family: "student_t",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: json!({
                "nu": {"residual": {"id": "NU"}},
                "mu": {"prediction": {}},
                "sigma": {"residual": {"id": "SCALE"}}
            }),
            residuals: vec![
                ("NU", 5.0, json!("positive"), 12.0),
                ("SCALE", 0.25, json!("positive"), 0.6),
            ],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        // Overdispersed counts: negative binomial (mean, phi) with the mean = prediction.
        Scenario {
            label: "neg_binomial_2 (overdispersed counts)",
            family: "neg_binomial_2",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 2000.0,
            structural: (4.0, 20.0),
            parameters: json!({"mu": {"prediction": {}}, "phi": {"residual": {"id": "PHI"}}}),
            residuals: vec![("PHI", 6.0, json!("positive"), 2.5)],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        // Proportions on (0, 1): beta by mean and precision. Issue #82 stage 8 gave `beta_proportion`
        // a closed-form Fisher weight for `mu` (via trigamma), so the default `Rtr` now works here
        // too; `Lbfgs` (gradient-only, needs no metric at all) remains a valid alternative.
        Scenario {
            label: "beta_proportion (bounded responses)",
            family: "beta_proportion",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Lbfgs,
            dose: 4.0,
            structural: (4.0, 20.0),
            parameters: json!({"mu": {"prediction": {}}, "kappa": {"residual": {"id": "KAPPA"}}}),
            residuals: vec![("KAPPA", 40.0, json!("positive"), 15.0)],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        // Skewed continuous responses: skew-normal by location, scale and a fixed shape. Its Fisher
        // weight is still `Unsupported` (a structurally different derivation than the trigamma gap
        // that closed `beta`/`beta_proportion`/`chi_square` in issue #82 stage 8 -- see
        // `docs/likelihood-library.md`), so this is the family the Monte Carlo score metric's
        // generality (issue #82, stage 7g) is checked against instead.
        Scenario {
            label: "skew_normal (skewed continuous responses)",
            family: "skew_normal",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Lbfgs,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: json!({
                "xi": {"prediction": {}},
                "omega": {"residual": {"id": "OMEGA_SN"}},
                "alpha": {"constant": {"value": 2.0}}
            }),
            residuals: vec![("OMEGA_SN", 0.3, json!("positive"), 0.7)],
            mixed: None,
            aggregate_sample_sizes: None,
        },
    ]
}

/// Residual-model scenarios (issue #188): `power_normal`, `combined_sd_normal` and
/// `sample_size_scaled` (`transform_both_sides` has its own dedicated recovery study — see the
/// comment above the removed scenario below). All declare
/// `ExpectedInformationSupport::ClosedForm`, so the default `Rtr` fits them, same as the plain
/// additive-family kinds.
pub fn residual_model_scenarios() -> Vec<Scenario> {
    vec![
        Scenario {
            label: "power_normal",
            family: "power_normal",
            likelihood: Some(
                json!({"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"}),
            ),
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![
                ("SIGMA_PROP", 0.15, json!("nonnegative"), 0.3),
                ("POWER", 1.3, json!("real"), 0.8),
            ],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        Scenario {
            label: "combined_sd_normal",
            family: "combined_sd_normal",
            likelihood: Some(
                json!({"kind": "combined_sd_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"}),
            ),
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![
                ("SIGMA_ADD", 0.3, json!("nonnegative"), 0.6),
                ("SIGMA_PROP", 0.15, json!("nonnegative"), 0.3),
            ],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        // `transform_both_sides` is not exercised here: this module's generic `simulated_population`
        // draws from the production `custom`-likelihood fallback sampler (a plain Gaussian around
        // the raw prediction), which does not respect `box_cox`'s `y > 0` requirement and fails the
        // fit's conditional-mode search. `transform_both_sides` has its own dedicated recovery study
        // with a proper box_cox-consistent hand-simulator, in
        // `crates/mantra-fit/examples/tbs_likelihood_evidence.rs` /
        // `validation/tbs_likelihoods/README.md` — see that study's own note on why it pairs
        // `box_cox` with `additive_normal`, not `proportional_normal` (a fitted power transform
        // combined with an error model that also scales as a power of the transformed prediction is
        // a much harder-to-separate combination).
        Scenario {
            label: "sample_size_scaled (event-declared n, proportional error)",
            family: "sample_size_scaled",
            likelihood: Some(json!({
                "kind": "sample_size_scaled",
                "n": {"kind": "event", "statistic": "n"},
                "error": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}
            })),
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![("SIGMA_PROP", 0.15, json!("nonnegative"), 0.3)],
            mixed: None,
            // `n` varies by record, as it does in real MBMA data: a fit that read a single
            // constant `n` cannot recover `SIGMA_PROP` from these, because each record's
            // precision differs by up to a factor of 4.5.
            aggregate_sample_sizes: Some(&[12.0, 24.0, 6.0, 36.0, 18.0, 9.0]),
        },
    ]
}

/// Mixture and inflation scenarios (issue #82, stage 5). A mixture has no closed-form Fisher weight,
/// but its exact expectation is summed at run time, so the default `Rtr` fits them.
pub fn mixed_scenarios() -> Vec<Scenario> {
    let poisson = json!({"kind": "distribution", "family": "poisson",
                         "parameters": {"lambda": {"prediction": {}}}});
    let mut hurdle = poisson.clone();
    hurdle["exclude"] = json!([0.0]);
    let zero = |weight: Value| json!({"kind": "point_mass", "value": 0.0, "weight": weight});
    vec![
        Scenario {
            label: "zero_inflated_poisson (structural zeros)",
            family: "zero_inflated_poisson",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 200.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![("LOGIT_ZERO", -0.7, json!("real"), 0.6)],
            aggregate_sample_sizes: None,
            mixed: Some(json!([
                poisson,
                zero(json!({"residual": {"id": "LOGIT_ZERO"}}))
            ])),
        },
        Scenario {
            label: "hurdle_poisson (zero part and positive part)",
            family: "hurdle_poisson",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 200.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![("LOGIT_ZERO", 0.8, json!("real"), -0.5)],
            aggregate_sample_sizes: None,
            mixed: Some(json!([
                hurdle,
                zero(json!({"residual": {"id": "LOGIT_ZERO"}}))
            ])),
        },
        Scenario {
            label: "cub (shifted binomial + uniform ratings)",
            family: "cub",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 60.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![("LOGIT_UNIFORM", -0.9, json!("real"), 0.5)],
            aggregate_sample_sizes: None,
            mixed: Some(json!([
                {"kind": "distribution", "family": "shifted_binomial",
                 "parameters": {"n": {"constant": {"value": 4.0}},
                                "theta": {"prediction": {"link": "logit"}}}},
                {"kind": "distribution", "family": "discrete_uniform",
                 "parameters": {"lower": {"constant": {"value": 1.0}},
                                "upper": {"constant": {"value": 5.0}}},
                 "weight": {"residual": {"id": "LOGIT_UNIFORM"}}}
            ])),
        },
        Scenario {
            label: "zero_inflated_beta (proportions with exact zeros)",
            family: "zero_inflated_beta",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 4.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![
                ("KAPPA", 40.0, json!("positive"), 15.0),
                ("LOGIT_ZERO", -0.5, json!("real"), 0.7),
            ],
            aggregate_sample_sizes: None,
            mixed: Some(json!([
                {"kind": "distribution", "family": "beta_proportion",
                 "parameters": {"mu": {"prediction": {}}, "kappa": {"residual": {"id": "KAPPA"}}}},
                zero(json!({"residual": {"id": "LOGIT_ZERO"}}))
            ])),
        },
        Scenario {
            label: "inflation falling with the prediction (a + b * pred)",
            family: "zero_inflated_poisson_prediction_weight",
            likelihood: None,
            times: None,
            optimizer: OptimizerKind::Rtr,
            dose: 200.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![
                ("A", 0.5, json!("real"), -0.5),
                ("B", -0.3, json!("real"), 0.1),
            ],
            aggregate_sample_sizes: None,
            mixed: Some(json!([
                poisson,
                zero(json!({"linear_in_prediction": {
                "intercept": "A", "slope": "B", "transform": "identity"}}))
            ])),
        },
    ]
}

pub const LAG_TIMES: [f64; 12] = [
    0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0,
];

fn lagged(link: &str, terms: Value) -> Value {
    json!({"lagged": {"link": link, "terms": terms}})
}

fn term(source: &str, transform: &str, id: &str) -> Value {
    json!({"source": source, "transform": transform, "coefficient": {"residual": {"id": id}}})
}

/// Observed-lag scenarios (issue #82, stage 6): the previous observation selects the distribution.
/// Simulation is the chain sampler at the true parameters, independent of the fit. Each is
/// expected-information compatible, so the default `Rtr` fits them.
pub fn lag_scenarios() -> Vec<Scenario> {
    let bernoulli = |theta: Value| json!({"kind": "distribution", "family": "bernoulli", "parameters": {"theta": theta}});
    let plain_logit = || json!({"prediction": {"link": "logit"}});
    let ordinal = |eta: Value| {
        json!({"kind": "distribution", "family": "ordered_logistic", "parameters": {
            "eta": eta, "c1": {"constant": {"value": -0.5}}, "d2": {"constant": {"value": 1.2}}}})
    };
    let poisson = |lambda: Value| json!({"kind": "distribution", "family": "poisson", "parameters": {"lambda": lambda}});
    let normal = |mu: Value| {
        json!({"kind": "distribution", "family": "normal",
               "parameters": {"mu": mu, "sigma": {"residual": {"id": "SIGMA"}}}})
    };
    vec![
        Scenario {
            label: "binary_markov (persistence after a 1)",
            family: "lag_binary_markov",
            likelihood: Some(json!({
                "kind": "observed_lag_likelihood",
                "initial": bernoulli(plain_logit()),
                "transitions": [
                    {"from": 0.0, "to": bernoulli(plain_logit())},
                    {"from": 1.0, "to": bernoulli(lagged("logit", json!([term("lag", "identity", "BETA")])))}]})),
            times: Some(&LAG_TIMES),
            optimizer: OptimizerKind::Rtr,
            dose: 30.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![("BETA", 1.2, json!("real"), 0.3)],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        Scenario {
            label: "ordinal_markov (three states, state shifts)",
            family: "lag_ordinal_markov",
            likelihood: Some(json!({
                "kind": "observed_lag_likelihood",
                "initial": ordinal(json!({"prediction": {}})),
                "transitions": [
                    {"from": 1.0, "to": ordinal(json!({"prediction": {}}))},
                    {"from": 2.0, "to": ordinal(lagged("identity", json!([term("lag", "identity", "G2")])))},
                    {"from": 3.0, "to": ordinal(lagged("identity", json!([term("lag", "identity", "G3")])))}]})),
            times: Some(&LAG_TIMES),
            optimizer: OptimizerKind::Rtr,
            dose: 100.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![
                ("G2", 0.6, json!("real"), 0.1),
                ("G3", 0.4, json!("real"), 0.9),
            ],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        Scenario {
            label: "poisson_ar (counts with a log1p(lag) term)",
            family: "lag_poisson_ar",
            likelihood: Some(json!({
                "kind": "observed_lag_likelihood",
                "initial": poisson(json!({"prediction": {"link": "log"}})),
                "otherwise": poisson(lagged("log", json!([term("lag", "log1p", "RHO")])))})),
            times: Some(&LAG_TIMES),
            optimizer: OptimizerKind::Rtr,
            dose: 20.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![("RHO", 0.5, json!("real"), 0.1)],
            mixed: None,
            aggregate_sample_sizes: None,
        },
        Scenario {
            label: "gaussian_ar_dt (lag and time-gap terms)",
            family: "lag_gaussian_ar",
            likelihood: Some(json!({
                "kind": "observed_lag_likelihood",
                "initial": normal(json!({"prediction": {}})),
                "otherwise": normal(lagged("identity", json!([
                    term("lag", "identity", "RHO"), term("dt", "log1p", "TAU")])))})),
            times: Some(&LAG_TIMES),
            optimizer: OptimizerKind::Rtr,
            dose: 20.0,
            structural: (4.0, 20.0),
            parameters: Value::Null,
            residuals: vec![
                ("SIGMA", 0.4, json!("positive"), 0.9),
                ("RHO", 0.5, json!("real"), 0.1),
                ("TAU", -0.6, json!("real"), 0.3),
            ],
            mixed: None,
            aggregate_sample_sizes: None,
        },
    ]
}

fn package(scenario: &Scenario, structural: (f64, f64), residuals: &[f64]) -> ExecutableModelPlan {
    let mut parameters = vec![
        json!({"id": "CL", "value": structural.0, "unit": {"symbol": "L/h"},
               "domain": "positive", "role": "structural"}),
        json!({"id": "V", "value": structural.1, "unit": {"symbol": "L"},
               "domain": "positive", "role": "structural"}),
    ];
    for ((id, _, domain, _), value) in scenario.residuals.iter().zip(residuals) {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": "1"},
                               "domain": domain, "role": "residual"}));
    }
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": format!("library-recovery-{}", scenario.family),
            "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[OMEGA]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
            ],
            "components": [{
                "kind": "one_compartment_linear", "id": "PK",
                "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"
            }],
            "endpoints": [{
                "id": "Y", "component": "PK", "prediction": "central_concentration",
                "likelihood": match (&scenario.likelihood, &scenario.mixed) {
                    (Some(likelihood), _) => likelihood.clone(),
                    (None, Some(components)) => {
                        json!({"kind": "mixed_likelihood", "components": components})
                    }
                    (None, None) => json!({"kind": "distribution", "family": scenario.family,
                                           "parameters": scenario.parameters}),
                }
            }]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

pub fn true_plan(scenario: &Scenario) -> ExecutableModelPlan {
    let truth: Vec<f64> = scenario.residuals.iter().map(|r| r.1).collect();
    package(scenario, scenario.structural, &truth)
}

pub fn start_plan(scenario: &Scenario) -> ExecutableModelPlan {
    let start: Vec<f64> = scenario.residuals.iter().map(|r| r.3).collect();
    package(
        scenario,
        (scenario.structural.0 * 1.3, scenario.structural.1 * 0.8),
        &start,
    )
}

fn record(subject: &str, row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// A population with the scenario's dosing design and placeholder observation values, simulated
/// with residual noise at the true parameters so the values are draws from the true likelihood.
pub fn simulated_population(scenario: &Scenario, seed: u64) -> SegmentedPopulation {
    let truth = true_plan(scenario);
    let mut records = Vec::new();
    for s in 0..SUBJECTS {
        let subject = format!("S{s:03}");
        let mut row = 0;
        records.push(record(
            &subject,
            row,
            0.0,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(scenario.dose),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
        for (index, &time) in scenario.times.unwrap_or(&TIMES).iter().enumerate() {
            row += 1;
            let event = match scenario.aggregate_sample_sizes {
                Some(sizes) => EventKind::AggregateObservation {
                    value: Some(1.0),
                    direction: Default::default(),
                    lloq: None,
                    uloq: None,
                    statistics: BTreeMap::from([(
                        "n".to_owned(),
                        SummaryStatisticValue::Number(sizes[index % sizes.len()]),
                    )]),
                },
                None => EventKind::Observation { value: 1.0 },
            };
            records.push(record(&subject, row, time, event));
        }
    }
    let template = compile(scenario, &records);
    let config = SimulationConfig {
        frem_experiment: None,
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed,
        replicates: 1,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: None,
        capture_failures: false,
        generic_ode_solver: Default::default(),
    };
    let mut observed = Vec::new();
    for subject in &template.subjects {
        let simulated = simulate_subject_stochastic(&truth, subject, 0, &config).unwrap();
        for record in simulated {
            if let Some(value) = record.simulated_observation {
                observed.push((record.subject.0.clone(), record.source_row, value));
            }
        }
    }
    for r in &mut records {
        let simulated = |subject: &str, row: usize| {
            observed
                .iter()
                .find(|(s, r, _)| s == subject && *r == row)
                .map(|(_, _, v)| *v)
                .expect("every observation was simulated")
        };
        match &mut r.event {
            EventKind::Observation { value } => *value = simulated(&r.subject.0, r.source_row),
            EventKind::AggregateObservation { value, .. } => {
                *value = Some(simulated(&r.subject.0, r.source_row))
            }
            _ => {}
        }
    }
    compile(scenario, &records)
}

/// Compiles the generated records, with the summary-statistic declarations an aggregate scenario's
/// records are typed against (issue #206). A per-observation scenario goes through
/// `compile_events` exactly as before.
fn compile(scenario: &Scenario, records: &[EventRecord]) -> SegmentedPopulation {
    let Some(_) = scenario.aggregate_sample_sizes else {
        return compile_events(records).unwrap();
    };
    let document = CanonicalEventDocument {
        record_values: Default::default(),
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        timeline: None,
        measured_covariates: Vec::new(),
        schema_version: EVENTS_SCHEMA.to_owned(),
        units: None,
        series: Vec::new(),
        dose_tags: Vec::new(),
        covariates: Vec::new(),
        summary_statistics: vec![SummaryStatisticDeclaration {
            id: "n".to_owned(),
            value: DeclaredValueType::Numeric {
                unit: "1".to_owned(),
                lower: Some(1.0),
                upper: None,
            },
            missingness: MissingnessDeclaration::Forbidden,
        }],
        records: records.to_vec(),
    };
    compile_event_document(&document).unwrap()
}

pub struct Recovery {
    pub id: &'static str,
    pub truth: f64,
    pub estimate: f64,
    pub converged: bool,
    pub objective: f64,
    pub iterations: usize,
    pub final_gradient_norm: f64,
}

/// Fits the scenario from its perturbed start and returns the residual-parameter estimates.
pub fn run(scenario: &Scenario, seed: u64) -> Vec<Recovery> {
    let population = simulated_population(scenario, seed);
    let start = start_plan(scenario);
    let config = FitConfig {
        max_iterations: 120,
        ..FitConfig::default()
    };
    let fit = fit_with_optimizer(
        scenario.optimizer,
        &start,
        &population,
        &RuntimePolicy::default(),
        &config,
    )
    .unwrap();
    let fitted = fit.model.compile().expect("the fitted model recompiles");
    let estimates = fitted.residual_parameter_values();
    scenario
        .residuals
        .iter()
        .map(|(id, truth, _, _)| Recovery {
            id,
            truth: *truth,
            estimate: estimates
                .iter()
                .find(|(name, _)| name == id)
                .map(|(_, value)| *value)
                .unwrap(),
            converged: fit.converged,
            objective: fit.objective,
            iterations: fit.iterations.len(),
            final_gradient_norm: fit.iterations.last().map_or(f64::NAN, |i| i.gradient_norm),
        })
        .collect()
}

pub fn semantic(id: &str) -> SemanticId {
    SemanticId(id.into())
}
