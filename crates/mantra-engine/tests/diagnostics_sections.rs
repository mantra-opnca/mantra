//! Issue #512: every section a model defines is in its diagnostics report, held to a reference that
//! shares no algorithm with it: enumeration of a chain's paths, a dense joint Gaussian law, Bayes'
//! rule over the classes, and the shortest distance to a polyline.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::diagnostics::{
    compute_population_diagnostics, DiagnosticsConfig, DiagnosticsSection, PopulationDiagnostics,
};
use mantra_engine::{evaluate_population, simulate_subject, PopulationEvaluation};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy,
};
use mantra_types::{math, SemanticId};
use serde_json::{json, Value};

const CHAIN: &str =
    include_str!("../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json");
const CHAIN_EVENTS: &str = include_str!(
    "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json"
);
const NOISE: &str = include_str!(
    "../../../validation/differential_classes/slices/sde/oral_process_noise.model.json"
);
const NOISE_EVENTS: &str = include_str!(
    "../../../validation/differential_classes/slices/sde/oral_process_noise.events.json"
);
const FREM: &str = include_str!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
const FREM_EVENTS: &str =
    include_str!("../../../fixtures/frem/one_compartment_oral_frem.events.json");
const ORDINAL: &str = include_str!("../../../fixtures/frem/linear_ordinal.model.json");
const ORDINAL_EVENTS: &str = include_str!("../../../fixtures/frem/linear_ordinal.events.json");
const CLASSES: &str =
    include_str!("../../../validation/population_mixture/fixtures/two_class_recovery.model.json");
const DISTANCE: &str =
    include_str!("../../../validation/geometric_residuals/fixtures/oral_distance.model.json");
const EVENT_TIMES: &str =
    include_str!("../../../examples/models/joint-pk-tte-alectinib/model.json");
const EVENT_TIMES_EVENTS: &str =
    include_str!("../../../examples/models/joint-pk-tte-alectinib/events.json");
const RECURRENT: &str =
    include_str!("../../../validation/tte_processes/fixtures/recurrent_total.model.json");
const RECURRENT_EVENTS: &str =
    include_str!("../../../validation/tte_processes/fixtures/recurrent_total.events.json");
const ORAL_EVENTS: &str =
    include_str!("../../../validation/basic/fixtures/simple_population.events.json");

fn document(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

fn plan(model: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population(model: &ExecutableModelPlan, events: &Value) -> SegmentedPopulation {
    let document = load_event_document(&serde_json::to_vec(events).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    mantra_engine::geometric::with_curve_knots(&model.model, &population)
        .unwrap()
        .into_owned()
}

struct Run {
    plan: ExecutableModelPlan,
    population: SegmentedPopulation,
    evaluation: PopulationEvaluation,
    policy: RuntimePolicy,
}

fn run(model: &Value, events: &Value) -> Run {
    let plan = plan(model);
    let population = population(&plan, events);
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    let policy = RuntimePolicy::default();
    let evaluation = evaluate_population(&plan, &population, &policy).unwrap();
    Run {
        plan,
        population,
        evaluation,
        policy,
    }
}

impl Run {
    fn report(&self, npde_replicates: usize) -> PopulationDiagnostics {
        self.with(&DiagnosticsConfig {
            npde_replicates,
            ..DiagnosticsConfig::default()
        })
        .unwrap()
    }

    fn with(&self, config: &DiagnosticsConfig) -> mantra_types::Result<PopulationDiagnostics> {
        compute_population_diagnostics(
            &self.plan,
            &self.population,
            "hash",
            &self.policy,
            &self.evaluation,
            config,
        )
    }
}

fn unavailable(report: &PopulationDiagnostics, section: DiagnosticsSection) -> &str {
    &report
        .unavailable_sections
        .iter()
        .find(|entry| entry.section == section)
        .unwrap_or_else(|| panic!("{} is not named", section.name()))
        .reason
}

/// The first `visits` scored records of each subject.
fn first_visits(events: &Value, visits: usize) -> Value {
    let mut out = events.clone();
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    out["records"].as_array_mut().unwrap().retain(|record| {
        if record["kind"] != "observation" {
            return true;
        }
        let count = seen
            .entry(record["subject"].as_str().unwrap().into())
            .or_default();
        *count += 1;
        *count <= visits
    });
    out
}

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + math::exp(-x))
}

fn poisson(lambda: f64, y: f64) -> f64 {
    let mut p = math::exp(-lambda);
    for i in 1..=(y as u32) {
        p *= lambda / f64::from(i);
    }
    p
}

/// Every one of the `2^T` state paths of a two-state chain with Poisson emissions, summed: the
/// state probabilities given all records, and each record's distribution function just below and at
/// its value given the earlier ones. No recursion is shared with the forward-backward pass.
#[allow(clippy::type_complexity)]
fn by_enumeration(rates: &[f64], values: &[f64]) -> (Vec<[f64; 2]>, Vec<(f64, f64)>) {
    let (burst, start, into, back) = (6.0, expit(-0.7), expit(-1.4), expit(-0.6));
    let step = [[1.0 - into, into], [back, 1.0 - back]];
    let emission = |t: usize, state: usize, y: f64| poisson(rates[t] + burst * state as f64, y);
    // The probability of a path's states and of the records before `until`.
    let weight = |path: usize, until: usize, length: usize| -> f64 {
        let state = |t: usize| (path >> t) & 1;
        let mut p = [1.0 - start, start][state(0)];
        for t in 0..length {
            if t > 0 {
                p *= step[state(t - 1)][state(t)];
            }
            if t < until {
                p *= emission(t, state(t), values[t]);
            }
        }
        p
    };
    let n = values.len();
    let mut smoothed = vec![[0.0; 2]; n];
    let mut total = 0.0;
    for path in 0..(1usize << n) {
        let p = weight(path, n, n);
        total += p;
        for (t, row) in smoothed.iter_mut().enumerate() {
            row[(path >> t) & 1] += p;
        }
    }
    for row in &mut smoothed {
        row[0] /= total;
        row[1] /= total;
    }
    let intervals = (0..n)
        .map(|t| {
            let (mut below, mut at, mut all) = (0.0, 0.0, 0.0);
            for path in 0..(1usize << (t + 1)) {
                let p = weight(path, t, t + 1);
                let state = (path >> t) & 1;
                all += p;
                for y in 0..=(values[t] as u32) {
                    let mass = p * emission(t, state, f64::from(y));
                    at += mass;
                    if f64::from(y) < values[t] {
                        below += mass;
                    }
                }
            }
            (below / all, at / all)
        })
        .collect();
    (smoothed, intervals)
}

/// The rate of the chain's fixture in closed form: `Rate' = -K (Rate - RINF)`, from `R0 e^eta`.
fn rate(eta: f64, t: f64) -> f64 {
    2.5 + (6.0 * math::exp(eta) - 2.5) * math::exp(-0.15 * t)
}

#[test]
fn a_hidden_chains_report_is_the_enumeration_of_its_paths() {
    let run = run(&document(CHAIN), &first_visits(&document(CHAIN_EVENTS), 8));
    let report = run.report(0);
    let chains = report.hidden_chains.as_ref().unwrap();
    assert!(chains.conditioning.contains("earlier records"));
    assert_eq!(chains.endpoints.len(), 1);
    let decoded = &chains.endpoints[0];
    assert_eq!(decoded.subjects.len(), 20);
    assert_eq!(decoded.summary.scored_records, 160);
    assert_eq!(report.subjects.len(), 20);
    for (subject, diagnostic) in decoded.subjects.iter().zip(&report.subjects) {
        assert_eq!(subject.subject, diagnostic.subject);
        let rates: Vec<f64> = subject
            .records
            .iter()
            .map(|r| rate(diagnostic.eta[0], r.time))
            .collect();
        let values: Vec<f64> = subject
            .records
            .iter()
            .map(|r| r.observation.unwrap())
            .collect();
        let (smoothed, intervals) = by_enumeration(&rates, &values);
        for ((record, smoothed), (below, at)) in
            subject.records.iter().zip(&smoothed).zip(&intervals)
        {
            for state in 0..2 {
                assert!(
                    (record.smoothed[state] - smoothed[state]).abs() < 1e-6,
                    "{record:?} against {smoothed:?}"
                );
            }
            let u =
                mantra_reference::likelihood::reference_normal_cdf(record.pseudo_residual.unwrap());
            assert!(
                *below - 1e-6 < u && u < *at + 1e-6,
                "{u} outside [{below}, {at}]"
            );
            // The row of the same record in the report's own table holds its data alone.
            let row = report
                .residuals
                .iter()
                .find(|row| row.source_row == record.source_row && row.subject == subject.subject)
                .unwrap();
            assert_eq!(row.observation, record.observation);
            assert!(row.ipred.is_none() && row.iwres.is_none() && row.cwres.is_none());
        }
    }
    for section in [
        DiagnosticsSection::Residuals,
        DiagnosticsSection::EpsilonShrinkage,
        DiagnosticsSection::InformationDistance,
        DiagnosticsSection::GeometricLeverage,
    ] {
        assert!(!unavailable(&report, section).is_empty());
    }
    assert!(report
        .unavailable_sections
        .iter()
        .any(|entry| entry.supported_command.as_deref() == Some("mantra decode MODEL EVENTS")));
    assert_eq!(report.eta_shrinkage.len(), 1);
    assert!(report.eta_shrinkage[0].sd_shrinkage_fraction.is_finite());
    assert!(report.epsilon_shrinkage.sd_iwres.is_nan());
    assert_eq!(report.epsilon_shrinkage.observation_count, 0);
}

/// The chain with a second endpoint on the same curve, `y ~ N(Rate, SIG^2)`, half an hour after
/// each count.
fn with_a_marker() -> (Value, Value) {
    let mut model = document(CHAIN);
    let science = &mut model["scientific_model"];
    let mut marker = science["endpoints"][0].clone();
    marker["id"] = json!("MARKER");
    marker["likelihood"] = json!({"kind": "additive_normal", "sigma_add": "SIG"});
    science["endpoints"].as_array_mut().unwrap().push(marker);
    let mut sigma = science["parameters"][3].clone();
    sigma["id"] = json!("SIG");
    sigma["value"] = json!(0.8);
    science["parameters"].as_array_mut().unwrap().push(sigma);
    let mut events = first_visits(&document(CHAIN_EVENTS), 8);
    let records = events["records"].as_array_mut().unwrap();
    let mut added = Vec::new();
    for (index, record) in records.iter_mut().enumerate() {
        record["endpoint"] = json!("SEIZURES");
        if record["kind"] != "observation" {
            continue;
        }
        let time = record["time"].as_f64().unwrap() + 0.5;
        let mut other = record.clone();
        other["endpoint"] = json!("MARKER");
        other["time"] = json!(time);
        other["source_row"] = json!(10_000 + index);
        other["value"] = json!(rate(0.1, time) + 0.7 * ((index % 5) as f64 - 2.0));
        added.push(other);
    }
    records.extend(added);
    (model, events)
}

#[test]
fn an_ordinary_endpoint_beside_a_chain_keeps_its_residuals_at_the_joint_mode() {
    let (model, events) = with_a_marker();
    let run = run(&model, &events);
    let report = run.report(200);
    assert_eq!(report.hidden_chains.as_ref().unwrap().endpoints.len(), 1);
    let (mut counts, mut markers) = (0, 0);
    for row in &report.residuals {
        let eta = report
            .subjects
            .iter()
            .find(|s| s.subject == row.subject)
            .unwrap()
            .eta[0];
        if row.endpoint.as_ref().unwrap().0 == "SEIZURES" {
            // A subject's missing count is a row too, as in every report.
            counts += usize::from(row.observation.is_some());
            assert!(row.iwres.is_none() && row.npde.is_none() && row.pred.is_none());
            continue;
        }
        markers += 1;
        let y = row.observation.unwrap();
        assert!(row.source_row >= 10_000, "the row is the record's own");
        assert!((row.pred.unwrap() - rate(0.0, row.time)).abs() < 1e-5);
        assert!((row.iwres.unwrap() - (y - rate(eta, row.time)) / 0.8).abs() < 1e-5);
        assert!(row.cwres.unwrap().is_finite() && row.npde.unwrap().is_finite());
        // The leverage would need the chain's information, which no record of it has.
        assert!(row.geometric_leverage.is_none());
    }
    assert_eq!((counts, markers), (160, 160));
    // Each unavailable section of the chain names its endpoint; the marker's are all there.
    for entry in &report.unavailable_sections {
        if entry.section == DiagnosticsSection::Residuals {
            assert_eq!(entry.endpoint.as_ref().unwrap().0, "SEIZURES");
        }
    }
    assert_eq!(report.epsilon_shrinkage.observation_count, 160);
    assert_eq!(report.epsilon_shrinkage.by_endpoint.len(), 1);
}

#[test]
fn an_explicit_request_for_an_undefined_statistic_is_an_error() {
    let chain = run(&document(CHAIN), &first_visits(&document(CHAIN_EVENTS), 3));
    let refused = chain
        .with(&DiagnosticsConfig {
            npde_replicates: 50,
            ..DiagnosticsConfig::default()
        })
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("npde_replicates") && refused.contains("hidden chain"),
        "{refused}"
    );
}

fn cholesky(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                (matrix[i][i] - sum).sqrt()
            } else {
                (matrix[i][j] - sum) / lower[j][j]
            };
        }
    }
    lower
}

fn solve_lower(lower: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; rhs.len()];
    for i in 0..rhs.len() {
        let sum: f64 = (0..i).map(|k| lower[i][k] * x[k]).sum();
        x[i] = (rhs[i] - sum) / lower[i][i];
    }
    x
}

/// An event time less a hazard is no residual, so the event record has none, and it does not enter the
/// whitening of the concentrations beside it: their CWRES are those of their own first-order law
/// `N(f(eta) - J eta, J omega J' + S)` at the joint mode.
#[test]
fn an_event_time_has_no_residual_and_leaves_the_others_whole() {
    let run = run(&document(EVENT_TIMES), &document(EVENT_TIMES_EVENTS));
    let report = run.report(200);
    let omega = run.plan.omega[0][0];
    let mut checked = 0;
    for subject in &run.population.subjects {
        let eta = report
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .unwrap()
            .eta[0];
        let concentrations = |eta: f64| -> Vec<f64> {
            simulate_subject(
                &run.plan,
                subject,
                &[eta],
                GenericOdeSolverPolicy::default(),
            )
            .unwrap()
            .iter()
            .filter(|row| row.endpoint == 0 && row.observation.is_some())
            .map(|row| row.prediction)
            .collect()
        };
        let (at, step) = (concentrations(eta), 1e-4);
        let slope: Vec<f64> = concentrations(eta + step)
            .iter()
            .zip(concentrations(eta - step))
            .map(|(up, down)| (up - down) / (2.0 * step))
            .collect();
        let rows: Vec<_> = report
            .residuals
            .iter()
            .filter(|row| row.subject == subject.subject)
            .collect();
        for row in rows
            .iter()
            .filter(|r| r.endpoint.as_ref().unwrap().0 == "PFS")
        {
            assert!(row.pred.is_none() && row.ires.is_none() && row.cwres.is_none());
            assert!(row.npde.is_none());
        }
        let own: Vec<_> = rows
            .iter()
            .filter(|r| r.endpoint.as_ref().unwrap().0 == "CONC" && r.observation.is_some())
            .collect();
        assert_eq!(own.len(), at.len());
        let covariance: Vec<Vec<f64>> = (0..own.len())
            .map(|i| {
                (0..own.len())
                    .map(|j| {
                        let sd = 0.15 * at[i];
                        slope[i] * omega * slope[j] + if i == j { sd * sd } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let centred: Vec<f64> = (0..own.len())
            .map(|i| own[i].observation.unwrap() - at[i] + slope[i] * eta)
            .collect();
        for (row, reference) in own
            .iter()
            .zip(solve_lower(&cholesky(&covariance), &centred))
        {
            let cwres = row.cwres.unwrap();
            assert!((cwres - reference).abs() < 1e-5, "{cwres} {reference}");
            assert!(row.npde.unwrap().is_finite());
            checked += 1;
        }
    }
    assert_eq!(checked, 151);
    let entry = report
        .unavailable_sections
        .iter()
        .find(|entry| entry.section == DiagnosticsSection::Residuals)
        .unwrap();
    assert_eq!(entry.endpoint.as_ref().unwrap().0, "PFS");
    assert!(entry.reason.contains("time of an event"), "{entry:?}");
    assert!(entry
        .supported_command
        .as_ref()
        .unwrap()
        .starts_with("mantra vpc"));

    // A recurrent process alone: a report, and an error where NPDE is asked for.
    let run = self::run(&document(RECURRENT), &document(RECURRENT_EVENTS));
    assert!(unavailable(&run.report(0), DiagnosticsSection::Residuals).contains("hazard"));
    let refused = run
        .with(&DiagnosticsConfig {
            npde_replicates: 2,
            ..DiagnosticsConfig::default()
        })
        .unwrap_err()
        .to_string();
    assert!(refused.contains("time of an event"), "{refused}");
}

/// `y(t) = Central(t) + e` with `dCentral = (KA Depot - K Central) dt + SW dw`, so the records are
/// jointly normal with covariance `SW^2 / (2 K) (e^(-K |t - s|) - e^(-K (t + s))) + SE^2 1(s = t)`.
/// The innovations are that matrix's Cholesky factor's, and the filter's are the same without one.
#[test]
fn innovations_are_the_dense_joint_gaussians() {
    let mut events = document(NOISE_EVENTS);
    for (index, record) in events["records"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        if record["kind"] == "observation" {
            let t = record["time"].as_f64().unwrap();
            let curve = 114.0 * (math::exp(-0.15 * t) - math::exp(-1.2 * t));
            record["value"] = json!(curve + 6.0 * ((index % 7) as f64 / 3.0 - 1.0));
        }
    }
    let run = run(&document(NOISE), &events);
    let report = run.report(0);
    let innovations = report.innovations.as_ref().unwrap();
    assert_eq!(innovations.scored_records, innovations.records.len());
    assert!(innovations.standardized_sd.unwrap() > 0.0);
    let (ka, sw, se) = (1.2, 3.0, 2.0);
    let mut checked = 0;
    for diagnostic in &report.subjects {
        let k = 0.15 * math::exp(diagnostic.eta[0]);
        let rows: Vec<_> = innovations
            .records
            .iter()
            .filter(|row| row.subject == diagnostic.subject)
            .collect();
        let times: Vec<f64> = rows.iter().map(|row| row.time).collect();
        let covariance: Vec<Vec<f64>> = times
            .iter()
            .map(|t| {
                times
                    .iter()
                    .map(|s| {
                        let process = sw * sw / (2.0 * k)
                            * (math::exp(-k * (t - s).abs()) - math::exp(-k * (t + s)));
                        process + if t == s { se * se } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let own = &run
            .population
            .subjects
            .iter()
            .find(|s| s.subject == diagnostic.subject)
            .unwrap()
            .events;
        let dose = own
            .iter()
            .find_map(|event| match &event.event {
                mantra_data::EventKind::Dose { .. } => {
                    serde_json::to_value(&event.event).unwrap()["amount"].as_f64()
                }
                _ => None,
            })
            .unwrap();
        let values: Vec<f64> = own
            .iter()
            .filter_map(|event| match &event.event {
                mantra_data::EventKind::Observation { value, .. } => Some(*value),
                _ => None,
            })
            .collect();
        let centred: Vec<f64> = times
            .iter()
            .zip(&values)
            .map(|(t, y)| y - dose * ka / (ka - k) * (math::exp(-k * t) - math::exp(-ka * t)))
            .collect();
        let lower = cholesky(&covariance);
        let standardized = solve_lower(&lower, &centred);
        for (index, row) in rows.iter().enumerate() {
            assert!(
                (row.standardized - standardized[index]).abs() < 1e-5,
                "{row:?} against {}",
                standardized[index]
            );
            let variance = lower[index][index] * lower[index][index];
            assert!((row.variance - variance).abs() < 1e-5 * variance);
            checked += 1;
        }
    }
    assert!(checked > 5);
    // The rows are there with their data, and what they cannot have is named.
    assert_eq!(report.residuals.len(), innovations.records.len());
    assert!(report.residuals.iter().all(|row| row.iwres.is_none()));
    assert!(unavailable(&report, DiagnosticsSection::Residuals).contains("process noise"));
    assert!(report.eta_shrinkage[0].population_sd > 0.0);
}

/// The FREM subject's rows by the dense route: the joint covariance of `(eta, z)` conditioned on
/// the recorded coordinates by the reference's sweep, derivatives by central differences of the
/// predictions, and one Cholesky factor of `J P J' + Sigma`.
#[test]
fn frem_residuals_are_those_of_the_conditional_gaussian() {
    let model = document(FREM);
    let events = document(FREM_EVENTS);
    let run = run(&model, &events);
    let report = run.report(0);
    let frem = report.frem.as_ref().unwrap();
    let omega: Vec<Vec<f64>> = serde_json::from_value(
        model["scientific_model"]["random_effects"][0]["covariance"].clone(),
    )
    .unwrap();
    let (add, prop) = (0.05, 0.1);
    let solver = GenericOdeSolverPolicy::default();
    let mut conditioned = 0;
    for (subject, section) in run.population.subjects.iter().zip(&frem.subjects) {
        assert_eq!(subject.subject, section.subject);
        let recorded = |id: &str| {
            events["records"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["subject"] == subject.subject.0.as_str() && r["covariate"] == id)
                .and_then(|r| r["value"].as_f64())
        };
        let z = [
            recorded("WT").map(|wt| math::ln(wt / 70.0) - 0.02),
            recorded("AGE").map(|age| age - 40.0 - 2.0),
        ];
        let subset: Vec<usize> = (0..2).filter(|&k| z[k].is_some()).collect();
        conditioned += subset.len();
        assert_eq!(section.observed_covariates.len(), subset.len());
        let (coefficients, remaining) =
            mantra_reference::frem::reference_frem_conditional_moments(&omega, 3, &subset);
        let mean: Vec<f64> = coefficients
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&subset)
                    .map(|(b, &k)| b * z[k].unwrap())
                    .sum()
            })
            .collect();
        let prior = section.conditional_prior.as_ref().unwrap();
        for k in 0..3 {
            assert!((prior.mean[k] - mean[k]).abs() < 1e-10);
            assert!((prior.sd[k] - remaining[k][k].sqrt()).abs() < 1e-10);
        }
        let eta = &report
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .unwrap()
            .eta;
        let curve = |eta: &[f64]| simulate_subject(&run.plan, subject, eta, solver).unwrap();
        let at_mode = curve(eta);
        let jacobian: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                let h = 1e-5;
                let moved = |step: f64| {
                    let mut eta = eta.clone();
                    eta[k] += step;
                    curve(&eta)
                };
                moved(h)
                    .iter()
                    .zip(moved(-h))
                    .map(|(up, down)| (up.prediction - down.prediction) / (2.0 * h))
                    .collect()
            })
            .collect();
        let rows: Vec<usize> = (0..at_mode.len())
            .filter(|&i| at_mode[i].observation.is_some())
            .collect();
        let covariance: Vec<Vec<f64>> = rows
            .iter()
            .map(|&i| {
                rows.iter()
                    .map(|&j| {
                        let mut v = 0.0;
                        for a in 0..3 {
                            for b in 0..3 {
                                v += jacobian[a][i] * remaining[a][b] * jacobian[b][j];
                            }
                        }
                        if i == j {
                            let f = at_mode[i].prediction;
                            v += add * add + prop * prop * f * f;
                        }
                        v
                    })
                    .collect()
            })
            .collect();
        let centred: Vec<f64> = rows
            .iter()
            .map(|&i| {
                let shift: f64 = (0..3).map(|k| jacobian[k][i] * (eta[k] - mean[k])).sum();
                at_mode[i].observation.unwrap() - at_mode[i].prediction + shift
            })
            .collect();
        let cwres = solve_lower(&cholesky(&covariance), &centred);
        let at_mean = curve(&mean);
        for (&i, cwres) in rows.iter().zip(&cwres) {
            let row = report
                .residuals
                .iter()
                .find(|r| r.subject == subject.subject && r.source_row == at_mode[i].source_row)
                .unwrap();
            assert!(
                (row.cwres.unwrap() - cwres).abs() < 1e-5,
                "{} against {cwres}",
                row.cwres.unwrap()
            );
            assert!((row.pred.unwrap() - at_mean[i].prediction).abs() < 1e-9);
        }
    }
    assert!(conditioned > 6, "the fixture records covariates");
    let simulated = run.report(300);
    assert!(simulated
        .residuals
        .iter()
        .filter(|row| row.observation.is_some())
        .all(|row| row.npde.is_some_and(f64::is_finite)));
}

#[test]
fn a_recorded_ordinal_covariate_leaves_a_subject_no_cwres_and_says_so() {
    let run = run(&document(ORDINAL), &document(ORDINAL_EVENTS));
    let report = run.report(0);
    let subjects = &report.frem.as_ref().unwrap().subjects;
    assert!(subjects.iter().any(|s| s.conditional_prior.is_none()));
    for subject in subjects.iter().filter(|s| s.conditional_prior.is_none()) {
        for row in report
            .residuals
            .iter()
            .filter(|row| row.subject == subject.subject && row.observation.is_some())
        {
            assert!(row.iwres.is_some() && row.cwres.is_none() && row.pred.is_none());
        }
    }
    for residual in ["cwres", "pred", "wres"] {
        let entry = report
            .unavailable_residuals
            .iter()
            .find(|entry| entry.residual == residual)
            .unwrap_or_else(|| panic!("{residual}"));
        assert!(entry.reason.contains("ordinal") && entry.affected_records > 0);
    }
}

#[test]
fn class_blocks_are_conditional_on_their_class_and_no_subject_is_assigned() {
    let model = document(CLASSES);
    let run = run(&model, &document(ORAL_EVENTS));
    let report = run.report(0);
    let mixture = report.mixture.as_ref().unwrap();
    assert_eq!(mixture.classes.len(), 2);
    // Bayes' rule over the classes' own marginal terms, at equal weights.
    let mut alone = Vec::new();
    for clearance in ["CL_SLOW", "CL_FAST"] {
        let mut one = model.clone();
        let science = one["scientific_model"].as_object_mut().unwrap();
        science.remove("population_mixture");
        science["individual_parameters"][0]["expression"]["args"][0] =
            json!({"op": "fixed", "id": clearance});
        let other = if clearance == "CL_SLOW" {
            "CL_FAST"
        } else {
            "CL_SLOW"
        };
        science["parameters"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["id"] != other);
        alone.push(self::run(&one, &document(ORAL_EVENTS)));
    }
    for subject in &mixture.classification.subjects {
        let nll: Vec<f64> = alone
            .iter()
            .map(|run| {
                let own = &run.evaluation.subjects;
                own.iter()
                    .find(|s| s.subject == subject.subject)
                    .unwrap()
                    .laplace_nll
            })
            .collect();
        let slow = 1.0 / (1.0 + math::exp(nll[0] - nll[1]));
        let probability = subject.posterior_probabilities[&SemanticId("SLOW".into())];
        assert!((probability - slow).abs() < 1e-6, "{probability} {slow}");
    }
    assert_eq!(mixture.classification.subjects.len(), 8);
    // Each block is the report of its class's own model.
    for (block, alone) in mixture.classes.iter().zip(&alone) {
        let own = alone.report(0);
        assert_eq!(block.subjects.len(), 8);
        assert_eq!(block.residuals.len(), own.residuals.len());
        for (row, own) in block.residuals.iter().zip(&own.residuals) {
            for (row, own) in [
                (row.iwres, own.iwres),
                (row.cwres, own.cwres),
                (row.pred, own.pred),
            ] {
                match (row, own) {
                    (Some(row), Some(own)) => assert!((row - own).abs() < 1e-5, "{row} {own}"),
                    (row, own) => assert_eq!(row, own),
                }
            }
        }
        assert!(block
            .conditioning
            .contains("conditional on the subject belonging"));
    }
    // No subject has residuals of its own, and the report says where they are.
    assert!(report.subjects.is_empty() && report.eta_shrinkage.is_empty());
    assert!(report
        .residuals
        .iter()
        .all(|row| row.iwres.is_none() && row.ipred.is_none()));
    assert!(unavailable(&report, DiagnosticsSection::Residuals).contains("class"));
    let refused = run
        .with(&DiagnosticsConfig {
            enable_shash: Some(true),
            ..DiagnosticsConfig::default()
        })
        .unwrap_err();
    assert!(refused.to_string().contains("enable_shash"));
    // The class is integrated over in a simulated prediction, so NPDE is a subject's own.
    let simulated = run.report(200);
    assert!(simulated.residuals.iter().any(|row| row.npde.is_some()));
    assert!(simulated.mixture.unwrap().classes[0]
        .residuals
        .iter()
        .all(|row| row.npde.is_none()));
}

#[test]
fn distances_are_those_to_a_fine_polyline_of_the_curve() {
    use mantra_reference::geometric_distance::{Geometry, Polyline};
    let run = run(&document(DISTANCE), &document(ORAL_EVENTS));
    let report = run.report(0);
    let [section] = &report.geometric_distance[..] else {
        panic!("one endpoint")
    };
    assert_eq!(section.counts.observed, section.records.len());
    assert!(section.failures.is_empty() && section.records.len() > 20);
    let geometry = Geometry {
        time_scale: section.time_scale,
        response_scale: section.response_scale,
    };
    let subject = &report.subjects[0];
    let (cl, v, ka) = (
        4.2 * math::exp(subject.eta[0]),
        19.0 * math::exp(subject.eta[1]),
        1.1 * math::exp(subject.eta[2]),
    );
    let k = cl / v;
    let dose = run.population.subjects[0]
        .events
        .iter()
        .find_map(|event| match &event.event {
            mantra_data::EventKind::Dose { .. } => {
                serde_json::to_value(&event.event).unwrap()["amount"].as_f64()
            }
            _ => None,
        })
        .unwrap();
    let curve = |t: f64| dose * ka / (v * (ka - k)) * (math::exp(-k * t) - math::exp(-ka * t));
    let line = Polyline::new(0.0, 24.0, 48_000, geometry, curve);
    for record in section
        .records
        .iter()
        .filter(|r| r.subject == subject.subject)
    {
        let (squared, _) = line.nearest(record.time, record.observation);
        assert!(
            (record.distance * record.distance - squared).abs() < 1e-3 * (1.0 + squared),
            "{record:?} against {squared}"
        );
        assert!(record.law.unwrap().probability > 0.0);
    }
    assert!(unavailable(&report, DiagnosticsSection::Residuals).contains("shortest distance"));
}

#[test]
fn a_failed_subject_is_counted_and_the_others_are_reported() {
    let events = document(ORAL_EVENTS);
    let mut run = run(&document(CLASSES), &events);
    // The first subject's evaluation fails.
    let failed = run.evaluation.subjects.remove(0).subject;
    run.evaluation.failures.push(
        serde_json::from_value(json!({
            "subject": failed, "stage": "conditional_mode_search",
            "error_kind": "other", "message": "stopped",
        }))
        .unwrap(),
    );
    let report = run.report(0);
    let failures = report.evaluation_failures.as_ref().unwrap();
    assert_eq!((failures.total_subjects, failures.failed_subjects), (8, 1));
    assert_eq!(failures.evaluated_subjects, 7);
    assert_eq!(failures.subjects[0].subject, failed);
    assert_eq!(report.mixture.unwrap().classes[0].subjects.len(), 7);
}

#[test]
fn every_section_is_the_same_at_any_thread_count() {
    let (marker, marker_events) = with_a_marker();
    for (model, events, replicates) in [
        (marker, marker_events, 50),
        (document(CLASSES), document(ORAL_EVENTS), 50),
        (document(FREM), document(FREM_EVENTS), 50),
        (document(DISTANCE), document(ORAL_EVENTS), 0),
    ] {
        let run = run(&model, &events);
        let at = |threads: usize| {
            mantra_exec::scope(Some(threads), || {
                serde_json::to_string(&run.report(replicates)).unwrap()
            })
            .unwrap()
        };
        let one = at(1);
        assert!(one == at(2) && one == at(8));
    }
}
