//! Mutation-sensitive evidence (issue #61). Each test pins a result that a plausible wrong
//! implementation changes: ignoring a parameter-dependent variance term, treating an amount as a
//! concentration, dropping an endpoint, or silently filtering a failed subject.

use mantra_types::math;
mod support;

use mantra_identifiability::*;
use mantra_reference::diagnostics::jacobi_eigenvalues_and_vectors;
use serde_json::{json, Value};
use support::*;

const ORAL_MODEL: &str =
    include_str!("../../../validation/design_sampling/fixtures/oral.model.json");
const ORAL_EVENTS: &str =
    include_str!("../../../validation/design_sampling/fixtures/oral.events.json");
const AMOUNT_MODEL: &str = include_str!(
    "../../../validation/identifiability_design/fixtures/amount_one_compartment.model.json"
);
const AMOUNT_EVENTS: &str = include_str!(
    "../../../validation/identifiability_design/fixtures/amount_one_compartment.events.json"
);

fn proportional_oral() -> String {
    let mut model: Value = serde_json::from_str(ORAL_MODEL).unwrap();
    let sm = &mut model["scientific_model"];
    sm["parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["id"] != "SIGMA_ADD");
    sm["parameters"].as_array_mut().unwrap().push(json!(
        {"id": "SIGMA_PROP", "value": 0.2, "unit": {"symbol": "1"},
         "domain": "nonnegative", "role": "residual"}
    ));
    sm["endpoints"][0]["likelihood"] =
        json!({"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"});
    model.to_string()
}

#[test]
fn parameter_dependent_variance_contributes_exactly_its_closed_form_term() {
    // Gaussian with V = (sigma mu)^2: I_ij = (1/V + 2/mu^2) dmu_i dmu_j. The "2/mu^2" part is the
    // information in the variance's own dependence on the fixed effects; an implementation that
    // keeps only the mean term (1/V) is 2 sigma^2 = 8% low in every eigenvalue.
    let (package, population) = load(&proportional_oral(), ORAL_EVENTS);
    let subjects = population.subjects.len() as f64;
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let sigma = 0.2_f64;
    let base = [math::ln(4.0_f64), math::ln(20.0_f64), math::ln(1.2_f64)];
    let mu = |p: [f64; 3], t: f64| {
        mantra_reference::one_compartment_oral(
            100.0,
            math::exp(p[0]),
            math::exp(p[1]),
            math::exp(p[2]),
            t,
        )
    };
    let h = 1e-6;
    let mut g = vec![vec![0.0; 3]; 3];
    for t in [2.0, 6.0, 12.0] {
        let mut d = [0.0; 3];
        for k in 0..3 {
            let (mut up, mut dn) = (base, base);
            up[k] += h;
            dn[k] -= h;
            d[k] = (mu(up, t) - mu(dn, t)) / (2.0 * h);
        }
        let weight = 1.0 / (sigma * mu(base, t)).powi(2) + 2.0 / mu(base, t).powi(2);
        for i in 0..3 {
            for j in 0..3 {
                g[i][j] += subjects * weight * d[i] * d[j];
            }
        }
    }
    let (mut oracle, _) = jacobi_eigenvalues_and_vectors(&g).unwrap();
    oracle.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let got = &report.points[0].spectrum.as_ref().unwrap().eigenvalues;
    for (a, b) in got.iter().zip(&oracle) {
        assert!((a - b).abs() <= 1e-5 * b.abs(), "{a} vs {oracle:?}");
        // the variance-free value would miss by 2 sigma^2 / (1 + 2 sigma^2)
        assert!((a - b / (1.0 + 2.0 * sigma * sigma)).abs() > 0.05 * b.abs() * 0.5);
    }
}

#[test]
fn an_amount_readout_is_not_a_concentration_readout() {
    // The same one-compartment IV bolus read as a concentration depends on V separately
    // (C = D e^{-kt} / V), so both CL and V are informed; read as an amount it does not.
    let (package, population) = load(AMOUNT_MODEL, AMOUNT_EVENTS);
    let amount = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );

    let mut model: Value = serde_json::from_str(AMOUNT_MODEL).unwrap();
    let sm = &mut model["scientific_model"];
    sm["components"] = json!([{
        "kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i", "volume": "V_i",
        "administration": "iv_bolus"
    }]);
    sm["endpoints"][0]["prediction"] = json!("central_concentration");
    let (package2, population2) = load(&model.to_string(), AMOUNT_EVENTS);
    let concentration = run(
        &package2,
        &population2,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let rank = |r: &IdentifiabilityReport| r.points[0].spectrum.as_ref().unwrap().numerical_rank;
    assert_eq!(rank(&amount), 1);
    assert_eq!(rank(&concentration), 2);
    assert_eq!(
        concentration.state,
        IdentifiabilityState::LocallyIdentifiedAtTestedPoints
    );
}

#[test]
fn removing_a_time_point_lowers_the_information_it_carried() {
    // A mutation that dropped a time point (or an endpoint) would leave the spectrum unchanged.
    let (package, population) = load(ORAL_MODEL, ORAL_EVENTS);
    let full = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let mut document: Value = serde_json::from_str(ORAL_EVENTS).unwrap();
    document["records"]
        .as_array_mut()
        .unwrap()
        .retain(|r| !(r["kind"] == "observation" && r["time"] == 6.0));
    let (package2, population2) = load(ORAL_MODEL, &document.to_string());
    let reduced = run(
        &package2,
        &population2,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    let trace = |r: &IdentifiabilityReport| -> f64 {
        r.points[0]
            .spectrum
            .as_ref()
            .unwrap()
            .eigenvalues
            .iter()
            .sum()
    };
    assert!(trace(&reduced) < 0.9 * trace(&full));
    assert_eq!(
        reduced.points[0].record_counts["observed"] * 3,
        full.points[0].record_counts["observed"] * 2
    );
}

#[test]
fn an_unsupported_expected_information_endpoint_is_never_scored_as_a_gaussian() {
    // A hidden-Markov endpoint has no per-record Fisher weight; the closed-form operator refuses it
    // (unsupported), and the point is reported as such rather than filtered or approximated.
    let model = include_str!(
        "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json"
    );
    let events = include_str!(
        "../../../validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json"
    );
    let (package, population) = load(model, events);
    let report = run(
        &package,
        &population,
        &request(OperatorSpec::EtaZeroExpectedFim),
    );
    assert_eq!(report.state, IdentifiabilityState::Indeterminate);
    assert_eq!(report.status, mantra_types::Status::Unsupported);
    assert_eq!(report.denominators.points_failed, 1);
}
