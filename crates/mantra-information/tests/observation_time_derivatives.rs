//! Issue #49: the exact derivatives of the first-order Fisher-Rao information and of the eta-zero
//! expected FIM in one observation's time, from the observation-rate plan (the readout with its
//! state replaced by the right-hand side) and the information formula on dual numbers, against
//! central differences of the information over moved event documents.

use mantra_data::{compile_events, load_event_document, EventKind, SegmentedPopulation};
use mantra_information::{
    expected_fim_eta_zero_time_derivatives, first_order_fisher_rao_information,
    first_order_fisher_rao_time_derivatives, information_decomposition, observation_rate_package,
    FirstOrderInformationVariant, InformationKind,
};
use mantra_model::{load_model_package, ExecutableModelPlan, ModelPackage, RuntimePolicy};

fn package(bytes: &[u8]) -> ModelPackage {
    load_model_package(bytes).unwrap().package
}

fn population(bytes: &[u8]) -> SegmentedPopulation {
    let events = load_event_document(bytes).unwrap();
    compile_events(&events.document.records).unwrap()
}

const ORAL_EVENTS: &[u8] =
    include_bytes!("../../../validation/design_information/fixtures/oral.events.json");

fn json_power() -> serde_json::Value {
    serde_json::json!({"kind": "power_normal", "sigma_prop": "SIGMA_PROP", "power": "POWER"})
}

/// `oral_combined` with its endpoint's likelihood replaced (issue #188's power and SD-additive
/// members of the normal family), and the extra residual parameters it names.
fn oral_with(likelihood: serde_json::Value, extra: &[(&str, f64, &str)]) -> ModelPackage {
    let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../validation/design_information/fixtures/oral_combined.model.json"
    ))
    .unwrap();
    for (id, v, domain) in extra {
        value["scientific_model"]["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": id, "value": v, "unit": {"symbol": "1"}, "domain": domain, "role": "residual"
            }));
    }
    value["scientific_model"]["endpoints"][0]["likelihood"] = likelihood;
    package(&serde_json::to_vec(&value).unwrap())
}

fn cases() -> Vec<(&'static str, ModelPackage, SegmentedPopulation)> {
    vec![
        (
            "combined",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/oral_combined.model.json"
            )),
            population(ORAL_EVENTS),
        ),
        (
            "proportional",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/oral_proportional.model.json"
            )),
            population(ORAL_EVENTS),
        ),
        (
            "lognormal",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/oral_lognormal.model.json"
            )),
            population(ORAL_EVENTS),
        ),
        (
            "power",
            oral_with(json_power(), &[("POWER", 1.3, "real")]),
            population(ORAL_EVENTS),
        ),
        (
            "combined_sd",
            oral_with(
                serde_json::json!({
                    "kind": "combined_sd_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"
                }),
                &[],
            ),
            population(ORAL_EVENTS),
        ),
        (
            "lmm",
            package(include_bytes!(
                "../../../validation/design_information/fixtures/lmm.model.json"
            )),
            population(include_bytes!(
                "../../../validation/design_information/fixtures/lmm.events.json"
            )),
        ),
    ]
}

fn moved(
    population: &SegmentedPopulation,
    subject: usize,
    row: usize,
    dt: f64,
) -> SegmentedPopulation {
    let mut out = population.clone();
    for record in &mut out.subjects[subject].events {
        if record.source_row == row {
            record.time += dt;
        }
    }
    out
}

fn single(population: &SegmentedPopulation, subject: usize) -> SegmentedPopulation {
    SegmentedPopulation {
        subjects: vec![population.subjects[subject].clone()],
        total_records: population.subjects[subject].events.len(),
        declarations: population.declarations.clone(),
    }
}

fn assert_close(case: &str, exact: &[Vec<f64>], fd: &[Vec<f64>]) {
    let scale = fd.iter().flatten().fold(1e-300_f64, |m, v| m.max(v.abs()));
    for (a, row) in exact.iter().enumerate() {
        for (b, v) in row.iter().enumerate() {
            assert!(
                (v - fd[a][b]).abs() <= 2e-6 * scale,
                "{case} [{a}][{b}]: exact {v} vs central difference {} (scale {scale})",
                fd[a][b]
            );
        }
    }
}

#[test]
fn first_order_time_derivatives_match_central_differences() {
    let policy = RuntimePolicy::default();
    for (name, package, population) in cases() {
        let plan = package.compile().unwrap();
        let rate: ExecutableModelPlan = observation_rate_package(&package)
            .unwrap()
            .compile()
            .unwrap();
        for variant in [
            FirstOrderInformationVariant::Full,
            FirstOrderInformationVariant::BlockDiagonal,
        ] {
            let exact = first_order_fisher_rao_time_derivatives(
                &plan,
                &rate,
                &population,
                variant,
                &policy,
            )
            .unwrap();
            assert!(!exact.is_empty());
            for derivative in &exact {
                let s = population
                    .subjects
                    .iter()
                    .position(|x| x.subject == derivative.subject)
                    .unwrap();
                let h = 1e-4;
                let info = |dt: f64| {
                    first_order_fisher_rao_information(
                        &plan,
                        &moved(&single(&population, s), 0, derivative.source_row, dt),
                        variant,
                        &policy,
                    )
                    .unwrap()
                    .information
                    .values
                };
                let (up, down) = (info(h), info(-h));
                let fd: Vec<Vec<f64>> = up
                    .iter()
                    .zip(&down)
                    .map(|(u, d)| u.iter().zip(d).map(|(a, b)| (a - b) / (2.0 * h)).collect())
                    .collect();
                assert_close(
                    &format!("{name} {variant:?} row {}", derivative.source_row),
                    &derivative.values,
                    &fd,
                );
            }
        }
    }
}

#[test]
fn eta_zero_time_derivatives_match_central_differences() {
    let policy = RuntimePolicy::default();
    for (name, package, population) in cases() {
        let plan = package.compile().unwrap();
        let rate = observation_rate_package(&package)
            .unwrap()
            .compile()
            .unwrap();
        let exact =
            expected_fim_eta_zero_time_derivatives(&plan, &rate, &population, &policy).unwrap();
        for derivative in &exact {
            let s = population
                .subjects
                .iter()
                .position(|x| x.subject == derivative.subject)
                .unwrap();
            let h = 1e-4;
            let info = |dt: f64| {
                information_decomposition(
                    InformationKind::IndividualExpectedFimAtEtaZero,
                    &plan,
                    &moved(&single(&population, s), 0, derivative.source_row, dt),
                    &policy,
                    1e-6,
                )
                .unwrap()
                .information
                .values
            };
            let (up, down) = (info(h), info(-h));
            let fd: Vec<Vec<f64>> = up
                .iter()
                .zip(&down)
                .map(|(u, d)| u.iter().zip(d).map(|(a, b)| (a - b) / (2.0 * h)).collect())
                .collect();
            assert_close(
                &format!("{name} eta-zero row {}", derivative.source_row),
                &derivative.values,
                &fd,
            );
        }
    }
}

/// An observation during an infusion is refused by name (its compartment has an input the
/// right-hand side does not hold), never differentiated as though there were none.
#[test]
fn an_observation_during_an_infusion_has_no_exact_derivative() {
    let (_, package, mut population) = cases().into_iter().next().unwrap();
    for record in &mut population.subjects[0].events {
        if let EventKind::Dose { duration, .. } = &mut record.event {
            *duration = Some(3.0);
        }
    }
    let plan = package.compile().unwrap();
    let Ok(rate) = observation_rate_package(&package).and_then(|p| p.compile()) else {
        return;
    };
    let error = first_order_fisher_rao_time_derivatives(
        &plan,
        &rate,
        &population,
        FirstOrderInformationVariant::Full,
        &RuntimePolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("infusion"), "{error}");
}

/// The readout a lowered package's endpoint `DV` reads, as JSON.
fn lowered_readout(lowered: &ModelPackage) -> serde_json::Value {
    let model = serde_json::to_value(&lowered.scientific_model).unwrap();
    let id = model["endpoints"][0]["prediction"]["output"]["id"].clone();
    model["interface"]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"] == id)
        .unwrap()["expression"]
        .clone()
}

/// `package` lowered, with endpoint `DV` reading a new output port `READOUT` holding `expression`.
fn reading(package: &ModelPackage, expression: serde_json::Value) -> ModelPackage {
    let lowered = mantra_model::composition::lower::lower_package(package)
        .unwrap()
        .package;
    let mut model = serde_json::to_value(&lowered.scientific_model).unwrap();
    model["interface"]["outputs"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"id": "READOUT", "expression": expression}));
    model["endpoints"][0]["prediction"] = serde_json::json!({"output": {"id": "READOUT"}});
    let mut out = lowered;
    out.scientific_model = serde_json::from_value(model).unwrap();
    out
}

/// The rate of an endpoint `DV` reads in the observation-rate package, as JSON.
fn rate_expression(rate: &ModelPackage) -> serde_json::Value {
    let model = serde_json::to_value(&rate.scientific_model).unwrap();
    model["interface"]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"] == "__observation_rate_DV")
        .unwrap()["expression"]
        .clone()
}

/// The observation-rate rewrite is the time derivative of a readout built from sums, scalings and
/// negations of a state readout: `d/dt -(2 (c + 1)) = -(2 c')`, the constant's rate dropped and
/// the state replaced by its right-hand side; a readout that multiplies two state readouts is not
/// linear in one state and is refused by name.
#[test]
fn the_rate_of_a_linear_readout_differentiates_sums_scalings_and_negations() {
    let (_, package, _) = cases().into_iter().next().unwrap();
    let lowered = mantra_model::composition::lower::lower_package(&package)
        .unwrap()
        .package;
    let readout = lowered_readout(&lowered);
    let base_rate = rate_expression(&observation_rate_package(&package).unwrap());
    let composite = serde_json::json!({"op": "negate", "arg": {"op": "multiply", "args": [
        {"op": "constant", "value": 2.0},
        {"op": "add", "args": [readout.clone(), {"op": "constant", "value": 1.0}]}
    ]}});
    let rate = observation_rate_package(&reading(&package, composite)).unwrap();
    // A sum with one varying term is that term (a one-argument `add` does not evaluate).
    let expected = serde_json::json!({"op": "negate", "arg": {"op": "multiply", "args": [
        {"op": "constant", "value": 2.0}, base_rate.clone()
    ]}});
    assert_eq!(rate_expression(&rate), expected);

    // A product of two varying factors takes the product rule.
    let product = serde_json::json!({"op": "multiply", "args": [readout.clone(), readout.clone()]});
    let rate = observation_rate_package(&reading(&package, product)).unwrap();
    let expected = serde_json::json!({"op": "add", "args": [
        {"op": "multiply", "args": [base_rate.clone(), readout.clone()]},
        {"op": "multiply", "args": [readout.clone(), base_rate]}
    ]});
    assert_eq!(rate_expression(&rate), expected);

    let nonlinear = serde_json::json!({"op": "exp", "arg": readout});
    let error = observation_rate_package(&reading(&package, nonlinear))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("endpoint DV's readout is not one whose time derivative this path forms")
            && error.contains("declare time_derivative central_difference"),
        "{error}"
    );
}

/// Issue #303: a readout that reads a clock varies in time through it, not only through its state.
/// The eta-zero information's exact time derivative against central differences over moved
/// records, for a readout scaled by a factor in the literal time and one plus a term in the time
/// since the last dose (a second dose at 4 h, so that clock is not the literal time). The rewrite
/// used to treat every term that reads no state as constant, and either dropped the clock's rate
/// or failed on a one-argument `add`.
#[test]
fn a_clock_in_the_readout_contributes_its_own_rate() {
    let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../validation/design_information/fixtures/oral_combined.model.json"
    ))
    .unwrap();
    value["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(
            serde_json::json!({"id": "B", "value": 0.4, "unit": {"symbol": "mg/L/h"},
                                 "domain": "real", "role": "structural"}),
        );
    let base = package(&serde_json::to_vec(&value).unwrap());
    let lowered = mantra_model::composition::lower::lower_package(&base)
        .unwrap()
        .package;
    let readout = lowered_readout(&lowered);
    let h = serde_json::json!({"symbol": "h"});
    let since = serde_json::json!({"op": "time_since", "anchor": {"kind": "dose", "basis": "record"},
        "select": "last", "side": "after", "unit": h});
    let guarded = serde_json::json!({"op": "select", "cmp": "ge",
        "lhs": {"op": "has_time_anchor", "clock": since}, "rhs": {"op": "constant", "value": 1.0},
        "then": since, "otherwise": {"op": "constant", "value": 0.0}});
    let readouts = [
        serde_json::json!({"op": "multiply", "args": [readout.clone(), {"op": "add", "args": [
            {"op": "constant", "value": 1.0},
            {"op": "multiply", "args": [{"op": "constant", "value": 0.05},
                {"op": "fixed", "id": "Ka"}, {"op": "time", "unit": h}]}]}]}),
        serde_json::json!({"op": "add", "args": [readout.clone(),
            {"op": "multiply", "args": [{"op": "fixed", "id": "B"}, guarded]}]}),
    ];
    let mut events: serde_json::Value = serde_json::from_slice(ORAL_EVENTS).unwrap();
    let records = events["records"].as_array_mut().unwrap();
    let subjects: std::collections::BTreeSet<String> = records
        .iter()
        .map(|r| r["subject"].as_str().unwrap().to_owned())
        .collect();
    for (next, subject) in (records.len()..).zip(subjects) {
        records.push(serde_json::json!({"subject": subject, "time": 5.0, "order": 0,
            "source_row": next, "kind": "dose", "administration": "extravascular", "amount": 100.0}));
    }
    let population = population(&serde_json::to_vec(&events).unwrap());
    let policy = RuntimePolicy::default();
    for (index, expression) in readouts.into_iter().enumerate() {
        let package = reading(&base, expression);
        let plan = package.compile().unwrap();
        let rate = observation_rate_package(&package)
            .unwrap()
            .compile()
            .unwrap();
        let exact =
            expected_fim_eta_zero_time_derivatives(&plan, &rate, &population, &policy).unwrap();
        assert!(!exact.is_empty());
        for derivative in &exact {
            let s = population
                .subjects
                .iter()
                .position(|x| x.subject == derivative.subject)
                .unwrap();
            let step = 1e-4;
            let info = |dt: f64| {
                information_decomposition(
                    InformationKind::IndividualExpectedFimAtEtaZero,
                    &plan,
                    &moved(&single(&population, s), 0, derivative.source_row, dt),
                    &policy,
                    1e-6,
                )
                .unwrap()
                .information
                .values
            };
            let (up, down) = (info(step), info(-step));
            let fd: Vec<Vec<f64>> = up
                .iter()
                .zip(&down)
                .map(|(u, d)| {
                    u.iter()
                        .zip(d)
                        .map(|(a, b)| (a - b) / (2.0 * step))
                        .collect()
                })
                .collect();
            assert_close(
                &format!("clock readout {index} row {}", derivative.source_row),
                &derivative.values,
                &fd,
            );
        }
    }
    // A clock this path has no rate for is refused by name.
    let nominal = serde_json::json!({"op": "multiply", "args": [readout,
        {"op": "nominal_time", "unit": h}]});
    let error = observation_rate_package(&reading(&base, nominal))
        .unwrap_err()
        .to_string();
    assert!(error.contains("issue #303"), "{error}");
}

/// What the observation-rate rewrite cannot hold is refused by name: a model reading covariates
/// (one may move an individual parameter between records), and transit dosing (its forcing term is
/// not in the right-hand side).
#[test]
fn the_observation_rate_package_refuses_covariates_and_transit_dosing() {
    let covariates = package(include_bytes!(
        "../../../validation/covariates_time_varying/fixtures/initial_covariate_smooth.model.json"
    ));
    let error = observation_rate_package(&covariates)
        .unwrap_err()
        .to_string();
    assert!(error.contains("the model reads covariates"), "{error}");
    let transit = package(include_bytes!(
        "../../../fixtures/generic_ode_transit_fixed_n.model.json"
    ));
    let error = observation_rate_package(&transit).unwrap_err().to_string();
    assert!(
        error.contains("transit dosing feeds a compartment"),
        "{error}"
    );
}
