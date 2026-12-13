//! Issue #197: an endpoint that observes a declared output port of a closed-form component.
//!
//! An output port is an expression of the component's states (amounts, by the kernel's own state
//! names). Before issue #197 only a `generic_ode` executed one; a closed-form component may now be
//! observed through one too, compiled as the `generic_ode` it solves (composition's lowering, the
//! same rewrite model-triggered events use), with a `lowered_for_outputs` notice. The oracle is
//! the kernel's own closed form, written here by hand: the depot amount and the central
//! concentration of an oral one-compartment model, and the peripheral amount of a two-compartment
//! model held to an independent `generic_ode` of the same system.
use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, CompilationNoticeCode, ExecutableModelPlan, GenericOdeSolverPolicy,
};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const DOSES: [(f64, f64); 2] = [(0.0, 100.0), (8.0, 60.0)];
const TIMES: [f64; 7] = [0.5, 1.5, 3.0, 7.0, 9.0, 12.0, 20.0];
const ETA: [f64; 3] = [0.1, -0.15, 0.2];

fn fixture(name: &str) -> Value {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    serde_json::from_slice(&std::fs::read(format!("{root}fixtures/{name}.model.json")).unwrap())
        .unwrap()
}

fn compile(document: &Value) -> Result<ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(document).map_err(|e| e.to_string())?)
        .map_err(|error| error.to_string())?
        .package
        .compile()
        .map_err(|error| error.to_string())
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

/// `document` observed through output port `id` = `expression`, with an additive error.
fn observing(mut document: Value, id: &str, expression: Value) -> Value {
    let scientific = &mut document["scientific_model"];
    scientific["interface"] = json!({"outputs": [{"id": id, "expression": expression}]});
    scientific["parameters"].as_array_mut().unwrap().push(
        json!({"id": "SIGMA_OUT", "value": 0.2, "unit": {"symbol": "1"},
                     "domain": "nonnegative", "role": "residual"}),
    );
    scientific["endpoints"] = json!([{"id": "DV", "component": "PK",
        "prediction": {"output": {"id": id}},
        "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_OUT"}}]);
    document
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn subject(administration: DoseAdministration) -> SubjectEvents {
    let mut timeline: Vec<(f64, EventKind)> = DOSES
        .iter()
        .map(|(time, amount)| {
            (
                *time,
                EventKind::Dose {
                    administration,
                    amount: Some(*amount),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: Default::default(),
                },
            )
        })
        .collect();
    timeline.extend(
        TIMES
            .iter()
            .map(|t| (*t, EventKind::Observation { value: 1.0 })),
    );
    timeline.sort_by(|a, b| a.0.total_cmp(&b.0));
    let records: Vec<EventRecord> = timeline
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect();
    compile_events(&records).unwrap().subjects.remove(0)
}

fn values(plan: &ExecutableModelPlan, subject: &SubjectEvents, eta: &[f64]) -> Vec<f64> {
    simulate_subject(plan, subject, eta, GenericOdeSolverPolicy::default())
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
}

/// The oral one-compartment closed form at `eta = [CL, V, KA]` effects: `(depot, concentration)`
/// at each of `TIMES`.
fn oral_oracle(eta: &[f64]) -> Vec<(f64, f64)> {
    let cl = 4.0 * math::exp(eta[0]);
    let v = 20.0 * math::exp(eta[1]);
    let ka = 1.2 * math::exp(eta[2]);
    let k = cl / v;
    TIMES
        .iter()
        .map(|t| {
            let mut depot = 0.0;
            let mut central = 0.0;
            for (dose_time, amount) in DOSES {
                if dose_time <= *t {
                    let dt = t - dose_time;
                    depot += amount * math::exp(-ka * dt);
                    central += amount * ka / (ka - k) * (math::exp(-k * dt) - math::exp(-ka * dt));
                }
            }
            (depot, central / v)
        })
        .collect()
}

fn assert_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * (1.0 + w.abs()),
            "{what}: {g} vs {w}"
        );
    }
}

#[test]
fn a_closed_form_components_depot_and_a_ratio_of_its_states_are_observed_through_outputs() {
    let oral = fixture("one_compartment_oral");
    let subject = subject(DoseAdministration::Extravascular);
    let oracle = oral_oracle(&ETA);
    let depot_plan = compile(&observing(oral.clone(), "GUT", state("depot"))).unwrap();
    let ratio = json!({"op": "divide", "numerator": state("central"),
                       "denominator": {"op": "individual", "id": "V_i"}});
    let concentration_plan = compile(&observing(oral.clone(), "CONC", ratio)).unwrap();
    // The plan says how it runs: the lowered linear system, propagated exactly.
    for plan in [&depot_plan, &concentration_plan] {
        let notices = plan.compilation_notices();
        assert_eq!(notices.len(), 1, "{notices:?}");
        assert_eq!(notices[0].code, CompilationNoticeCode::LoweredForOutputs);
        assert_eq!(notices[0].authored_kind, "one_compartment_linear");
    }
    assert_close(
        &values(&depot_plan, &subject, &ETA),
        &oracle.iter().map(|(depot, _)| *depot).collect::<Vec<_>>(),
        1e-10,
        "depot",
    );
    assert_close(
        &values(&concentration_plan, &subject, &ETA),
        &oracle.iter().map(|(_, c)| *c).collect::<Vec<_>>(),
        1e-10,
        "concentration",
    );
    // The same concentration as the closed-form kernel's own central_concentration read-out.
    let native = compile(&oral).unwrap();
    assert_close(
        &values(&concentration_plan, &subject, &ETA),
        &values(&native, &subject, &ETA),
        1e-10,
        "against the native read-out",
    );
}

#[test]
fn an_observed_output_carries_first_and_second_order_derivatives() {
    let oral = fixture("one_compartment_oral");
    let subject = subject(DoseAdministration::Extravascular);
    let plan = compile(&observing(oral, "GUT", state("depot"))).unwrap();
    let solver = GenericOdeSolverPolicy::default();
    let first = simulate_subject_with_sensitivities(&plan, &subject, &ETA, solver).unwrap();
    let second =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, solver).unwrap();
    let h = 1e-6;
    for i in 0..ETA.len() {
        let mut up = ETA;
        let mut down = ETA;
        up[i] += h;
        down[i] -= h;
        let (plus, minus) = (oral_oracle(&up), oral_oracle(&down));
        for (r, row) in first.iter().enumerate() {
            let expected = (plus[r].0 - minus[r].0) / (2.0 * h);
            let got = row.eta_derivatives[i];
            assert!(
                (got - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
                "d depot[{r}]/d eta[{i}]: {got} vs {expected}"
            );
            assert!((second[r].eta_gradient[i] - got).abs() <= 1e-9 * (1.0 + got.abs()));
        }
    }
}

#[test]
fn a_peripheral_amount_and_a_nonlinear_kernels_amount_are_observed_through_outputs() {
    // Mammillary: the peripheral amount, held to an independent generic_ode of the same system.
    let mammillary = fixture("mammillary_two_compartment");
    let observed = compile(&observing(
        mammillary.clone(),
        "PERI",
        state("peripheral_1"),
    ))
    .unwrap();
    let mut independent = observing(mammillary, "PERI", state("Peripheral"));
    let rate = |num: &str, den: &str| {
        json!({"op": "divide", "numerator": {"op": "individual", "id": num},
               "denominator": {"op": "individual", "id": den}})
    };
    let product = |a: Value, b: Value| json!({"op": "multiply", "args": [a, b]});
    independent["scientific_model"]["components"] = json!([{
        "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Peripheral"],
        "derivatives": [
            {"op": "add", "args": [
                {"op": "negate", "arg": product(rate("CL_i", "V_i"), state("Central"))},
                {"op": "negate", "arg": product(rate("Q1_i", "V_i"), state("Central"))},
                product(rate("Q1_i", "V2_i"), state("Peripheral"))]},
            {"op": "subtract",
             "left": product(rate("Q1_i", "V_i"), state("Central")),
             "right": product(rate("Q1_i", "V2_i"), state("Peripheral"))}],
        "dosing": {"mode": "direct", "dose_compartment": "Central"}}]);
    let independent = compile(&independent).unwrap();
    let iv = subject(DoseAdministration::Iv);
    let eta = vec![0.1; observed.eta_dimension()];
    assert_close(
        &values(&observed, &iv, &eta),
        &values(&independent, &iv, &eta),
        1e-9,
        "peripheral",
    );

    // Michaelis-Menten (nonlinear, so integrated): the central amount is the native
    // concentration times the volume.
    let mm = fixture("one_compartment_michaelis_menten_multi_dose");
    let native = compile(&mm).unwrap();
    let observed = compile(&observing(mm.clone(), "AMOUNT", state("central"))).unwrap();
    let notices = observed.compilation_notices();
    assert_eq!(notices[0].code, CompilationNoticeCode::LoweredForOutputs);
    let eta = vec![0.05; native.eta_dimension()];
    let volume: f64 = mm["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == "V")
        .unwrap()["value"]
        .as_f64()
        .unwrap();
    let scaled: Vec<f64> = values(&native, &iv, &eta)
        .into_iter()
        .map(|c| c * volume)
        .collect();
    assert_close(
        &values(&observed, &iv, &eta),
        &scaled,
        1e-5,
        "michaelis-menten",
    );
}

#[test]
fn a_component_the_lowering_cannot_write_refuses_an_observed_output_by_name() {
    let k0ka = fixture("mammillary_k0ka");
    let error = compile(&observing(k0ka, "CENTRAL", state("central"))).unwrap_err();
    assert!(error.contains("output port"), "{error}");
    assert!(error.contains("issue #197"), "{error}");
}

#[test]
fn an_observed_output_runs_under_occasion_level_effects_as_the_native_read_out_does() {
    use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
    use mantra_engine::occasions::build_subject_schedule;
    let mut oral = fixture("one_compartment_oral");
    let scientific = &mut oral["scientific_model"];
    scientific["random_effects"].as_array_mut().unwrap().push(
        json!({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
               "level": {"occasion": {"trigger": {"kind": "dose"},
                                      "sharing": {"mode": "independent"},
                                      "before_first_boundary": "own_occasion"}}}),
    );
    scientific["individual_parameters"][0]["expression"] = json!(
        {"op": "multiply", "args": [{"op": "fixed", "id": "CL"},
         {"op": "exp", "arg": {"op": "add", "args": [
             {"op": "random_effect", "id": "ETA_CL"},
             {"op": "random_effect", "id": "KAPPA_CL"}]}}]});
    let native = compile(&oral).unwrap();
    let ratio = json!({"op": "divide", "numerator": state("central"),
                       "denominator": {"op": "individual", "id": "V_i"}});
    let observed = compile(&observing(oral, "CONC", ratio)).unwrap();
    let subject = subject(DoseAdministration::Extravascular);
    let latent = [0.1, -0.15, 0.2, 0.3, -0.25];
    let run = |plan: &ExecutableModelPlan| -> Vec<f64> {
        let schedule = build_subject_schedule(
            plan.occasion_block
                .as_ref()
                .unwrap()
                .observed_rule("test")
                .unwrap(),
            &subject,
        )
        .unwrap();
        simulate_subject_occasion_aware(
            plan,
            &subject,
            &schedule,
            &latent,
            GenericOdeSolverPolicy::default(),
        )
        .unwrap()
        .into_iter()
        .map(|p| p.prediction)
        .collect()
    };
    assert_close(
        &run(&observed),
        &run(&native),
        1e-6,
        "occasion-level output",
    );
}
