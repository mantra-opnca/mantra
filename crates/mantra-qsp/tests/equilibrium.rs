//! Equilibrated initial states (issue #329, slice 3; `docs/qsp.md`, "Equilibrated initial
//! states"): an `integrate` run compiled before the experiment's state start, checked by its
//! residual certificate against the closed-form binding equilibrium of `fixtures/reactions/
//! binding.model.json`, and its refusals by name.

use mantra_model::{load_model_package, ModelPackage, RuntimePolicy};
use mantra_qsp::protocol::QspProtocol;
use serde_json::{json, Value};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/reactions/binding.model.json"
);

fn package() -> ModelPackage {
    load_model_package(&std::fs::read(FIXTURE).unwrap())
        .unwrap()
        .package
}

fn parameter(package: &ModelPackage, id: &str) -> f64 {
    package
        .scientific_model
        .parameters
        .iter()
        .find(|p| p.id.0 == id)
        .unwrap()
        .value
}

/// `L + R <-> C` closed: the complex concentration at equilibrium, the smaller root of
/// `(a - c)(b - c) = Kd c`.
fn closed_form_complex(package: &ModelPackage) -> f64 {
    let (a, b) = (parameter(package, "L0"), parameter(package, "R0"));
    let kd = parameter(package, "KOFF") / parameter(package, "KON");
    let s = a + b + kd;
    (s - (s * s - 4.0 * a * b).sqrt()) / 2.0
}

fn protocol(duration: f64, interventions: Value) -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-equilibrium",
        "context_of_use": {
            "question": "Where does the closed binding system settle?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "settled",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {
                "policy": "equilibrated",
                "method": "integrate",
                "duration": duration,
                "residual_tolerance": 1e-8,
                "absolute_floor": 1e-9
            },
            "interventions": interventions,
            "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 2.0]}]
        }]
    }))
    .unwrap()
}

#[test]
fn an_integrated_run_reaches_the_closed_form_binding_equilibrium_and_passes_its_certificate() {
    let package = package();
    let trajectories = mantra_qsp::trajectories::simulate(
        &package,
        &protocol(200.0, json!([])),
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let expected = closed_form_complex(&package);
    let endpoint = &trajectories.experiments[0].endpoints[0];
    for (time, value) in endpoint.times.iter().zip(&endpoint.values) {
        // With no intervention the equilibrium holds after the state start too.
        assert!(
            (value - expected).abs() <= 1e-6 * expected,
            "COMPLEX at {time}: {value} against the closed form {expected}"
        );
    }
    let certificate = &trajectories.equilibria[0];
    assert!(certificate.passed, "{certificate:?}");
    assert!(certificate.residual.unwrap() <= 1e-8);
    // Conservation along the run: L + C and R + C keep their declared totals.
    let amount = |state: &str| {
        certificate
            .states
            .iter()
            .find(|s| s.state == state)
            .unwrap()
            .amount
    };
    let volume = parameter(&package, "V");
    for (free, total) in [("L", "L0"), ("R", "R0")] {
        let declared = parameter(&package, total) * volume;
        assert!(
            (amount(free) + amount("C") - declared).abs() <= 1e-8 * declared,
            "{free} + C"
        );
    }
}

#[test]
fn a_run_too_short_to_settle_is_reported_failing_never_dropped() {
    let trajectories = mantra_qsp::trajectories::simulate(
        &package(),
        &protocol(0.05, json!([])),
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let certificate = &trajectories.equilibria[0];
    assert!(!certificate.passed);
    assert!(certificate.residual.unwrap() > 1e-8, "{certificate:?}");
    assert_eq!(certificate.states.len(), 3);
}

#[test]
fn a_dose_after_the_equilibration_acts_on_the_settled_state() {
    let package = package();
    // A ligand dose at the experiment's state start, after the run: the complex starts from the
    // equilibrium and rises.
    let trajectories = mantra_qsp::trajectories::simulate(
        &package,
        &protocol(
            200.0,
            json!([{"time": 0.0, "order": 1, "action":
                {"kind": "dose", "administration": "iv", "amount": 3.0}}]),
        ),
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let values = &trajectories.experiments[0].endpoints[0].values;
    let expected = closed_form_complex(&package);
    assert!(
        (values[0] - expected).abs() <= 1e-6 * expected,
        "{values:?}"
    );
    assert!(values[1] > values[0] * 1.01, "{values:?}");
    assert!(trajectories.equilibria[0].passed);
}

#[test]
fn a_measurement_inside_the_run_and_time_reading_dynamics_are_refused_by_name() {
    let package = package();
    let measurements: mantra_qsp::QspMeasurements = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-measurements/v1alpha1",
        "protocol": "binding-equilibrium",
        "rows": [{"experiment": "settled", "endpoint": "COMPLEX", "time": -1.0,
                  "record": {"kind": "observation", "value": 1.0}}]
    }))
    .unwrap();
    let error = mantra_qsp::compile(
        &package,
        &protocol(200.0, json!([])),
        Some(&measurements),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("inside its equilibration run"), "{error}");

    let mut document: Value = serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap();
    let component = &mut document["scientific_model"]["components"][0];
    component["derivatives"][0] = json!({"op": "multiply", "args": [
        component["derivatives"][0].clone(),
        {"op": "add", "args": [{"op": "constant", "value": 1.0}, {"op": "multiply", "args": [
            {"op": "time", "unit": {"symbol": "h"}}, {"op": "fixed", "id": "KOFF"}]}]}
    ]});
    component.as_object_mut().unwrap().remove("reactions");
    let timed = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package;
    let error = mantra_qsp::compile(&timed, &protocol(200.0, json!([])), None, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("read the event time"), "{error}");
}

#[test]
fn non_positive_or_non_finite_settings_are_refused_by_name() {
    for (field, value) in [
        ("duration", json!(0.0)),
        ("residual_tolerance", json!(-1.0)),
        ("absolute_floor", json!(0.0)),
    ] {
        let mut document = serde_json::to_value(protocol(200.0, json!([]))).unwrap();
        document["experiments"][0]["initial_state"][field] = value;
        let protocol: QspProtocol = serde_json::from_value(document).unwrap();
        let error = protocol.validate().unwrap_err().to_string();
        assert!(error.contains(field), "{field}: {error}");
    }
}

/// A protocol naming an equilibrated experiment the compile wrote no subject for keeps its place
/// in the certificates with the reason, read at that experiment's own state start, never dropped.
#[test]
fn an_equilibrated_experiment_with_no_compiled_subject_is_certified_failing_by_name() {
    let compiled =
        mantra_qsp::compile(&package(), &protocol(200.0, json!([])), None, None).unwrap();
    let mut other = serde_json::to_value(protocol(
        150.0,
        json!([{"time": 2.5, "action": {"kind": "state_start"}}]),
    ))
    .unwrap();
    other["experiments"][0]["id"] = json!("elsewhere");
    let other: QspProtocol = serde_json::from_value(other).unwrap();
    let certificates = mantra_qsp::equilibrium::certificates(
        &compiled,
        &other,
        mantra_model::GenericOdeSolverPolicy::default(),
        1,
    )
    .unwrap();
    assert_eq!(certificates.len(), 1);
    let certificate = &certificates[0];
    assert_eq!(certificate.experiment, "elsewhere");
    assert_eq!(certificate.failure.as_deref(), Some("no subject"));
    assert!(!certificate.passed);
    assert_eq!(certificate.residual, None);
    assert!(certificate.states.is_empty());
    assert_eq!(certificate.duration, Some(150.0));
    assert_eq!(certificate.time, 2.5);
    assert_eq!(certificate.residual_tolerance, 1e-8);
    assert_eq!(certificate.absolute_floor, 1e-9);
}

/// A run the solver cannot finish within its declared step budget is a failed certificate that
/// carries the solver's own failure, never a residual read from a state it did not reach.
#[test]
fn a_run_the_solver_cannot_finish_is_certified_failing_with_its_reason() {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.tolerances.step_budget = 1;
    let trajectories =
        mantra_qsp::trajectories::simulate(&package(), &protocol(200.0, json!([])), None, &policy)
            .unwrap();
    assert!(trajectories.experiments[0].failure.is_some());
    let certificate = &trajectories.equilibria[0];
    assert!(!certificate.passed);
    assert_eq!(certificate.residual, None);
    assert!(certificate.states.is_empty());
    let failure = certificate.failure.as_deref().unwrap();
    assert!(failure.contains("step"), "{failure}");
}

/// The analytical one-compartment fixture with its random effects removed, so a QSP protocol may
/// equilibrate it: its states are the kernel's own compartments, not a `generic_ode`'s.
fn analytical_package() -> ModelPackage {
    let mut document: Value = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let model = &mut document["scientific_model"];
    model["random_effects"] = json!([]);
    for (individual, fixed) in [("CL_i", "CL"), ("V_i", "V"), ("Ka_i", "Ka")] {
        let parameter = model["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|p| p["id"] == individual)
            .unwrap();
        parameter["expression"] = json!({"op": "fixed", "id": fixed});
    }
    document["capability_requirements"] =
        json!(["pk.one_compartment", "route.extravascular_first_order"]);
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

#[test]
fn an_analytical_kernel_is_certified_over_its_own_compartments() {
    let protocol: QspProtocol = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "analytical-equilibrium",
        "context_of_use": {"question": "Is an empty system at rest?", "intended_outputs": ["DV"]},
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{
            "id": "empty",
            "condition": "baseline",
            "split": "calibration",
            "initial_state": {"policy": "equilibrated", "method": "integrate", "duration": 10.0,
                              "residual_tolerance": 1e-8, "absolute_floor": 1e-9},
            "interventions": [],
            "outputs": [{"endpoint": "DV", "times": [1.0]}]
        }]
    }))
    .unwrap();
    let trajectories = mantra_qsp::trajectories::simulate(
        &analytical_package(),
        &protocol,
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    let certificate = &trajectories.equilibria[0];
    assert_eq!(certificate.failure, None);
    let states: Vec<&str> = certificate
        .states
        .iter()
        .map(|s| s.state.as_str())
        .collect();
    assert_eq!(states, ["central", "depot"]);
    // Nothing was given, so the system rests at zero and the certificate reads exactly that.
    for state in &certificate.states {
        assert_eq!(
            (state.amount, state.rate, state.scaled_rate),
            (0.0, 0.0, 0.0)
        );
    }
    assert_eq!(certificate.residual, Some(0.0));
    assert!(certificate.passed);
}

/// A root equilibration (`newton` or `auto`) on the closed binding system.
fn root_protocol(method: &str, pre_condition: Option<&str>) -> QspProtocol {
    let mut initial = json!({
        "policy": "equilibrated", "method": method, "max_iterations": 50,
        "residual_tolerance": 1e-10, "absolute_floor": 1e-12
    });
    if let Some(pre) = pre_condition {
        initial["pre_condition"] = json!(pre);
    }
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding-root",
        "context_of_use": {"question": "Where does the system settle?",
                           "intended_outputs": ["complex concentration"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "covariates": [{"id": "SCALE", "value": {"type": "numeric", "unit": "1"},
                        "missingness": {"policy": "forbidden"}}],
        "conditions": [{"id": "baseline", "values": {"SCALE": 1.0}},
                       {"id": "loaded", "values": {"SCALE": 2.0}}],
        "experiments": [{
            "id": "settled", "condition": "baseline", "split": "calibration",
            "initial_state": initial,
            "interventions": [],
            "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 2.0]}]
        }]
    }))
    .unwrap()
}

/// The binding fixture with its ligand total scaled by the covariate `SCALE`, which only the
/// initial state reads.
fn scaled_package() -> ModelPackage {
    let mut document: Value = serde_json::from_slice(&std::fs::read(FIXTURE).unwrap()).unwrap();
    let individual = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let l0 = individual.iter_mut().find(|p| p["id"] == "L0_i").unwrap();
    l0["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "covariate", "id": "SCALE"}));
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
}

#[test]
fn a_root_equilibration_starts_at_the_closed_form_and_certifies_its_root() {
    let package = scaled_package();
    let expected = closed_form_complex(&package);
    for method in ["newton", "auto"] {
        let trajectories = mantra_qsp::trajectories::simulate(
            &package,
            &root_protocol(method, None),
            None,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let endpoint = &trajectories.experiments[0].endpoints[0];
        for value in &endpoint.values {
            assert!(
                (value - expected).abs() <= 1e-9 * expected,
                "{method}: {value} against {expected}"
            );
        }
        let certificate = &trajectories.equilibria[0];
        assert!(certificate.passed, "{certificate:?}");
        assert_eq!(certificate.duration, None);
        let root = certificate.root.as_ref().unwrap();
        assert_eq!(root.class, Some(mantra_qsp::equilibrium::RootClass::Stable));
        assert_eq!(root.conserved.len(), 2, "{root:?}");
        assert_eq!(root.free_spectrum.len(), 1);
        assert!(root.attempts[0].converged);
        let serialized = serde_json::to_value(certificate).unwrap();
        assert_eq!(serialized["root"]["multiplicity"], "not_checked");
    }
}

#[test]
fn a_pre_condition_sets_the_totals_the_root_is_found_under() {
    // Under `loaded` the ligand total is doubled; the dynamics do not read SCALE, so the
    // experiment holds the loaded equilibrium after its state start under `baseline`.
    let package = scaled_package();
    let (b, kd) = (
        parameter(&package, "R0"),
        parameter(&package, "KOFF") / parameter(&package, "KON"),
    );
    let a = 2.0 * parameter(&package, "L0");
    let s = a + b + kd;
    let expected = (s - (s * s - 4.0 * a * b).sqrt()) / 2.0;
    let trajectories = mantra_qsp::trajectories::simulate(
        &package,
        &root_protocol("newton", Some("loaded")),
        None,
        &RuntimePolicy::default(),
    )
    .unwrap();
    for value in &trajectories.experiments[0].endpoints[0].values {
        assert!(
            (value - expected).abs() <= 1e-9 * expected,
            "{value} against {expected}"
        );
    }
    let certificate = &trajectories.equilibria[0];
    assert!(certificate.passed, "{certificate:?}");
    assert_eq!(certificate.pre_condition.as_deref(), Some("loaded"));
}

#[test]
fn a_root_equilibration_refuses_mismatched_settings_by_name() {
    for (edit, expected) in [
        (json!({"duration": 10.0}), "takes no duration"),
        (json!({"max_iterations": 0}), "max_iterations"),
        (json!({"pre_condition": "nowhere"}), "pre-condition nowhere"),
    ] {
        let mut document = serde_json::to_value(root_protocol("newton", None)).unwrap();
        for (key, value) in edit.as_object().unwrap() {
            document["experiments"][0]["initial_state"][key] = value.clone();
        }
        let protocol: QspProtocol = serde_json::from_value(document).unwrap();
        let error = protocol.validate().unwrap_err().to_string();
        assert!(error.contains(expected), "{expected}: {error}");
    }
    // An integrate run takes no pre-condition.
    let mut document = serde_json::to_value(protocol(200.0, json!([]))).unwrap();
    document["experiments"][0]["initial_state"]["pre_condition"] = json!("baseline");
    let protocol: QspProtocol = serde_json::from_value(document).unwrap();
    let error = protocol.validate().unwrap_err().to_string();
    assert!(error.contains("pre_condition"), "{error}");
}
