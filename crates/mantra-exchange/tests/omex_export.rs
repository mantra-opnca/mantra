//! The COMBINE/OMEX export (issue #329, slice 3; `docs/exchange.md`, "OMEX export"): the
//! archive's members and their digests, the SED-ML tasks each experiment gets, the KiSAO term of
//! the declared method, each output's report row, the equilibrium a steady state names, and every
//! experiment not written as a lossy entry by name. The external check, an independent reader
//! (libsedml and libroadrunner) reproducing MANTRA's predictions, is `validation/omex_exchange/`.

use std::collections::BTreeMap;

use mantra_exchange::{export_omex, OmexExportRequest};
use mantra_model::{
    load_model_package, GenericOdeSolverMethod, GenericOdeSolverPolicy, ModelPackage,
};
use mantra_qsp::protocol::QspProtocol;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn root(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn package(path: &str) -> ModelPackage {
    load_model_package(&std::fs::read(root(path)).unwrap())
        .unwrap()
        .package
}

fn ligand() -> (ModelPackage, QspProtocol) {
    let example = "examples/models/qsp-ligand-receptor-signal";
    let protocol: QspProtocol =
        serde_json::from_slice(&std::fs::read(root(&format!("{example}/protocol.json"))).unwrap())
            .unwrap();
    (package(&format!("{example}/model.json")), protocol)
}

fn lossy() -> OmexExportRequest {
    OmexExportRequest {
        allow_lossy: true,
        ..Default::default()
    }
}

/// The stored members of a ZIP archive, each checked against its CRC-32.
fn members(archive: &[u8]) -> BTreeMap<String, Vec<u8>> {
    let u16_at = |at: usize| u16::from_le_bytes([archive[at], archive[at + 1]]) as usize;
    let u32_at = |at: usize| {
        u32::from_le_bytes([
            archive[at],
            archive[at + 1],
            archive[at + 2],
            archive[at + 3],
        ])
    };
    let mut out = BTreeMap::new();
    let mut at = 0;
    while u32_at(at) == 0x0403_4b50 {
        assert_eq!(u16_at(at + 8), 0, "a stored member");
        let crc = u32_at(at + 14);
        let size = u32_at(at + 18) as usize;
        let name_len = u16_at(at + 26);
        let extra = u16_at(at + 28);
        let name = String::from_utf8(archive[at + 30..at + 30 + name_len].to_vec()).unwrap();
        let start = at + 30 + name_len + extra;
        let bytes = archive[start..start + size].to_vec();
        assert_eq!(crc32fast::hash(&bytes), crc, "{name}'s CRC-32");
        out.insert(name, bytes);
        at = start + size;
    }
    assert_eq!(
        u32_at(at),
        0x0201_4b50,
        "the central directory follows the members"
    );
    out
}

fn text(members: &BTreeMap<String, Vec<u8>>, name: &str) -> String {
    String::from_utf8(members[name].clone()).unwrap()
}

#[test]
fn a_protocol_s_time_courses_are_written_with_their_changes_and_report_rows() {
    let (package, protocol) = ligand();
    let exported = export_omex(&package, &protocol, &lossy()).unwrap();
    let members = members(&exported.archive);
    assert_eq!(
        members.keys().cloned().collect::<Vec<_>>(),
        [
            "manifest.xml",
            "mantra/model.json",
            "mantra/protocol.json",
            "mantra/provenance.json",
            "model.xml",
            "simulation.sedml"
        ]
    );
    let manifest = text(&members, "manifest.xml");
    for file in ["model.xml", "simulation.sedml", "mantra/provenance.json"] {
        assert!(
            manifest.contains(&format!("location=\"./{file}\"")),
            "{manifest}"
        );
    }
    assert!(manifest.contains("sed-ml.level-1.version-5\" master=\"true\""));

    let provenance: Value = serde_json::from_slice(&members["mantra/provenance.json"]).unwrap();
    for (file, digest) in provenance["files"].as_object().unwrap() {
        assert_eq!(
            digest.as_str().unwrap(),
            format!("{:x}", Sha256::digest(&members[file])),
            "{file}"
        );
    }
    // The default value-only method is BDF, written as the generic BDF term, never CVODE.
    assert_eq!(provenance["solver"]["kisao"], "KISAO:0000288");
    assert_eq!(provenance["solver"]["method"], "bdf");

    let sedml = text(&members, "simulation.sedml");
    assert!(sedml.contains("level=\"1\" version=\"5\""));
    assert!(sedml.contains("kisaoID=\"KISAO:0000288\""));
    assert!(!sedml.contains("KISAO:0000019"), "never CVODE");
    // Each experiment's model sets its condition's covariates.
    assert!(sedml.contains(
        "<model id=\"e1_high_model\" name=\"experiment high under condition high_ligand\""
    ));
    assert!(sedml.contains("parameter[@id='L0']/@value\" newValue=\"10.0\""));
    let sbml = text(&members, "model.xml");
    assert!(sbml.contains("<parameter id=\"L0\" value=\"1.0\" constant=\"true\"/>"));

    // The outputs at 0.25 to 48 h on the 0.25 h grid: 191 steps, 48 h at row 191.
    let experiments = provenance["experiments"].as_array().unwrap();
    let low = &experiments[0];
    assert_eq!(low["time_course"]["number_of_steps"], 191);
    assert_eq!(low["time_course"]["output_start_time"], 0.25);
    let rows = &low["time_course"]["outputs"][0]["rows"];
    assert_eq!(rows[0], json!([0.25, 0]));
    assert_eq!(rows[2], json!([1.0, 3]));
    assert_eq!(
        rows.as_array().unwrap().last().unwrap(),
        &json!([48.0, 191])
    );
    assert!(sedml.contains("numberOfSteps=\"191\""));

    // The re-challenge doses at 24 h: not written, by name.
    let rechallenge = experiments
        .iter()
        .find(|e| e["experiment"] == "rechallenge")
        .unwrap();
    assert!(rechallenge.get("time_course").is_none());
    assert!(rechallenge["not_written"][0]
        .as_str()
        .unwrap()
        .contains("a dose at 24"));
    assert!(exported
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "experiment rechallenge"));

    // The same inputs give the same bytes.
    let again = export_omex(&package, &protocol, &lossy()).unwrap();
    assert_eq!(again.archive, exported.archive);
}

#[test]
fn a_lossy_export_is_refused_unless_accepted_and_the_method_names_its_term() {
    let (package, protocol) = ligand();
    let refused = export_omex(&package, &protocol, &OmexExportRequest::default()).unwrap_err();
    assert!(refused.contains("pass --allow-lossy"), "{refused}");
    assert!(
        refused.contains("experiment rechallenge: a dose at 24"),
        "{refused}"
    );

    let rodas = OmexExportRequest {
        allow_lossy: true,
        solver: GenericOdeSolverPolicy {
            value_only: GenericOdeSolverMethod::Rodas4,
            ..Default::default()
        },
        ..Default::default()
    };
    let exported = export_omex(&package, &protocol, &rodas).unwrap();
    assert_eq!(exported.provenance.solver.kisao, "KISAO:0000033");
    assert_eq!(exported.provenance.solver.kisao_name, "Rosenbrock method");
}

fn binding_protocol(initial_state: Value) -> QspProtocol {
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "binding",
        "context_of_use": {
            "question": "Where does the closed binding system settle?",
            "intended_outputs": ["complex concentration"]
        },
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [
            {
                "id": "approach",
                "condition": "baseline",
                "split": "calibration",
                "initial_state": {"policy": "declared"},
                "outputs": [{"endpoint": "COMPLEX", "times": [0.5, 1.0, 2.0, 8.0]}]
            },
            {
                "id": "settled",
                "condition": "baseline",
                "split": "calibration",
                "initial_state": initial_state,
                "outputs": [{"endpoint": "COMPLEX", "times": [0.0, 2.0]}]
            }
        ]
    }))
    .unwrap()
}

#[test]
fn an_equilibrated_start_is_a_steady_state_and_its_time_course_is_named_unwritten() {
    let package = package("fixtures/reactions/binding.model.json");
    let protocol = binding_protocol(json!({
        "policy": "equilibrated",
        "method": "newton",
        "residual_tolerance": 1e-10,
        "absolute_floor": 1e-12,
        "max_iterations": 50
    }));
    let exported = export_omex(&package, &protocol, &lossy()).unwrap();
    let sedml = text(&members(&exported.archive), "simulation.sedml");
    assert!(sedml.contains(
        "<steadyState id=\"e1_settled_steady\"><algorithm kisaoID=\"KISAO:0000408\">\
         <listOfAlgorithmParameters><algorithmParameter kisaoID=\"KISAO:0000486\" value=\"50\"/>"
    ));
    let settled = &exported.provenance.experiments[1];
    let steady = settled.steady_state.as_ref().unwrap();
    assert_eq!(steady.method, "newton");
    assert_eq!(steady.residual_tolerance, 1e-10);
    assert_eq!(
        steady
            .states
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>(),
        ["C", "L", "R"]
    );
    assert!(settled.time_course.is_none());
    assert!(settled.not_written[0].contains("needs a repeated task"));
    assert!(exported.provenance.experiments[0].time_course.is_some());

    // An integrated start is no steady state: with nothing else, nothing is written.
    let integrate = binding_protocol(json!({
        "policy": "equilibrated",
        "method": "integrate",
        "duration": 200.0,
        "residual_tolerance": 1e-8,
        "absolute_floor": 1e-9
    }));
    let mut only = integrate.clone();
    only.experiments.remove(0);
    let refused = export_omex(&package, &only, &lossy()).unwrap_err();
    assert!(
        refused.contains("no experiment of the protocol has a task"),
        "{refused}"
    );
    let exported = export_omex(&package, &integrate, &lossy()).unwrap();
    assert!(exported.provenance.experiments[1].not_written[0]
        .contains("integration of declared length"));
}

/// A linear one-state `generic_ode`, `A' = -K A` from `A(0) = 10`, observed as its compartment.
fn decay() -> ModelPackage {
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "capability_requirements": ["pk.generic_ode"],
        "data_bindings": [],
        "extensions": {},
        "scientific_model": {
            "id": "decay",
            "parameters": [
                {"id": "K", "role": "structural", "domain": "positive", "value": 0.5,
                 "unit": {"symbol": "1/h"}},
                {"id": "SD", "role": "residual", "domain": "positive", "value": 0.1,
                 "unit": {"symbol": "nmol"}}
            ],
            "random_effects": [],
            "individual_parameters": [],
            "components": [{
                "id": "DECAY", "kind": "generic_ode",
                "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply",
                    "args": [{"op": "fixed", "id": "K"}, {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "state_units": {"A": {"symbol": "nmol"}},
                "initial_state": {"A": {"source": "literal", "value": 10.0}}
            }],
            "endpoints": [{"id": "AMOUNT", "component": "DECAY",
                           "prediction": {"compartment": {"id": "A"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SD"},
                           "unit": {"symbol": "nmol"}}]
        }
    });
    load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap_or_else(|e| panic!("{e}"))
        .package
}

/// A protocol of `decay`'s experiments, each `(id, times, interventions)`.
fn decay_protocol(experiments: &[(&str, Vec<f64>, Value)]) -> QspProtocol {
    let experiments: Vec<Value> = experiments
        .iter()
        .map(|(id, times, interventions)| {
            let mut experiment = json!({
                "id": id, "condition": "baseline", "split": "calibration",
                "initial_state": {"policy": "declared"},
                "outputs": [{"endpoint": "AMOUNT", "times": times}]
            });
            if !interventions.is_null() {
                experiment["interventions"] = interventions.clone();
            }
            experiment
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "decay",
        "context_of_use": {"question": "How fast does A decay?", "intended_outputs": ["A"]},
        "units": {"time": "h", "amount": "nmol", "concentration": "nmol/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": experiments
    }))
    .unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn a_linear_model_is_named_by_the_generic_term_and_its_compartment_is_read_as_a_species() {
    let package = decay();
    let protocol = decay_protocol(&[("1st run", vec![1.0, 2.0, 4.0], Value::Null)]);
    let exported = export_omex(&package, &protocol, &lossy()).unwrap();
    // The proved matrix exponential is not an integrator: the generic ODE-solver term.
    assert_eq!(exported.provenance.solver.backend, "matrix_exponential");
    assert_eq!(exported.provenance.solver.kisao, "KISAO:0000694");
    let members = members(&exported.archive);
    let sedml = text(&members, "simulation.sedml");
    // The experiment's SId: other characters `_`, and a leading `_` before a digit.
    assert!(sedml.contains("<task id=\"e0__1st_run_task\""), "{sedml}");
    // The endpoint reads the compartment's species.
    assert!(
        sedml.contains("sbml:listOfSpecies/sbml:species[@id='A']"),
        "{sedml}"
    );
    let course = exported.provenance.experiments[0]
        .time_course
        .as_ref()
        .unwrap();
    assert_eq!(course.number_of_steps, 3);
    assert_eq!(course.outputs[0].rows, [(1.0, 0), (2.0, 1), (4.0, 3)]);

    // Every other value-only method by its KiSAO term, through the integrator.
    for (method, term) in [
        (GenericOdeSolverMethod::Tsit45, "KISAO:0000302"),
        (GenericOdeSolverMethod::Vern7Jet, "KISAO:0000302"),
        (GenericOdeSolverMethod::Esdirk34, "KISAO:0000064"),
        (GenericOdeSolverMethod::Auto, "KISAO:0000694"),
    ] {
        let request = OmexExportRequest {
            allow_lossy: true,
            solver: GenericOdeSolverPolicy {
                value_only: method,
                backend: mantra_model::GenericOdeBackendChoice::Integrator,
                ..Default::default()
            },
            ..Default::default()
        };
        let exported = export_omex(&package, &protocol, &request).unwrap();
        assert_eq!(exported.provenance.solver.kisao, term, "{method:?}");
        assert_eq!(exported.provenance.solver.backend, "integrator");
    }
}

#[test]
fn output_times_in_exponent_form_share_a_grid_and_a_grid_with_no_step_is_named_unwritten() {
    let package = decay();
    let protocol = decay_protocol(&[
        ("far", vec![1e16, 2e16, 4e16], Value::Null),
        ("tiny", vec![1e-7, 3e-7], Value::Null),
        ("at-start", vec![0.0], Value::Null),
        ("too-fine", vec![0.001, 0.002, 1000.0], Value::Null),
        (
            "reset",
            vec![1.0, 2.0],
            json!([{"time": 1.5, "action": {"kind": "reset"}}]),
        ),
    ]);
    let refused = export_omex(&package, &protocol, &OmexExportRequest::default()).unwrap_err();
    assert!(refused.contains("experiment at-start"), "{refused}");
    let exported = export_omex(&package, &protocol, &lossy()).unwrap();
    let experiment = |id: &str| {
        exported
            .provenance
            .experiments
            .iter()
            .find(|e| e.experiment == id)
            .unwrap()
            .clone()
    };
    let far = experiment("far").time_course.unwrap();
    assert_eq!(far.number_of_steps, 3);
    assert_eq!(far.outputs[0].rows, [(1e16, 0), (2e16, 1), (4e16, 3)]);
    // 1e-7 and 3e-7: one step of 2e-7 from the first output.
    let tiny = experiment("tiny").time_course.unwrap();
    assert_eq!(tiny.number_of_steps, 1);
    assert_eq!(tiny.output_start_time, 1e-7);
    assert!(experiment("at-start").not_written[0]
        .contains("its time course is not written: every output time is the output start"));
    assert!(experiment("too-fine").not_written[0]
        .contains("share no uniform grid of at most 100000 steps"));
    assert!(experiment("reset").not_written[0].contains("a reset at 1.5"));
}

#[test]
fn a_covariate_sbml_cannot_hold_and_a_model_sbml_cannot_write_are_refused() {
    // INHIB as a categorical covariate: the model reads it, and SBML holds numbers.
    let (package, protocol) = ligand();
    let mut categorical = serde_json::to_value(&protocol).unwrap();
    for covariate in categorical["covariates"].as_array_mut().unwrap() {
        if covariate["id"] == "INHIB" {
            covariate["value"] = json!({"type": "categorical", "levels": ["off", "on"]});
        }
    }
    for condition in categorical["conditions"].as_array_mut().unwrap() {
        let on = condition["values"]["INHIB"] == json!(1.0);
        condition["values"]["INHIB"] = json!(if on { "on" } else { "off" });
    }
    let categorical: QspProtocol = serde_json::from_value(categorical).unwrap();
    let refused = export_omex(&package, &categorical, &lossy()).unwrap_err();
    assert!(
        refused.contains("reads the categorical covariate `INHIB`, and SBML holds numbers"),
        "{refused}"
    );

    // A covariate the model does not read is left out of every model change.
    let mut extra = serde_json::to_value(&protocol).unwrap();
    extra["covariates"].as_array_mut().unwrap().push(
        json!({"id": "SITE", "value": {"type": "numeric", "unit": "1"},
                     "missingness": {"policy": "forbidden"}}),
    );
    for condition in extra["conditions"].as_array_mut().unwrap() {
        condition["values"]["SITE"] = json!(7.0);
    }
    let extra: QspProtocol = serde_json::from_value(extra).unwrap();
    let exported = export_omex(&package, &extra, &lossy()).unwrap();
    let sedml = text(&members(&exported.archive), "simulation.sedml");
    assert!(!sedml.contains("SITE"), "{sedml}");
    assert!(sedml.contains("parameter[@id='L0']/@value"));

    // A closed-form kernel has no SBML form.
    let oral = package_of_fixture("fixtures/one_compartment_oral.model.json");
    let endpoint = oral.scientific_model.endpoints[0].id.0.clone();
    let protocol: QspProtocol = serde_json::from_value(json!({
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "oral",
        "context_of_use": {"question": "q", "intended_outputs": ["c"]},
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "conditions": [{"id": "baseline", "values": {}}],
        "experiments": [{"id": "e", "condition": "baseline", "split": "calibration",
                         "initial_state": {"policy": "declared"},
                         "outputs": [{"endpoint": endpoint, "times": [1.0, 2.0]}]}]
    }))
    .unwrap();
    let refused = export_omex(&oral, &protocol, &lossy()).unwrap_err();
    assert!(refused.contains("generic_ode"), "{refused}");
}

fn package_of_fixture(path: &str) -> ModelPackage {
    package(path)
}

#[test]
fn an_auto_equilibrium_is_written_and_one_from_a_state_assignment_is_named_unwritten() {
    let package = package("fixtures/reactions/binding.model.json");
    let protocol = binding_protocol(json!({
        "policy": "equilibrated",
        "method": "auto",
        "residual_tolerance": 1e-10,
        "absolute_floor": 1e-12,
        "max_iterations": 20
    }));
    let exported = export_omex(&package, &protocol, &lossy()).unwrap();
    let steady = exported.provenance.experiments[1]
        .steady_state
        .as_ref()
        .unwrap();
    assert_eq!(steady.method, "auto");
    assert_eq!(steady.kisao, "KISAO:0000630");
    let sedml = text(&members(&exported.archive), "simulation.sedml");
    assert!(sedml
        .contains("<steadyState id=\"e1_settled_steady\"><algorithm kisaoID=\"KISAO:0000630\">"));

    let assigned = binding_protocol(json!({
        "policy": "equilibrated",
        "method": "newton",
        "assignment": "primed",
        "residual_tolerance": 1e-10,
        "absolute_floor": 1e-12,
        "max_iterations": 20
    }));
    let exported = export_omex(&package, &assigned, &lossy()).unwrap();
    let settled = &exported.provenance.experiments[1];
    assert!(settled.steady_state.is_none());
    assert!(settled.not_written[0].contains("from the state assignment primed"));
}
