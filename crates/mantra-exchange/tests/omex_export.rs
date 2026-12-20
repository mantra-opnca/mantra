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
