//! `mantra exchange sbml-import` (issue #329, slice 3, `docs/exchange.md`) and `mantra plot
//! goodness-of-fit` (issue #439) on the command line: the package and certificate written, the
//! package simulated, and each refusal by name.

use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mantra-exchange-cli-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const SBML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="decay" timeUnits="hour" substanceUnits="mole">
    <listOfUnitDefinitions>
      <unitDefinition id="hour"><listOfUnits><unit kind="second" exponent="1" scale="0" multiplier="3600"/></listOfUnits></unitDefinition>
      <unitDefinition id="per_hour"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="3600"/></listOfUnits></unitDefinition>
    </listOfUnitDefinitions>
    <listOfCompartments><compartment id="V" size="4" units="litre" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="V" initialAmount="8" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="0.25" units="per_hour" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="loss" reversible="false">
        <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>X</ci><ci>V</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"#;

#[test]
fn an_sbml_document_is_imported_with_its_certificate_and_simulates() {
    let dir = scratch("import");
    let model = dir.join("decay.xml");
    std::fs::write(&model, SBML).unwrap();
    let package = dir.join("decay.model.json");
    let certificate = dir.join("decay.certificate.json");
    let out = mantra(&[
        "exchange",
        "sbml-import",
        model.to_str().unwrap(),
        "--output",
        package.to_str().unwrap(),
        "--certificate",
        certificate.to_str().unwrap(),
        "--observe",
        "X",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("declared by the import"), "{stderr}");
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&certificate).unwrap()).unwrap();
    assert_eq!(written["adapter"], "mantra.sbml-import");
    assert_eq!(written["sbml_level_version"], serde_json::json!([3, 2]));
    // The package simulates: X / V = 2 e^(-k t).
    let events = dir.join("events.json");
    std::fs::write(
        &events,
        serde_json::to_vec(&serde_json::json!({
            "schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mol", "concentration": "mol/L"},
            "records": [{"subject": "s", "time": 4.0, "order": 0, "source_row": 0,
                         "kind": "observation", "endpoint": "X", "value": 1.0}]
        }))
        .unwrap(),
    )
    .unwrap();
    let simulated = mantra(&[
        "simulate",
        package.to_str().unwrap(),
        events.to_str().unwrap(),
    ]);
    assert!(
        simulated.status.success(),
        "{}",
        String::from_utf8_lossy(&simulated.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&simulated.stdout).unwrap();
    let text = report.to_string();
    let expected = 2.0 * mantra_types::math::exp(-0.25 * 4.0);
    fn first(value: &serde_json::Value, key: &str) -> Option<f64> {
        match value {
            serde_json::Value::Object(map) => map
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .or_else(|| map.values().find_map(|v| first(v, key))),
            serde_json::Value::Array(items) => items.iter().find_map(|v| first(v, key)),
            _ => None,
        }
    }
    let found = first(&report, "prediction").unwrap_or_else(|| panic!("no prediction in {text}"));
    assert!((found - expected).abs() < 1e-6, "{found} vs {expected}");
    // A construct outside the subset is refused by name, and nothing is written.
    let refused_model = dir.join("event.xml");
    std::fs::write(
        &refused_model,
        SBML.replace(
            "</listOfReactions>",
            r#"</listOfReactions><listOfEvents><event id="e"/></listOfEvents>"#,
        ),
    )
    .unwrap();
    let refused_package = dir.join("refused.json");
    let out = mantra(&[
        "exchange",
        "sbml-import",
        refused_model.to_str().unwrap(),
        "--output",
        refused_package.to_str().unwrap(),
        "--certificate",
        dir.join("refused.certificate.json").to_str().unwrap(),
        "--observe",
        "X",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("events are not read"));
    assert!(!refused_package.exists());
    // The package exported back to SBML: refused as lossy until accepted, then written.
    let exported = dir.join("exported.xml");
    let export = |lossy: bool| {
        let mut arguments = vec![
            "exchange".to_string(),
            "sbml-export".to_string(),
            package.to_str().unwrap().to_string(),
            "--output".to_string(),
            exported.to_str().unwrap().to_string(),
            "--certificate".to_string(),
            dir.join("exported.certificate.json")
                .to_str()
                .unwrap()
                .to_string(),
        ];
        if lossy {
            arguments.push("--allow-lossy".to_string());
        }
        mantra(&arguments.iter().map(String::as_str).collect::<Vec<_>>())
    };
    let out = export(false);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("pass --allow-lossy"));
    assert!(!exported.exists());
    let out = export(true);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let document = std::fs::read_to_string(&exported).unwrap();
    assert!(document.contains(r#"<reaction id="loss""#), "{document}");
}

#[test]
fn goodness_of_fit_draws_a_bundle_s_records_and_refuses_an_unknown_kind() {
    let dir = scratch("gof");
    let figure = dir.join("gof.json");
    let out = mantra(&[
        "plot",
        "goodness-of-fit",
        "validation/plotting/fixtures/golden_bundle",
        "--against",
        "ipred",
        "--output",
        figure.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&figure).unwrap()).unwrap();
    assert!(
        written["notes"].to_string().contains("IPRED: E[Y]"),
        "{written}"
    );
    let out = mantra(&[
        "plot",
        "goodness-of-fit",
        "validation/plotting/fixtures/golden_bundle",
        "--against",
        "epred",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown prediction `epred`"));
}
