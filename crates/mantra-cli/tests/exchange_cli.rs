//! `mantra exchange sbml-import`, `petab-import` and `omex-export` (issue #329, slice 3,
//! `docs/exchange.md`) and `mantra plot goodness-of-fit` (issue #439) on the command line: the
//! documents and certificate written, the package simulated, and each refusal by name.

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

const SBML: &str = include_str!("../../../fixtures/sbml/decay.sbml.xml");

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
    // The certificate is printed as the command's record, and written.
    let printed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(printed["adapter"], "mantra.sbml-import");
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
            r#"</listOfReactions><listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><gt/><ci>X</ci><cn>1</cn></apply></math></trigger><listOfEventAssignments><eventAssignment variable="undeclared"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math></eventAssignment></listOfEventAssignments></event></listOfEvents>"#,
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
    assert!(String::from_utf8_lossy(&out.stderr).contains("it changes `undeclared`"));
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
        "eipred",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown prediction `eipred`"));
    // A calibration view needs its bins declared.
    let out = mantra(&[
        "plot",
        "goodness-of-fit",
        "validation/plotting/fixtures/golden_bundle",
        "--view",
        "calibration",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("needs a declared --bins"));
    let out = mantra(&[
        "plot",
        "goodness-of-fit",
        "validation/plotting/fixtures/golden_bundle",
        "--view",
        "calibration",
        "--bins",
        "4",
        "--output",
        dir.join("calibration.json").to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

const DEMONSTRATOR: &str = "examples/models/qsp-ligand-receptor-signal";
const PETAB: &str = "validation/r_cli_parity/fixtures/qsp/petab/problem.yaml";

/// `mantra exchange petab-import` writes the package, protocol, measurements, request and
/// certificate, each loading again, and says each declaration the import made on stderr; a lossy
/// import without `--allow-lossy` is refused by name and writes nothing.
#[test]
fn a_petab_problem_is_imported_with_its_declarations() {
    let dir = scratch("petab");
    let out = dir.join("imported");
    let output = mantra(&[
        "exchange",
        "petab-import",
        PETAB,
        "--output-dir",
        out.to_str().unwrap(),
        "--allow-lossy",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["adapter"], "mantra.petab-import");
    assert_eq!(report["lossy_approved"], true);
    let declared = report["declared_by_import"].as_array().unwrap();
    assert!(!declared.is_empty());
    for line in declared {
        assert!(
            stderr.contains(&format!(
                "declared by the import: {}",
                line.as_str().unwrap()
            )),
            "{stderr}"
        );
    }
    let read = |name: &str| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(out.join(name)).unwrap()).unwrap()
    };
    assert_eq!(read("certificate.json"), report);
    assert_eq!(
        read("model.json")["schema_version"],
        "mantra.model-package/v1alpha5"
    );
    assert_eq!(
        read("protocol.json")["schema_version"],
        "mantra.qsp-protocol/v1alpha1"
    );
    assert_eq!(
        read("measurements.json")["schema_version"],
        "mantra.qsp-measurements/v1alpha1"
    );
    // The written problem compiles through `qsp compile` as it stands.
    let compiled = dir.join("compiled");
    let path = |name: &str| out.join(name).to_str().unwrap().to_string();
    let output = mantra(&[
        "qsp",
        "compile",
        &path("model.json"),
        &path("protocol.json"),
        "--measurements",
        &path("measurements.json"),
        "--request",
        &path("request.json"),
        "--out-dir",
        compiled.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(compiled.join("events.json").exists());

    let refused = dir.join("refused");
    let output = mantra(&[
        "exchange",
        "petab-import",
        PETAB,
        "--output-dir",
        refused.to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("problem.yaml: the import is lossy"),
        "{stderr}"
    );
    assert!(!refused.exists());
}

/// `mantra exchange omex-export` writes a COMBINE archive and its certificate, at the package's
/// values or, with `--fit` and the inputs it was fitted from, at the fit's estimates; a lossy
/// export without `--allow-lossy` is refused by name.
#[test]
fn a_protocol_is_exported_as_an_omex_archive_at_the_package_or_a_fit() {
    let dir = scratch("omex");
    let input = |name: &str| format!("{DEMONSTRATOR}/{name}");
    let export = |name: &str, extra: &[&str]| {
        let archive = dir.join(format!("{name}.omex"));
        let certificate = dir.join(format!("{name}.certificate.json"));
        let mut args = vec![
            "exchange".to_string(),
            "omex-export".to_string(),
            input("model.json"),
            input("protocol.json"),
            "--output".to_string(),
            archive.to_str().unwrap().to_string(),
            "--certificate".to_string(),
            certificate.to_str().unwrap().to_string(),
        ];
        args.extend(extra.iter().map(|s| s.to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        (mantra(&args), archive, certificate)
    };
    let (output, archive, certificate) = export("package", &["--allow-lossy"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let at_package = std::fs::read(&archive).unwrap();
    assert_eq!(&at_package[..4], b"PK\x03\x04", "a zip archive");
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&certificate).unwrap()).unwrap();
    let printed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(written, printed);
    assert_eq!(written["adapter"], "mantra.omex-export");
    assert_eq!(written["lossy_approved"], true);
    assert!(written["entries"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["class"] == "lossy"));

    let fit = dir.join("fit.json");
    let fitted = mantra(&[
        "qsp",
        "fit",
        &input("model.json"),
        &input("protocol.json"),
        &input("measurements.json"),
        &input("request.json"),
        "--threads",
        "1",
        "--output",
        fit.to_str().unwrap(),
    ]);
    assert!(
        fitted.status.success(),
        "{}",
        String::from_utf8_lossy(&fitted.stderr)
    );
    let (output, archive, certificate) = export(
        "fit",
        &[
            "--fit",
            fit.to_str().unwrap(),
            "--measurements",
            &input("measurements.json"),
            "--request",
            &input("request.json"),
            "--allow-lossy",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let at_fit = std::fs::read(&archive).unwrap();
    assert_ne!(at_fit, at_package, "the fit's estimates are written");
    let written: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&certificate).unwrap()).unwrap();
    assert_ne!(
        written["source_hash"], printed["source_hash"],
        "the source is the fitted package"
    );

    let (output, _, _) = export("refused", &[]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("protocol.json: the export is lossy") && stderr.contains("--allow-lossy"),
        "{stderr}"
    );
}
