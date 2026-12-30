//! The authoring behaviours of issue #336 through the binary: the draft status and the exit
//! contract, `explain`, the macros, the batch and its preview, and the intent review.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-model-ux-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn json(args: &[&str]) -> Value {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "mantra {} printed no JSON: {e}\n{}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn failure(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        !output.status.success(),
        "mantra {} succeeded",
        args.join(" ")
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn text(args: &[&str]) -> String {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn hash_of(model: &str) -> String {
    json(&["inspect-model", model])["semantic_hash"]
        .as_str()
        .unwrap()
        .to_string()
}

fn edit(args: &[&str]) -> Value {
    let report = json(args);
    assert_eq!(report["schema_version"], "mantra.model-package/v1alpha5");
    report
}

fn new_empty(dir: &std::path::Path) -> String {
    let m = dir.join("m.json").to_str().unwrap().to_string();
    json(&["model", "new", &m, "--id", "draft"]);
    m
}

/// A script that reads an edit's exit status alone cannot tell a draft from a model: the report's
/// `status.ready` can, `--require compiles` makes the exit status say it, and `check` is the gate.
#[test]
fn an_applied_edit_is_not_a_ready_model_and_the_contract_says_which() {
    let dir = scratch("contract");
    let m = new_empty(&dir);
    let report = edit(&[
        "model",
        "add-parameter",
        &m,
        "CL",
        "4",
        "--unit",
        "L/h",
        "--summary",
    ]);
    assert_eq!(report["compiles"], false);
    let status = &report["status"];
    assert_eq!(status["loadable"], true);
    assert_eq!(status["compiles"], false);
    assert_eq!(status["ready"], false);
    let codes: Vec<&str> = status["missing"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["code"].as_str().unwrap())
        .collect();
    assert_eq!(codes, ["no_component", "no_endpoint"]);
    // The next commands name this file, not a placeholder.
    let next = status["next"][0].as_str().unwrap();
    assert!(
        next.starts_with(&format!("mantra model add-component {} ", shell_word(&m))),
        "{next}"
    );
    assert_eq!(status["unread"][0]["code"], "unread_parameter");

    // `--summary` is on stderr; stdout stayed one JSON document (it parsed above).
    let output = mantra(&[
        "model",
        "add-parameter",
        &m,
        "V",
        "20",
        "--unit",
        "L",
        "--summary",
    ]);
    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("draft: does not compile; 2 missing, 0 invalid")
            && stderr.contains("next: "),
        "{stderr}"
    );
    serde_json::from_slice::<Value>(&output.stdout).unwrap();
    // Without the flag, nothing is added to stderr.
    let quiet = mantra(&["model", "add-parameter", &m, "Ka", "1", "--unit", "1/h"]);
    assert!(
        quiet.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&quiet.stderr)
    );

    // Under `--require compiles` the same kind of edit is refused, exits 1 and writes nothing.
    let before = fs::read(&m).unwrap();
    let output = mantra(&[
        "model",
        "add-parameter",
        &m,
        "Q",
        "1",
        "--unit",
        "L/h",
        "--require",
        "compiles",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("does not compile") && stderr.contains("`--require compiles` refused"),
        "{stderr}"
    );
    assert_eq!(fs::read(&m).unwrap(), before);

    // `status` reports and exits 0; `check` reports the same status and exits 1.
    let status = json(&["model", "status", &m]);
    assert_eq!(status["status"]["ready"], false);
    let line = text(&["model", "status", &m, "--format", "text"]);
    assert!(line.starts_with("draft: does not compile"), "{line}");
    let check = mantra(&["model", "check", &m]);
    assert_eq!(check.status.code(), Some(1));
    let check: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(check["status"], status["status"]);
    assert_eq!(
        json(&["model", "show", &m, "--format", "json"])["status"]["ready"],
        false
    );

    // A model that compiles is ready, passes `--require compiles`, and has nothing next.
    let ready = dir.join("ready.json");
    let ready = ready.to_str().unwrap();
    json(&["model", "new", ready, "--template", "one_compartment_oral"]);
    let report = edit(&[
        "model",
        "set-parameter",
        ready,
        "CL",
        "--value",
        "5",
        "--require",
        "compiles",
    ]);
    assert_eq!(report["status"]["ready"], true);
    assert_eq!(report["status"]["next"], serde_json::json!([]));
    assert_eq!(
        text(&["model", "status", ready, "--format", "text"]).trim(),
        "model: compiles"
    );
}

fn stderr_of(args: &[&str]) -> String {
    let output = mantra(args);
    assert_eq!(output.status.code(), Some(1), "mantra {}", args.join(" "));
    assert!(output.stdout.is_empty(), "a refusal prints no report");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Splits a command line as a shell would for the simple quoting `explain` prints.
fn words(command: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut quote = None;
    let mut open = false;
    for c in command.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => current.push(c),
            (None, '\'' | '"') => {
                quote = Some(c);
                open = true;
            }
            (None, ' ') => {
                if open || !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                    open = false;
                }
            }
            (None, c) => current.push(c),
        }
    }
    if open || !current.is_empty() {
        out.push(current);
    }
    out
}

/// `explain` lists what the grammar has, and every example it prints is a model: its commands,
/// run through this binary, build the package its typed operations build.
#[test]
fn explain_lists_the_grammar_and_its_examples_run() {
    let dir = scratch("explain");
    let components = json(&["model", "explain", "component"]);
    assert_eq!(components["kinds"].as_array().unwrap().len(), 7);
    let likelihoods = json(&["model", "explain", "likelihood"]);
    assert_eq!(likelihoods["kinds"].as_array().unwrap().len(), 23);
    assert!(
        text(&["model", "explain", "expression", "--format", "text"]).contains("  exp: exp(arg)")
    );
    // `kinds` is the same listing it always printed.
    let kinds = json(&["model", "kinds"]);
    assert_eq!(
        kinds["kinds"][0]["required"],
        serde_json::json!(["clearance", "volume"])
    );

    let mut ran = 0;
    for (topic, listing) in [("component", &components), ("likelihood", &likelihoods)] {
        for entry in listing["kinds"].as_array().unwrap() {
            let kind = entry["kind"].as_str().unwrap();
            let explanation = json(&["model", "explain", topic, kind]);
            assert_eq!(explanation["kind"], kind);
            let example = &explanation["example"];
            let base = example["base"].as_str().unwrap();
            let start = |name: &str| -> String {
                let path = dir.join(format!("{topic}-{kind}-{name}.json"));
                let path = path.to_str().unwrap().to_string();
                if base == "empty" {
                    json(&["model", "new", &path, "--id", "example"]);
                } else {
                    json(&["model", "new", &path, "--id", "example", "--template", base]);
                }
                path
            };
            // The typed operations, in one edit that must compile.
            let by_operations = start("ops");
            let operations = example["operations"].to_string();
            let report = edit(&[
                "model",
                "apply",
                &by_operations,
                "--op",
                &operations,
                "--require",
                "compiles",
            ]);
            assert_eq!(report["status"]["ready"], true, "{kind}");
            // The commands, where the example gives them: the same package.
            let commands = example["commands"].as_array().cloned().unwrap_or_default();
            if !commands.is_empty() {
                let by_commands = start("commands");
                let mut last = Value::Null;
                for command in &commands {
                    let argv: Vec<String> = words(command.as_str().unwrap())
                        .into_iter()
                        .skip(1)
                        .map(|w| if w == "MODEL" { by_commands.clone() } else { w })
                        .collect();
                    let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
                    last = edit(&argv);
                }
                assert_eq!(last["semantic_hash"], report["semantic_hash"], "{kind}");
                assert_eq!(
                    fs::read(&by_commands).unwrap(),
                    fs::read(&by_operations).unwrap()
                );
                ran += 1;
            }
        }
    }
    assert_eq!(
        ran, 29,
        "every component kind's example gives its commands, and every likelihood kind's but \
         time_to_event's, whose component is built from an empty model"
    );
    let text_view = text(&[
        "model",
        "explain",
        "likelihood",
        "combined_normal",
        "--format",
        "text",
    ]);
    assert!(text_view.contains("definition: Var(y | pred) = sigma_add^2 + (sigma_prop * pred)^2"));
    assert!(text_view.contains("scale: sd, unit: endpoint"));
    let unknown = failure(&["model", "explain", "likelihood", "normal"]);
    assert!(
        unknown.contains("`normal` is no likelihood kind; allowed: additive_normal"),
        "{unknown}"
    );
}

fn oral_in_six(m: &str) -> Value {
    json(&["model", "new", m, "--id", "oral-one-compartment"]);
    for (id, value, unit, eta, variance) in [
        ("CL", "4.0", "L/h", "ETA_CL", "0.09"),
        ("V", "20.0", "L", "ETA_V", "0.09"),
        ("Ka", "1.2", "1/h", "ETA_KA", "0.16"),
    ] {
        let individual = format!("{id}_i");
        edit(&[
            "model",
            "add-structural",
            m,
            id,
            value,
            "--unit",
            unit,
            "--individual",
            &individual,
            "--mapping",
            "exponential",
            "--effect",
            eta,
            "--block",
            "IIV",
            "--variance",
            variance,
        ]);
    }
    edit(&["model", "set-covariance", m, "ETA_CL", "ETA_V", "0.01"]);
    edit(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "administration=extravascular_first_order",
        "--set",
        "clearance=CL_i",
        "--set",
        "volume=V_i",
        "--set",
        "absorption_rate=Ka_i",
    ]);
    edit(&[
        "model",
        "add-endpoint",
        m,
        "DV",
        "--component",
        "PK",
        "--prediction",
        "central_concentration",
        "--likelihood",
        "combined_normal",
        "--new-residual",
        "sigma_add=SIGMA_ADD=0.05:mg/L",
        "--new-residual",
        "sigma_prop=SIGMA_PROP=0.1:1",
        "--require",
        "compiles",
    ])
}

/// The oral one-compartment model in six edits is the committed fixture, and a macro's report
/// is its expansion: replaying `operations` writes the same bytes.
#[test]
fn the_macros_build_the_fixture_in_six_edits_and_are_their_expansions() {
    let dir = scratch("macros");
    let m = dir.join("six.json");
    let m = m.to_str().unwrap();
    let last = oral_in_six(m);
    let fixture = "fixtures/one_compartment_oral.model.json";
    assert_eq!(last["semantic_hash"].as_str().unwrap(), hash_of(fixture));
    assert_eq!(
        text(&["model", "show", m]),
        text(&["model", "show", fixture])
    );
    let words: Vec<&str> = last["operations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["kind"].as_str().unwrap())
        .collect();
    assert_eq!(words, ["add_parameter", "add_parameter", "add_endpoint"]);

    // Replaying a macro's operations is the macro.
    let a = dir.join("a.json");
    let b = dir.join("b.json");
    let (a, b) = (a.to_str().unwrap(), b.to_str().unwrap());
    json(&["model", "new", a, "--id", "x"]);
    json(&["model", "new", b, "--id", "x"]);
    let report = edit(&[
        "model",
        "add-structural",
        a,
        "CL",
        "4",
        "--unit",
        "L/h",
        "--individual",
        "CL_i",
        "--mapping",
        "exponential",
        "--effect",
        "ETA_CL",
        "--block",
        "IIV",
        "--sd",
        "0.3",
    ]);
    assert_eq!(report["macro"]["name"], "add_structural");
    assert_eq!(
        report["macro"]["arguments"]["expression"],
        "CL * exp(ETA_CL)"
    );
    let resolved = &report["macro"]["resolved"]["ETA_CL"];
    assert_eq!(resolved["given"], "sd");
    assert_eq!(resolved["sd"], 0.3);
    assert_eq!(resolved["variance"], 0.3 * 0.3);
    assert_eq!(report["operations"][1]["variance"], 0.3 * 0.3);
    let replayed = edit(&[
        "model",
        "apply",
        b,
        "--op",
        &report["operations"].to_string(),
    ]);
    assert!(replayed.get("macro").is_none());
    assert_eq!(fs::read(a).unwrap(), fs::read(b).unwrap());
    assert_eq!(replayed["result_digest"], report["result_digest"]);

    // The SD-for-variance mistake: `--sd 0.3` and `--variance 0.3` are different models, and
    // the report of each says both numbers.
    let as_sd = edit(&[
        "model",
        "add-effect",
        a,
        "ETA_V",
        "--block",
        "IIV",
        "--sd",
        "0.3",
        "--dry-run",
    ]);
    let as_variance = edit(&[
        "model",
        "add-effect",
        a,
        "ETA_V",
        "--block",
        "IIV",
        "--variance",
        "0.3",
        "--dry-run",
    ]);
    assert_eq!(as_sd["operations"][0]["variance"], 0.3 * 0.3);
    assert_eq!(as_variance["operations"][0]["variance"], 0.3);
    assert_ne!(as_sd["result_digest"], as_variance["result_digest"]);
    // A plain variance is the edit it always was: no macro in its report.
    assert!(as_variance.get("macro").is_none());

    // A correlation is resolved at the stored variances.
    edit(&[
        "model",
        "add-effect",
        a,
        "ETA_V",
        "--block",
        "IIV",
        "--variance",
        "0.16",
    ]);
    let correlated = edit(&[
        "model",
        "set-covariance",
        a,
        "ETA_CL",
        "ETA_V",
        "--correlation",
        "-0.5",
    ]);
    let expected = -0.5 * (0.3f64 * 0.3 * 0.16).sqrt();
    assert_eq!(correlated["operations"][0]["value"], expected);
    assert_eq!(correlated["macro"]["resolved"]["covariance"], expected);
    assert_eq!(correlated["macro"]["resolved"]["variances"]["ETA_V"], 0.16);
}

/// The leaves for operations that had none write exactly the operation.
#[test]
fn the_covariate_and_residual_leaves_are_their_operations() {
    let dir = scratch("leaves");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    let term = edit(&[
        "model",
        "add-covariate-term",
        m,
        "CL_i",
        "WT",
        "--term",
        "linear",
        "--chart",
        "log",
        "--reference",
        "70",
        "--entry",
        "multiplicative",
        "--coefficient",
        "BETA_WT=0.75:1",
        "--dry-run",
    ]);
    let typed = serde_json::json!({
        "kind": "add_covariate_term", "individual_parameter": "CL_i", "covariate": "WT",
        "term": {"kind": "linear", "chart": {"kind": "log"}, "reference": 70.0},
        "entry": "multiplicative",
        "coefficients": [{"id": "BETA_WT", "value": 0.75, "unit": "1", "domain": "real"}]
    });
    assert_eq!(term["operations"][0], typed);
    let applied = edit(&["model", "apply", m, "--op", &typed.to_string(), "--dry-run"]);
    assert_eq!(applied["result_digest"], term["result_digest"]);
    assert_eq!(term["status"]["ready"], true);

    let spline = edit(&[
        "model",
        "add-covariate-term",
        m,
        "V_i",
        "AGE",
        "--term",
        "restricted_cubic_spline",
        "--chart",
        "identity",
        "--knots",
        "30,50,70",
        "--reference",
        "50",
        "--entry",
        "multiplicative",
        "--coefficient",
        "B1=0:1",
        "--coefficient",
        "B2=0:1",
        "--dry-run",
    ]);
    assert_eq!(
        spline["operations"][0]["term"]["knots"],
        serde_json::json!([30.0, 50.0, 70.0])
    );
    let contrasts = edit(&[
        "model",
        "add-covariate-term",
        m,
        "CL_i",
        "SEX",
        "--term",
        "treatment_contrasts",
        "--levels",
        "F,M",
        "--reference-level",
        "F",
        "--entry",
        "multiplicative",
        "--coefficient",
        "B_M=0:1",
        "--dry-run",
    ]);
    assert_eq!(contrasts["operations"][0]["term"]["reference_level"], "F");
    // What a term needs is asked for by name, never assumed.
    let no_chart = failure(&[
        "model",
        "add-covariate-term",
        m,
        "CL_i",
        "WT",
        "--term",
        "linear",
        "--reference",
        "70",
        "--entry",
        "multiplicative",
        "--coefficient",
        "B=0:1",
    ]);
    assert!(no_chart.contains("states its `--chart` (allowed: identity, log, logit:LOWER,UPPER)"));
    let no_entry = failure(&[
        "model",
        "add-covariate-term",
        m,
        "CL_i",
        "WT",
        "--term",
        "linear",
        "--chart",
        "log",
        "--reference",
        "70",
        "--coefficient",
        "B=0:1",
    ]);
    assert!(no_entry.contains("--entry"), "{no_entry}");

    let effect = edit(&[
        "model",
        "add-covariate-effect",
        m,
        "CL_i",
        "WT",
        "--form",
        "power",
        "--reference",
        "70",
        "--coefficient",
        "THETA_WT=0.75:1:real",
    ]);
    assert_eq!(effect["operations"][0]["kind"], "add_covariate_effect");
    assert_eq!(effect["status"]["ready"], true);

    let residual = edit(&[
        "model",
        "set-residual-error",
        m,
        "DV",
        "--likelihood",
        "proportional_normal",
        "--residual",
        "sigma_prop=SIGMA_PROP",
    ]);
    assert_eq!(residual["operations"][0]["kind"], "set_residual_error");
    assert_eq!(residual["status"]["ready"], true);
    let declared = edit(&[
        "model",
        "set-residual-error",
        m,
        "DV",
        "--likelihood",
        "additive_normal",
        "--new-residual",
        "sigma_add=S_NEW=0.2:mg/L",
    ]);
    assert_eq!(
        declared["operations"][0]["new_parameters"][0]["id"],
        "S_NEW"
    );
    assert_eq!(declared["status"]["ready"], true);
    let twice = failure(&[
        "model",
        "set-residual-error",
        m,
        "DV",
        "--likelihood",
        "additive_normal",
        "--residual",
        "sigma_add=S_NEW",
        "--new-residual",
        "sigma_add=S2=0.2:mg/L",
    ]);
    assert!(
        twice.contains("allowed: one of the two for a field"),
        "{twice}"
    );
}

/// The five mistakes the issue names, each refused or reported with where, what was found,
/// what is allowed and a repair.
#[test]
fn a_mistake_is_reported_with_its_path_value_choices_and_repair() {
    let dir = scratch("errors");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    let before = fs::read(m).unwrap();

    // A missing field.
    let missing = stderr_of(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "clearance=CL_i",
    ]);
    assert!(
        missing.contains("scientific_model.components[id=PK].volume: `one_compartment_linear` requires `volume` (string, the id of a declared individual_parameter)")
            && missing.contains("see `mantra model explain component one_compartment_linear`"),
        "{missing}"
    );

    // An invalid enumeration word.
    let invalid = stderr_of(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "clearance=CL_i",
        "--set",
        "volume=V_i",
        "--set",
        "administration=oral",
    ]);
    assert!(
        invalid.contains("scientific_model.components[id=PK].administration: `oral` is not allowed for `administration` of `one_compartment_linear`; found \"oral\"; allowed: iv_bolus, infusion, extravascular_first_order"),
        "{invalid}"
    );
    let likelihood = stderr_of(&[
        "model",
        "add-endpoint",
        m,
        "DV2",
        "--component",
        "PK",
        "--prediction",
        "central_concentration",
        "--likelihood",
        "combined_normal",
        "--residual",
        "sigma_add=SIGMA_ADD",
    ]);
    assert!(
        likelihood.contains("scientific_model.endpoints[id=DV2].likelihood.sigma_prop: `combined_normal` requires `sigma_prop`"),
        "{likelihood}"
    );

    // An undeclared identifier: refused in an expression, a finding in a slot.
    let undeclared = stderr_of(&[
        "model",
        "set-expression",
        m,
        "CL_i",
        "--expression",
        "CL * exp(ETA_CLX)",
    ]);
    assert!(
        undeclared.contains("column") && undeclared.contains("`ETA_CLX` is not declared"),
        "{undeclared}"
    );
    let slot = edit(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "clearance=CLX_i",
        "--set",
        "volume=V_i",
        "--set",
        "administration=iv_bolus",
        "--dry-run",
    ]);
    let finding = &slot["status"]["missing"][0];
    assert_eq!(finding["code"], "undeclared_individual");
    assert_eq!(
        finding["path"],
        "scientific_model.components[id=PK].clearance"
    );
    assert_eq!(finding["found"], "CLX_i");
    assert_eq!(
        finding["allowed"],
        serde_json::json!(["CL_i", "Ka_i", "V_i"])
    );
    assert_eq!(
        finding["repair"],
        format!(
            "mantra model add-individual {} CLX_i --unit UNIT --expression EXPRESSION",
            shell_word(m)
        )
    );

    // A unit mismatch: the compiler's finding, at the declaration it names, with the operation.
    let unit = edit(&[
        "model",
        "apply",
        m,
        "--dry-run",
        "--op",
        r#"[{"kind": "set_initial", "parameter": "V", "value": 21.0},
            {"kind": "set_parameter", "id": "CL", "unit": "L"}]"#,
    ]);
    let finding = &unit["status"]["invalid"][0];
    assert_eq!(finding["code"], "compiler");
    assert_eq!(
        finding["path"],
        "scientific_model.individual_parameters[id=CL_i]"
    );
    assert_eq!(finding["operation"], 1);
    assert!(finding["message"]
        .as_str()
        .unwrap()
        .contains("declared L^3·T^-1"));
    let refused = stderr_of(&[
        "model",
        "set-parameter",
        m,
        "CL",
        "--unit",
        "L",
        "--require",
        "compiles",
    ]);
    assert!(
        refused.contains("unit check")
            && refused.contains("scientific_model.individual_parameters[id=CL_i]"),
        "{refused}"
    );

    // A mutually inconsistent set.
    let both = stderr_of(&[
        "model",
        "add-effect",
        m,
        "ETA_X",
        "--block",
        "IIV",
        "--variance",
        "0.09",
        "--sd",
        "0.3",
    ]);
    assert!(
        both.contains("both given") && both.contains("allowed: one of --variance, --sd"),
        "{both}"
    );
    let neither = stderr_of(&["model", "add-effect", m, "ETA_X", "--block", "IIV"]);
    assert!(neither.contains("none is assumed"), "{neither}");
    let mapping = stderr_of(&[
        "model",
        "add-structural",
        m,
        "Q",
        "1",
        "--unit",
        "L/h",
        "--individual",
        "Q_i",
        "--mapping",
        "none",
        "--effect",
        "ETA_Q",
        "--block",
        "IIV",
        "--sd",
        "0.3",
    ]);
    assert!(
        mapping.contains("allowed: exponential, additive, proportional"),
        "{mapping}"
    );
    let cell = stderr_of(&[
        "model",
        "set-covariance",
        m,
        "ETA_CL",
        "ETA_V",
        "0.01",
        "--correlation",
        "0.1",
    ]);
    assert!(
        cell.contains("allowed: one of VALUE, --correlation"),
        "{cell}"
    );

    assert_eq!(fs::read(m).unwrap(), before, "no refusal wrote anything");
}

fn sha256(path: &str) -> String {
    mantra_api::bundle::compute_sha256(&fs::read(path).unwrap())
}

/// A path as a repair command names it: bare when every character is shell-safe, else quoted
/// (a Windows path, by its backslashes, is quoted).
fn shell_word(path: &str) -> String {
    if path
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | '+' | ':' | '~'))
    {
        path.to_string()
    } else {
        format!("'{}'", path.replace('\'', "'\\''"))
    }
}

/// A batch is built leaf by leaf without touching the model, previewed, and committed whole;
/// what is committed is what was previewed, and a list that fails writes nothing.
#[test]
fn a_batch_is_previewed_and_committed_whole_or_not_at_all() {
    let dir = scratch("batch");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    let ops = dir.join("ops.json");
    let ops = ops.to_str().unwrap();
    json(&["model", "new", m, "--id", "batched"]);
    let empty = fs::read(m).unwrap();

    let first = edit(&[
        "model",
        "add-structural",
        m,
        "CL",
        "4",
        "--unit",
        "L/h",
        "--individual",
        "CL_i",
        "--mapping",
        "exponential",
        "--effect",
        "ETA_CL",
        "--block",
        "IIV",
        "--sd",
        "0.3",
        "--to-batch",
        ops,
    ]);
    assert_eq!(first["output"], Value::Null);
    assert_eq!(first["batch"]["operations"], 3);
    // A later leaf reads what the batch declared: `CL` exists only in the batch.
    edit(&[
        "model",
        "add-individual",
        m,
        "V_i",
        "--unit",
        "L",
        "--expression",
        "CL * 5",
        "--to-batch",
        ops,
    ]);
    let third = edit(&[
        "model",
        "add-component",
        m,
        "one_compartment_linear",
        "PK",
        "--set",
        "administration=iv_bolus",
        "--set",
        "clearance=CL_i",
        "--set",
        "volume=V_i",
        "--to-batch",
        ops,
    ]);
    assert_eq!(third["batch"]["operations"], 5);
    assert_eq!(
        fs::read(m).unwrap(),
        empty,
        "a batched edit leaves the model alone"
    );
    let at = format!("@{ops}");

    // The preview: nothing written, each operation's effect, the listing before and after.
    let preview = edit(&["model", "apply", m, "--op", &at, "--preview"]);
    assert_eq!(preview["output"], Value::Null);
    assert_eq!(fs::read(m).unwrap(), empty);
    let steps = preview["preview"]["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 5);
    // No random effect is a fixed-effects model, not a missing declaration (issue #389).
    assert_eq!(steps[1]["resolved"], serde_json::json!([]));
    // The wrong unit of `V_i = CL * 5` is the fourth operation's doing.
    assert_eq!(steps[3]["introduced"][0]["code"], "compiler");
    assert_eq!(steps[3]["introduced"][0]["operation"], 3);
    assert_eq!(
        steps[4]["resolved"],
        serde_json::json!(["scientific_model.components"])
    );
    assert!(preview["preview"]["before"]
        .as_str()
        .unwrap()
        .contains("parameters (0)"));
    assert!(preview["preview"]["after"]
        .as_str()
        .unwrap()
        .contains("CL_i = CL * exp(ETA_CL)"));
    let invalid: Vec<&Value> = preview["status"]["invalid"]
        .as_array()
        .unwrap()
        .iter()
        .collect();
    assert_eq!(invalid[0]["operation"], 3);
    assert_eq!(preview["status"]["ready"], false);
    let digest = preview["result_digest"].as_str().unwrap().to_string();

    // `--require compiles` refuses the whole batch and writes nothing.
    let refused = stderr_of(&["model", "apply", m, "--op", &at, "--require", "compiles"]);
    assert!(refused.contains("unit check"), "{refused}");
    assert_eq!(fs::read(m).unwrap(), empty);
    // A digest that is not the preview's refuses the commit.
    let wrong = stderr_of(&[
        "model",
        "apply",
        m,
        "--op",
        &at,
        "--expect-digest",
        &"0".repeat(64),
    ]);
    assert!(
        wrong.contains("not the expected") && wrong.contains(&digest),
        "{wrong}"
    );
    assert_eq!(fs::read(m).unwrap(), empty);

    // The commit under the preview's digest writes exactly the previewed bytes.
    let committed = edit(&["model", "apply", m, "--op", &at, "--expect-digest", &digest]);
    assert_eq!(committed["result_digest"], digest);
    assert_eq!(sha256(m), digest);
    assert_eq!(committed["diff"], preview["diff"]);
    assert_eq!(committed["status"], preview["status"]);
    assert_eq!(
        text(&["model", "show", m]),
        preview["preview"]["after"].as_str().unwrap()
    );
    // The same operations no longer produce those bytes from the changed model.
    let stale = failure(&["model", "apply", m, "--op", &at, "--expect-digest", &digest]);
    assert!(!stale.is_empty());

    // A list whose third operation fails names it and leaves the file byte for byte.
    let before = fs::read(m).unwrap();
    let failing = stderr_of(&[
        "model",
        "apply",
        m,
        "--op",
        r#"[{"kind": "set_initial", "parameter": "CL", "value": 5.0},
            {"kind": "set_parameter", "id": "CL", "unit": "L/h", "value": 6.0},
            {"kind": "remove_parameter", "id": "NOPE"}]"#,
    ]);
    assert!(
        failing.contains("operation 2: remove_parameter")
            && failing.contains("\"id\":\"NOPE\"")
            && failing.contains("nothing was written"),
        "{failing}"
    );
    assert_eq!(fs::read(m).unwrap(), before);
}

/// The review's binding and evaluation sections come from outside the package: nothing is
/// called bound without events, the events' own check decides, and every record state is
/// counted apart.
#[test]
fn the_review_reads_the_data_only_from_events_it_is_given() {
    let covariate_model = "validation/basic/fixtures/simple_covariate.model.json";
    let covariate_events = "validation/basic/fixtures/simple_covariate.events.json";
    let oral_model = "fixtures/one_compartment_oral.model.json";
    let oral_events = "fixtures/one_compartment_oral.events.json";

    let alone = json(&["model", "review", covariate_model]);
    assert_eq!(alone["schema_version"], "mantra.model-review/v1alpha2");
    assert_eq!(
        alone["covariates"][0]["binding"],
        serde_json::json!({"state": "requires_binding"})
    );
    assert!(alone.get("data").is_none());
    assert!(alone["notice"]
        .as_str()
        .unwrap()
        .starts_with("An audit aid"));

    let bound = json(&[
        "model",
        "review",
        covariate_model,
        "--events",
        covariate_events,
        "--evaluate",
    ]);
    assert_eq!(bound["covariates"][0]["binding"]["state"], "declared");
    assert_eq!(bound["data"]["covariate_check"]["state"], "passed");
    assert_eq!(bound["data"]["unit_boundary"]["state"], "passed");
    assert!(!bound["data"]["unit_boundary"]["unverified"]
        .as_array()
        .unwrap()
        .is_empty());
    assert_eq!(bound["data"]["evaluation"]["state"], "evaluated");
    assert_eq!(bound["data"]["evaluation"]["records"], 9);
    assert_eq!(bound["data"]["events_by_kind"]["dose"], 3);

    // Events that do not supply the covariate: refused by name, and nothing is evaluated on a
    // value carried from anywhere else.
    let refused = json(&[
        "model",
        "review",
        covariate_model,
        "--events",
        oral_events,
        "--evaluate",
    ]);
    assert_eq!(refused["covariates"][0]["binding"]["state"], "refused");
    assert_eq!(refused["data"]["covariate_check"]["state"], "refused");
    assert_eq!(refused["data"]["evaluation"]["state"], "refused");
    assert!(refused["data"]["evaluation"]["reason"]
        .as_str()
        .unwrap()
        .contains("WT"));

    // Missing, censored and observed records are three counts, and doses are events, not records.
    let states = json(&[
        "model",
        "review",
        oral_model,
        "--events",
        oral_events,
        "--evaluate",
    ]);
    let by_state = &states["data"]["evaluation"]["records_by_state"];
    assert_eq!(by_state["observed"], 10);
    assert_eq!(by_state["censored"], 1);
    assert_eq!(by_state["missing"], 1);
    assert_eq!(by_state["excluded"], 0);
    assert_eq!(by_state["aggregate"], 0);
    assert_eq!(states["data"]["events_by_kind"]["dose"], 2);
    // The evaluation is this binary's own `simulate` of the same model and events.
    let simulated = json(&["simulate", oral_model, oral_events]);
    assert_eq!(
        states["data"]["evaluation"]["first_records"][0]["prediction"],
        simulated[0]["prediction"]
    );
    assert_eq!(
        states["data"]["evaluation"]["records"],
        simulated.as_array().unwrap().len()
    );

    let text_view = text(&["model", "review", oral_model, "--format", "text"]);
    assert!(
        text_view
            .contains("ETA_KA: variance 0.16 (sd 0.400000); read by individual Ka_i expression"),
        "{text_view}"
    );
    let needs_events = failure(&["model", "review", oral_model, "--evaluate"]);
    assert!(needs_events.contains("--events"), "{needs_events}");
}

/// What a leaf cannot build from its arguments it refuses in its own words: each covariate term
/// states what its kind needs, a random effect is named whole or not at all, and a trajectory's
/// lists are read as what they are.
fn refs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

#[test]
fn a_leaf_refuses_arguments_it_cannot_build_from_by_name() {
    let dir = scratch("refusals");
    let m = dir.join("m.json");
    let m = m.to_str().unwrap();
    json(&["model", "new", m, "--template", "one_compartment_oral"]);
    let term = |rest: &[&str]| -> Vec<String> {
        let mut args = vec!["model", "add-covariate-term", m, "CL_i", "WT"];
        args.extend_from_slice(rest);
        args.push("--dry-run");
        args.into_iter().map(String::from).collect()
    };
    let coefficient = ["--entry", "multiplicative", "--coefficient", "B=0.1:1"];

    let mut logit = vec![
        "--term",
        "linear",
        "--chart",
        "logit:0,200",
        "--reference",
        "70",
    ];
    logit.extend_from_slice(&coefficient);
    let report = edit(&refs(&term(&logit)));
    assert_eq!(
        report["operations"][0]["term"]["chart"],
        serde_json::json!({"kind": "logit", "lower": 0.0, "upper": 200.0})
    );

    let mut polynomial = vec![
        "--term",
        "fractional_polynomial",
        "--powers",
        "-0.5,1",
        "--reference",
        "70",
        "--entry",
        "multiplicative",
        "--coefficient",
        "B1=0.1:1",
        "--coefficient",
        "B2=0.1:1",
    ];
    let report = edit(&refs(&term(&polynomial)));
    assert_eq!(
        report["operations"][0]["term"],
        serde_json::json!({"kind": "fractional_polynomial", "powers": [-0.5, 1.0], "reference": 70.0})
    );
    polynomial.truncate(4);
    polynomial.extend_from_slice(&coefficient);
    let no_reference = failure(&refs(&term(&polynomial)));
    assert!(
        no_reference.contains("a `fractional_polynomial` term states its `--reference` value"),
        "{no_reference}"
    );

    let mut contrasts = vec![
        "--term",
        "treatment_contrasts",
        "--levels",
        "1,2",
        "--reference-level",
        "1",
    ];
    contrasts.extend_from_slice(&coefficient);
    let report = edit(&refs(&term(&contrasts)));
    assert_eq!(
        report["operations"][0]["term"]["kind"],
        "treatment_contrasts"
    );
    assert_eq!(report["operations"][0]["term"]["reference_level"], "1");
    let mut no_level = vec!["--term", "treatment_contrasts", "--levels", "1,2"];
    no_level.extend_from_slice(&coefficient);
    let refused = failure(&refs(&term(&no_level)));
    assert!(
        refused.contains("states its `--reference-level`"),
        "{refused}"
    );

    for (chart, says) in [
        (
            None,
            "a `linear` term states its `--chart` (allowed: identity, log, logit:LOWER,UPPER)",
        ),
        (
            Some("sqrt"),
            "`sqrt` is not a chart (allowed: identity, log, logit:LOWER,UPPER)",
        ),
        (Some("logit:0"), "`logit:0` is not logit:LOWER,UPPER"),
        (Some("logit:a,b"), "`logit:a,b` is not logit:LOWER,UPPER"),
    ] {
        let mut args = vec!["--term", "linear", "--reference", "70"];
        if let Some(chart) = chart {
            args.extend_from_slice(&["--chart", chart]);
        }
        args.extend_from_slice(&coefficient);
        let refused = failure(&refs(&term(&args)));
        assert!(refused.contains(says), "{chart:?}: {refused}");
    }

    // A random effect is `--effect` and `--block` together, and a spread belongs to one.
    let structural = |rest: &[&str]| -> String {
        let mut args = vec![
            "model",
            "add-structural",
            m,
            "Q",
            "2",
            "--unit",
            "L/h",
            "--individual",
            "Q_i",
            "--mapping",
            "exponential",
        ];
        args.extend_from_slice(rest);
        failure(&args)
    };
    let half = structural(&["--effect", "ETA_Q", "--variance", "0.1"]);
    assert!(
        half.contains("`--effect ID` and `--block BLOCK` together"),
        "{half}"
    );
    let orphan = structural(&["--sd", "0.3"]);
    assert!(
        orphan.contains("no `--effect ID --block BLOCK` names one"),
        "{orphan}"
    );

    // A batch written against an earlier model is refused once the model has moved under it.
    let batch = dir.join("batch.json");
    let batch = batch.to_str().unwrap();
    let parameter = ["model", "add-parameter", m, "Q", "2", "--unit", "L/h"];
    let mut to_batch = parameter.to_vec();
    to_batch.extend_from_slice(&["--to-batch", batch]);
    json(&to_batch);
    json(&parameter);
    let stale = failure(&[
        "model",
        "add-parameter",
        m,
        "Q2",
        "2",
        "--unit",
        "L/h",
        "--to-batch",
        batch,
    ]);
    assert!(stale.contains("no longer applies to"), "{stale}");
    assert!(stale.contains(batch), "{stale}");

    // A trajectory's lists.
    let t = dir.join("t.json");
    fs::copy(
        root().join("validation/frem/longitudinal/fixtures/weight_pk/pk_interpolated.model.json"),
        &t,
    )
    .unwrap();
    let t = t.to_str().unwrap();
    let trajectory = |form: &[&str], effect: &str, window: &str, origin: &str| -> String {
        let mut args = vec![
            "model",
            "add-trajectory",
            t,
            "BW",
            "BW_i",
            "--unit",
            "kg",
            "--clock",
            "time(h)",
            "--parameter",
            "BW0=3.2:kg",
            "--parameter",
            "BWSLOPE=0.001:kg/h:real",
            "--error",
            "SIGMA_BW=0.1:kg",
            "--dry-run",
        ];
        args.extend_from_slice(form);
        args.extend_from_slice(&["--random-effect", effect, "--window", window]);
        args.extend_from_slice(&["--time-origin", origin]);
        failure(&args)
    };
    let linear = ["--form", "linear"];
    let good = "BW0=ETA_BW0:0.01";
    for (refused, says) in [
        (
            trajectory(&["--form", "rcs"], good, "0,672", "0"),
            "`--form rcs` needs `--knots`",
        ),
        (
            trajectory(
                &["--form", "linear", "--knots", "0,1,2"],
                good,
                "0,672",
                "0",
            ),
            "`--knots` belongs to `--form rcs`",
        ),
        (
            trajectory(&["--form", "rcs", "--knots", "0,x"], good, "0,672", "0"),
            "--knots `0,x` is a comma-separated list of numbers",
        ),
        (
            trajectory(&linear, "BW0", "0,672", "0"),
            "`BW0` is not PARAMETER=EFFECT:VARIANCE",
        ),
        (
            trajectory(&linear, "BW0=ETA:x", "0,672", "0"),
            "`BW0=ETA:x` is not PARAMETER=EFFECT",
        ),
        (
            trajectory(&linear, "BW0=ETA:0.1:squared", "0,672", "0"),
            "the entry is `multiplicative` or `additive`",
        ),
        (
            trajectory(&linear, good, "0", "0"),
            "`--window` is START,END",
        ),
        (
            trajectory(&linear, good, "0,672", "birth"),
            "`--time-origin` is a time or `state_start`",
        ),
    ] {
        assert!(refused.contains(says), "{says}: {refused}");
    }
}

/// A draft that does not compile is still reviewed against events: its covariates are read from
/// the events' declarations, a series and a time-invariant covariate named apart, and the plan's
/// own checks say they are unavailable rather than passing.
#[test]
fn a_draft_is_reviewed_against_events_without_its_plan() {
    let dir = scratch("review-draft");
    let m = dir.join("m.json");
    fs::copy(
        root().join("validation/basic/fixtures/simple_covariate.model.json"),
        &m,
    )
    .unwrap();
    let m = m.to_str().unwrap();
    let removed = edit(&["model", "remove-endpoint", m, "DV"]);
    assert_eq!(removed["status"]["ready"], false);
    let events = "validation/basic/fixtures/simple_covariate.events.json";
    let draft = json(&["model", "review", m, "--events", events]);
    assert_eq!(draft["status"]["ready"], false);
    assert_eq!(draft["covariates"][0]["binding"]["state"], "declared");
    assert_eq!(draft["data"]["plan"]["state"], "unavailable");
    assert!(draft["data"].get("covariate_check").is_none());
    assert!(draft["data"].get("evaluation").is_none());
    let text_view = text(&["model", "review", m, "--events", events, "--format", "text"]);
    assert!(
        text_view.contains("declared by the events ("),
        "{text_view}"
    );
    assert!(
        text_view.contains("\"state\": \"unavailable\""),
        "{text_view}"
    );
    assert!(
        text_view.contains("population parameters (stored values)"),
        "{text_view}"
    );
}

/// A preview's ranges are per endpoint in its own unit and its sample rows name their endpoint;
/// a requirement exits 1 with the report still written and the unmet requirement named, and the
/// two previews the review refuses (FREM, a population mixture) stay refused (issue #407).
#[test]
fn a_preview_is_split_by_endpoint_and_a_requirement_exits_one_with_the_report_written() {
    let model = "examples/models/friberg-myelosuppression/model.json";
    let events = "examples/models/friberg-myelosuppression/events.json";
    let report = json(&[
        "model",
        "review",
        model,
        "--events",
        events,
        "--evaluate",
        "--require",
        "evaluated",
    ]);
    let ranges = report["data"]["evaluation"]["prediction_ranges"]
        .as_array()
        .unwrap();
    let by_endpoint: Vec<(&str, &str)> = ranges
        .iter()
        .map(|r| (r["endpoint"].as_str().unwrap(), r["unit"].as_str().unwrap()))
        .collect();
    assert_eq!(by_endpoint, [("CONC", "mg/L"), ("NEUTROPHILS", "10*9/L")]);
    let total: u64 = ranges.iter().map(|r| r["records"].as_u64().unwrap()).sum();
    assert_eq!(
        total,
        report["data"]["evaluation"]["records"].as_u64().unwrap()
    );
    assert!(report["data"]["evaluation"]["first_records"]
        .as_array()
        .unwrap()
        .iter()
        .all(|r| r["endpoint"].is_string()));
    assert!(report["data"]["evaluation"]["what"]
        .as_str()
        .unwrap()
        .contains("never a likelihood"));

    for (slug, refusal) in [
        ("frem-covariates", "FREM"),
        ("population-mixture", "mixture"),
    ] {
        let model = format!("examples/models/{slug}/model.json");
        let events = format!("examples/models/{slug}/events.json");
        // By default a refused preview is reported and the command succeeds.
        let report = json(&["model", "review", &model, "--events", &events, "--evaluate"]);
        let evaluation = &report["data"]["evaluation"];
        assert_eq!(evaluation["state"], "refused", "{slug}");
        assert!(
            evaluation["reason"].as_str().unwrap().contains(refusal),
            "{slug}: {evaluation}"
        );
        // Required, it exits 1, names the requirement, and still writes the same report.
        let output = mantra(&[
            "model",
            "review",
            &model,
            "--events",
            &events,
            "--evaluate",
            "--require",
            "evaluated",
        ]);
        assert!(!output.status.success(), "{slug}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("review requirement not met: evaluated: the preview was refused"),
            "{stderr}"
        );
        let written: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(written, report, "{slug}");
    }

    // `interpreted` is unmet where a field is shown as declared, and says how many.
    let output = mantra(&[
        "model",
        "review",
        "examples/models/hmm-fev1-pro-bivariate/model.json",
        "--require",
        "interpreted",
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("interpreted: 1 of"), "{stderr}");
    assert!(serde_json::from_slice::<Value>(&output.stdout).is_ok());
    // A model every field of which is restated meets it.
    json(&[
        "model",
        "review",
        "fixtures/one_compartment_oral.model.json",
        "--require",
        "interpreted",
    ]);
    // Without --evaluate, `evaluated` is unmet by name.
    let stderr = failure(&[
        "model",
        "review",
        "fixtures/one_compartment_oral.model.json",
        "--require",
        "evaluated",
    ]);
    assert!(stderr.contains("no preview was run"), "{stderr}");
}

/// Every example the library declares (its `example.toml`'s top-level `model` and `events`) is
/// reviewed against its events with the preview: each preview runs or is refused by name (only
/// the FREM and population-mixture examples are), and every range names an endpoint of the
/// model with that endpoint's own unit (issue #407).
#[test]
fn every_example_is_reviewed_against_its_events_with_the_preview() {
    let library = root().join("examples/models");
    let mut refused = Vec::new();
    let mut reviewed = 0;
    for entry in fs::read_dir(&library).unwrap() {
        let dir = entry.unwrap().path();
        let Ok(toml) = fs::read_to_string(dir.join("example.toml")) else {
            continue;
        };
        let value = |key: &str| -> Option<String> {
            toml.lines()
                .take_while(|line| !line.trim_start().starts_with('['))
                .find_map(|line| {
                    let (k, v) = line.split_once('=')?;
                    (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
                })
        };
        let model = dir.join(value("model").unwrap());
        let events = dir.join(value("events").unwrap());
        let (model, events) = (model.to_str().unwrap(), events.to_str().unwrap());
        let report = json(&["model", "review", model, "--events", events, "--evaluate"]);
        let package: Value = serde_json::from_slice(&fs::read(model).unwrap()).unwrap();
        let units: std::collections::BTreeMap<&str, Option<&str>> = package["scientific_model"]
            ["endpoints"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e["id"].as_str().unwrap(), e["unit"]["symbol"].as_str()))
            .collect();
        let evaluation = &report["data"]["evaluation"];
        match evaluation["state"].as_str() {
            Some("evaluated") => {
                for range in evaluation["prediction_ranges"].as_array().unwrap() {
                    let endpoint = range["endpoint"].as_str().unwrap();
                    assert_eq!(
                        range["unit"].as_str(),
                        *units
                            .get(endpoint)
                            .unwrap_or_else(|| panic!("{model}: {endpoint}")),
                        "{model}"
                    );
                }
            }
            Some("refused") => {
                refused.push(dir.file_name().unwrap().to_string_lossy().into_owned())
            }
            other => panic!("{model}: {other:?}"),
        }
        reviewed += 1;
    }
    refused.sort();
    assert_eq!(refused, ["frem-covariates", "population-mixture"]);
    assert!(reviewed > 2);
}
