//! Issue #503: extensions of the `.mantra` language through the binary. The three that come with
//! MANTRA against packages written without them, and what a project's own module may and may not do.
#![cfg(feature = "model-text")]

use mantra_api::bundle::compute_sha256;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const WORKED: &str = "validation/model_text/extensions";
const MACROS: &str = "validation/model_macros/fixtures";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command.current_dir(root()).args(args).output().unwrap()
}

fn dsl(args: &[&str]) -> Output {
    mantra(&[&["dsl"], args].concat())
}

fn err(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The standard output of a command that must succeed.
fn good(args: &[&str]) -> String {
    let output = dsl(args);
    assert!(output.status.success(), "{args:?}: {}", err(&output));
    String::from_utf8(output.stdout).unwrap()
}

/// What a command that must fail says.
fn refused(args: &[&str]) -> String {
    let output = dsl(args);
    assert!(!output.status.success(), "{args:?} succeeded");
    String::from_utf8_lossy(&output.stdout).into_owned() + &err(&output)
}

/// A directory of one test, removed with it.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("mantra-ext-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("modules")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }

    fn write(&self, name: &str, text: &str) -> String {
        fs::write(self.0.join(name), text).unwrap();
        self.path(name)
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn digest(package: &[u8]) -> String {
    let loaded = mantra_api::model::load_model_package(package).unwrap();
    loaded.package.canonical_digest().unwrap()
}

fn built(document: &str, flags: &[&str]) -> String {
    digest(good(&[&["build", document], flags].concat()).as_bytes())
}

/// The worked documents, each with the committed package it must be.
fn worked() -> Vec<(PathBuf, String)> {
    [
        "friberg-myelosuppression",
        "hmm-fev1-pro-bivariate",
        "irt-mixed-item-3pl",
    ]
    .iter()
    .map(|name| {
        let model = root().join("examples/models").join(name).join("model.json");
        let document = Path::new(WORKED).join(format!("{name}.mantra"));
        (document, digest(&fs::read(model).unwrap()))
    })
    .collect()
}

#[test]
fn each_worked_document_is_the_committed_package_and_so_is_its_core() {
    let dir = Dir::new("worked");
    for (i, (document, package)) in worked().into_iter().enumerate() {
        let document = document.display().to_string();
        assert_eq!(built(&document, &[]), package, "{document}");
        assert_eq!(good(&["fmt", "--check", &document]), "", "{document}");
        // The core rows stand without the extensions, for a reader who has none.
        let core = dir.path(&format!("{i}.mantra"));
        good(&["expand", &document, "-o", &core]);
        assert_eq!(built(&core, &[]), package, "{core}");
        assert_eq!(good(&["expand", &core]), fs::read_to_string(&core).unwrap());
        let parsed = mantra_model_text::analyze(&fs::read_to_string(&core).unwrap(), 1);
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
    }
}

#[test]
fn a_finding_in_a_generated_row_is_at_the_cell_it_came_from() {
    let dir = Dir::new("places");
    let text = |name: &str| fs::read_to_string(root().join(WORKED).join(name)).unwrap();
    let found = |document: &str| -> Vec<(String, u64, String)> {
        let output = dsl(&["check", document, "--format", "json"]);
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        let all = report["diagnostics"].as_array().unwrap().iter();
        all.filter(|d| d["severity"] == "error")
            .map(|d| {
                let message = d["message"].as_str().unwrap().to_string();
                let line = d["place"]["start"]["line"].as_u64();
                let line = line.or(d["start"]["line"].as_u64()).expect("a line");
                (d["code"].as_str().unwrap().into(), line, message)
            })
            .collect()
    };
    let line_of =
        |text: &str, part: &str| text.lines().position(|l| l.contains(part)).unwrap() as u64 + 1;
    // A name nothing declares, in a cell.
    let hmm = text("hmm-fev1-pro-bivariate.mantra");
    let cell = hmm
        .lines()
        .find(|l| l.contains("remission,    prediction"))
        .unwrap();
    let wrong = hmm.replacen(cell, &cell.replace("SIG_", "NO_"), 1);
    assert_ne!(wrong, hmm);
    let errors = found(&dir.write("cell.mantra", &wrong));
    assert!(!errors.is_empty());
    assert!(
        errors
            .iter()
            .any(|(code, line, message)| code == "undeclared_name"
                && *line == line_of(&wrong, "remission,    prediction")
                && message.contains("mantra.hmm")),
        "{errors:?}"
    );
    // A bound of the registration, before the module is asked.
    let friberg = text("friberg-myelosuppression.mantra");
    let none = friberg.replace("Compartments = 3", "Compartments = 0");
    let errors = found(&dir.write("count.mantra", &none));
    let at = line_of(&none, "Compartments = 0");
    assert!(
        errors
            .iter()
            .any(|(_, line, m)| *line == at && m.contains("below 1")),
        "{errors:?}"
    );
    // A second owner of the destination's equation.
    let twice = friberg.replacen("    d(PROL)/dt", "    d(CIRC)/dt = 0\n    d(PROL)/dt", 1);
    assert_ne!(twice, friberg);
    let errors = found(&dir.write("twice.mantra", &twice));
    assert!(
        errors.iter().any(|(_, _, m)| m.contains("CIRC")),
        "{errors:?}"
    );
}

#[test]
fn a_comment_moves_the_source_and_not_the_science() {
    let dir = Dir::new("comment");
    let (document, package) = worked().remove(0);
    let text = fs::read_to_string(root().join(document)).unwrap();
    let noted = dir.write("noted.mantra", &format!("# looked at again\n{text}"));
    assert_eq!(built(&noted, &[]), package);
}

const LAB: &str = r#"
api_version = 1
extension = {
  id = "lab.exponential", version = "2.1.0",
  description = "An individual parameter with one normal effect on its log",
  declarations = { {
    id = "lognormal", description = "P = TV * exp(E)",
    heading = "Lognormal parameter {name}", within = "Individual parameters",
    rows = {
      { name = "Typical", key = "typical", type = "expression" },
      { name = "Effect", key = "effect", type = "name" },
      { name = "Unit", key = "unit", type = "unit" },
    },
    writes = { "CL_i", "V_i" },
  } },
}
function expand(out, call)
  local value = call.rows.typical * ("exp(" .. call.rows.effect .. ")")
  out:row(call.names.name, value .. " [" .. call.rows.unit .. "]", "typical")
end
"#;

/// The bolus example with its clearance written in the lab's own way.
fn lab_document() -> String {
    let text = good(&[
        "export",
        "examples/models/one-compartment-iv-bolus/model.json",
    ]);
    let row = text
        .lines()
        .find(|l| l.trim_start().starts_with("CL_i"))
        .unwrap();
    let call = "    Lognormal parameter CL_i\n        Typical = CL\n        Effect = ETA_CL\n        Unit = L/h";
    let others: Vec<&str> = text.lines().filter(|l| *l != row).collect();
    let others = others.join("\n") + "\n";
    let section = "Individual parameters\n";
    assert!(
        others.contains(section) && row.contains("exp(ETA_CL)"),
        "{row}"
    );
    let before = others.replacen(section, &format!("{section}{call}\n"), 1);
    format!("Use DSL extension lab.exponential\n\n{before}")
}

#[test]
fn a_projects_module_runs_only_on_trust_and_only_as_it_was_locked() {
    let dir = Dir::new("project");
    let original = fs::read(root().join("examples/models/one-compartment-iv-bolus/model.json"));
    let original = digest(&original.unwrap());
    let document = dir.write("one.mantra", &lab_document());
    let trust = "--trust-project";
    let says = |args: &[&str], words: &str| {
        let said = refused(args);
        assert!(said.contains(words), "{args:?}: {said}");
    };
    says(&["check", &document], "no mantra.lua");
    dir.write("modules/lab.lua", LAB);
    let listed = "return { language = \"1\", extensions = { \"mantra.transit\", { path = \"modules/lab.lua\" } } }\n";
    dir.write("mantra.lua", listed);
    let place = dir.0.display().to_string();
    says(&["check", &document, trust], "mantra dsl lock");
    says(&["lock", &place], "--trust-project");
    good(&["lock", &place, trust]);
    let lock = dir.read("mantra.lock");
    for id in [
        "mantra.transit",
        "mantra.hmm",
        "mantra.irt",
        "lab.exponential",
    ] {
        assert!(lock.contains(&format!("\"{id}\"")), "{lock}");
    }
    // Locked, and still nothing of the project runs unasked.
    says(&["check", &document], "--trust-project");
    says(&["build", &document], "--trust-project");
    good(&["check", &document, trust]);
    assert_eq!(built(&document, &[trust]), original);
    // Laid out the same whether or not the heading's place is known.
    let laid = good(&["fmt", &document, trust]);
    assert!(
        laid.contains(
            "    Lognormal parameter CL_i\n        Typical = CL\n        Effect  = ETA_CL\n"
        ),
        "{laid}"
    );
    // The build says what wrote it, and has the document a colleague can read.
    let out = dir.path("out");
    good(&["build", &document, trust, "--out-dir", &out]);
    let manifest: Value = serde_json::from_str(&dir.read("out/manifest.json")).unwrap();
    let used = manifest["extensions"].as_array().unwrap();
    assert_eq!(used.len(), 1);
    assert_eq!(used[0]["id"], "lab.exponential");
    assert_eq!(used[0]["sha256"], compute_sha256(LAB.as_bytes()));
    assert_eq!(built(&dir.path("out/expanded.mantra"), &[]), original);
    // What changed since the lock is refused, and only a new lock takes it.
    dir.write("modules/lab.lua", &format!("{LAB}-- edited\n"));
    says(
        &["build", &document, trust],
        "is not the file mantra.lock pins",
    );
    good(&["lock", &place, trust]);
    assert_eq!(built(&document, &[trust]), original);
    dir.write("mantra.lua", &format!("-- edited\n{listed}"));
    says(&["build", &document, trust], "mantra.lua");
    // A lock holds what comes with MANTRA too.
    good(&["lock", &place, trust]);
    let worked = worked().remove(0).0;
    let friberg = fs::read_to_string(root().join(worked)).unwrap();
    let friberg = dir.write("friberg.mantra", &friberg);
    good(&["check", &friberg]);
    let mut lock: Value = serde_json::from_str(&dir.read("mantra.lock")).unwrap();
    lock["modules"][0]["sha256"] = "0".repeat(64).into();
    dir.write("mantra.lock", &lock.to_string());
    says(&["check", &friberg], "does not pin");
    // Nor is a lock of another format read, nor a module that is not the version it says.
    good(&["lock", &place, trust]);
    let written: Value = serde_json::from_str(&dir.read("mantra.lock")).unwrap();
    let changed = |change: &dyn Fn(&mut Value), words: &str| {
        let mut lock = written.clone();
        change(&mut lock);
        dir.write("mantra.lock", &lock.to_string());
        says(&["check", &document, trust], words);
    };
    changed(&|l| l["schema_version"] = "v0".into(), "is `v0`");
    let lab = |lock: &mut Value, key: &str, value: &str| {
        let all = lock["modules"].as_array_mut().unwrap();
        let lab = all.iter_mut().find(|m| m["id"] == "lab.exponential");
        lab.unwrap()[key] = value.into();
    };
    changed(&|l| lab(l, "version", "9.9.9"), "it says it is");
    changed(&|l| lab(l, "path", "../lab.lua"), "no path inside");
    changed(&|l| lab(l, "id", "lab.other"), "no module of that id");
    dir.write("mantra.lock", "{");
    says(&["check", &document, trust], "is no lock");
}

#[test]
fn a_module_writes_what_it_registered_and_takes_no_heading_of_another() {
    let dir = Dir::new("held");
    let document = dir.write("one.mantra", &lab_document());
    let place = dir.0.display().to_string();
    let lock = |module: &str| {
        dir.write("modules/lab.lua", module);
        dir.write(
            "mantra.lua",
            "return { language = \"1\", extensions = { { path = \"modules/lab.lua\" } } }",
        );
        dsl(&["lock", &place, "--trust-project"])
    };
    let with = |body: &str| {
        let (head, _) = LAB.split_once("function expand").unwrap();
        let output = lock(&format!("{head}function expand(out, call) {body} end"));
        assert!(output.status.success(), "{}", err(&output));
        refused(&["check", &document, "--trust-project"])
    };
    for (body, words) in [
        ("out:row('KA_i', 1)", "did not register"),
        ("out:section('Outputs')", "begins a section"),
        ("out:line('CL_i = 1\\nKA_i = 2')", "one line"),
        ("error('no such clearance')", "no such clearance"),
        ("while true do end", "instruction budget"),
        ("out:row('CL_i', io.open('/etc/hosts'))", "io"),
    ] {
        let said = with(body);
        assert!(
            said.contains(words) && said.contains("lab.exponential"),
            "{body}: {said}"
        );
    }
    let stolen = lock(&LAB.replace("Lognormal parameter {name}", "Transit {name}"));
    assert!(
        err(&stolen).contains("cannot stand beside"),
        "{}",
        err(&stolen)
    );
    let stolen = lock(&LAB.replace("Lognormal parameter {name}", "Parameter block {name}"));
    assert!(stolen.status.success(), "{}", err(&stolen));
    let stolen = lock(&LAB.replace("Lognormal parameter {name}", "Observe {name}"));
    assert!(err(&stolen).contains("own heading"), "{}", err(&stolen));
}

/// The macro fixture's base as a document, its calls written as rows. The base has a mammillary
/// component with no compartment but the central one, which compiles only once it is expanded.
const MIXED: &str = "\
Model mixed-absorption-two-compartment
    Requires = iiv.lognormal

Structural parameters
    CL = 1.4 [L/h] positive
    V  = 12  [L]   positive

Residual parameters
    SIGMA_ADD  = 0.05 [mg/L] nonnegative
    SIGMA_PROP = 0.1  [1]    nonnegative

Subject variability IIV
    Structure = dense
    variance ETA_CL          = 0.09
    variance ETA_V           = 0.06
    covariance ETA_CL, ETA_V = 0.01

Individual parameters
    CL_i = CL * exp(ETA_CL) [L/h]
    V_i  = V * exp(ETA_V) [L]

Component PK
    Type = mammillary linear
    Dosing = IV bolus
    Peripheral = none
    Central clearance = CL_i
    Central volume = V_i

Observe DV from PK
    Prediction = central concentration
    Likelihood = combined normal
    sigma_add = SIGMA_ADD
    sigma_prop = SIGMA_PROP

Expand model mixed
    Base = mixed-absorption-two-compartment

    Call k0ka as ABS
        Changes           = PK, IIV
        component         = PK
        block             = IIV
        fraction          = 0.65 [1]
        duration          = 2.5 [h]
        rate              = 0.45 [1/h]
        lag               = 0.6 [h]
        duration_variance = 0.04 [1]
        rate_variance     = 0.05 [1]

    Call peripheral as P1
        Changes   = PK
        clearance = 0.9 [L/h]
        volume    = 20 [L]

Build mixed
    Expand model = mixed
";

#[test]
fn calls_in_a_document_are_the_model_sources_calls() {
    let dir = Dir::new("calls");
    for module in ["k0ka", "peripheral"] {
        let text = fs::read_to_string(root().join(MACROS).join(format!("modules/{module}.lua")));
        dir.write(&format!("modules/{module}.lua"), &text.unwrap());
    }
    dir.write(
        "mantra.lua",
        "return { language = \"1\", model_macros = { { path = \"modules/k0ka.lua\" }, { path = \"modules/peripheral.lua\" } } }",
    );
    let trust = "--trust-project";
    good(&["lock", &dir.0.display().to_string(), trust]);
    let document = dir.write("mixed.mantra", MIXED);
    let direct = dir.path("direct.json");
    let source = format!("{MACROS}/mixed_absorption.source.json");
    let output = mantra(&["model", "expand", &source, "--output", &direct]);
    assert!(output.status.success(), "{}", err(&output));
    let direct = digest(&fs::read(&direct).unwrap());
    assert_eq!(built(&document, &["--build", "mixed", trust]), direct);
    // No reading of the document runs a macro, and the model alone is the draft it was.
    let said = good(&["check", &document]);
    assert!(said.contains("only when it is expanded"), "{said}");
    let said = refused(&["build", &document, "--build", "base", trust]);
    assert!(said.contains("peripheral"), "{said}");
    assert!(good(&["expand", &document]).contains("    Call k0ka as ABS\n"));
    assert_eq!(good(&["fmt", "--check", &document]), "");
    let said = refused(&["build", &document, "--build", "mixed"]);
    assert!(said.contains("--trust-project"), "{said}");
    // A wrong argument is the module's own refusal.
    let wrong = MIXED.replace("volume    = 20 [L]", "volume    = 20 [mg]");
    let wrong = dir.write("wrong.mantra", &wrong);
    let said = refused(&["build", &wrong, "--build", "mixed", trust]);
    assert!(said.contains("never converted"), "{said}");
}

#[test]
fn neither_kind_of_module_stands_for_the_other() {
    let dir = Dir::new("kinds");
    dir.write("modules/lab.lua", LAB);
    let k0ka = fs::read_to_string(root().join(MACROS).join("modules/k0ka.lua")).unwrap();
    dir.write("modules/k0ka.lua", &k0ka);
    let place = dir.0.display().to_string();
    let trust = "--trust-project";
    let configure = |extension: &str, package_macro: &str| {
        dir.write(
            "mantra.lua",
            &format!(
                "return {{ language = \"1\", extensions = {{ {{ path = \"modules/{extension}.lua\" }} }}, \
                 model_macros = {{ {{ path = \"modules/{package_macro}.lua\" }} }} }}"
            ),
        );
    };
    configure("k0ka", "lab");
    let said = refused(&["lock", &place, trust]);
    assert!(said.contains("is a package macro"), "{said}");
    configure("lab", "lab");
    let said = refused(&["lock", &place, trust]);
    assert!(said.contains("is a language extension"), "{said}");
    configure("lab", "k0ka");
    good(&["lock", &place, trust]);
    let used = lab_document().replace("lab.exponential", "k0ka");
    let said = refused(&["check", &dir.write("used.mantra", &used), trust]);
    assert!(said.contains("it is a package macro"), "{said}");
    assert!(said.contains("used.mantra:1:"), "{said}");
    let called = MIXED.replace("Call k0ka as", "Call lab.exponential as");
    let called = dir.write("called.mantra", &called);
    let said = refused(&["build", &called, "--build", "mixed", trust]);
    assert!(said.contains("it is a language extension"), "{said}");
    // The list a compiled model carries activates nothing.
    let capable = lab_document().replace("Use DSL extension lab.exponential\n\n", "");
    let said = refused(&["check", &dir.write("unnamed.mantra", &capable), trust]);
    assert!(!said.contains("lab.exponential"), "{said}");
}

#[test]
fn an_expansion_reports_what_wrote_it() {
    let dir = Dir::new("report");
    let document = worked().remove(0).0.display().to_string();
    let (core, report) = (dir.path("core.mantra"), dir.path("report.json"));
    good(&["expand", &document, "-o", &core, "--report", &report]);
    let record: Value = serde_json::from_str(&dir.read("report.json")).unwrap();
    assert_eq!(
        record["expanded_sha256"],
        compute_sha256(dir.read("core.mantra").as_bytes())
    );
    assert_eq!(record["modules"][0]["id"], "mantra.transit");
    let call = &record["calls"][0];
    assert_eq!(call["arguments"]["rows"]["compartments"], 3);
    assert_eq!(call["rows"].as_array().unwrap().len(), 10);
    let said = refused(&["expand", &document, "-o", &core]);
    assert!(said.contains("--overwrite"), "{said}");
    let source = good(&["extensions", "--source", "mantra.transit"]);
    assert_eq!(
        compute_sha256(source.as_bytes()),
        record["modules"][0]["sha256"]
    );
    assert!(good(&["extensions"]).contains("Transit PREFIX from SOURCE to DESTINATION"));
}
