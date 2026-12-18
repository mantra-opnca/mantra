//! The covariate-analysis starter plotsets (issue #380): a FREM analysis and a covariate search
//! with its base and refitted models, recorded in one project, each starter written, rendered and
//! held to its inputs; a plot the inputs cannot supply named in `omitted`; named checks; and the
//! refusals of a request that does not fit its source.

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const BASE: &str = "validation/frem/fixtures/base.model.json";
const EVENTS: &str = "validation/covariate_plotset/fixtures/population.events.json";
const FIXTURES: &str = "validation/covariate_plotset/fixtures";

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

fn run(args: &[&str]) -> Vec<u8> {
    let output = mantra(args);
    assert!(
        output.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn json_of(args: &[&str]) -> Value {
    serde_json::from_slice(&run(args)).unwrap()
}

/// `project show`'s manifest, from its `mantra.project-show/v1alpha1` document (issue #430).
fn manifest(args: &[&str]) -> Value {
    let shown = json_of(args);
    assert_eq!(shown["schema_version"], "mantra.project-show/v1alpha1");
    assert!(shown["payloads"].is_null(), "no --payloads, no payloads");
    shown["manifest"].clone()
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

fn s(path: &Path) -> String {
    path.display().to_string()
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn write(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

/// Every run of the two analyses as bundles under a scratch directory, recorded in a project.
fn analyses() -> (PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("mantra-covariate-plotset-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let at = |name: &str| s(&dir.join(name));

    // FREM: constructed, fitted, drawn and reported, with and without what the ridges need.
    run(&[
        "frem",
        "construct",
        BASE,
        EVENTS,
        "--request",
        &fixture("frem-construction-request.json"),
        "--package",
        &at("frem.model.json"),
    ]);
    run(&[
        "fit",
        &at("frem.model.json"),
        EVENTS,
        "--bundle",
        &at("frem-fit"),
    ]);
    fs::copy(
        dir.join("frem-fit/estimates.json"),
        dir.join("frem.fit.json"),
    )
    .unwrap();
    run(&[
        "uncertainty",
        &at("frem.model.json"),
        EVENTS,
        "--fit-result",
        &at("frem.fit.json"),
        "--draws",
        "40",
        "--output",
        &at("frem.uncertainty.json"),
    ]);
    let mut plain = read(&root().join(fixture("frem-report-request.json")));
    plain.as_object_mut().unwrap().remove("retain_draws");
    plain.as_object_mut().unwrap().remove("joint_covariance");
    write(&dir.join("plain.json"), &plain);
    for (request, bundle) in [
        (fixture("frem-report-request.json"), "frem-report"),
        (at("plain.json"), "frem-report-plain"),
    ] {
        run(&[
            "frem",
            "report",
            &at("frem.model.json"),
            EVENTS,
            "--fit-result",
            &at("frem.fit.json"),
            "--uncertainty",
            &at("frem.uncertainty.json"),
            "--request",
            &request,
            "--bundle",
            &at(bundle),
        ]);
    }

    // The search: base fit, COSSAC, its selected structure written and refitted, both simulated.
    run(&["fit", BASE, EVENTS, "--bundle", &at("base")]);
    let estimates = at("base/estimates.json");
    run(&[
        "search-covariates",
        BASE,
        EVENTS,
        "--fit-result",
        &estimates,
        "--request",
        &fixture("covariate-search-request.json"),
        "--bundle",
        &at("search"),
    ]);
    let search = read(&dir.join("search/covariate-search.json"));
    assert_eq!(
        search["selected_groups"],
        json!(["CL_i~WT", "V_i~WT", "CL_i~SEX"])
    );
    fs::copy(root().join(BASE), dir.join("selected.model.json")).unwrap();
    for (parameter, name) in [("CL_i", "THETA_CL_WT=0:1"), ("V_i", "THETA_V_WT=0:1")] {
        run(&[
            "model",
            "add-covariate-term",
            &at("selected.model.json"),
            parameter,
            "WT",
            "--term",
            "linear",
            "--entry",
            "multiplicative",
            "--chart",
            "log",
            "--reference",
            "70",
            "--coefficient",
            name,
        ]);
    }
    run(&[
        "model",
        "add-covariate-term",
        &at("selected.model.json"),
        "CL_i",
        "SEX",
        "--term",
        "treatment_contrasts",
        "--entry",
        "multiplicative",
        "--levels",
        "F,M",
        "--reference-level",
        "F",
        "--coefficient",
        "THETA_CL_SEX_M=0:1",
    ]);
    run(&[
        "fit",
        &at("selected.model.json"),
        EVENTS,
        "--bundle",
        &at("refit"),
    ]);
    for fit in ["base", "refit"] {
        run(&[
            "simulate",
            &at(&format!("{fit}/model/package.json")),
            EVENTS,
            "--fit",
            &at(fit),
            "--replicates",
            "20",
            "--seed",
            "380",
            "--bundle",
            &at(&format!("{fit}-sim")),
        ]);
    }
    // The interval-only source.
    let postre = [
        BASE,
        EVENTS,
        "--fit-result",
        &estimates,
        "--request",
        &fixture("postre-request.json"),
    ];
    let mut bank = vec!["postre", "bank"];
    bank.extend(postre);
    let bank_path = at("bank.json");
    bank.extend(["--output", &bank_path]);
    run(&bank);
    let mut full = vec!["postre", "full-model"];
    full.extend(postre);
    let full_bundle = at("full-model");
    full.extend(["--bank", &bank_path, "--bundle", &full_bundle]);
    run(&full);

    let project = at("project");
    run(&["project", "init", &project, "--name", "covariates"]);
    for name in [
        "frem-report",
        "frem-report-plain",
        "frem-fit",
        "base",
        "search",
        "refit",
        "base-sim",
        "refit-sim",
        "full-model",
    ] {
        run(&[
            "project",
            "record-attempt",
            "--project",
            &project,
            "--bundle",
            &at(name),
            "--name",
            name,
        ]);
    }
    (dir, project)
}

/// A starter written to a file, recorded under `name` and rendered: `(plotset, rendering)`.
fn rendered(dir: &Path, project: &str, name: &str, arguments: &[&str]) -> (Value, Value) {
    let path = s(&dir.join(format!("{name}.plotset.json")));
    let mut starter = vec![
        "project",
        "starter-plotset",
        "--project",
        project,
        "--plotset-name",
        name,
        "--output",
        &path,
    ];
    starter.extend(arguments);
    run(&starter);
    let plotset = read(Path::new(&path));
    let checked = json_of(&["project", "validate-plotset", "--project", project, &path]);
    assert_eq!(checked["valid"], true, "{checked}");
    assert_eq!(checked.get("omitted"), plotset.get("omitted"));
    // A ref of its own: a plotset named `search` would take the search run's ref.
    let reference = format!("plots-{name}");
    run(&[
        "project",
        "add-plotset",
        "--project",
        project,
        &path,
        "--name",
        &reference,
    ]);
    let rendering = json_of(&[
        "project",
        "render-plotset",
        "--project",
        project,
        &reference,
    ]);
    assert_eq!(rendering["failed"], 0, "{rendering}");
    assert_eq!(rendering.get("omitted"), plotset.get("omitted"));
    (plotset, rendering)
}

fn names(list: &Value) -> Vec<&str> {
    list.as_array()
        .map(|l| {
            l.iter()
                .map(|p| p.get("name").or(p.get("plot")).unwrap().as_str().unwrap())
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn the_covariate_starters_draw_what_their_runs_hold_and_name_what_they_cannot() {
    let (dir, project) = analyses();
    let request = fixture("vpc-request.json");

    // ---- a FREM analysis -------------------------------------------------------------------
    let (frem, rendering) = rendered(
        &dir,
        &project,
        "frem",
        &[
            "--kind",
            "covariate-frem",
            "--frem-report",
            "frem-report",
            "--fit",
            "base",
            "--simulation",
            "base-sim",
            "--vpc-request",
            &request,
        ],
    );
    assert_eq!(
        names(&frem["plots"]),
        [
            "effects-forest",
            "effects-ridgeline",
            "effects-combined",
            "effect-profile-WT",
            "variability",
            "joint-correlation",
            "covariate-correlation",
            "vpc-stratified"
        ]
    );
    assert!(frem.get("omitted").is_none());
    assert_eq!(rendering["written"], 8);

    // The same starter from a report with no draws and no joint covariance, and no fit: each
    // plot it cannot write is named with its reason, and none of them is drawn.
    let (plain, rendering) = rendered(
        &dir,
        &project,
        "frem-plain",
        &[
            "--kind",
            "covariate-frem",
            "--frem-report",
            "frem-report-plain",
        ],
    );
    assert_eq!(
        names(&plain["omitted"]),
        [
            "effects-ridgeline",
            "effects-combined",
            "joint-correlation",
            "vpc-stratified"
        ]
    );
    for omitted in plain["omitted"].as_array().unwrap() {
        assert!(
            omitted["reason"]
                .as_str()
                .unwrap()
                .starts_with("insufficient inputs: "),
            "{omitted}"
        );
    }
    assert_eq!(
        names(&rendering["plots"]),
        [
            "effects-forest",
            "effect-profile-WT",
            "variability",
            "covariate-correlation"
        ]
    );

    // A FREM fit is not what a VPC reads; an unstratified request is not this panel.
    let mut unstratified = read(&root().join(&request));
    unstratified.as_object_mut().unwrap().remove("stratify");
    write(&dir.join("unstratified.json"), &unstratified);
    let (flat, _) = rendered(
        &dir,
        &project,
        "frem-flat",
        &[
            "--kind",
            "covariate-frem",
            "--frem-report",
            "frem-report",
            "--fit",
            "base",
            "--simulation",
            "base-sim",
            "--vpc-request",
            &s(&dir.join("unstratified.json")),
        ],
    );
    assert_eq!(names(&flat["omitted"]), ["vpc-stratified"]);
    assert!(flat["omitted"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("declares no `stratify`"));
    let (of_frem, _) = rendered(
        &dir,
        &project,
        "frem-own-fit",
        &[
            "--kind",
            "covariate-frem",
            "--frem-report",
            "frem-report",
            "--fit",
            "frem-fit",
            "--simulation",
            "base-sim",
            "--vpc-request",
            &request,
        ],
    );
    assert!(of_frem["omitted"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("is a fit of a FREM model"));

    // ---- a search with its base and refitted models ------------------------------------------
    let (search, rendering) = rendered(
        &dir,
        &project,
        "search",
        &[
            "--kind",
            "covariate-search",
            "--search",
            "search",
            "--fit",
            "base",
            "--refit",
            "refit",
            "--simulation",
            "base-sim",
            "--refit-simulation",
            "refit-sim",
            "--full-model",
            "full-model",
            "--vpc-request",
            &request,
        ],
    );
    assert_eq!(
        names(&search["plots"]),
        [
            "search-path",
            "search-candidates",
            "effects-forest",
            "covariate-correlation",
            "estimates",
            "vpc-matched"
        ]
    );
    assert_eq!(names(&search["omitted"]), ["effects-ridgeline"]);
    // The matched VPC is one plot with two named checks, each summary an argument by name.
    let matched = &search["plots"][5];
    assert_eq!(names(&matched["checks"]), ["base", "refit"]);
    assert_eq!(matched["arguments"][0], json!({"summary_of": "base"}));
    assert_eq!(matched["arguments"][2], json!({"summary_of": "refit"}));
    let figure_id = rendering["plots"][5]["figure_id"].as_str().unwrap();
    let figure = manifest(&["project", "show", "--project", &project, figure_id]);
    assert_eq!(names(&figure["checks"]), ["base", "refit"]);
    assert!(figure.get("check").is_none());

    // From the search and its base fit alone.
    let (alone, rendering) = rendered(
        &dir,
        &project,
        "search-alone",
        &[
            "--kind",
            "covariate-search",
            "--search",
            "search",
            "--fit",
            "base",
        ],
    );
    assert_eq!(
        names(&alone["omitted"]),
        [
            "effects-forest",
            "effects-ridgeline",
            "estimates",
            "vpc-matched"
        ]
    );
    assert!(alone["omitted"][3]["reason"]
        .as_str()
        .unwrap()
        .ends_with("not given: --refit, --simulation, --refit-simulation, --vpc-request"));
    assert_eq!(
        names(&rendering["plots"]),
        ["search-path", "search-candidates", "covariate-correlation"]
    );

    // The fit-diagnostics starter names the VPC it was given nothing for.
    let (diagnostics, _) = rendered(&dir, &project, "diagnostics", &["--fit", "base"]);
    assert_eq!(names(&diagnostics["omitted"]), ["vpc"]);

    // Every figure of every starter verifies.
    let verified = json_of(&["project", "verify-figure", "--project", &project]);
    assert_eq!(verified["valid"], true);

    // ---- what a starter refuses ------------------------------------------------------------
    let starter = |arguments: &[&str]| {
        let mut all = vec!["project", "starter-plotset", "--project", &project];
        all.extend(arguments);
        failure(&all)
    };
    for (arguments, phrase) in [
        (
            &["--kind", "covariate-frem"][..],
            "a `covariate-frem` starter needs --frem-report",
        ),
        (
            &["--kind", "covariate-search", "--fit", "base"],
            "a `covariate-search` starter needs --search",
        ),
        (
            &[
                "--kind",
                "covariate-frem",
                "--frem-report",
                "frem-report",
                "--search",
                "search",
            ],
            "--search is not read by a `covariate-frem` starter",
        ),
        (
            &["--fit", "base", "--refit", "refit"],
            "--refit is not read by a `fit-diagnostics` starter",
        ),
        (
            &["--kind", "covariate-frem", "--frem-report", "base"],
            "holds no FREM report",
        ),
        (
            &["--kind", "covariate-search", "--search", "base"],
            "holds no covariate search report",
        ),
        (
            &[
                "--kind",
                "covariate-search",
                "--search",
                "search",
                "--fit",
                "base-sim",
            ],
            "is a `simulate` run, not a fit",
        ),
        (
            &[
                "--kind",
                "covariate-frem",
                "--frem-report",
                "frem-report",
                "--fit",
                "base",
            ],
            "a stratified VPC needs --fit, --simulation and --vpc-request together",
        ),
    ] {
        let message = starter(arguments);
        assert!(message.contains(phrase), "{phrase}: {message}");
    }

    // ---- what a builder refuses ------------------------------------------------------------
    let sink = s(&dir.join("sink.json"));
    for (arguments, phrase) in [
        (
            vec!["covariate-effects", "full-model", "--view", "ridgeline"],
            "insufficient inputs: a ridgeline needs draws",
        ),
        (
            vec![
                "covariate-effects",
                "frem-report-plain",
                "--view",
                "ridgeline",
            ],
            "insufficient inputs: a ridgeline needs draws",
        ),
        (
            vec![
                "covariate-correlation",
                "frem-report-plain",
                "--view",
                "joint",
            ],
            "insufficient inputs:",
        ),
    ] {
        let source = s(&dir.join(arguments[1]));
        let mut all = vec!["plot", arguments[0], &source];
        all.extend(&arguments[2..]);
        all.extend(["--output", &sink]);
        let message = failure(&all);
        assert!(message.contains(phrase), "{phrase}: {message}");
    }
    // A combined view of an interval-only source keeps its estimates and names the ridges.
    let combined = json_of(&[
        "plot",
        "covariate-effects",
        &s(&dir.join("full-model")),
        "--view",
        "combined",
    ]);
    assert!(combined["layers"]
        .as_array()
        .unwrap()
        .iter()
        .all(|l| l["geom"]["kind"] != "polygon"));

    // A matched VPC is one check of two models: two requests are not.
    for (fit, request, output) in [
        ("base", request.clone(), "vpc-base.json"),
        ("refit", s(&dir.join("unstratified.json")), "vpc-refit.json"),
    ] {
        run(&[
            "vpc",
            &s(&dir.join(fit).join("model/package.json")),
            EVENTS,
            "--fit",
            &s(&dir.join(fit)),
            "--simulation",
            &s(&dir.join(format!("{fit}-sim"))),
            "--request",
            &request,
            "--output",
            &s(&dir.join(output)),
        ]);
    }
    let base = s(&dir.join("vpc-base.json"));
    let refit = s(&dir.join("vpc-refit.json"));
    let message = failure(&[
        "plot",
        "vpc",
        &base,
        "--against",
        &refit,
        "--labels",
        "base,refit",
        "--output",
        &sink,
    ]);
    assert!(
        message.contains("the two summaries are not one check of two models: the requests differ"),
        "{message}"
    );
    let message = failure(&["plot", "vpc", &base, "--against", &base, "--output", &sink]);
    assert!(message.contains("--labels"), "{message}");
    let _ = fs::remove_dir_all(&dir);
}

/// A plotset's named checks and omitted plots are held to the document's own rules.
#[test]
fn named_checks_and_omitted_plots_are_validated_by_name() {
    let dir = std::env::temp_dir().join(format!("mantra-covariate-checks-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let project = s(&dir.join("project"));
    run(&["project", "init", &project, "--name", "checks"]);
    let fit = "validation/plotting/fixtures/golden_bundle";
    run(&[
        "project",
        "record-attempt",
        "--project",
        &project,
        "--bundle",
        fit,
        "--name",
        "fit",
    ]);
    let check = |name: &str| {
        json!({"name": name, "command": "vpc", "arguments": [
            {"source": "fit", "part": "model"}, {"source": "fit", "part": "events"},
            "--fit", {"source": "fit"}, "--simulation", {"source": "fit"},
            "--request", {"document": "request"}]})
    };
    let plotset = |plot: Value, omitted: Value| {
        let mut document = json!({
            "schema_version": "mantra.plotset/v1alpha1",
            "name": "checks",
            "sources": {"fit": {"kind": "ref", "name": "fit"}},
            "documents": {"request": read(&root().join("validation/vpc/fixtures/requests/vpc.json"))},
            "plots": [plot],
        });
        if !omitted.is_null() {
            document["omitted"] = omitted;
        }
        let path = dir.join("plotset.json");
        write(&path, &document);
        let output = mantra(&[
            "project",
            "validate-plotset",
            "--project",
            &project,
            &s(&path),
        ]);
        serde_json::from_slice::<Value>(&output.stdout)
            .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&output.stderr)))
    };
    let pair = json!([{"summary_of": "a"}, "--against", {"summary_of": "b"}, "--labels", "a,b"]);
    let good = plotset(
        json!({"name": "vpc", "builder": "vpc", "checks": [check("a"), check("b")], "arguments": pair}),
        json!([{"name": "later", "builder": "forest", "reason": "no uncertainty report"}]),
    );
    assert_eq!(good["valid"], true, "{good}");
    assert_eq!(good["omitted"][0]["name"], "later");
    for (plot, omitted, phrase) in [
        (
            json!({"name": "vpc", "builder": "vpc", "checks": [check("a"), check("a")], "arguments": pair}),
            Value::Null,
            "a",
        ),
        (
            json!({"name": "vpc", "builder": "vpc", "checks": [check("a")], "arguments": pair}),
            Value::Null,
            "b",
        ),
        (
            json!({"name": "vpc", "builder": "vpc", "check": check("a"), "checks": [check("b")],
                   "arguments": pair}),
            Value::Null,
            "check",
        ),
        (
            json!({"name": "vpc", "builder": "vpc", "checks": [check("a"), check("b")], "arguments": pair}),
            json!([{"name": "vpc", "builder": "forest", "reason": "x"}]),
            "named twice",
        ),
        (
            json!({"name": "vpc", "builder": "vpc", "checks": [check("a"), check("b")], "arguments": pair}),
            json!([{"name": "later", "builder": "forest", "reason": " "}]),
            "states its reason",
        ),
    ] {
        let checked = plotset(plot, omitted);
        assert_eq!(checked["valid"], false, "{phrase}: {checked}");
        assert!(
            checked["problems"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p.as_str().unwrap().contains(phrase)),
            "{phrase}: {checked}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
