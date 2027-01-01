//! Issue #512: what the commands read of a model with effects at several levels, and what a
//! structured fit's bundle carries.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

const CHAIN_MODEL: &str = "validation/r_cli_parity/fixtures/group_chain.model.json";
const CHAIN_EVENTS: &str = "validation/r_cli_parity/fixtures/group_chain.events.json";
const GROUP_IOV_MODEL: &str = "fixtures/one_compartment_iv_bolus_group_iov.model.json";
const GROUP_IOV_EVENTS: &str = "fixtures/one_compartment_iv_bolus_group_iov.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(args: &[&str]) -> std::result::Result<Value, String> {
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap();
    if output.status.success() {
        Ok(serde_json::from_slice(&output.stdout).unwrap_or(Value::Null))
    } else {
        Err(String::from_utf8_lossy(&output.stderr).into_owned())
    }
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(path)).unwrap()).unwrap()
}

struct Dir(PathBuf);

impl Dir {
    fn new(label: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("mantra-structured-{label}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }
    fn write(&self, name: &str, value: &Value) -> String {
        std::fs::write(self.0.join(name), serde_json::to_vec(value).unwrap()).unwrap();
        self.path(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A short fit, and its package with the fitted values written in.
fn fitted(dir: &Dir, model: &str, events: &str) -> (Value, String) {
    let fit = run(&[
        "fit",
        model,
        events,
        "--max-iterations",
        "2",
        "--no-uncertainty",
    ])
    .unwrap();
    let mut package = read(model);
    package["scientific_model"] = fit["model"].clone();
    (fit, dir.write("fitted.model.json", &package))
}

#[test]
fn an_evaluation_of_two_group_tiers_is_the_fits_objective_and_its_readers_read_it() {
    let dir = Dir::new("tiers");
    let (fit, package) = fitted(&dir, CHAIN_MODEL, CHAIN_EVENTS);
    let evaluation = run(&["evaluate-population", &package, CHAIN_EVENTS]).unwrap();
    let objective = evaluation["objective"].as_f64().unwrap();
    let at_the_fit = fit["objective"].as_f64().unwrap();
    assert!(
        (objective - at_the_fit).abs() < 1e-8 * at_the_fit.abs(),
        "{objective} against {at_the_fit}"
    );
    let modes = dir.write("modes.json", &evaluation);
    let request = dir.write(
        "trace.json",
        &json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "conditional_modes", "source": "population_evaluation"},
            "schedule": {"kind": "times", "values": [1.0], "event_side": "after"},
            "row_quantities": [
                {"id": "CL", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}],
            "run_quantities": [{"id": "OBJ", "source": {"kind": "population_objective"}}]
        }),
    );
    let traces = run(&[
        "outputs",
        &package,
        CHAIN_EVENTS,
        &request,
        "--evaluation",
        &modes,
    ])
    .unwrap();
    assert_eq!(traces["failed_rows"], 0);
    assert_eq!(traces["run_values"][0]["value"], evaluation["objective"]);

    // The decomposition's terms add up to the same objective.
    let parts = run(&["objective-decomposition", &modes, "--format", "json"]).unwrap();
    assert_eq!(parts["status"], "available");
    let total = parts["population"]["total_nll"].as_f64().unwrap();
    assert!(
        (total - objective).abs() < 1e-10 * objective.abs(),
        "{total} against {objective}"
    );

    // A subject's own clearance is the product of every tier it belongs to, and a linear model's
    // whole area is the dose over it.
    let subject = traces["rows"][0]["subject"].as_str().unwrap();
    let clearance = traces["rows"][0]["values"][0]["value"].as_f64().unwrap();
    let dose = read(CHAIN_EVENTS)["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| record["subject"] == subject)
        .filter_map(|record| record["amount"].as_f64())
        .sum::<f64>();
    let metrics = run(&[
        "metrics",
        &package,
        CHAIN_EVENTS,
        &ebe(&dir, subject, "modes.json"),
    ])
    .unwrap();
    let area = metrics["results"][0]["metrics"][0]["value"]
        .as_f64()
        .unwrap();
    assert!(
        (area * clearance - dose).abs() < 1e-6 * dose,
        "{area} {clearance} {dose}"
    );

    // A group fit lists its closures, not each subject's effects at every level.
    dir.write("fit.json", &fit);
    let refused = run(&[
        "metrics",
        &package,
        CHAIN_EVENTS,
        &ebe(&dir, subject, "fit.json"),
    ])
    .unwrap_err();
    assert!(refused.contains("evaluate-population"), "{refused}");
}

/// Nested tiers beside occasion effects. With one site a study, the two tiers enter as one sum, so
/// the model with one tier of the summed variance has the same objective and the same clearances.
#[test]
fn nested_groups_beside_occasions_are_read_as_one_tier_of_their_sum_is() {
    let dir = Dir::new("nested-occasions");
    let mut model = read(GROUP_IOV_MODEL);
    let science = &mut model["scientific_model"];
    let effects = science["random_effects"].as_array_mut().unwrap();
    assert_eq!(effects[2]["covariance"], json!([[0.09]]));
    effects[2]["covariance"] = json!([[0.03]]);
    effects[2]["level"]["group"]["parent"] = json!("STUDY");
    effects.push(
        json!({"id": "IOG_STUDY", "effects": ["KAPPA_STUDY"], "covariance": [[0.06]],
        "level": {"group": {"covariate": "STUDY"}}}),
    );
    science["individual_parameters"][0]["expression"]["args"][1]["arg"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "random_effect", "id": "KAPPA_STUDY"}));
    let mut events = read(GROUP_IOV_EVENTS);
    let mut study = events["covariates"][0].clone();
    study["id"] = json!("STUDY");
    study["value"]["levels"] = json!(["T0", "T1"]);
    events["covariates"].as_array_mut().unwrap().push(study);
    let records = events["records"].as_array_mut().unwrap();
    let mut studies: Vec<Value> = records
        .iter()
        .filter(|record| record["covariate"] == "SITE")
        .cloned()
        .collect();
    for record in &mut studies {
        record["covariate"] = json!("STUDY");
        record["value"] = json!(record["value"].as_str().unwrap().replace('S', "T"));
    }
    records.extend(studies);
    let model = dir.write("nested.model.json", &model);
    let events = dir.write("nested.events.json", &events);

    let trace = dir.write(
        "trace.json",
        &json!({
            "schema_version": "mantra.output-trace-request/v1alpha1",
            "context": {"kind": "conditional_modes", "source": "population_evaluation"},
            "schedule": {"kind": "times", "values": [1.0, 30.0], "event_side": "after"},
            "row_quantities": [
                {"id": "CL", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}]
        }),
    );
    let read_back = |model: &str, events: &str, name: &str| {
        let evaluation = run(&["evaluate-population", model, events]).unwrap();
        let modes = dir.write(name, &evaluation);
        let args = ["outputs", model, events, &trace, "--evaluation", &modes];
        (evaluation, run(&args).unwrap())
    };
    let (nested, traces) = read_back(&model, &events, "nested.json");
    let (single, expected) = read_back(GROUP_IOV_MODEL, GROUP_IOV_EVENTS, "single.json");
    let number = |value: &Value| value.as_f64().unwrap();
    let (a, b) = (number(&nested["objective"]), number(&single["objective"]));
    assert!((a - b).abs() < 1e-8 * b.abs(), "{a} against {b}");
    for (two, one) in nested["groups"]
        .as_array()
        .unwrap()
        .iter()
        .zip(single["groups"].as_array().unwrap())
    {
        // The prior alone divides the sum, in proportion to the variances.
        let sum = number(&one["group"][0]);
        let site = number(&two["nested_groups"][0]["group"][0]);
        assert!((site - sum / 3.0).abs() < 1e-6, "{two} against {one}");
        assert!((number(&two["group"][0]) - 2.0 * sum / 3.0).abs() < 1e-6);
    }
    let rows = traces["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 8);
    for (row, one) in rows.iter().zip(expected["rows"].as_array().unwrap()) {
        let (a, b) = (
            number(&row["values"][0]["value"]),
            number(&one["values"][0]["value"]),
        );
        assert!((a - b).abs() < 1e-6 * b, "{row} against {one}");
    }
    let subject = rows[0]["subject"].as_str().unwrap();
    let area = |model: &str, events: &str, name: &str| {
        let report = run(&["metrics", model, events, &ebe(&dir, subject, name)]).unwrap();
        number(&report["results"][0]["metrics"][0]["value"])
    };
    let a = area(&model, &events, "nested.json");
    let b = area(GROUP_IOV_MODEL, GROUP_IOV_EVENTS, "single.json");
    assert!((a - b).abs() < 1e-6 * b, "{a} against {b}");
}

fn ebe(dir: &Dir, subject: &str, artifact: &str) -> String {
    dir.write(
        &format!("ebe-{artifact}"),
        &json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                "event_side": "after", "end_event_side": "before"},
            "metrics": [{"id": "auc", "kind": "integral_to_infinity"}],
            "population": {"kind": "individual",
                "source": {"kind": "ebe", "artifact": artifact, "subject": subject}},
            "numerics": {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-9,
                "maximum_refinements": 40}
        }),
    )
}

#[test]
fn a_structured_fits_bundle_carries_what_it_held() {
    let dir = Dir::new("held");
    let held = dir.write(
        "held.json",
        &json!({"schema_version": "mantra.held-parameter-request/v1alpha1",
                "held": [{"kind": "parameter", "id": "V"}]}),
    );
    let bundle = dir.path("bundle");
    run(&[
        "fit",
        GROUP_IOV_MODEL,
        GROUP_IOV_EVENTS,
        "--max-iterations",
        "1",
        "--no-uncertainty",
        "--held-request",
        &held,
        "--bundle",
        &bundle,
    ])
    .unwrap();
    let carried: Value = serde_json::from_slice(
        &std::fs::read(Path::new(&bundle).join("held-request.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(carried["held"][0]["id"], "V");
}

/// The report a structured fit's uncertainty writes gives the parameter draws of its metrics.
#[test]
fn metrics_draw_from_a_structured_uncertainty_report() {
    let dir = Dir::new("draws");
    // The few groups barely inform the variances, whose draws would overflow: they are held.
    let block = |id: &str, effect: &str| json!({"kind": "random_effect_group", "block": id, "effects": [effect]});
    let held = dir.write(
        "held.json",
        &json!({"schema_version": "mantra.held-parameter-request/v1alpha1",
                "held": [block("IIV", "ETA_CL"), block("IOV", "KAPPA_CL"), block("IOG", "KAPPA_SITE")]}),
    );
    let fit = run(&[
        "fit",
        GROUP_IOV_MODEL,
        GROUP_IOV_EVENTS,
        "--max-iterations",
        "40",
        "--uncertainty-draws",
        "6",
        "--held-request",
        &held,
    ])
    .unwrap();
    let report = dir.write("uncertainty.json", &fit["uncertainty"]);
    let request = dir.write(
        "request.json",
        &json!({
            "schema_version": "mantra.derived-metric-request/v1alpha2",
            "target": {"endpoint": "DV"},
            "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                "event_side": "after", "end_event_side": "before"},
            "metrics": [{"id": "auc", "kind": "integral"}],
            "population": {"kind": "parameter_uncertainty", "variability_draws": 2, "seed": 3},
            "numerics": {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-7,
                "maximum_refinements": 30}
        }),
    );
    let refused = run(&["metrics", GROUP_IOV_MODEL, GROUP_IOV_EVENTS, &request]).unwrap_err();
    assert!(refused.contains("uncertainty"), "{refused}");
    let from_report = [
        "metrics",
        GROUP_IOV_MODEL,
        GROUP_IOV_EVENTS,
        &request,
        "--parameter-uncertainty-report",
        &report,
    ];
    let refused = run(&from_report).unwrap_err();
    assert!(
        refused.contains("coordinate dimension mismatch"),
        "{refused}"
    );
    let metrics = run(&[&from_report[..], &["--held-request", &held]].concat()).unwrap();
    let uncertainty = &metrics["provenance"]["parameter_uncertainty"];
    let draws = uncertainty["parameter_draws"].as_u64().unwrap() as usize;
    assert_eq!(draws, fit["uncertainty"]["draws"].as_array().unwrap().len());
    assert_eq!(uncertainty["source"]["qualified"], "true", "{uncertainty}");
    // Every subject has an area at every draw, and a draw moves it.
    let results = metrics["results"].as_array().unwrap();
    let subjects: std::collections::BTreeSet<&str> = results
        .iter()
        .map(|r| r["subject"].as_str().unwrap())
        .collect();
    assert_eq!(results.len(), subjects.len() * draws * 2);
    let mut areas = std::collections::BTreeSet::new();
    for result in results {
        let area = result["metrics"][0]["value"].as_f64().unwrap();
        assert!(area.is_finite() && area > 0.0, "{result}");
        areas.insert(area.to_bits());
    }
    assert!(areas.len() > results.len() / 2, "{}", areas.len());
}
