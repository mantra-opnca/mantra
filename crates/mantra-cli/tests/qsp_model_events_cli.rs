//! `mantra qsp` over a model with a condition rule (issue #479, `docs/model-events.md`): a ligand
//! bolus the protocol states as an intervention, and the same bolus given by a rule of the model
//! (`when 0.75 h has passed, L becomes L + 3`), are one experiment, so every leaf must give the two
//! the same numbers. A leaf whose evaluator ran the model without its rules would give the answer
//! with no bolus, which every comparison also shows is far outside its tolerance.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

const BINDING: &str = "fixtures/reactions/binding.model.json";
const BOLUS_TIME: f64 = 0.75;
const BOLUS: f64 = 3.0;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn fixture(name: &str) -> Value {
    read(&root().join(format!("validation/r_cli_parity/fixtures/qsp/{name}")))
}

/// One statement of the bolus: a directory holding its model and protocols, and the leaves' output.
struct Arm {
    dir: PathBuf,
}

impl Arm {
    fn path(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().to_owned()
    }

    fn write(&self, name: &str, value: &Value) -> String {
        std::fs::write(self.dir.join(name), serde_json::to_vec(value).unwrap()).unwrap();
        self.path(name)
    }

    /// Runs one leaf in the arm's directory and reads what it wrote to `out`.
    fn run(&self, args: &[&str], out: &str) -> Value {
        self.call(&[args, &["--output", out]].concat());
        read(&self.dir.join(out))
    }

    fn call(&self, args: &[&str]) {
        let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
            .current_dir(&self.dir)
            .arg("qsp")
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// The protocols every leaf below reads, each from its declared initial state.
const PROTOCOLS: [&str; 3] = [
    "two.protocol.json",
    "sbi.protocol.json",
    "cohort.protocol.json",
];

/// The arm whose protocol gives the bolus, the arm whose model does, and one that gives none.
fn arms(name: &str) -> [Arm; 3] {
    ["protocol", "rule", "none"].map(|kind| {
        let dir = std::env::temp_dir().join(format!(
            "mantra-qsp-events-{}-{name}-{kind}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let arm = Arm { dir };
        let mut model = read(&root().join(BINDING));
        if kind == "rule" {
            model["scientific_model"]["model_events"] = json!([{
                "id": "bolus",
                "trigger": {"kind": "condition", "initial_value": true, "persistent": true,
                    "when": {"any": [{"all": [{"cmp": "ge", "lhs": {"op": "time", "unit": {"symbol": "h"}},
                        "rhs": {"op": "constant", "value": BOLUS_TIME}}]}]}},
                "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
                    "state_read": "before_application",
                    "action": {"kind": "assign", "targets": [{"compartment": "L", "value":
                        {"op": "add", "args": [{"op": "state", "id": "L"},
                                               {"op": "constant", "value": BOLUS}]}}]}}]
            }]);
        }
        arm.write("model.json", &model);
        for name in PROTOCOLS {
            let mut protocol = fixture(name);
            for experiment in protocol["experiments"].as_array_mut().unwrap() {
                // An equilibrated start is refused beside a rule.
                experiment["initial_state"] = json!({"policy": "declared"});
                if kind == "protocol" {
                    let interventions = experiment["interventions"].as_array_mut().unwrap();
                    interventions.push(json!({"time": BOLUS_TIME, "order": 0, "action":
                        {"kind": "dose", "administration": "iv", "amount": BOLUS}}));
                }
                // No output at the bolus itself, where which side is read is the protocol's rule.
                for output in experiment["outputs"].as_array_mut().unwrap() {
                    let times = output["times"].as_array_mut().unwrap();
                    times.retain(|t| *t != json!(BOLUS_TIME));
                }
            }
            arm.write(name, &protocol);
        }
        for name in ["two.measurements.json", "abc.measurements.json"] {
            arm.write(name, &fixture(name));
        }
        arm
    })
}

/// The largest relative difference between two results' numbers, and where. Text (digests, paths,
/// ids) is left out, and so is what only the arm with rules reports.
fn largest_difference(a: &Value, b: &Value, at: &str, worst: &mut (f64, String)) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            let difference = (x - y).abs() / x.abs().max(1.0);
            if difference > worst.0 {
                *worst = (difference, format!("{at}: {x} against {y}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            for (key, value) in x {
                if let Some(other) = y.get(key) {
                    largest_difference(value, other, &format!("{at}/{key}"), worst);
                }
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                *worst = (
                    f64::INFINITY,
                    format!("{at}: {} entries against {}", x.len(), y.len()),
                );
                return;
            }
            for (i, (value, other)) in x.iter().zip(y).enumerate() {
                largest_difference(value, other, &format!("{at}/{i}"), worst);
            }
        }
        (Value::Null, Value::Null) | (Value::Bool(_), Value::Bool(_)) => assert_eq!(a, b, "{at}"),
        (Value::String(_), Value::String(_)) => {}
        _ => panic!("{at}: {a} against {b}"),
    }
}

/// The two statements of the bolus agree within `tolerance`, and the arm with no bolus lies more
/// than a hundred tolerances away, so a leaf that ran the model without its rules would be seen.
fn assert_same(leaf: &str, tolerance: f64, by_protocol: &Value, by_rule: &Value, by_none: &Value) {
    assert!(!by_protocol.is_null(), "{leaf} is not in the report");
    let mut worst = (0.0, String::new());
    largest_difference(by_protocol, by_rule, "", &mut worst);
    assert!(worst.0 <= tolerance, "{leaf}: {} at {}", worst.0, worst.1);
    let mut control = (0.0, String::new());
    largest_difference(by_protocol, by_none, "", &mut control);
    assert!(
        control.0 > 100.0 * tolerance,
        "{leaf} does not see the bolus: {}",
        control.0
    );
}

const HELD: [&str; 4] = ["V", "L0", "R0", "PROP"];

fn calibration(objective: Value, held: &[&str]) -> Value {
    json!({
        "schema_version": "mantra.qsp-calibration-request/v1alpha1",
        "objective": objective,
        "held": {"schema_version": "mantra.held-parameter-request/v1alpha1",
                 "held": held.iter().map(|id| json!({"kind": "parameter", "id": id}))
                     .collect::<Vec<_>>()},
        "dependence": "independent_records",
        "failure_policy": "refuse_trial",
        "optimizer": "rtr",
    })
}

/// Compile, simulate, fit (the likelihood and the residual cost) and profile.
#[test]
fn a_rule_and_an_intervention_calibrate_alike() {
    let arms = arms("calibrate");
    let mut predictions = Vec::new();
    let mut fits = Vec::new();
    for arm in &arms {
        let simulated = arm.run(
            &["simulate", "model.json", "two.protocol.json"],
            "simulated.json",
        );
        predictions.push(simulated["experiments"].clone());
        arm.write(
            "likelihood.json",
            &calibration(
                json!({"kind": "deterministic_mechanistic_likelihood"}),
                &HELD[..3],
            ),
        );
        arm.write(
            "cost.json",
            &calibration(
                json!({"kind": "weighted_residual_cost", "transform": "log",
                       "variance_meaning": "relative",
                       "weights": [{"endpoint": "COMPLEX", "weight": 1.0}]}),
                &HELD,
            ),
        );
        let inputs = ["model.json", "two.protocol.json", "two.measurements.json"];
        for request in ["likelihood.json", "cost.json"] {
            arm.call(&[
                "compile",
                inputs[0],
                inputs[1],
                "--measurements",
                inputs[2],
                "--request",
                request,
                "--out-dir",
                "compiled",
            ]);
        }
        let fit = |request: &str, out: &str| {
            let args = [&["fit"], &inputs[..], &[request]].concat();
            let fit = arm.run(&args, out);
            assert_eq!(fit["outcome"], "fitted", "{fit}");
            let estimates: Vec<Value> = ["KON", "KOFF"]
                .iter()
                .map(|id| estimate(&fit, id))
                .collect();
            json!({"total": fit["total"], "estimates": estimates})
        };
        let likelihood = fit("likelihood.json", "likelihood-fit.json");
        let cost = fit("cost.json", "cost-fit.json");
        arm.write(
            "exploration.json",
            &json!({
                "schema_version": "mantra.surface-exploration-request/v1alpha1",
                "anchor": {"kind": "model"},
                "axes": [{"coordinate": "log_KON", "range":
                    {"kind": "chart_offset_from_anchor", "min": -0.2, "max": 0.2}}],
                "nuisance_treatment": {"kind": "held_at_anchor"},
                "evaluands": [{"id": "objective", "kind": "supplied_objective"}],
                "design": {"kind": "tensor_grid", "points_per_axis": 3},
                "summaries": [],
            }),
        );
        let mut profiles = Vec::new();
        for request in ["likelihood.json", "cost.json"] {
            let args = [
                &["profile"],
                &inputs[..],
                &[request, "exploration.json", "--points", "points.ndjson"],
            ]
            .concat();
            arm.run(&args, "profile.json");
            profiles.push(lines(&arm.dir.join("points.ndjson")));
        }
        fits.push(json!({"likelihood": likelihood, "cost": cost, "profiles": profiles}));
    }
    let [by_protocol, by_rule, by_none] = &predictions[..] else {
        unreachable!()
    };
    assert_same("simulate", 1e-7, by_protocol, by_rule, by_none);
    for leaf in ["likelihood", "cost", "profiles"] {
        assert_same(leaf, 1e-4, &fits[0][leaf], &fits[1][leaf], &fits[2][leaf]);
    }
}

fn estimate(fit: &Value, id: &str) -> Value {
    fit["estimates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["parameter"] == id)
        .unwrap_or_else(|| panic!("no estimate of {id}"))["value"]
        .clone()
}

fn lines(path: &Path) -> Value {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| serde_json::from_str(line).unwrap())
        .collect::<Vec<Value>>()
        .into()
}

/// The virtual-population leaves: a cohort, its weights, the weighted simulation, the sensitivity
/// of an output, the surrogate-screened cohort and one patient's ABC sample.
#[test]
fn a_rule_and_an_intervention_give_the_same_virtual_patients() {
    let arms = arms("cohort");
    let mut results = Vec::new();
    for arm in &arms {
        for name in [
            "cohort.request.json",
            "surrogate.request.json",
            "sensitivity.request.json",
            "abc.request.json",
        ] {
            let mut request = fixture(name);
            if name == "cohort.request.json" {
                // Every candidate is accepted in each arm, so each arm weights the same ones.
                request["rules"] = json!([{"id": "bound", "experiment": "dosed",
                    "endpoint": "COMPLEX", "read": {"kind": "at", "time": 1.5}, "lower": 0.0}]);
            }
            arm.write(name, &request);
        }
        let mut result = serde_json::Map::new();
        arm.run(
            &[
                "cohort",
                "model.json",
                "cohort.protocol.json",
                "cohort.request.json",
                "--ledger",
                "ledger.ndjson",
            ],
            "cohort.json",
        );
        result.insert("ledger".into(), lines(&arm.dir.join("ledger.ndjson")));
        let mut weighting = fixture("vpop.request.json");
        weighting["ledger_sha256"] = json!(mantra_api::qsp::compile::sha256_hex(
            &std::fs::read(arm.dir.join("ledger.ndjson")).unwrap()
        ));
        weighting["targets"][0]["experiment"] = json!("dosed");
        weighting["targets"][0]["time"] = json!(3.0);
        arm.write("vpop.request.json", &weighting);
        let vpop = arm.run(&["vpop", "ledger.ndjson", "vpop.request.json"], "vpop.json");
        result.insert("weights".into(), vpop["weights"].clone());
        let simulated = arm.run(
            &[
                "simulate",
                "model.json",
                "cohort.protocol.json",
                "--vpop",
                "vpop.json",
                "--ledger",
                "ledger.ndjson",
            ],
            "vpop-simulation.json",
        );
        result.insert("summaries".into(), simulated["summaries"].clone());
        arm.run(
            &[
                "sensitivity",
                "model.json",
                "cohort.protocol.json",
                "sensitivity.request.json",
                "--experiment",
                "dosed",
                "--endpoint",
                "COMPLEX",
                "--time",
                "1.5",
                "--points",
                "points.ndjson",
            ],
            "sensitivity.json",
        );
        result.insert("sensitivity".into(), lines(&arm.dir.join("points.ndjson")));
        arm.run(
            &[
                "surrogate-cohort",
                "model.json",
                "sbi.protocol.json",
                "surrogate.request.json",
                "--ledger",
                "surrogate.ndjson",
            ],
            "surrogate.json",
        );
        result.insert("surrogate".into(), lines(&arm.dir.join("surrogate.ndjson")));
        let abc = arm.run(
            &[
                "abc",
                "model.json",
                "sbi.protocol.json",
                "abc.measurements.json",
                "abc.request.json",
            ],
            "abc.json",
        );
        result.insert("abc".into(), abc["particles"].clone());
        results.push(result);
    }
    for (leaf, by_protocol) in &results[0] {
        assert_same(
            leaf,
            1e-5,
            by_protocol,
            &results[1][leaf],
            &results[2][leaf],
        );
    }
}

/// The posterior sampler and the archive of costs held apart, which read derivatives.
#[test]
fn a_rule_and_an_intervention_give_the_same_posterior_and_archive() {
    let arms = arms("posterior");
    let mut results = Vec::new();
    for arm in &arms {
        let mut request = fixture("posterior.request.json");
        // A short run: later draws would magnify the two solves' rounding along the trajectories.
        request["sampling"]["warmup"] = json!(10);
        request["sampling"]["draws"] = json!(5);
        arm.write("posterior.request.json", &request);
        arm.write("pareto.request.json", &fixture("pareto.request.json"));
        let inputs = ["model.json", "two.protocol.json", "two.measurements.json"];
        let args = [
            &["posterior"],
            &inputs[..],
            &["posterior.request.json", "--draws", "draws.ndjson"],
        ]
        .concat();
        arm.run(&args, "posterior.json");
        let args = [&["pareto"], &inputs[..], &["pareto.request.json"]].concat();
        let archive = arm.run(&args, "archive.json");
        let values: Vec<Value> = archive["members"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["values"].clone())
            .collect();
        results.push(json!({"draws": lines(&arm.dir.join("draws.ndjson")), "archive": values}));
    }
    for leaf in ["draws", "archive"] {
        assert_same(
            leaf,
            1e-3,
            &results[0][leaf],
            &results[1][leaf],
            &results[2][leaf],
        );
    }
}
