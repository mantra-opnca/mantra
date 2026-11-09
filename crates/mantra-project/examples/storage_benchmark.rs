//! The run phase of the project storage benchmark (issue #291), driven by
//! `validation/scripts/project_storage_benchmark.py`.
//!
//! Records `--count` completed runs of the `explore` analysis into an existing project, numbered
//! from `--first`, through the calls a submitted step makes: the analysis is recorded from the
//! step's request and policy (`record_analysis`), the command's bundle builder holds the model,
//! the registered events and its outputs, `publish_run` publishes them as a run record under the
//! attempt id (what `Ctx::write_bundle` does under `--record-run`), and the attempt is recorded
//! completed, as the registrar records it. Each run's request, report and points are the
//! templates (a real `explore` run's outputs) with every number moved by a run-specific factor,
//! so no two runs share an output object and the outputs keep their real size. Prints one JSON
//! line per run with its wall time.
//!
//! ```text
//! storage_benchmark --project DIR --revision ID --view ID --events FILE --policy FILE \
//!     --request FILE --report FILE --points FILE --first N --count N
//! ```

use mantra_interop::bundle::{BundleEnvironment, RunBundleBuilder, RunBundleStatus};
use mantra_jobs::{ExitOutcome, JobId, JobState};
use mantra_project::register::{publish_run, record_analysis, AnalysisInputs};
use mantra_project::{
    Attempt, AttemptJob, ExecutionRecord, JobsRootKind, RuntimeRecord, Store, ATTEMPT_SCHEMA,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

const RECORDED_AT: &str = "2026-10-19T12:00:00Z";

fn perturb(value: &mut Value, factor: f64) {
    match value {
        Value::Number(n) => {
            if let Some(x) = n.as_f64().filter(|x| x.fract() != 0.0) {
                if let Some(moved) = serde_json::Number::from_f64(x * factor) {
                    *n = moved;
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|v| perturb(v, factor)),
        Value::Object(map) => map.values_mut().for_each(|v| perturb(v, factor)),
        _ => {}
    }
}

/// A JSON document (or NDJSON, one document per line) with every fractional number moved.
fn moved(bytes: &[u8], factor: f64, ndjson: bool) -> Vec<u8> {
    let text = std::str::from_utf8(bytes).expect("utf-8 template");
    if ndjson {
        let mut out = String::new();
        for line in text.lines().filter(|l| !l.is_empty()) {
            let mut value: Value = serde_json::from_str(line).expect("ndjson template line");
            perturb(&mut value, factor);
            out.push_str(&serde_json::to_string(&value).unwrap());
            out.push('\n');
        }
        out.into_bytes()
    } else {
        let mut value: Value = serde_json::from_str(text).expect("json template");
        perturb(&mut value, factor);
        let mut out = serde_json::to_vec_pretty(&value).unwrap();
        out.push(b'\n');
        out
    }
}

fn main() {
    let mut args: BTreeMap<String, String> = BTreeMap::new();
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        let name = flag
            .strip_prefix("--")
            .unwrap_or_else(|| panic!("unexpected `{flag}`"));
        args.insert(
            name.to_string(),
            argv.next().expect("a value after each flag"),
        );
    }
    let get = |name: &str| {
        args.get(name)
            .unwrap_or_else(|| panic!("--{name} is required"))
    };
    let read = |name: &str| std::fs::read(get(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let store = Store::open(&PathBuf::from(get("project"))).expect("open the project");
    let revision = store.revision(get("revision")).expect("revision");
    let view = store.view(get("view")).expect("view");
    let first: u64 = get("first").parse().expect("--first");
    let count: u64 = get("count").parse().expect("--count");
    let model_bytes = store.read_object(&revision.model.digest).expect("model");
    let events_bytes = read("events");
    let policy = read("policy");
    let (request, report, points) = (read("request"), read("report"), read("points"));
    let events_schema_version = store
        .data(&view.source)
        .expect("data")
        .events
        .map(|e| e.schema_version)
        .unwrap_or_default();
    let environment = BundleEnvironment {
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        rustc_version: "1.98.0".into(),
        cli_args: Vec::new(),
        git_commit: None,
        frontend: None,
    };
    for index in first..first + count {
        let started = Instant::now();
        let factor = 1.0 + index as f64 * 1e-9;
        let attempt_id =
            JobId::parse(&format!("explore-20261019-120000-{index:04x}")).expect("attempt id");
        let request_bytes = moved(&request, factor, false);
        let analysis = record_analysis(
            &store,
            &AnalysisInputs {
                command: "explore".into(),
                revision: &revision,
                view: &view,
                requests: BTreeMap::from([("request".to_string(), request_bytes.clone())]),
                runtime_policy: policy.clone(),
                arguments: Vec::new(),
                engine_version: env!("CARGO_PKG_VERSION").into(),
                events_schema_version: events_schema_version.clone(),
            },
        )
        .expect("record the analysis");
        let mut env = environment.clone();
        env.cli_args = vec![
            "mantra".into(),
            "explore".into(),
            "model.json".into(),
            "events.json".into(),
            "request.json".into(),
        ];
        // The command's builder: the events are the bytes it read, not a copy it makes.
        let builder = RunBundleBuilder::new(
            attempt_id.as_str(),
            "explore",
            RunBundleStatus::Success,
            env.clone(),
            model_bytes.clone(),
            events_bytes.clone(),
            policy.clone(),
        )
        .with_artifact(
            "request",
            "request.json",
            "surface_exploration_request",
            request_bytes,
        )
        .with_artifact(
            "report",
            "report.json",
            "surface_exploration_report",
            moved(&report, factor, false),
        )
        .with_artifact(
            "points",
            "points.ndjson",
            "surface_exploration_points",
            moved(&points, factor, true),
        );
        let publication =
            publish_run(&store, &builder, &attempt_id, RECORDED_AT.into()).expect("publish");
        let run = publication.record;
        let attempt = Attempt {
            schema_version: ATTEMPT_SCHEMA.into(),
            attempt_id: attempt_id.as_str().to_string(),
            analysis_id: analysis.analysis_id.clone(),
            fingerprint: analysis.fingerprint.clone(),
            job: Some(AttemptJob {
                job_id: attempt_id.as_str().to_string(),
                jobs_root: JobsRootKind::Project,
            }),
            execution: ExecutionRecord {
                state: JobState::Completed,
                started_at: Some(RECORDED_AT.into()),
                ended_at: Some(RECORDED_AT.into()),
                exit: Some(ExitOutcome::Exited { code: 0 }),
            },
            environment: run.environment.clone(),
            runtime: RuntimeRecord::default(),
            scientific_status: Some(run.status),
            warnings_count: run.warnings_count,
            failures_count: run.failures_count,
            run_id: Some(run.run_id.clone()),
            reused_from: None,
            failure: None,
            external: None,
            activity: None,
        };
        store.record_attempt(&attempt).expect("record the attempt");
        println!(
            "{}",
            serde_json::json!({
                "index": index,
                "attempt_id": attempt_id.as_str(),
                "run_id": run.run_id,
                "seconds": started.elapsed().as_secs_f64(),
            })
        );
    }
}
