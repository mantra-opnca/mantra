//! The batched gradient's source compiled as C by this machine's compiler, against the engine's own
//! checkpointed adjoint to the bit (issue #484): the example library's `generic_ode` packages with
//! their own events and a hybrid network, on both explicit pairs.
#![cfg(unix)]

#[path = "../support/wide_network.rs"]
mod wide_network;

use std::collections::{BTreeSet, HashMap};
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use mantra_engine::contracted_adjoint::batch::{
    GradientBatch, LaneSweep, RecordCotangents, SweepLanes, SweepOperation, SweepProblem,
};
use mantra_engine::contracted_adjoint::ExplicitAdjoint;
use mantra_engine::ode_batch::{LaneStates, OdeBatchBackend, OdeBatchProblem, OdeLanes};
use mantra_exec::Axis;
use mantra_kernel_cuda::gradient::source;
use mantra_kernel_cuda::gradient_lanes::{pack, Arrays};
use mantra_model::{load_model_package, GenericOdeSolverMethod, GenericOdeSolverPolicy};

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Run = unsafe extern "C" fn(*const Arrays, c_int, c_int);

#[derive(Default)]
struct HostSweeps {
    /// The kinds of operation the schedules asked had.
    met: Mutex<BTreeSet<&'static str>>,
    kernels: Mutex<HashMap<String, usize>>,
}

impl HostSweeps {
    fn kernel(&self, text: String) -> Run {
        let mut kernels = self.kernels.lock().unwrap();
        // The tests of this file run side by side, each with kernels of its own.
        static KERNELS: AtomicUsize = AtomicUsize::new(0);
        let address = *kernels.entry(text).or_insert_with_key(|text| {
            let count = KERNELS.fetch_add(1, Ordering::Relaxed);
            let stem = std::env::temp_dir().join(format!(
                "mantra-host-gradient-{}-{count}",
                std::process::id()
            ));
            let (file, library) = (stem.with_extension("c"), stem.with_extension("so"));
            std::fs::write(&file, text).unwrap();
            let status = std::process::Command::new("cc")
                .args([
                    "-std=c99",
                    "-O1",
                    "-ffp-contract=off",
                    "-w",
                    "-shared",
                    "-fPIC",
                    "-o",
                ])
                .args([&library, &file])
                .arg("-lm")
                .status()
                .unwrap();
            assert!(status.success(), "{} did not compile", file.display());
            let path = CString::new(library.to_str().unwrap()).unwrap();
            // SAFETY: loads the library just built and looks up the one function it exports.
            let run = unsafe { dlsym(dlopen(path.as_ptr(), 2), c"run".as_ptr()) };
            assert!(!run.is_null());
            let _ = (std::fs::remove_file(&file), std::fs::remove_file(&library));
            run as usize
        });
        // SAFETY: the address is `run`'s, whose parameters `Run` lists.
        unsafe { std::mem::transmute::<usize, Run>(address) }
    }
}

impl OdeBatchBackend for HostSweeps {
    fn name(&self) -> String {
        "host C".into()
    }

    fn solve(&self, _: &OdeBatchProblem, _: &OdeLanes) -> Result<Vec<LaneStates>, String> {
        Err("only gradients are asked here".into())
    }

    fn sweep(
        &self,
        problem: &SweepProblem,
        lanes: &SweepLanes,
        records: &RecordCotangents<'_>,
    ) -> Result<Vec<LaneSweep>, String> {
        let (mut text, room) = source(problem).map_err(|why| why.to_string())?;
        text.push_str(
            "void run(const SweepArrays *a, int backward, int attempts) {\n\
             for (int lane = 0; lane < a->lanes; lane++)\n\
             if (backward) backward_lane(a, lane, attempts); else forward_lane(a, lane, attempts);\n}\n",
        );
        let run = self.kernel(text);
        let operations = lanes.schedules.iter().flat_map(|of| &of.operations);
        self.met
            .lock()
            .unwrap()
            .extend(operations.map(|operation| match operation {
                SweepOperation::Solve { at_start: 0, .. } => "solve",
                SweepOperation::Solve { .. } => "solve with a target at its start",
                SweepOperation::Read { solved: true, .. } => "read before a solve",
                SweepOperation::Read { .. } => "read alone",
                SweepOperation::Jump { .. } => "jump",
                SweepOperation::Rate { .. } => "rate",
                SweepOperation::Leaf { .. } => "leaf",
                SweepOperation::Reset { .. } => "reset",
            }));
        // Little room at first, so that lanes outgrow it.
        let mut capacity = 32;
        loop {
            let mut packed = pack(problem, lanes, room);
            let mut own = packed.own(capacity);
            // A few steps a launch, so that lanes stop and go on in the middle of a run.
            while packed.states.iter().any(|state| state.is_running()) {
                // SAFETY: the arrays have the sizes the source indexes.
                unsafe { run(&packed.arrays(&mut own, &[], &[]), 0, 7) }
            }
            if packed.is_full() {
                capacity *= 4;
                continue;
            }
            let RecordCotangents::Host(score) = records;
            let predictions = packed.predictions(lanes, &own.prediction);
            let given: Vec<_> = predictions
                .iter()
                .enumerate()
                .map(|(lane, predictions)| score(lane, predictions.as_ref()?))
                .collect();
            let (cotangents, scored) = packed.turn(lanes, &given);
            own.z.fill(0.0);
            own.last.fill(0.0);
            while packed.states.iter().any(|state| state.is_running()) {
                // SAFETY: as above.
                unsafe { run(&packed.arrays(&mut own, &cotangents, &scored), 1, 5) }
            }
            return Ok(packed.unpack(lanes, &given, &own.total, &own.closed));
        }
    }
}

const WIDE: &str = "two hidden layers of 32";

fn latent(width: usize, item: usize) -> Vec<f64> {
    (0..width)
        .map(|at| ((item * 7 + at * 3 + 1) % 11) as f64 / 20.0 - 0.25)
        .collect()
}

/// Every package's gradients on `method`: `(package, items at the back end, items)`.
fn hold(method: GenericOdeSolverMethod) -> Vec<(String, usize, usize)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut sources: Vec<(PathBuf, PathBuf)> = std::fs::read_dir(root.join("examples/models"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| (path.join("model.json"), path.join("events.json")))
        .filter(|(_, events)| events.is_file())
        .collect();
    sources.sort();
    let hybrid = |kind: &str| root.join(format!("fixtures/neural_hybrid_ode.{kind}.json"));
    sources.push((hybrid("model"), hybrid("events")));
    let mut sources: Vec<_> = sources
        .into_iter()
        .filter_map(|(model, events)| {
            let name = model.strip_prefix(&root).unwrap().display().to_string();
            Some((name, std::fs::read(&model).ok()?, events))
        })
        .collect();
    sources.push((
        WIDE.into(),
        wide_network::wide_network(32),
        hybrid("events"),
    ));
    let solver = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        ..Default::default()
    };
    let host = Arc::new(HostSweeps::default());
    let backend: Arc<dyn OdeBatchBackend> = host.clone();
    let mut held = Vec::new();
    for (name, package, events) in sources {
        let Some(plan) = load_model_package(&package)
            .ok()
            .and_then(|loaded| loaded.package.compile().ok())
            .filter(|plan| plan.ode_tape_leaf_ids().is_some())
        else {
            continue;
        };
        let mut events: serde_json::Value =
            serde_json::from_slice(&std::fs::read(events).unwrap()).unwrap();
        if name.contains("friberg") {
            // The declared start is restored while the model runs, and a record is missing.
            let records = events["records"].as_array_mut().unwrap();
            let at = |time: f64| move |record: &serde_json::Value| record["time"] == time;
            let reset = records.iter().position(at(240.0)).unwrap();
            let subject = records[reset]["subject"].clone();
            let missing = &mut records[reset - 1];
            missing["kind"] = "missing_observation".into();
            missing.as_object_mut().unwrap().remove("value");
            let row = records.len();
            records.insert(
                reset,
                serde_json::json!({"subject": subject, "time": 200.0, "order": null,
                    "source_row": row, "kind": "reset"}),
            );
        }
        let events = serde_json::to_vec(&events).unwrap();
        let events = mantra_data::load_event_document(&events).unwrap().document;
        let events = mantra_data::compile_event_document(&events).unwrap();
        let plan =
            mantra_engine::covariates::bind_series_backed_covariates(plan, &events.declarations)
                .unwrap();
        let batch = match GradientBatch::new(backend.clone(), &plan, solver) {
            Ok(batch) => batch,
            Err(why) => {
                println!("{name}: refused, {why}");
                continue;
            }
        };
        let engine = ExplicitAdjoint::new(&plan, solver).unwrap();
        let subjects: Vec<_> = events.subjects.iter().take(4).collect();
        let bound: Vec<_> = subjects
            .iter()
            .map(|subject| {
                mantra_engine::covariates::bind_subject_covariates(&plan, subject)
                    .unwrap()
                    .unwrap_or_else(|| plan.clone())
            })
            .collect();
        let mut etas: Vec<_> = (0..subjects.len() * 3)
            .map(|item| latent(plan.eta_ids.len(), item))
            .collect();
        // Far from any effect: a solve or a likelihood fails, and the engine says why.
        etas.push(vec![200.0; plan.eta_ids.len()]);
        let items: Vec<_> = etas
            .iter()
            .enumerate()
            .map(|(item, eta)| {
                let subject = item % subjects.len();
                (&bound[subject], subjects[subject], eta.as_slice())
            })
            .collect();
        let expected = mantra_exec::map(Axis::Point, &items, |(plan, subject, eta)| {
            engine.observation_gradient(plan, subject, eta, solver)
        });
        let (found, report) = batch.evaluate(&items);
        for (item, (found, expected)) in found.iter().zip(&expected).enumerate() {
            match (found, expected) {
                (Ok(found), Ok(expected)) => {
                    let bits = |of: &(f64, Vec<f64>)| -> Vec<u64> {
                        std::iter::once(&of.0)
                            .chain(&of.1)
                            .map(|number| number.to_bits())
                            .collect()
                    };
                    assert_eq!(bits(found), bits(expected), "{name}, item {item}");
                }
                (Err(found), Err(expected)) => assert_eq!(found.to_string(), expected.to_string()),
                _ => panic!("{name}, item {item}: {found:?} against {expected:?}"),
            }
        }
        println!(
            "{name}: {} of {}; {:?}",
            report.solved,
            items.len(),
            report.engine
        );
        held.push((name, report.solved, items.len() - 1));
    }
    let met = host.met.lock().unwrap();
    assert_eq!(met.len(), 8, "{met:?}");
    held
}

fn holds_most(held: &[(String, usize, usize)]) {
    let whole = held.iter().filter(|(_, solved, items)| solved >= items);
    assert!(whole.count() * 10 >= held.len() * 8, "{held:?}");
    for wanted in ["friberg", "neural_hybrid", WIDE] {
        let of = held.iter().find(|(name, ..)| name.contains(wanted));
        assert!(
            of.is_some_and(|(_, solved, items)| solved >= items),
            "{wanted}"
        );
    }
}

#[test]
fn a_batched_gradient_is_the_engine_s_on_the_pair_with_a_continuous_extension() {
    holds_most(&hold(GenericOdeSolverMethod::Tsit45Jet));
}

#[test]
fn a_batched_gradient_is_the_engine_s_on_the_pair_that_lands_on_every_record() {
    holds_most(&hold(GenericOdeSolverMethod::Vern7Jet));
}
