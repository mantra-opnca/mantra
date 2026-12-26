//! The batched gradient's source compiled as C by this machine's compiler, against the engine's own
//! checkpointed adjoint to the bit (issue #484): the example library's `generic_ode` packages with
//! their own events and a hybrid network, on both explicit pairs.
#![cfg(unix)]

#[path = "../support/gradient_items.rs"]
mod gradient_items;
#[path = "../support/wide_network.rs"]
mod wide_network;

use std::collections::{BTreeSet, HashMap};
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gradient_items::{outcomes, Outcome, WIDE};
use mantra_engine::contracted_adjoint::batch::{
    LaneSweep, RecordCotangents, SweepLanes, SweepOperation, SweepProblem,
};
use mantra_engine::ode_batch::{LaneStates, OdeBatchBackend, OdeBatchProblem, OdeLanes};
use mantra_kernel_cuda::gradient::source;
use mantra_kernel_cuda::gradient_lanes::{pack, Arrays};
use mantra_model::{load_model_package, GenericOdeSolverMethod};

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
            let mut packed = pack(problem, lanes, 0..lanes.schedule.len(), room);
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

fn holds_most(method: GenericOdeSolverMethod) {
    let host = Arc::new(HostSweeps::default());
    let backend: Arc<dyn OdeBatchBackend> = host.clone();
    let held = outcomes(&backend, method, 4, 3);
    for of in &held {
        println!(
            "{}: {} of {}; {}",
            of.package, of.solved, of.items, of.report
        );
        assert_eq!(of.different, 0, "{}", of.package);
    }
    let met = host.met.lock().unwrap();
    assert_eq!(met.len(), 8, "{met:?}");
    // One item of each is out of any solve's reach.
    let whole = |of: &&Outcome| of.solved >= of.items - 1;
    assert!(held.iter().filter(whole).count() * 10 >= held.len() * 8);
    for wanted in ["friberg", "neural_hybrid", WIDE] {
        let of = held.iter().find(|of| of.package.contains(wanted));
        assert!(of.as_ref().is_some_and(whole), "{wanted}");
    }
}

#[test]
fn a_batched_gradient_is_the_engine_s_on_the_pair_with_a_continuous_extension() {
    holds_most(GenericOdeSolverMethod::Tsit45Jet);
}

#[test]
fn a_batched_gradient_is_the_engine_s_on_the_pair_that_lands_on_every_record() {
    holds_most(GenericOdeSolverMethod::Vern7Jet);
}

/// A variational run with its gradients taken together is the run without: the plain bound, steps
/// that cannot be evaluated and an encoder with a pretraining, at any thread count. A run whose
/// gradients no batch takes is refused by name.
#[test]
fn a_variational_run_with_batched_gradients_is_the_run_without() {
    use mantra_engine::ode_batch::Installed;
    use mantra_fit::{fit_variational, FitConfig, PopulationObjective, VariationalPolicy};
    use mantra_model::RuntimePolicy;
    use mantra_types::OdeGradientRealization;
    use serde_json::{json, Value};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let read = |name: &str| std::fs::read(root.join(name)).unwrap();
    let package = load_model_package(&read("neural_hybrid_ode.model.json")).unwrap();
    let plan = package.package.compile().unwrap();
    let events = mantra_data::load_event_document(&read("neural_hybrid_ode.events.json")).unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.value_only = GenericOdeSolverMethod::Tsit45Jet;
    policy.generic_ode_solver.first_order = GenericOdeSolverMethod::Tsit45Jet;
    policy.execution.ode_gradient = OdeGradientRealization::CheckpointedAdjoint;
    let run = |request: &Value, policy: &RuntimePolicy| {
        let rules: VariationalPolicy = serde_json::from_value(request.clone()).unwrap();
        let config = FitConfig {
            population_objective: PopulationObjective::GaussianVariationalBound,
            variational: Some(rules),
            ..FitConfig::default()
        };
        fit_variational(&plan, &population, policy, &config)
    };
    let plain = |rate: f64| {
        json!({"seed": 4, "family": {"kind": "structured"}, "draws": 2, "draw_rule": "fresh",
            "schedule": {"kind": "joint", "optimizer": "adam"},
            "posterior_optimizer": "natural_gradient",
            "adam": {"learning_rate": rate, "final_learning_rate": rate},
            "posterior_start": "prior", "iterations": 3, "gradient_tolerance": 1e-3,
            "posterior_tolerance": 1e-5, "evaluation_draws": 4})
    };
    let mut encoder = plain(0.01);
    encoder["amortization"] = json!({"observation_input": "typical_difference",
        "reads_doses": true, "initial_sd": 0.1, "batch_subjects": 2,
        "adam": {"learning_rate": 0.01, "final_learning_rate": 0.01},
        "pretraining_iterations": 2, "warmup_iterations": 1, "gap_steps": 0});
    for (name, request) in [
        ("plain", plain(0.01)),
        ("long steps", plain(40.0)),
        ("encoder", encoder),
    ] {
        let alone = serde_json::to_string(&run(&request, &policy).unwrap()).unwrap();
        for threads in [1, 4] {
            let mut policy = policy.clone();
            policy.num_threads = Some(threads);
            let installed = Installed::new(Arc::new(HostSweeps::default()));
            let found = installed.run(|| run(&request, &policy)).unwrap();
            assert!(serde_json::to_string(&found).unwrap() == alone, "{name}");
            let report = installed.report();
            println!("{name}, {threads} threads: {report:?}");
            assert!(report.solved > 0, "{name}");
        }
    }
    let refusal = |request: &Value, policy: &RuntimePolicy| {
        let installed = Installed::new(Arc::new(HostSweeps::default()));
        let refused = installed.run(|| run(request, policy));
        refused.unwrap_err().to_string()
    };
    let mut other = plain(0.01);
    other["draw_rule"] = "fixed".into();
    other["draws"] = 8.into();
    other["schedule"] = json!({"kind": "profiled", "posterior_steps": 1});
    let why = refusal(&other, &policy);
    assert!(why.contains("`joint` schedule"), "{why}");
    policy.execution.ode_gradient = OdeGradientRealization::Forward;
    let why = refusal(&plain(0.01), &policy);
    assert!(why.contains("`checkpointed_adjoint` route"), "{why}");
}
