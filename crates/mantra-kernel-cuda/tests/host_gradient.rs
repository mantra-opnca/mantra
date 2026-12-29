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
use mantra_kernel_cuda::gradient_lanes::{in_batches, pack, Arrays, Own, Packed};
use mantra_model::{load_model_package, GenericOdeSolverMethod};

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Run = unsafe extern "C" fn(*const Arrays, c_int, c_int, c_int);

struct HostSweeps {
    /// The kinds of operation the schedules asked had.
    met: Mutex<BTreeSet<&'static str>>,
    kernels: Mutex<HashMap<String, usize>>,
    /// The room for steps a lane starts with, and each batch run: its lanes and their room.
    kept: AtomicUsize,
    runs: Mutex<Vec<(usize, usize)>>,
}

impl Default for HostSweeps {
    /// Little room, so that lanes outgrow it.
    fn default() -> Self {
        Self {
            met: Mutex::default(),
            kernels: Mutex::default(),
            kept: AtomicUsize::new(32),
            runs: Mutex::default(),
        }
    }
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
            "void run(const SweepArrays *a, int mode, int forward, int back) {\n\
             for (int lane = 0; lane < a->lanes; lane++) run_lane(a, lane, mode, forward, back);\n}\n",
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
        let laws = match records {
            RecordCotangents::Laws(laws) => Some(*laws),
            RecordCotangents::Host(_) => None,
        };
        let by = if laws.is_some() {
            "by law"
        } else {
            "by the host"
        };
        self.met.lock().unwrap().insert(by);
        // The memory of a few thousand steps, whatever a lane's room.
        let fit = |capacity: usize| (1 << 20) / capacity;
        in_batches(lanes.schedule.len(), &self.kept, fit, |places, capacity| {
            self.runs.lock().unwrap().push((places.len(), capacity));
            let mut packed = pack(problem, lanes, places, laws, room);
            let mut own = packed.own(capacity);
            // A few steps a launch, so that lanes stop and go on in the middle of a run.
            let launch = |packed: &mut Packed, own: &mut Own, mode: c_int| {
                while packed.states.iter().any(|state| state.is_running()) {
                    // SAFETY: the arrays have the sizes the source indexes.
                    unsafe { run(&packed.arrays(own), mode, 7, 5) }
                }
            };
            match records {
                RecordCotangents::Laws(_) => launch(&mut packed, &mut own, 2),
                RecordCotangents::Host(score) => {
                    launch(&mut packed, &mut own, 0);
                    let predictions = packed.predictions(lanes, &own.prediction);
                    let given: Vec<_> = predictions
                        .iter()
                        .zip(places)
                        .map(|(predictions, &place)| score(place, predictions.as_ref()?))
                        .collect();
                    (own.given, own.scored) = packed.turn(lanes, &given);
                    own.z.fill(0.0);
                    own.last.fill(0.0);
                    launch(&mut packed, &mut own, 1);
                }
            }
            let sums = laws.map(|_| own.sums.as_slice());
            let swept = packed.unpack(lanes, &own.total, &own.closed, sums);
            Ok((swept, packed.full()))
        })
    }
}

fn holds_most(method: GenericOdeSolverMethod) {
    let host = Arc::new(HostSweeps::default());
    let backend: Arc<dyn OdeBatchBackend> = host.clone();
    let held = outcomes(&backend, method, 4, 3, |_| ());
    for of in &held {
        println!(
            "{}: {} of {}; {}",
            of.package, of.solved, of.items, of.report
        );
        assert_eq!(of.different, 0, "{}", of.package);
    }
    let met = host.met.lock().unwrap();
    assert_eq!(met.len(), 10, "{met:?}");
    // One item of each is out of any solve's reach.
    let whole = |of: &&Outcome| of.solved >= of.items - 1;
    assert!(held.iter().filter(whole).count() * 10 >= held.len() * 8);
    for wanted in ["friberg", "neural_hybrid", WIDE] {
        let of = held.iter().find(|of| of.package.contains(wanted));
        assert!(of.as_ref().is_some_and(whole), "{wanted}");
    }
    // Left-censored records among the observed ones are scored where the solves are.
    for wanted in ["indirect-response-type-1", "viral-kinetics"] {
        let of = held.iter().find(|of| of.package.contains(wanted));
        let of = of.unwrap_or_else(|| panic!("{wanted}"));
        assert!(of.scored > 0 && of.scored == of.solved, "{}", of.report);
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
            let by_the_host: usize = report.unscored.values().sum();
            assert_eq!(report.scored + by_the_host, report.solved, "{report:?}");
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

/// A NUTS run whose gradients are the checkpointed adjoint's (issue #480), with the chains'
/// subjects taken together at the back end, is the run on the threads: the same bytes at any
/// thread count, though which chains shared a batch differs from run to run. The route differs
/// from the forward sensitivities' in the last digits, so it is taken only where it is declared,
/// and a run with a back end installed that did not declare it is refused by name.
#[test]
fn a_nuts_run_with_batched_gradients_is_the_run_without() {
    use mantra_engine::ode_batch::Installed;
    use mantra_fit::{FitConfig, OptimizerKind, PopulationObjective};
    use mantra_model::RuntimePolicy;
    use mantra_types::OdeGradientRealization;
    use serde_json::{json, Value};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/models");
    let read = |name: &str| std::fs::read(root.join("friberg-myelosuppression").join(name));
    let package = load_model_package(&read("model.json").unwrap()).unwrap();
    let plan = package.package.compile().unwrap();
    let events = mantra_data::load_event_document(&read("events.json").unwrap()).unwrap();
    let mut population = mantra_data::compile_event_document(&events.document).unwrap();
    population.subjects.truncate(3);
    let plan =
        mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
    let lognormal = |(parameter, mean): (&str, f64)| {
        json!({"kind": "scalar", "parameter": parameter, "measure": "natural",
               "family": {"kind": "lognormal", "mu": mantra_types::math::ln(mean), "sigma": 0.3}})
    };
    let mut factors: Vec<Value> = [
        ("CL", 35.0),
        ("V", 50.0),
        ("CIRC0", 5.05),
        ("MTT", 88.7),
        ("GAMMA", 0.161),
        ("SLOPE", 10.6),
        ("PROP_CP", 0.15),
        ("PROP_ANC", 0.273),
    ]
    .map(lognormal)
    .into();
    factors.push(json!({
        "kind": "inverse_wishart", "block": "IIV", "effects": ["ETA_CIRC0", "ETA_SLOPE"],
        "input": {"convention": "mode", "df": 8.0, "matrix": [[0.16, 0.0], [0.0, 0.3]]}
    }));
    let prior = json!({
        "schema_version": mantra_fit::population_prior::POPULATION_PRIOR_SCHEMA,
        "factors": factors
    });
    let config = FitConfig {
        population_objective: PopulationObjective::BayesianJointContinuous,
        population_prior: Some(Box::new(serde_json::from_value(prior).unwrap())),
        posterior_sampling: Some(mantra_fit::posterior_sampling::PosteriorSamplingPolicy {
            seed: 480,
            chains: 3,
            warmup: 3,
            draws: 4,
            retain_latent: true,
            nuts: Some(mantra_fit::posterior_sampling::nuts::NutsSettings {
                max_depth: 3,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..FitConfig::default()
    };
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.value_only = GenericOdeSolverMethod::Tsit45Jet;
    policy.generic_ode_solver.first_order = GenericOdeSolverMethod::Tsit45Jet;
    let run = |policy: &RuntimePolicy| {
        let optimizer = OptimizerKind::Nuts;
        // Without its wall times and the thread count it records.
        fn untimed(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    map.retain(|key, _| !key.ends_with("seconds") && key != "threads");
                    map.values_mut().for_each(untimed);
                }
                Value::Array(items) => items.iter_mut().for_each(untimed),
                _ => {}
            }
        }
        mantra_fit::stage::fit_stage("nuts", optimizer, &plan, &population, policy, &config).map(
            |stage| {
                let mut value = serde_json::to_value(&stage).unwrap();
                untimed(&mut value);
                value.to_string()
            },
        )
    };
    let forward = run(&policy).unwrap();
    policy.execution.ode_gradient = OdeGradientRealization::CheckpointedAdjoint;
    let alone = run(&policy).unwrap();
    // The declared route is named in the result, and is another route: not the forward bytes.
    assert!(alone.contains("checkpointed_adjoint"));
    assert!(alone != forward);
    for threads in [1, 4] {
        let mut policy = policy.clone();
        policy.num_threads = Some(threads);
        assert!(run(&policy).unwrap() == alone, "{threads} threads");
        let installed = Installed::new(Arc::new(HostSweeps::default()));
        let found = installed.run(|| run(&policy)).unwrap();
        assert!(found == alone, "{threads} threads, installed");
        let report = installed.report();
        println!("nuts, {threads} threads: {report:?}");
        assert!(report.solved > 0);
    }
    policy.execution.ode_gradient = OdeGradientRealization::Forward;
    let installed = Installed::new(Arc::new(HostSweeps::default()));
    let why = installed.run(|| run(&policy)).unwrap_err().to_string();
    assert!(
        why.contains("`--ode-gradient checkpointed_adjoint`"),
        "{why}"
    );
}

/// One lane that takes many more steps than the rest is run again alone with more room: the same
/// bits, nothing of the others repeated, and the room of the next batch as it was.
#[test]
fn a_long_lane_among_short_ones_is_run_again_alone() {
    use mantra_engine::contracted_adjoint::{batch::GradientBatch, ExplicitAdjoint};
    use mantra_model::GenericOdeSolverPolicy;

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let read = |name: &str| std::fs::read(root.join(name)).unwrap();
    let package = load_model_package(&read("neural_hybrid_ode.model.json")).unwrap();
    let plan = package.package.compile().unwrap();
    let events = mantra_data::load_event_document(&read("neural_hybrid_ode.events.json")).unwrap();
    let population = mantra_data::compile_event_document(&events.document).unwrap();
    let declared = &population.declarations;
    let plan = mantra_engine::covariates::bind_series_backed_covariates(plan, declared).unwrap();
    let subject = &population.subjects[0];
    let method = GenericOdeSolverMethod::Tsit45Jet;
    let solver = GenericOdeSolverPolicy {
        value_only: method,
        first_order: method,
        ..Default::default()
    };
    let (lanes, long) = (300, 123);
    let etas: Vec<Vec<f64>> = (0..lanes)
        .map(|lane| {
            let mut eta = vec![(lane % 7) as f64 / 50.0; plan.eta_ids.len()];
            if lane == long {
                eta[0] = 4.0;
            }
            eta
        })
        .collect();
    let host = Arc::new(HostSweeps {
        kept: AtomicUsize::new(256),
        ..HostSweeps::default()
    });
    let batch = GradientBatch::new(host.clone(), &plan, solver).unwrap();
    let engine = ExplicitAdjoint::new(&plan, solver).unwrap();
    let items: Vec<_> = etas
        .iter()
        .map(|eta| (&plan, subject, eta.as_slice()))
        .collect();
    let (found, report) = batch.evaluate(&items);
    let runs = host.runs.lock().unwrap().clone();
    println!("{runs:?} {report:?}");
    assert_eq!(report.solved, lanes);
    assert_eq!((report.scored, report.unscored.len()), (lanes, 0));
    for ((_, subject, eta), found) in items.iter().zip(&found) {
        let expected = engine.observation_gradient(&plan, subject, eta, solver);
        assert_eq!(found.as_ref().unwrap(), &expected.unwrap());
    }
    assert_eq!(runs[0], (lanes, 256));
    let again = &runs[1..];
    assert!((1..=5).contains(&again.len()), "{again:?}");
    let doubled = |(at, run): (usize, &(usize, usize))| *run == (1, 512 << at);
    assert!(again.iter().enumerate().all(doubled), "{again:?}");
    assert_eq!(host.kept.load(Ordering::Relaxed), 256);
}

/// The room grows where a real share of the lanes outgrew it, and a lane no room holds ends as it
/// is; every lane keeps its place.
#[test]
fn the_room_for_steps_follows_a_share_of_the_lanes_and_not_one() {
    use mantra_engine::ode_batch::LaneEnd;
    let run = |needs: &[usize], kept: &AtomicUsize| {
        let mut lanes_run = 0;
        let swept = in_batches::<()>(
            needs.len(),
            kept,
            |capacity| 4096 / capacity,
            |places, capacity| {
                lanes_run += places.len();
                let full = places.iter().copied().filter(|&at| needs[at] > capacity);
                let swept = places.iter().map(|&at| LaneSweep {
                    end: match needs[at] > capacity {
                        true => LaneEnd::Unfinished("full"),
                        false => LaneEnd::Done,
                    },
                    leaves: vec![at as f64],
                    amounts: Vec::new(),
                    records: None,
                });
                Ok((swept.collect(), full.collect()))
            },
        );
        let swept = swept.unwrap();
        for (at, swept) in swept.iter().enumerate() {
            assert_eq!(swept.leaves, [at as f64]);
            assert_eq!(swept.end == LaneEnd::Done, needs[at] <= 4096);
        }
        lanes_run
    };
    let kept = AtomicUsize::new(256);
    let mut needs = vec![200; 1000];
    needs[17] = 3000;
    assert_eq!(run(&needs, &kept), 1000 + 4);
    assert_eq!(kept.load(Ordering::Relaxed), 256);
    needs[18] = 9000;
    assert_eq!(run(&needs, &kept), 1000 + 4 + 4);
    assert_eq!(kept.load(Ordering::Relaxed), 256);
    for need in needs.iter_mut().skip(100).take(100) {
        *need = 400;
    }
    assert_eq!(run(&needs, &kept), 1000 + 100 + 2 * 4);
    assert_eq!(kept.load(Ordering::Relaxed), 512);
}
