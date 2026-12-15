//! Accelerator spike (issue #88, Phase 1): the observation term of a one-compartment plan and its
//! first-order gradient for many latent draws per subject, on a CUDA device in f64, held to the
//! host engine's numbers item by item.
//!
//!     accelerator_spike ROOT [--draws 1,16,256,4096] [--threads N] [--host-cap ITEMS]
//!
//! Writes one JSON object to stdout. Nothing here is on a production path.

mod backend;
mod contract;
mod louis;
mod lowered;
mod matexp;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use mantra_data::{compile_event_document, load_event_document, EventKind, SubjectEvents};
use mantra_engine::KeyedRng;
use mantra_exec::Axis;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use mantra_types::DoseAdministration;
use serde_json::{json, Value};

const MODEL: &str = "validation/large_scale/fixtures/sparse_multidose_study.model.json";
const EVENTS: &str = "validation/large_scale/fixtures/sparse_multidose_study.events.json";
const KERNEL: &str = include_str!("kernel.cu");
const NP: usize = 8;
const Q: usize = 3;

/// The flat columns a device is handed: no plan, no identifiers.
struct Packed {
    time: Vec<f64>,
    value: Vec<f64>,
    kind: Vec<i32>,
    rec_off: Vec<i32>,
    /// [log CL, log V, log Ka, sigma_add, sigma_prop]
    par: Vec<f64>,
}

/// Lowers the one supported form, or says why not. The form is checked on the package's own
/// graph because this spike hand-writes one kernel; a general lowering would compile the plan's
/// individual-parameter tape.
fn pack(package: &Value, subjects: &[SubjectEvents]) -> Result<Packed, String> {
    let model = &package["scientific_model"];
    let component = &model["components"][0];
    if model["components"].as_array().map(Vec::len) != Some(1)
        || component["kind"] != "one_compartment_linear"
        || component["administration"] != "extravascular_first_order"
    {
        return Err("not a single one_compartment_linear extravascular component".into());
    }
    let endpoint = &model["endpoints"][0];
    if model["endpoints"].as_array().map(Vec::len) != Some(1)
        || endpoint["likelihood"]["kind"] != "combined_normal"
    {
        return Err("not a single combined_normal endpoint".into());
    }
    let parameter = |id: &str| -> Result<f64, String> {
        model["parameters"]
            .as_array()
            .and_then(|all| all.iter().find(|p| p["id"] == id))
            .and_then(|p| p["value"].as_f64())
            .ok_or_else(|| format!("parameter {id} not found"))
    };
    let mut par = Vec::new();
    for (role, effect_at) in [("clearance", 0), ("volume", 1), ("absorption_rate", 2)] {
        let id = component[role].as_str().ok_or("component role missing")?;
        let individual = model["individual_parameters"]
            .as_array()
            .and_then(|all| all.iter().find(|p| p["id"] == id))
            .ok_or("individual parameter missing")?;
        let expression = &individual["expression"];
        let args = &expression["args"];
        let effects = &model["random_effects"][0]["effects"];
        if expression["op"] != "multiply"
            || args[0]["op"] != "fixed"
            || args[1]["op"] != "exp"
            || args[1]["arg"]["op"] != "random_effect"
            || args[1]["arg"]["id"] != effects[effect_at]
        {
            return Err(format!("{id} is not fixed * exp(effect {effect_at})"));
        }
        par.push(parameter(args[0]["id"].as_str().unwrap())?.ln());
    }
    par.push(parameter(endpoint["likelihood"]["sigma_add"].as_str().unwrap())?);
    par.push(parameter(endpoint["likelihood"]["sigma_prop"].as_str().unwrap())?);

    let (mut time, mut value, mut kind, mut rec_off) = (vec![], vec![], vec![], vec![0i32]);
    for subject in subjects {
        for record in &subject.events {
            match &record.event {
                EventKind::Dose {
                    administration: DoseAdministration::Extravascular,
                    amount: Some(amount),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    ..
                } => {
                    kind.push(1);
                    value.push(*amount);
                }
                EventKind::Observation { value: observed } => {
                    kind.push(0);
                    value.push(*observed);
                }
                other => return Err(format!("record kind not lowered: {other:?}")),
            }
            time.push(record.time);
        }
        rec_off.push(time.len() as i32);
    }
    Ok(Packed {
        time,
        value,
        kind,
        rec_off,
        par,
    })
}

struct Device {
    stream: Arc<CudaStream>,
    value_fn: CudaFunction,
    gradient_fn: CudaFunction,
    add_one: CudaFunction,
    hessian_fn: CudaFunction,
    simulate_fn: CudaFunction,
    time: CudaSlice<f64>,
    value: CudaSlice<f64>,
    kind: CudaSlice<i32>,
    rec_off: CudaSlice<i32>,
    par: CudaSlice<f64>,
}

struct DeviceOutcome {
    nll: Vec<f64>,
    gradient: Option<Vec<f64>>,
    status: Vec<i32>,
    upload: f64,
    compute: f64,
    download: f64,
}

impl Device {
    fn run(&self, item_subject: &[i32], eta: &[f64], gradient: bool) -> DeviceOutcome {
        let n = item_subject.len();
        let stream = &self.stream;
        let start = Instant::now();
        let items = stream.clone_htod(item_subject).unwrap();
        let etas = stream.clone_htod(eta).unwrap();
        let mut out = stream.alloc_zeros::<f64>(n).unwrap();
        let mut status = stream.alloc_zeros::<i32>(n).unwrap();
        let mut grad = gradient.then(|| stream.alloc_zeros::<f64>(n * NP).unwrap());
        stream.synchronize().unwrap();
        let upload = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let count = n as i32;
        let config = blocks(n);
        let function = if gradient {
            &self.gradient_fn
        } else {
            &self.value_fn
        };
        let mut launch = stream.launch_builder(function);
        launch.arg(&self.time);
        launch.arg(&self.value);
        launch.arg(&self.kind);
        launch.arg(&self.rec_off);
        launch.arg(&items);
        launch.arg(&etas);
        launch.arg(&self.par);
        launch.arg(&mut out);
        if let Some(grad) = grad.as_mut() {
            launch.arg(grad);
        }
        launch.arg(&mut status);
        launch.arg(&count);
        unsafe { launch.launch(config) }.unwrap();
        stream.synchronize().unwrap();
        let compute = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let nll = stream.clone_dtoh(&out).unwrap();
        let status = stream.clone_dtoh(&status).unwrap();
        let gradient = grad.map(|grad| stream.clone_dtoh(&grad).unwrap());
        let download = start.elapsed().as_secs_f64();
        DeviceOutcome {
            nll,
            gradient,
            status,
            upload,
            compute,
            download,
        }
    }

    /// Value, gradient and packed Hessian per item; seconds end to end.
    fn hessian(&self, item_subject: &[i32], eta: &[f64]) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
        let n = item_subject.len();
        let stream = &self.stream;
        let start = Instant::now();
        let items = stream.clone_htod(item_subject).unwrap();
        let etas = stream.clone_htod(eta).unwrap();
        let mut out = stream.alloc_zeros::<f64>(n).unwrap();
        let mut grad = stream.alloc_zeros::<f64>(n * NP).unwrap();
        let mut hess = stream.alloc_zeros::<f64>(n * lowered::NH).unwrap();
        let mut status = stream.alloc_zeros::<i32>(n).unwrap();
        let count = n as i32;
        let mut launch = stream.launch_builder(&self.hessian_fn);
        launch.arg(&self.time);
        launch.arg(&self.value);
        launch.arg(&self.kind);
        launch.arg(&self.rec_off);
        launch.arg(&items);
        launch.arg(&etas);
        launch.arg(&self.par);
        launch.arg(&mut out);
        launch.arg(&mut grad);
        launch.arg(&mut hess);
        launch.arg(&mut status);
        launch.arg(&count);
        let config = LaunchConfig { grid_dim: (n.div_ceil(64) as u32, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
        unsafe { launch.launch(config) }.unwrap();
        let out = stream.clone_dtoh(&out).unwrap();
        let grad = stream.clone_dtoh(&grad).unwrap();
        let hess = stream.clone_dtoh(&hess).unwrap();
        let status = stream.clone_dtoh(&status).unwrap();
        (start.elapsed().as_secs_f64(), out, grad, hess, status)
    }

    /// Predictions and simulated values, `width` slots per item; seconds end to end.
    fn simulate(&self, item_subject: &[i32], eta: &[f64], eps: &[f64], width: usize) -> (f64, Vec<f64>, Vec<f64>, Vec<i32>) {
        let n = item_subject.len();
        let stream = &self.stream;
        let start = Instant::now();
        let items = stream.clone_htod(item_subject).unwrap();
        let etas = stream.clone_htod(eta).unwrap();
        let noise = stream.clone_htod(eps).unwrap();
        let mut pred = stream.alloc_zeros::<f64>(n * width).unwrap();
        let mut sim = stream.alloc_zeros::<f64>(n * width).unwrap();
        let mut status = stream.alloc_zeros::<i32>(n).unwrap();
        let (count, slots) = (n as i32, width as i32);
        let mut launch = stream.launch_builder(&self.simulate_fn);
        launch.arg(&self.time);
        launch.arg(&self.value);
        launch.arg(&self.kind);
        launch.arg(&self.rec_off);
        launch.arg(&items);
        launch.arg(&etas);
        launch.arg(&noise);
        launch.arg(&self.par);
        launch.arg(&mut pred);
        launch.arg(&mut sim);
        launch.arg(&mut status);
        launch.arg(&count);
        launch.arg(&slots);
        unsafe { launch.launch(blocks(n)) }.unwrap();
        let pred = stream.clone_dtoh(&pred).unwrap();
        let sim = stream.clone_dtoh(&sim).unwrap();
        let status = stream.clone_dtoh(&status).unwrap();
        (start.elapsed().as_secs_f64(), pred, sim, status)
    }

    /// One round trip of `n` doubles through a kernel that does nothing: what a dispatch costs.
    fn overhead(&self, n: usize) -> f64 {
        let host = vec![1.0f64; n];
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let start = Instant::now();
            let x = self.stream.clone_htod(&host).unwrap();
            let mut y = self.stream.alloc_zeros::<f64>(n).unwrap();
            let count = n as i32;
            let mut launch = self.stream.launch_builder(&self.add_one);
            launch.arg(&x);
            launch.arg(&mut y);
            launch.arg(&count);
            unsafe { launch.launch(blocks(n)) }.unwrap();
            let back = self.stream.clone_dtoh(&y).unwrap();
            assert_eq!(back[n - 1], 2.0);
            best = best.min(start.elapsed().as_secs_f64());
        }
        best
    }
}

/// One thread per item in blocks of 128: the gradient kernel's registers do not fit 1,024.
fn blocks(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n.div_ceil(128) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// `rounds` timings of `work`, the median.
fn timed<R>(rounds: usize, mut work: impl FnMut() -> R) -> (f64, R) {
    let mut seconds = Vec::new();
    let mut last = None;
    for _ in 0..rounds {
        let start = Instant::now();
        last = Some(work());
        seconds.push(start.elapsed().as_secs_f64());
    }
    (median(seconds), last.unwrap())
}

type HostItem = Result<(f64, Vec<f64>), String>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = Path::new(args.first().expect("ROOT"));
    let option = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|at| args.get(at + 1))
            .cloned()
    };
    let draws: Vec<usize> = option("--draws")
        .unwrap_or_else(|| "1,16,256,4096".into())
        .split(',')
        .map(|d| d.parse().unwrap())
        .collect();
    let threads: usize = option("--threads")
        .map(|t| t.parse().unwrap())
        .unwrap_or_else(|| std::thread::available_parallelism().unwrap().get());
    let host_cap: usize = option("--host-cap")
        .map(|t| t.parse().unwrap())
        .unwrap_or(76_800);

    let model_bytes = std::fs::read(root.join(MODEL)).unwrap();
    let plan: ExecutableModelPlan = load_model_package(&model_bytes)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let package: Value = serde_json::from_slice(&model_bytes).unwrap();
    let population = compile_event_document(
        &load_event_document(&std::fs::read(root.join(EVENTS)).unwrap())
            .unwrap()
            .document,
    )
    .unwrap();
    let subjects = &population.subjects;
    let solver = RuntimePolicy::default().generic_ode_solver;

    let start = Instant::now();
    let packed = pack(&package, subjects).expect("the plan is outside the lowered form");
    let pack_seconds = start.elapsed().as_secs_f64();

    // The packed columns, a set of draws and the lowered CPU values, for a second backend that is
    // built apart from this crate (`--dump DIR`).
    if let Some(dir) = args.iter().position(|a| a == "--dump").and_then(|i| args.get(i + 1)) {
        let dir = std::path::Path::new(dir);
        std::fs::create_dir_all(dir).unwrap();
        let f64s = |name: &str, v: &[f64]| {
            std::fs::write(dir.join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap()
        };
        let u32s = |name: &str, v: &[i32]| {
            std::fs::write(dir.join(name), v.iter().flat_map(|x| (*x as u32).to_le_bytes()).collect::<Vec<u8>>()).unwrap()
        };
        let per_subject = 256usize;
        let sd = [0.09f64.sqrt(), 0.04f64.sqrt(), 0.04f64.sqrt()];
        let (mut item_subject, mut eta, mut reference) = (Vec::new(), Vec::new(), Vec::new());
        for (s, subject) in subjects.iter().enumerate() {
            let mut rng = KeyedRng::new(88, None, 0, &subject.subject.0, "accelerator_spike");
            let (a, b) = (packed.rec_off[s] as usize, packed.rec_off[s + 1] as usize);
            for _ in 0..per_subject {
                item_subject.push(s as i32);
                let draw: Vec<f64> = sd.iter().map(|scale| scale * rng.sample_standard_normal()).collect();
                let value: f64 = lowered::subject_nll(&packed.time[a..b], &packed.value[a..b], &packed.kind[a..b], &draw, &packed.par);
                reference.push(value);
                eta.extend(draw);
            }
        }
        let mut par = packed.par.clone();
        par.push(0.918_938_533_204_672_8);
        f64s("time.f64", &packed.time);
        f64s("value.f64", &packed.value);
        u32s("kind.u32", &packed.kind);
        u32s("rec_off.u32", &packed.rec_off);
        u32s("item_subject.u32", &item_subject);
        f64s("eta.f64", &eta);
        f64s("par.f64", &par);
        f64s("reference.f64", &reference);
        println!("{}", json!({"dumped": dir, "items": reference.len(), "records": packed.time.len()}));
        return;
    }

    // Cold start: context, compile, module, static columns.
    let start = Instant::now();
    let context = CudaContext::new(0).unwrap();
    let context_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let ptx = compile_ptx_with_opts(
        KERNEL,
        CompileOptions {
            fmad: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    let compile_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let module = context.load_module(ptx).unwrap();
    let stream = context.default_stream();
    if args.iter().any(|a| a == "--matexp") {
        println!("{}", serde_json::to_string_pretty(&matexp::run(root, &context, 20)).unwrap());
        return;
    }
    if args.iter().any(|a| a == "--louis") {
        let device = backend::CudaBackend::new(&context);
        println!("{}", serde_json::to_string_pretty(&louis::run(&context, &device, 4096, 12)).unwrap());
        return;
    }
    if args.iter().any(|a| a == "--contract") {
        let device = backend::CudaBackend::new(&context);
        println!("{}", serde_json::to_string_pretty(&contract::run(&device)).unwrap());
        return;
    }
    let device = Device {
        value_fn: module.load_function("nll_value").unwrap(),
        gradient_fn: module.load_function("nll_gradient").unwrap(),
        add_one: module.load_function("add_one").unwrap(),
        hessian_fn: module.load_function("nll_hessian").unwrap(),
        simulate_fn: module.load_function("simulate").unwrap(),
        time: stream.clone_htod(&packed.time).unwrap(),
        value: stream.clone_htod(&packed.value).unwrap(),
        kind: stream.clone_htod(&packed.kind).unwrap(),
        rec_off: stream.clone_htod(&packed.rec_off).unwrap(),
        par: stream.clone_htod(&packed.par).unwrap(),
        stream: stream.clone(),
    };
    stream.synchronize().unwrap();
    let load_seconds = start.elapsed().as_secs_f64();

    let overhead: Vec<Value> = [1usize, 1_000, 100_000, 1_000_000, 10_000_000]
        .iter()
        .map(|&n| json!({"doubles": n, "round_trip_seconds": device.overhead(n)}))
        .collect();

    // Prior standard deviations, to scale the draws (host-generated, keyed per subject).
    let sd = [0.09f64.sqrt(), 0.04f64.sqrt(), 0.04f64.sqrt()];
    let mut sizes = Vec::new();
    for &per_subject in &draws {
        let n = subjects.len() * per_subject;
        let mut item_subject = Vec::with_capacity(n);
        let mut eta = Vec::with_capacity(n * Q);
        for (s, subject) in subjects.iter().enumerate() {
            let mut rng = KeyedRng::new(88, None, 0, &subject.subject.0, "accelerator_spike");
            for _ in 0..per_subject {
                item_subject.push(s as i32);
                for scale in sd {
                    eta.push(scale * rng.sample_standard_normal());
                }
            }
        }
        // One draw that cannot be scored, to see what each side says of it.
        let poisoned = (per_subject > 1).then_some(n / 2);
        if let Some(at) = poisoned {
            eta[at * Q] = 800.0;
        }

        device.run(&item_subject, &eta, true); // warm
        let (value_seconds, value_outcome) = timed(5, || device.run(&item_subject, &eta, false));
        let (gradient_seconds, gradient_outcome) =
            timed(5, || device.run(&item_subject, &eta, true));

        // The host, on the items it is asked for (every item up to the cap, then a stride).
        let stride = n.div_ceil(host_cap).max(1);
        let chosen: Vec<usize> = (0..n).step_by(stride).collect();
        let host = |threads: usize, gradient: bool| -> (f64, Vec<HostItem>) {
            timed(if chosen.len() > 20_000 { 1 } else { 3 }, || {
                mantra_engine::prepared::region(subjects, Some(threads), || {
                    mantra_exec::map(Axis::Draw, &chosen, |&i| -> HostItem {
                        let subject = &subjects[item_subject[i] as usize];
                        let at = &eta[i * Q..(i + 1) * Q];
                        if gradient {
                            mantra_engine::observation_nll_joint_gradient(
                                &plan, subject, at, solver,
                            )
                            .map_err(|e| e.to_string())
                        } else {
                            mantra_engine::observation_nll_at_eta(&plan, subject, at, solver)
                                .map(|v| (v, Vec::new()))
                                .map_err(|e| e.to_string())
                        }
                    })
                })
                .unwrap()
            })
        };
        let (host_value_1, _) = host(1, false);
        let (host_value_n, host_values) = host(threads, false);
        let (host_gradient_1, _) = host(1, true);
        let (host_gradient_n, host_gradients) = host(threads, true);
        // The CPU's best form for draws of one subject: the first-order pass in lanes.
        #[cfg(feature = "first_order_node_lanes")]
        let lanes_seconds = (per_subject >= 8 && chosen.len() == n).then(|| {
            timed(3, || {
                mantra_engine::prepared::region(subjects, Some(threads), || {
                    mantra_exec::map_indexed(Axis::Subject, subjects.len(), |s| {
                        let points: Vec<&[f64]> = (0..per_subject)
                            .map(|d| {
                                let i = s * per_subject + d;
                                &eta[i * Q..(i + 1) * Q]
                            })
                            .collect();
                        mantra_engine::lane_passes::observation_nll_joint_gradients_at(
                            &plan,
                            &subjects[s],
                            &points,
                            8,
                            solver,
                        )
                        .1
                    })
                })
                .unwrap()
            })
            .0
        });

        #[cfg(not(feature = "first_order_node_lanes"))]
        let lanes_seconds: Option<f64> = None;

        // The same lowered arithmetic on the host: every item, 1 and n threads.
        let lowered = |threads: usize, gradient: bool| -> (f64, Vec<(f64, [f64; NP])>) {
            timed(3, || {
                mantra_exec::scope(Some(threads), || {
                    mantra_exec::map_indexed(Axis::Draw, n, |i| {
                        let s = item_subject[i] as usize;
                        let (a, b) = (packed.rec_off[s] as usize, packed.rec_off[s + 1] as usize);
                        let at = &eta[i * Q..(i + 1) * Q];
                        if gradient {
                            let r: lowered::Dual = lowered::subject_nll(
                                &packed.time[a..b], &packed.value[a..b], &packed.kind[a..b], at, &packed.par);
                            (r.v, r.d)
                        } else {
                            let r: f64 = lowered::subject_nll(
                                &packed.time[a..b], &packed.value[a..b], &packed.kind[a..b], at, &packed.par);
                            (r, [0.0; NP])
                        }
                    })
                })
                .unwrap()
            })
        };
        let (lowered_value_1, _) = lowered(1, false);
        let (lowered_value_n, _) = lowered(threads, false);
        let (lowered_gradient_1, _) = lowered(1, true);
        let (lowered_gradient_n, lowered_items) = lowered(threads, true);
        let (mut lowered_error, mut lowered_bitwise) = (0.0f64, 0usize);
        for (i, (value, gradient)) in lowered_items.iter().enumerate() {
            if gradient_outcome.status[i] != 0 {
                continue;
            }
            if value.to_bits() == gradient_outcome.nll[i].to_bits() {
                lowered_bitwise += 1;
            }
            lowered_error = lowered_error.max((value - gradient_outcome.nll[i]).abs() / value.abs().max(1.0));
            let largest = gradient.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1.0);
            let device_gradient = &gradient_outcome.gradient.as_ref().unwrap()[i * NP..(i + 1) * NP];
            for (a, b) in device_gradient.iter().zip(gradient) {
                lowered_error = lowered_error.max((a - b).abs() / largest);
            }
        }

        // Agreement, item by item.
        let (mut value_error, mut gradient_error) = (0.0f64, 0.0f64);
        let (mut bitwise_values, mut status_disagreements, mut host_failed) = (0usize, 0, 0);
        let mut failure_example = None;
        for (at, &i) in chosen.iter().enumerate() {
            let accepted = gradient_outcome.status[i] == 0;
            match (&host_gradients[at], &host_values[at]) {
                (Ok((value, gradient)), Ok((value_only, _))) => {
                    let finite = value.is_finite() && gradient.iter().all(|g| g.is_finite());
                    if finite != accepted {
                        status_disagreements += 1;
                    }
                    if !finite || !accepted {
                        continue;
                    }
                    if value_outcome.nll[i].to_bits() == value_only.to_bits() {
                        bitwise_values += 1;
                    }
                    value_error = value_error
                        .max((value_outcome.nll[i] - value_only).abs() / value_only.abs().max(1.0))
                        .max((gradient_outcome.nll[i] - value).abs() / value.abs().max(1.0));
                    let largest = gradient.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1.0);
                    let device_gradient =
                        &gradient_outcome.gradient.as_ref().unwrap()[i * NP..(i + 1) * NP];
                    assert_eq!(gradient.len(), NP, "host gradient width");
                    for (a, b) in device_gradient.iter().zip(gradient) {
                        gradient_error = gradient_error.max((a - b).abs() / largest);
                    }
                }
                (Err(reason), _) | (_, Err(reason)) => {
                    host_failed += 1;
                    failure_example.get_or_insert_with(|| reason.clone());
                    if accepted {
                        status_disagreements += 1;
                    }
                }
            }
        }
        let scale = n as f64 / chosen.len() as f64;
        let device_sum: f64 = gradient_outcome
            .nll
            .iter()
            .zip(&gradient_outcome.status)
            .filter(|(_, s)| **s == 0)
            .map(|(v, _)| *v)
            .sum();
        sizes.push(json!({
            "draws_per_subject": per_subject,
            "items": n,
            "records_stepped": packed.time.len() * per_subject,
            "host_items_compared": chosen.len(),
            "device": {
                "value_seconds": value_seconds,
                "value_upload": value_outcome.upload,
                "value_compute": value_outcome.compute,
                "value_download": value_outcome.download,
                "gradient_seconds": gradient_seconds,
                "gradient_upload": gradient_outcome.upload,
                "gradient_compute": gradient_outcome.compute,
                "gradient_download": gradient_outcome.download,
                "rejected": gradient_outcome.status.iter().filter(|s| **s != 0).count(),
                "accepted_sum": device_sum,
            },
            "host": {
                "threads": threads,
                "value_seconds_1_thread": host_value_1 * scale,
                "value_seconds_n_threads": host_value_n * scale,
                "gradient_seconds_1_thread": host_gradient_1 * scale,
                "gradient_seconds_n_threads": host_gradient_n * scale,
                "gradient_seconds_n_threads_8_lanes": lanes_seconds,
                "extrapolated_from_items": (chosen.len() != n).then_some(chosen.len()),
                "failed": host_failed,
                "failure_example": failure_example,
            },
            "host_lowered": {
                "what": "the device kernel's arithmetic in Rust on the host, every item",
                "value_seconds_1_thread": lowered_value_1,
                "value_seconds_n_threads": lowered_value_n,
                "gradient_seconds_1_thread": lowered_gradient_1,
                "gradient_seconds_n_threads": lowered_gradient_n,
                "device_max_relative_error": lowered_error,
                "device_values_bitwise_equal": lowered_bitwise,
                "device_gradient_speedup_vs_1_thread": lowered_gradient_1 / gradient_seconds,
                "device_gradient_speedup_vs_n_threads": lowered_gradient_n / gradient_seconds,
                "device_value_speedup_vs_1_thread": lowered_value_1 / value_seconds,
                "device_value_speedup_vs_n_threads": lowered_value_n / value_seconds,
                "lowering_gain_gradient_1_thread": host_gradient_1 * scale / lowered_gradient_1,
            },
            "agreement": {
                "value_max_relative_error": value_error,
                "gradient_max_relative_error": gradient_error,
                "values_bitwise_equal": bitwise_values,
                "status_disagreements": status_disagreements,
                "poisoned_item": poisoned,
            },
            "speedup_end_to_end": {
                "value_vs_1_thread": host_value_1 * scale / value_seconds,
                "value_vs_n_threads": host_value_n * scale / value_seconds,
                "gradient_vs_1_thread": host_gradient_1 * scale / gradient_seconds,
                "gradient_vs_n_threads": host_gradient_n * scale / gradient_seconds,
                "gradient_vs_n_threads_8_lanes": lanes_seconds.map(|s| s / gradient_seconds),
            },
        }));
    }

    // Higher orders, at `--order-draws` draws per subject: what the mode search (second order)
    // and the Laplace closure (fourth order, Hessian grading) take per item.
    let order_draws: usize = option("--order-draws").map(|t| t.parse().unwrap()).unwrap_or(16);
    let orders = {
        let n = subjects.len() * order_draws;
        let mut item_subject = Vec::with_capacity(n);
        let mut eta = Vec::with_capacity(n * Q);
        for (s, subject) in subjects.iter().enumerate() {
            let mut rng = KeyedRng::new(88, None, 1, &subject.subject.0, "accelerator_spike");
            for _ in 0..order_draws {
                item_subject.push(s as i32);
                for scale in sd {
                    eta.push(scale * rng.sample_standard_normal());
                }
            }
        }
        device.hessian(&item_subject, &eta);
        let mut device_seconds = Vec::new();
        let mut device_out = None;
        for _ in 0..5 {
            let run = device.hessian(&item_subject, &eta);
            device_seconds.push(run.0);
            device_out = Some(run);
        }
        let (_, _, device_gradient, device_hessian, device_status) = device_out.unwrap();
        let engine2 = |threads: usize| {
            timed(3, || {
                mantra_engine::prepared::region(subjects, Some(threads), || {
                    mantra_exec::map_indexed(Axis::Draw, n, |i| {
                        mantra_engine::observation_nll_joint_gradient_hessian(
                            &plan, &subjects[item_subject[i] as usize], &eta[i * Q..(i + 1) * Q], solver)
                        .map_err(|e| e.to_string())
                    })
                })
                .unwrap()
            })
        };
        let engine4 = |threads: usize| {
            timed(1, || {
                mantra_engine::prepared::region(subjects, Some(threads), || {
                    mantra_exec::map_indexed(Axis::Draw, n, |i| {
                        mantra_engine::conditional_nll_joint_higher_order_derivatives(
                            &plan, &subjects[item_subject[i] as usize], &eta[i * Q..(i + 1) * Q],
                            mantra_model::GradingPolicy::Hessian, solver)
                        .is_ok()
                    })
                })
                .unwrap()
            })
            .0
        };
        let lowered2 = |threads: usize| {
            timed(3, || {
                mantra_exec::scope(Some(threads), || {
                    mantra_exec::map_indexed(Axis::Draw, n, |i| {
                        let s = item_subject[i] as usize;
                        let (a, b) = (packed.rec_off[s] as usize, packed.rec_off[s + 1] as usize);
                        let r: lowered::Dual2 = lowered::subject_nll(
                            &packed.time[a..b], &packed.value[a..b], &packed.kind[a..b],
                            &eta[i * Q..(i + 1) * Q], &packed.par);
                        r.h[0]
                    })
                })
                .unwrap()
            })
            .0
        };
        let (engine2_1, _) = engine2(1);
        let (engine2_n, engine_items) = engine2(threads);
        let mut error = 0.0f64;
        for (i, item) in engine_items.iter().enumerate() {
            let Ok((_, gradient, hessian)) = item else { continue };
            if device_status[i] != 0 { continue; }
            let largest = hessian.iter().flatten().fold(0.0f64, |m, g| m.max(g.abs())).max(1.0);
            let mut k = 0;
            for a in 0..NP {
                error = error.max((device_gradient[i * NP + a] - gradient[a]).abs() / largest);
                for b in a..NP {
                    error = error.max((device_hessian[i * lowered::NH + k] - hessian[a][b]).abs() / largest);
                    k += 1;
                }
            }
        }
        let device2 = median(device_seconds);
        let (lowered2_1, lowered2_n) = (lowered2(1), lowered2(threads));
        let (engine4_1, engine4_n) = (engine4(1), engine4(threads));
        json!({
            "items": n,
            "second_order": {
                "engine_seconds_1_thread": engine2_1,
                "engine_seconds_n_threads": engine2_n,
                "lowered_seconds_1_thread": lowered2_1,
                "lowered_seconds_n_threads": lowered2_n,
                "device_seconds": device2,
                "device_max_relative_error_vs_engine": error,
                "lowering_gain_1_thread": engine2_1 / lowered2_1,
                "device_vs_lowered_n_threads": lowered2_n / device2,
                "device_vs_engine_n_threads": engine2_n / device2,
            },
            "fourth_order_hessian_grading": {
                "engine_seconds_1_thread": engine4_1,
                "engine_seconds_n_threads": engine4_n,
                "microseconds_per_item_1_thread": engine4_1 * 1e6 / n as f64,
                "ratio_to_engine_second_order": engine4_1 / engine2_1,
            },
        })
    };

    // Simulation: replicates of the whole study (a VPC's or a trial simulation's inner loop).
    let replicate_counts: Vec<usize> = option("--replicates")
        .unwrap_or_else(|| "100,1000".into())
        .split(',')
        .map(|d| d.parse().unwrap())
        .collect();
    let width = subjects
        .iter()
        .map(|s| s.events.iter().filter(|r| matches!(r.event, EventKind::Observation { .. })).count())
        .max()
        .unwrap();
    let mut simulations = Vec::new();
    for &replicates in &replicate_counts {
        let n = subjects.len() * replicates;
        let start = Instant::now();
        let mut item_subject = Vec::with_capacity(n);
        let mut eta = Vec::with_capacity(n * Q);
        let mut eps = Vec::with_capacity(n * width);
        for replicate in 0..replicates {
            for (s, subject) in subjects.iter().enumerate() {
                let mut rng = KeyedRng::new(88, None, replicate, &subject.subject.0, "accelerator_spike_simulation");
                item_subject.push(s as i32);
                for scale in sd {
                    eta.push(scale * rng.sample_standard_normal());
                }
                for _ in 0..width {
                    eps.push(rng.sample_standard_normal());
                }
            }
        }
        let draw_seconds = start.elapsed().as_secs_f64();
        device.simulate(&item_subject, &eta, &eps, width);
        let mut device_seconds = Vec::new();
        let mut device_out = None;
        for _ in 0..5 {
            let run = device.simulate(&item_subject, &eta, &eps, width);
            device_seconds.push(run.0);
            device_out = Some(run);
        }
        let (_, device_pred, device_sim, _) = device_out.unwrap();
        let stride = n.div_ceil(host_cap).max(1);
        let chosen: Vec<usize> = (0..n).step_by(stride).collect();
        let engine = |threads: usize| {
            timed(1, || {
                mantra_engine::prepared::region(subjects, Some(threads), || {
                    mantra_exec::map(Axis::Replicate, &chosen, |&i| {
                        mantra_engine::simulate_subject(
                            &plan, &subjects[item_subject[i] as usize], &eta[i * Q..(i + 1) * Q], solver)
                        .map(|p| p.iter().map(|p| p.prediction).collect::<Vec<f64>>())
                        .map_err(|e| e.to_string())
                    })
                })
                .unwrap()
            })
        };
        let (engine_1, _) = engine(1);
        let (engine_n, engine_predictions) = engine(threads);
        let lowered = |threads: usize| {
            timed(3, || {
                mantra_exec::scope(Some(threads), || {
                    mantra_exec::map_indexed(Axis::Replicate, n, |i| {
                        let s = item_subject[i] as usize;
                        let (a, b) = (packed.rec_off[s] as usize, packed.rec_off[s + 1] as usize);
                        let (mut pred, mut sim) = ([0.0f64; 64], [0.0f64; 64]);
                        lowered::simulate(&packed.time[a..b], &packed.value[a..b], &packed.kind[a..b],
                            &eta[i * Q..(i + 1) * Q], &packed.par, &eps[i * width..(i + 1) * width],
                            &mut pred[..width], &mut sim[..width]);
                        sim[0]
                    })
                })
                .unwrap()
            })
            .0
        };
        let (lowered_1, lowered_n) = (lowered(1), lowered(threads));
        let (mut error, mut sim_error, mut observations) = (0.0f64, 0.0f64, 0usize);
        for (at, &i) in chosen.iter().enumerate() {
            let Ok(predictions) = &engine_predictions[at] else { continue };
            for (slot, f) in predictions.iter().enumerate() {
                observations += 1;
                error = error.max((device_pred[i * width + slot] - f).abs() / f.abs().max(1e-12));
                let sd_prop = packed.par[4] * f;
                let y = f + (packed.par[3] * packed.par[3] + sd_prop * sd_prop).sqrt() * eps[i * width + slot];
                sim_error = sim_error.max((device_sim[i * width + slot] - y).abs() / y.abs().max(1.0));
            }
        }
        let scale = n as f64 / chosen.len() as f64;
        let device_seconds = median(device_seconds);
        simulations.push(json!({
            "replicates": replicates,
            "items": n,
            "host_draw_seconds_1_thread": draw_seconds,
            "device_seconds": device_seconds,
            "engine_seconds_1_thread": engine_1 * scale,
            "engine_seconds_n_threads": engine_n * scale,
            "engine_items_timed": chosen.len(),
            "lowered_seconds_1_thread": lowered_1,
            "lowered_seconds_n_threads": lowered_n,
            "observations_compared": observations,
            "prediction_max_relative_error": error,
            "simulated_value_max_relative_error": sim_error,
            "device_vs_engine_n_threads": engine_n * scale / device_seconds,
            "device_vs_lowered_n_threads": lowered_n / device_seconds,
            "lowering_gain_1_thread": engine_1 * scale / lowered_1,
            "device_plus_draws_vs_engine_n_threads": engine_n * scale / (device_seconds + draw_seconds),
        }));
    }

    let report = json!({
        "what": "observation NLL and first-order gradient per (subject, draw): CUDA f64 against mantra-engine",
        "model": MODEL,
        "events": EVENTS,
        "subjects": subjects.len(),
        "records": packed.time.len(),
        "device": {
            "name": context.name().unwrap(),
            "memory_bytes": context.total_mem().unwrap(),
            "backend": "cudarc 0.19.10, NVRTC, fmad=false",
        },
        "cold_start_seconds": {
            "pack_columns": pack_seconds,
            "context": context_seconds,
            "compile_kernel": compile_seconds,
            "load_module_and_columns": load_seconds,
        },
        "dispatch_overhead": overhead,
        "sizes": sizes,
        "orders": orders,
        "simulations": simulations,
        "host_threads": threads,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
