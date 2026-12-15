//! Fixture 3 of issue #88's Phase 1: a `matrix_exponential` component on the device.
//! `fixtures/two_compartment_matrix_exponential`: two compartments, an IV bolus, one random
//! effect on clearance, additive normal error. Items are draws of the random effect.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::KeyedRng;
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};
use serde_json::{json, Value};

const MODEL: &str = "fixtures/two_compartment_matrix_exponential.model.json";
const EVENTS: &str = "fixtures/two_compartment_matrix_exponential.events.json";

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

pub fn run(root: &Path, context: &Arc<CudaContext>, threads: usize) -> Value {
    let model_bytes = std::fs::read(root.join(MODEL)).unwrap();
    let plan: ExecutableModelPlan = load_model_package(&model_bytes).unwrap().package.compile().unwrap();
    let package: Value = serde_json::from_slice(&model_bytes).unwrap();
    let events_bytes = std::fs::read(root.join(EVENTS)).unwrap();
    let population = compile_event_document(&load_event_document(&events_bytes).unwrap().document).unwrap();
    let subject = &population.subjects[0];
    let solver = RuntimePolicy::default().generic_ode_solver;

    // Flat columns from the event document; parameters from the package, structural ones in log.
    let raw: Value = serde_json::from_slice(&events_bytes).unwrap();
    let (mut time, mut value, mut kind) = (Vec::new(), Vec::new(), Vec::new());
    for record in raw["records"].as_array().unwrap() {
        time.push(record["time"].as_f64().unwrap());
        match record["kind"].as_str().unwrap() {
            "bolus_dose" => { kind.push(1i32); value.push(record["amount"].as_f64().unwrap()); }
            "observation" => { kind.push(0i32); value.push(record["value"].as_f64().unwrap()); }
            other => panic!("record kind {other} is outside the lowered form"),
        }
    }
    let parameter = |id: &str| {
        package["scientific_model"]["parameters"].as_array().unwrap().iter()
            .find(|p| p["id"] == id).unwrap()["value"].as_f64().unwrap()
    };
    let par = [parameter("CL").ln(), parameter("V1").ln(), parameter("Q").ln(), parameter("V2").ln(), parameter("SIGMA_ADD")];
    let records = time.len() as i32;

    let source = format!("{}{}", include_str!("kernel.cu"), include_str!("matexp.cu"));
    let ptx = compile_ptx_with_opts(source, CompileOptions { fmad: Some(false), ..Default::default() }).unwrap();
    let module = context.load_module(ptx).unwrap();
    let (gradient_fn, value_fn) = (module.load_function("mx_gradient").unwrap(), module.load_function("mx_value").unwrap());
    let stream = context.default_stream();
    let (d_time, d_value, d_kind, d_par) = (
        stream.clone_htod(&time).unwrap(), stream.clone_htod(&value).unwrap(),
        stream.clone_htod(&kind).unwrap(), stream.clone_htod(&par).unwrap(),
    );

    let mut sizes = Vec::new();
    for &n in &[4_096usize, 262_144] {
        let mut rng = KeyedRng::new(88, None, 0, &subject.subject.0, "accelerator_spike_matrix_exponential");
        let mut eta: Vec<f64> = (0..n).map(|_| 0.3 * rng.sample_standard_normal()).collect();
        eta[n / 2] = 800.0; // a draw that cannot be scored
        let count = n as i32;
        let config = LaunchConfig { grid_dim: (n.div_ceil(128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let device = |gradient: bool| {
            let mut seconds = Vec::new();
            let mut last = None;
            for _ in 0..7 {
                let start = Instant::now();
                let d_eta = stream.clone_htod(&eta).unwrap();
                let mut out = stream.alloc_zeros::<f64>(n).unwrap();
                let mut grad = stream.alloc_zeros::<f64>(if gradient { n * 6 } else { 1 }).unwrap();
                let mut status = stream.alloc_zeros::<i32>(n).unwrap();
                let mut launch = stream.launch_builder(if gradient { &gradient_fn } else { &value_fn });
                launch.arg(&d_time);
                launch.arg(&d_value);
                launch.arg(&d_kind);
                launch.arg(&records);
                launch.arg(&d_eta);
                launch.arg(&d_par);
                launch.arg(&mut out);
                if gradient {
                    launch.arg(&mut grad);
                }
                launch.arg(&mut status);
                launch.arg(&count);
                unsafe { launch.launch(config) }.unwrap();
                let result = (stream.clone_dtoh(&out).unwrap(), stream.clone_dtoh(&grad).unwrap(), stream.clone_dtoh(&status).unwrap());
                seconds.push(start.elapsed().as_secs_f64());
                last = Some(result);
            }
            (median(seconds), last.unwrap())
        };
        let (device_value_seconds, _) = device(false);
        let (device_gradient_seconds, (values, gradients, status)) = device(true);

        // The engine, per item: every item at 4,096, a prefix of 8,192 beyond that (scaled).
        let host_items = n.min(8_192);
        let host = |workers: usize| {
            let start = Instant::now();
            let chunk = host_items.div_ceil(workers);
            let results: Vec<Result<(f64, Vec<f64>), String>> = std::thread::scope(|scope| {
                let handles: Vec<_> = eta[..host_items].chunks(chunk).map(|part| {
                    let plan = &plan;
                    scope.spawn(move || part.iter().map(|e| {
                        mantra_engine::observation_nll_joint_gradient(plan, subject, &[*e], solver).map_err(|e| e.to_string())
                    }).collect::<Vec<_>>())
                }).collect();
                handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            (start.elapsed().as_secs_f64() * n as f64 / host_items as f64, results)
        };
        let (host_1, _) = host(1);
        let (host_n, reference) = host(threads);
        let (mut value_error, mut gradient_error, mut status_disagreements, mut rejected) = (0.0f64, 0.0f64, 0usize, 0usize);
        let mut host_failure = None;
        for (i, item) in reference.iter().enumerate() {
            match item {
                Ok((v, g)) => {
                    if status[i] != 0 { status_disagreements += 1; continue; }
                    value_error = value_error.max((values[i] - v).abs() / v.abs().max(1.0));
                    let scale = g.iter().fold(1.0f64, |m, x| m.max(x.abs()));
                    for (j, x) in g.iter().enumerate() {
                        gradient_error = gradient_error.max((gradients[i * 6 + j] - x).abs() / scale);
                    }
                }
                Err(reason) => {
                    rejected += 1;
                    host_failure = Some(reason.clone());
                    if status[i] == 0 { status_disagreements += 1; }
                }
            }
        }
        sizes.push(json!({
            "items": n, "host_items_run": host_items,
            "engine_gradient_seconds_1_thread": host_1, "engine_gradient_seconds_n_threads": host_n,
            "device_value_seconds": device_value_seconds, "device_gradient_seconds": device_gradient_seconds,
            "device_gradient_speedup_vs_engine_n_threads": host_n / device_gradient_seconds,
            "max_relative_value_error": value_error, "max_relative_gradient_error": gradient_error,
            "rejected_on_host": rejected, "rejected_on_device": status.iter().filter(|s| **s != 0).count(),
            "status_disagreements": status_disagreements, "host_failure": host_failure,
        }));
    }
    json!({
        "what": "matrix_exponential fixture: observation NLL and its gradient per draw, device against mantra-engine",
        "fixture": MODEL, "records": records, "coordinates": 6, "threads": threads,
        "device_method": "Pade [6/6], scaling to a 1-norm of 0.25, closed-form 2x2 solve, squaring",
        "engine_method": "Pade [6/6] scaling and squaring with LU (mantra_engine::matrix_exponential)",
        "not_compared": "no lowered CPU kernel was written for this family, so lowering and device gains are not separated here",
        "sizes": sizes,
    })
}
