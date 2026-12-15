//! The second backend candidate of issue #88's Phase 1: the spike's value kernel written once in
//! CubeCL and run on its CUDA and wgpu runtimes in f64, against the lowered CPU values the main
//! spike dumped. Usage: cubecl_candidate DUMP_DIR

use std::path::Path;
use std::time::Instant;

use cubecl::prelude::*;
use cubecl::Device;
use serde_json::{json, Value};

/// The observation NLL of one (subject, draw): the arithmetic of `lowered::subject_nll`, in its
/// order. `par` = [log CL, log V, log Ka, sigma_add, sigma_prop, half log 2 pi].
#[cube(launch_unchecked)]
fn nll_value<F: Float>(
    time: &[F],
    value: &[F],
    kind: &[u32],
    rec_off: &[u32],
    item_subject: &[u32],
    eta: &[F],
    par: &[F],
    out: &mut [F],
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let s = item_subject[i] as usize;
        let cl = F::exp(par[0] + eta[i * 3]);
        let v = F::exp(par[1] + eta[i * 3 + 1]);
        let ka = F::exp(par[2] + eta[i * 3 + 2]);
        let sa = par[3];
        let sp = par[4];
        let half = F::new(0.5);
        let k = cl / v;
        let gain = ka / (ka - k);
        let mut depot = F::new(0.0);
        let mut central = F::new(0.0);
        let mut nll = F::new(0.0);
        let mut t = F::new(0.0);
        let begin = rec_off[s] as usize;
        let end = rec_off[s + 1] as usize;
        for r in begin..end {
            let dt = time[r] - t;
            if dt > F::new(0.0) {
                let ed = F::exp(ka * (-dt));
                let ek = F::exp(k * (-dt));
                central = central * ek + depot * gain * (ek - ed);
                depot = depot * ed;
                t = time[r];
            }
            if kind[r] == 1 {
                depot = depot + value[r];
            } else {
                let f = central / v;
                let sd_prop = sp * f;
                let var = sa * sa + sd_prop * sd_prop;
                let res = value[r] - f;
                nll = nll + ((F::ln(var) * half + res * res / var * half) + par[5]);
            }
        }
        out[i] = nll;
    }
}

fn f64s(path: &Path) -> Vec<f64> {
    std::fs::read(path).unwrap().chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn u32s(path: &Path) -> Vec<u32> {
    std::fs::read(path).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

struct Columns {
    time: Vec<f64>,
    value: Vec<f64>,
    kind: Vec<u32>,
    rec_off: Vec<u32>,
    item_subject: Vec<u32>,
    eta: Vec<f64>,
    par: Vec<f64>,
    reference: Vec<f64>,
}

fn run(device: &Device, c: &Columns) -> Value {
    let start = Instant::now();
    let client = device.client();
    let client_seconds = start.elapsed().as_secs_f64();
    let n = c.reference.len();
    let statics = (
        client.create_from_slice(f64::as_bytes(&c.time)),
        client.create_from_slice(f64::as_bytes(&c.value)),
        client.create_from_slice(u32::as_bytes(&c.kind)),
        client.create_from_slice(u32::as_bytes(&c.rec_off)),
        client.create_from_slice(f64::as_bytes(&c.par)),
    );
    let mut once = || {
        let start = Instant::now();
        let items = client.create_from_slice(u32::as_bytes(&c.item_subject));
        let eta = client.create_from_slice(f64::as_bytes(&c.eta));
        let out = client.empty(n * core::mem::size_of::<f64>());
        unsafe {
            nll_value::launch_unchecked::<f64>(
                &client,
                CubeCount::Static(n.div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(statics.0.clone(), c.time.len()),
                BufferArg::from_raw_parts(statics.1.clone(), c.value.len()),
                BufferArg::from_raw_parts(statics.2.clone(), c.kind.len()),
                BufferArg::from_raw_parts(statics.3.clone(), c.rec_off.len()),
                BufferArg::from_raw_parts(items, n),
                BufferArg::from_raw_parts(eta, n * 3),
                BufferArg::from_raw_parts(statics.4.clone(), c.par.len()),
                BufferArg::from_raw_parts(out.clone(), n),
            )
        };
        let bytes = client.read_one(out).unwrap();
        (start.elapsed().as_secs_f64(), f64::from_bytes(&bytes).to_vec())
    };
    let (cold_seconds, _) = once();
    let mut warm: Vec<f64> = Vec::new();
    let mut values = Vec::new();
    for _ in 0..7 {
        let (seconds, got) = once();
        warm.push(seconds);
        values = got;
    }
    warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bitwise = values.iter().zip(&c.reference).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    let error = values.iter().zip(&c.reference).fold(0.0f64, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1.0)));
    json!({
        "ran": true, "items": n, "client_seconds": client_seconds, "cold_first_launch_seconds": cold_seconds,
        "warm_end_to_end_seconds": warm[warm.len() / 2],
        "max_relative_error_vs_lowered_cpu": error,
        "bitwise_equal_fraction": bitwise as f64 / n as f64,
    })
}

fn main() {
    let dir = std::env::args().nth(1).expect("usage: cubecl_candidate DUMP_DIR");
    let dir = Path::new(&dir);
    let columns = Columns {
        time: f64s(&dir.join("time.f64")),
        value: f64s(&dir.join("value.f64")),
        kind: u32s(&dir.join("kind.u32")),
        rec_off: u32s(&dir.join("rec_off.u32")),
        item_subject: u32s(&dir.join("item_subject.u32")),
        eta: f64s(&dir.join("eta.f64")),
        par: f64s(&dir.join("par.f64")),
        reference: f64s(&dir.join("reference.f64")),
    };
    let which = std::env::args().nth(2).unwrap_or_else(|| "cuda".into());
    let device = match which.as_str() {
        "cuda" => Device::cuda(0).map_err(|e| e.to_string()),
        "vulkan" => Device::vulkan(cubecl::device::WgpuDeviceKind::DiscreteGpu(0)).map_err(|e| e.to_string()),
        "dx12" => Device::dx12(cubecl::device::WgpuDeviceKind::DiscreteGpu(0)).map_err(|e| e.to_string()),
        other => Err(format!("unknown runtime {other}")),
    };
    let report = match device {
        Err(reason) => json!({"ran": false, "refused": reason}),
        Ok(device) => {
            let columns = std::panic::AssertUnwindSafe(&columns);
            match std::panic::catch_unwind(|| run(&device, &columns)) {
                Ok(report) => report,
                Err(panic) => json!({"ran": false, "refused": panic.downcast_ref::<String>().cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))}),
            }
        }
    };
    println!("{}", serde_json::to_string_pretty(&json!({"runtime": which, "cubecl": "0.11.4", "precision": "f64", "result": report})).unwrap());
}
