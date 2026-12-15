//! A linear-Gaussian fixture with exact identities (issue #88, Phase 1, fixture 1).
//!
//! `y_ij = mu + eta_i + eps_ij`, `eta_i ~ N(0, omega)`, `eps_ij ~ N(0, sigma)`, parameters
//! `(mu, omega, sigma)` on their natural scale. The conditional law of `eta_i` is Gaussian in
//! closed form, so draws from it are exact, and both sides of
//!
//!     Fisher:  E[S_c | y] = S        Louis:  E[B_c | y] - Var[S_c | y] = I_obs
//!
//! are known: the left sides by Monte Carlo over draws (the device computes each draw's complete
//! -data score `S_c` and information `B_c`, and reduces them through the batch boundary), the
//! right sides from the marginal law `y_i ~ N(mu 1, sigma I + omega 1 1')`, differentiated here by
//! central differences of its closed-form log likelihood, which shares nothing with the device.

use std::sync::Arc;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use mantra_engine::KeyedRng;
use mantra_exec::backend::{dispatch, BatchOperation, BatchRequest, Fallback, HostBackend};
use mantra_types::ReductionOrder;
use serde_json::{json, Value};

use crate::backend::CudaBackend;

const KERNEL: &str = r#"
// Per (subject, draw): the complete-data score (3) and information (9, row by row).
extern "C" __global__ void complete_data(const double* y, const int* off, const int* item_subject,
                                         const double* eta, const double* par, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = item_subject[i];
    double mu = par[0], omega = par[1], sigma = par[2], e = eta[i];
    double sum_r = 0.0, sum_rr = 0.0;
    int count = off[s + 1] - off[s];
    for (int j = off[s]; j < off[s + 1]; ++j) { double r = y[j] - mu - e; sum_r += r; sum_rr += r * r; }
    double* o = out + (size_t)i * 12;
    o[0] = sum_r / sigma;
    o[1] = -1.0 / (2.0 * omega) + e * e / (2.0 * omega * omega);
    o[2] = -count / (2.0 * sigma) + sum_rr / (2.0 * sigma * sigma);
    o[3] = count / sigma;            o[4] = 0.0;                                             o[5] = sum_r / (sigma * sigma);
    o[6] = 0.0;                      o[7] = -1.0 / (2.0 * omega * omega) + e * e / (omega * omega * omega); o[8] = 0.0;
    o[9] = sum_r / (sigma * sigma);  o[10] = 0.0;                                            o[11] = -count / (2.0 * sigma * sigma) + sum_rr / (sigma * sigma * sigma);
}
"#;

/// The marginal log likelihood of one subject, in closed form.
fn marginal(y: &[f64], par: &[f64; 3]) -> f64 {
    let (mu, omega, sigma) = (par[0], par[1], par[2]);
    let n = y.len() as f64;
    let sum: f64 = y.iter().map(|v| v - mu).sum();
    let squares: f64 = y.iter().map(|v| (v - mu) * (v - mu)).sum();
    let total = sigma + n * omega;
    -0.5 * ((n - 1.0) * sigma.ln() + total.ln() + n * (2.0 * std::f64::consts::PI).ln()
        + (squares - omega * sum * sum / total) / sigma)
}

pub fn run(context: &Arc<CudaContext>, device: &CudaBackend, draws: usize, repeats: usize) -> Value {
    let par = [1.5f64, 0.3, 0.2];
    let subjects = 200usize;
    // Data from the model itself, irregular counts per subject.
    let (mut y, mut off) = (Vec::new(), vec![0i32]);
    for s in 0..subjects {
        let mut rng = KeyedRng::new(881, None, 0, &format!("S{s}"), "linear_gaussian_data");
        let eta = par[1].sqrt() * rng.sample_standard_normal();
        for _ in 0..(2 + s % 7) {
            y.push(par[0] + eta + par[2].sqrt() * rng.sample_standard_normal());
        }
        off.push(y.len() as i32);
    }
    let rows = |s: usize| &y[off[s] as usize..off[s + 1] as usize];

    // Exact: score and observed information of the marginal law, by central differences.
    let total = |p: &[f64; 3]| (0..subjects).map(|s| marginal(rows(s), p)).sum::<f64>();
    let h = 1e-4;
    let shifted = |moves: &[(usize, f64)]| {
        let mut p = par;
        for (at, by) in moves {
            p[*at] += by * h;
        }
        total(&p)
    };
    let exact_score: Vec<f64> = (0..3).map(|a| (shifted(&[(a, 1.0)]) - shifted(&[(a, -1.0)])) / (2.0 * h)).collect();
    let mut exact_information = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            exact_information[a][b] = -(shifted(&[(a, 1.0), (b, 1.0)]) - shifted(&[(a, 1.0), (b, -1.0)])
                - shifted(&[(a, -1.0), (b, 1.0)]) + shifted(&[(a, -1.0), (b, -1.0)])) / (4.0 * h * h);
        }
    }

    let ptx = compile_ptx_with_opts(KERNEL, CompileOptions { fmad: Some(false), ..Default::default() }).unwrap();
    let function = context.load_module(ptx).unwrap().load_function("complete_data").unwrap();
    let stream = context.default_stream();
    let (device_y, device_off, device_par) = (
        stream.clone_htod(&y).unwrap(),
        stream.clone_htod(&off).unwrap(),
        stream.clone_htod(&par).unwrap(),
    );
    let tree = ReductionOrder::PairwiseTree;
    let mut estimates: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let (mut device_host_bitwise, mut reductions) = (true, 0usize);
    for repeat in 0..repeats {
        // Exact conditional draws, on the host's keyed streams.
        let n = subjects * draws;
        let (mut item_subject, mut eta) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for s in 0..subjects {
            let count = rows(s).len() as f64;
            let variance = 1.0 / (count / par[2] + 1.0 / par[1]);
            let mean = variance * rows(s).iter().map(|v| v - par[0]).sum::<f64>() / par[2];
            let mut rng = KeyedRng::new(881, None, repeat, &format!("S{s}"), "linear_gaussian_conditional");
            for _ in 0..draws {
                item_subject.push(s as i32);
                eta.push(mean + variance.sqrt() * rng.sample_standard_normal());
            }
        }
        let (items, etas) = (stream.clone_htod(&item_subject).unwrap(), stream.clone_htod(&eta).unwrap());
        let mut out = stream.alloc_zeros::<f64>(n * 12).unwrap();
        let count = n as i32;
        let mut launch = stream.launch_builder(&function);
        launch.arg(&device_y);
        launch.arg(&device_off);
        launch.arg(&items);
        launch.arg(&etas);
        launch.arg(&device_par);
        launch.arg(&mut out);
        launch.arg(&count);
        unsafe {
            launch.launch(LaunchConfig { grid_dim: (n.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }
        .unwrap();
        let per_draw = stream.clone_dtoh(&out).unwrap();

        // Per subject: E[S_c], E[S_c S_c'], E[B_c], reduced through the boundary on the device.
        let (mut score, mut information) = (vec![0.0f64; 3], vec![0.0f64; 9]);
        for s in 0..subjects {
            let block = &per_draw[s * draws * 12..(s + 1) * draws * 12];
            let scores: Vec<f64> = block.chunks(12).flat_map(|c| c[..3].to_vec()).collect();
            let infos: Vec<f64> = block.chunks(12).flat_map(|c| c[3..].to_vec()).collect();
            let run = |backend: &dyn mantra_exec::backend::BatchBackend, operation| {
                dispatch(backend, &BatchRequest::new(operation, tree), Fallback::Refuse).unwrap().values
            };
            let requests = [
                BatchOperation::ColumnSum { width: 3, values: &scores },
                BatchOperation::WeightedGram { width: 3, values: &scores, weights: None },
                BatchOperation::ColumnSum { width: 9, values: &infos },
            ];
            let on_device: Vec<Vec<f64>> = requests.iter().map(|r| run(device, *r)).collect();
            if s % 20 == 0 {
                for (request, got) in requests.iter().zip(&on_device) {
                    let host = run(&HostBackend, *request);
                    device_host_bitwise &= host.iter().zip(got).all(|(a, b)| a.to_bits() == b.to_bits());
                    reductions += 1;
                }
            }
            let d = draws as f64;
            for a in 0..3 {
                score[a] += on_device[0][a] / d;
                for b in 0..3 {
                    let covariance = on_device[1][a * 3 + b] / d - (on_device[0][a] / d) * (on_device[0][b] / d);
                    information[a * 3 + b] += on_device[2][a * 3 + b] / d - covariance;
                }
            }
        }
        estimates.push((score, information));
    }

    // Monte Carlo mean and standard error over the repeats, against the exact values.
    let summarize = |pick: &dyn Fn(&(Vec<f64>, Vec<f64>)) -> f64, exact: f64| {
        let values: Vec<f64> = estimates.iter().map(pick).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (values.len() as f64 - 1.0);
        let se = (variance / values.len() as f64).sqrt();
        json!({"exact": exact, "monte_carlo": mean, "standard_error": se, "z": (mean - exact) / se})
    };
    let names = ["mu", "omega", "sigma"];
    let mut score_rows = Vec::new();
    let mut information_rows = Vec::new();
    let mut worst = 0.0f64;
    for a in 0..3 {
        let row = summarize(&|e| e.0[a], exact_score[a]);
        worst = worst.max(row["z"].as_f64().unwrap().abs());
        score_rows.push(json!({"coordinate": names[a], "fisher_identity": row}));
        for b in a..3 {
            let row = summarize(&|e| e.1[a * 3 + b], exact_information[a][b]);
            worst = worst.max(row["z"].as_f64().unwrap().abs());
            information_rows.push(json!({"entry": format!("{},{}", names[a], names[b]), "louis_identity": row}));
        }
    }
    json!({
        "what": "linear-Gaussian fixture: Fisher's and Louis' identities from device draws against the exact marginal law",
        "subjects": subjects, "records": y.len(), "draws_per_subject": draws, "repeats": repeats,
        "score": score_rows,
        "information": information_rows,
        "largest_absolute_z": worst,
        "within_4_standard_errors": worst < 4.0,
        "device_reductions_bitwise_equal_to_host": device_host_bitwise,
        "device_reductions_compared": reductions,
    })
}
