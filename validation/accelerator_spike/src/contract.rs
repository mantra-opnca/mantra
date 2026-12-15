//! The batch boundary's contract (docs/execution-contract.md, section 3.2), held on the device
//! against the host backend.

use std::time::Instant;

use mantra_exec::backend::{
    dispatch, BatchBackend, BatchOperation, BatchRequest, Fallback, HostBackend, ItemFailure,
    ItemStatus, Precision,
};
use mantra_types::ReductionOrder;
use serde_json::{json, Value};

use crate::backend::{CudaBackend, TOLERANCE};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn bits_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn relative(a: &[f64], b: &[f64]) -> f64 {
    let largest = b.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(f64::MIN_POSITIVE);
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs() / largest))
}

pub fn run(device: &CudaBackend) -> Value {
    let tree = ReductionOrder::PairwiseTree;
    let mut cases = Vec::new();
    let mut all = true;
    let mut record = |name: String, pass: bool, detail: Value| {
        all &= pass;
        cases.push(json!({"case": name, "pass": pass, "detail": detail}));
    };

    // Sums: the host's bits, with rejected items out of the tree and in the count.
    for &n in &[1usize, 2, 3, 5, 7, 8, 131, 1000, 100_003] {
        for &width in &[1usize, 3, 8] {
            let mut rng = Lcg(n as u64 * 31 + width as u64);
            let mut values: Vec<f64> = (0..n * width).map(|_| rng.next() * 1e3).collect();
            let weights: Vec<f64> = (0..n).map(|_| rng.next().abs()).collect();
            let mut offered = vec![true; n];
            if n > 4 {
                values[2 * width] = f64::NAN;
                values[(n - 1) * width + width - 1] = f64::INFINITY;
                offered[3] = false;
            }
            for (label, operation) in [
                ("column_sum", BatchOperation::ColumnSum { width, values: &values }),
                ("weighted_gram", BatchOperation::WeightedGram { width, values: &values, weights: Some(&weights) }),
                ("gram", BatchOperation::WeightedGram { width, values: &values, weights: None }),
            ] {
                let mut request = BatchRequest::new(operation, tree);
                request.offered = Some(&offered);
                let host = dispatch(&HostBackend, &request, Fallback::Refuse).unwrap();
                let got = dispatch(device, &request, Fallback::Refuse).unwrap();
                let pass = bits_equal(&got.values, &host.values) && got.status == host.status;
                record(format!("{label} n={n} width={width}"), pass, json!({
                    "bitwise": bits_equal(&got.values, &host.values),
                    "statuses_equal": got.status == host.status,
                    "accepted": got.accepted(), "items": got.status.len(),
                }));
            }
        }
    }

    // Importance weights: within the declared tolerance, a rejected draw zero and counted.
    for &n in &[1usize, 2, 9, 1000, 100_003] {
        let mut rng = Lcg(n as u64 + 7);
        let mut log_weights: Vec<f64> = (0..n).map(|_| rng.next() * 30.0 - 500.0).collect();
        if n > 4 {
            log_weights[1] = f64::NAN;
        }
        let request = BatchRequest::new(BatchOperation::ImportanceWeights { log_weights: &log_weights }, tree);
        let host = dispatch(&HostBackend, &request, Fallback::Refuse).unwrap();
        let got = dispatch(device, &request, Fallback::Refuse).unwrap();
        let error = relative(&got.values, &host.values);
        let ess = (got.effective_sample_size.unwrap() - host.effective_sample_size.unwrap()).abs()
            / host.effective_sample_size.unwrap().max(1.0);
        let rejected_zero = n <= 4 || (got.values[1] == 0.0 && got.status[1] == ItemStatus::Rejected(ItemFailure::Nonfinite));
        record(format!("importance_weights n={n}"), error <= TOLERANCE && ess <= TOLERANCE && rejected_zero && got.status == host.status, json!({
            "max_relative_error": error, "ess_relative_error": ess,
            "ess": got.effective_sample_size, "bitwise": bits_equal(&got.values, &host.values),
        }));
    }

    // No silent fallback: a left fold is refused by name, or run on the host with the reason.
    let values = [1.0, 2.0, 3.0];
    let fold = BatchRequest::new(BatchOperation::ColumnSum { width: 1, values: &values }, ReductionOrder::OrderedLeftFold);
    let refused = dispatch(device, &fold, Fallback::Refuse);
    let message = refused.as_ref().err().map(|e| e.to_string()).unwrap_or_default();
    record("left fold refused by name".into(), refused.is_err() && message.contains("cuda") && message.contains("OrderedLeftFold"), json!({"error": message}));
    let handed = dispatch(device, &fold, Fallback::Host).unwrap();
    record("left fold on the host by declared fallback".into(),
        handed.provenance.backend == "host" && handed.provenance.fallback.is_some() && handed.values == vec![6.0],
        json!({"fallback": handed.provenance.fallback}));
    let mut single = BatchRequest::new(BatchOperation::ColumnSum { width: 1, values: &values }, tree);
    single.precision = Precision::F32;
    let refused = dispatch(device, &single, Fallback::Refuse);
    record("f32 refused".into(), refused.is_err(), json!({"error": refused.err().map(|e| e.to_string())}));
    let empty: [f64; 0] = [];
    let none = dispatch(device, &BatchRequest::new(BatchOperation::ColumnSum { width: 4, values: &empty }, tree), Fallback::Refuse).unwrap();
    record("no items".into(), none.values == vec![0.0; 4] && none.status.is_empty(), json!({}));
    let capabilities = device.capabilities();

    // What the boundary costs: a Gram of 8-wide scores (a score outer product).
    let mut timings = Vec::new();
    for &n in &[10_000usize, 1_000_000] {
        let mut rng = Lcg(n as u64);
        let values: Vec<f64> = (0..n * 8).map(|_| rng.next()).collect();
        let weights: Vec<f64> = (0..n).map(|_| rng.next().abs()).collect();
        let request = BatchRequest::new(BatchOperation::WeightedGram { width: 8, values: &values, weights: Some(&weights) }, tree);
        let time = |backend: &dyn BatchBackend| {
            let mut best = f64::INFINITY;
            let mut out = None;
            for _ in 0..5 {
                let start = Instant::now();
                out = Some(dispatch(backend, &request, Fallback::Refuse).unwrap());
                best = best.min(start.elapsed().as_secs_f64());
            }
            (best, out.unwrap())
        };
        let (host_seconds, host) = time(&HostBackend);
        let (device_seconds, got) = time(device);
        timings.push(json!({"operation": "weighted_gram width 8", "items": n, "host_seconds_1_thread": host_seconds,
            "device_seconds": device_seconds, "bitwise": bits_equal(&got.values, &host.values)}));
    }
    json!({
        "all_pass": all,
        "cases_run": cases.len(),
        "failed": cases.iter().filter(|c| c["pass"] == false).cloned().collect::<Vec<_>>(),
        "sample": cases.iter().step_by(11).cloned().collect::<Vec<_>>(),
        "capabilities": format!("{capabilities:?}"),
        "timings": timings,
    })
}
