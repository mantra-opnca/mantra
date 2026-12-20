//! EPRED (issue #439) through the binary, held to an independent marginal mean: the oral
//! one-compartment fixture's `E[Y]` over its correlated log-normal random effects, integrated in
//! closed form along each record's time by a tensor trapezoid rule on the standard normal (no
//! production code read). A figure drawn against PRED instead, or a mean over fewer replicates,
//! misses by more than the declared Monte Carlo bound.

use mantra_types::math::exp;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "fixtures/one_compartment_oral.events.json";
const REPLICATES: usize = 5000;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Vec<u8> {
    let out = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// `E[f]`, `E[f^2]` of the oral one-compartment concentration at `t` (dose 100, CL 4, V 20,
/// Ka 1.2), with `eta = L z` over the fixture's Omega, by a trapezoid rule on `z` in [-6, 6]^3.
fn marginal_moments(t: f64) -> (f64, f64) {
    let omega: [[f64; 3]; 3] = [[0.09, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.16]];
    // Cholesky by hand.
    let l00 = omega[0][0].sqrt();
    let l10 = omega[1][0] / l00;
    let l11 = (omega[1][1] - l10 * l10).sqrt();
    let l22 = omega[2][2].sqrt();
    let (n, lo, hi) = (61usize, -6.0_f64, 6.0_f64);
    let h = (hi - lo) / (n - 1) as f64;
    let phi = |z: f64| exp(-0.5 * z * z) / (2.0 * std::f64::consts::PI).sqrt();
    let (mut m1, mut m2) = (0.0, 0.0);
    for i in 0..n {
        let z0 = lo + h * i as f64;
        for j in 0..n {
            let z1 = lo + h * j as f64;
            for k in 0..n {
                let z2 = lo + h * k as f64;
                let w = phi(z0) * phi(z1) * phi(z2) * h * h * h;
                let cl = 4.0 * exp(l00 * z0);
                let v = 20.0 * exp(l10 * z0 + l11 * z1);
                let ka = 1.2 * exp(l22 * z2);
                let ke = cl / v;
                let f = 100.0 * ka / (v * (ka - ke)) * (exp(-ke * t) - exp(-ka * t));
                m1 += w * f;
                m2 += w * f * f;
            }
        }
    }
    (m1, m2)
}

#[test]
fn epred_is_the_simulation_mean_of_the_marginal_law_within_its_monte_carlo_error() {
    let dir = std::env::temp_dir().join(format!("mantra-epred-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let diagnostics = dir.join("diagnostics.json");
    let simulation = dir.join("simulation.json");
    std::fs::write(&diagnostics, mantra(&["diagnostics", MODEL, EVENTS])).unwrap();
    std::fs::write(
        &simulation,
        mantra(&[
            "simulate",
            MODEL,
            EVENTS,
            "--replicates",
            &REPLICATES.to_string(),
            "--seed",
            "7",
        ]),
    )
    .unwrap();
    let figure: Value = serde_json::from_slice(&mantra(&[
        "plot",
        "goodness-of-fit",
        diagnostics.to_str().unwrap(),
        "--against",
        "epred",
        "--simulation",
        simulation.to_str().unwrap(),
    ]))
    .unwrap();
    let report: Value = serde_json::from_slice(&std::fs::read(&diagnostics).unwrap()).unwrap();
    // The drawn table's x is EPRED, in record order of the observed records.
    let table = &figure["tables"][0];
    let column = |name: &str| -> Vec<f64> {
        table["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap()["values"]["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect()
    };
    let epred = column("x");
    let observed: Vec<&Value> = report["residuals"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["record_state"] == "observed")
        .collect();
    assert_eq!(epred.len(), observed.len());
    let combined_sd = |f: f64| (0.05_f64.powi(2) + (0.1 * f).powi(2)).sqrt();
    let mut discriminated = 0;
    for (value, record) in epred.iter().zip(&observed) {
        let t = record["time"].as_f64().unwrap();
        let (m1, m2) = marginal_moments(t);
        // Var Y = Var f + E[sigma(f)^2]: the residual is mean zero, so E[Y] = E[f].
        let residual = 0.05_f64.powi(2) + 0.01 * m2;
        let bound = 4.0 * ((m2 - m1 * m1 + residual) / REPLICATES as f64).sqrt();
        assert!(
            (value - m1).abs() < bound,
            "t = {t}: EPRED {value} vs E[Y] {m1} (bound {bound}; sd at the mean {})",
            combined_sd(m1)
        );
        // PRED (eta = 0) sits outside the bound at every record this check relies on.
        if (record["pred"].as_f64().unwrap() - m1).abs() > bound {
            discriminated += 1;
        }
    }
    assert!(
        discriminated >= 3,
        "PRED was within the bound at too many records"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
