//! `--device` (issues #425, #88): `off` is the default and moves no byte; `cuda` is refused by name
//! by a command with no batch for a device, for a model the device has no form of, and on a machine
//! without one, and where there is one it gives the same bytes.

use std::path::PathBuf;
use std::process::{Command, Output};

const MODEL: &str = "examples/models/indirect-response-type-1/model.json";
const EVENTS: &str = "examples/models/indirect-response-type-1/events.json";

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(args)
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into()
}

#[test]
fn a_command_with_no_batch_refuses_the_device_by_name() {
    for args in [
        vec!["--device", "cuda", "inspect-model", MODEL],
        // The one marginal optimizer with no mode search to hand over.
        vec![
            "--device",
            "cuda",
            "fit",
            MODEL,
            EVENTS,
            "--optimizer",
            "joint-simultaneous",
        ],
        vec!["--device", "cuda", "information", MODEL, EVENTS],
        vec![
            "--device",
            "cuda",
            "qsp",
            "sensitivity",
            "m",
            "p",
            "e",
            "--experiment",
            "x",
            "--metric",
            "auc",
            "--metrics",
            "r",
        ],
    ] {
        let refused = mantra(&args);
        assert!(!refused.status.success());
        let said = stderr(&refused);
        assert!(said.contains("evaluates no batch a device takes"), "{said}");
    }
}

#[test]
fn a_simulation_on_a_device_is_the_threads_bytes_or_a_refusal() {
    let run = |device: &[&str]| {
        let mut args = device.to_vec();
        args.extend([
            "simulate",
            MODEL,
            EVENTS,
            "--replicates",
            "2",
            "--generic-ode-solver-value-only",
            "tsit45_jet",
        ]);
        mantra(&args)
    };
    let default = run(&[]);
    assert!(default.status.success(), "{}", stderr(&default));
    let off = run(&["--device", "off"]);
    assert_eq!(default.stdout, off.stdout);
    assert!(!stderr(&off).contains("device"), "{}", stderr(&off));
    let cuda = run(&["--device", "cuda"]);
    if cuda.status.success() {
        assert_eq!(default.stdout, cuda.stdout);
        assert!(stderr(&cuda).contains("items solved on the device"));
    } else {
        let said = stderr(&cuda);
        assert!(
            said.contains("no CUDA device") || said.contains("built without a device back end"),
            "{said}"
        );
    }
}
