//! Issue #425: the `mantra` binary runs the engine's kernel programs as compiled code by default,
//! and only where it holds the engine's bits. `MANTRA_KERNEL_JIT=off` runs the engine's own code
//! alone and `MANTRA_KERNEL_JIT=stats` says on stderr what ran compiled; neither moves a byte of
//! the output.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// A nonlinear `generic_ode` (Michaelis-Menten elimination): its solve runs the tape.
const MODEL: &str = "fixtures/one_compartment_iv_bolus_michaelis_menten.model.json";
const EVENTS: &str = "fixtures/one_compartment_iv_bolus_michaelis_menten.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Runs `mantra simulate` with `MANTRA_KERNEL_JIT` set to `setting` (unset for `None`); returns the
/// output file's bytes and stderr.
fn simulate(setting: Option<&str>) -> (Vec<u8>, String) {
    let output_path = std::env::temp_dir().join(format!(
        "mantra-kernel-jit-{}-{}.json",
        setting.unwrap_or("default"),
        std::process::id()
    ));
    let mut command = Command::new(env!("CARGO_BIN_EXE_mantra"));
    command
        .current_dir(root())
        .args(["simulate", MODEL, EVENTS, "--output"])
        .arg(&output_path)
        .env_remove("MANTRA_KERNEL_JIT");
    if let Some(setting) = setting {
        command.env("MANTRA_KERNEL_JIT", setting);
    }
    let output = command.output().unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{setting:?}: {stderr}");
    let bytes = fs::read(&output_path).unwrap();
    let _ = fs::remove_file(output_path);
    (bytes, stderr)
}

/// The number after `field: ` in the stderr line that starts with `label`.
fn statistic(stderr: &str, label: &str, field: &str) -> u64 {
    let line = stderr
        .lines()
        .find(|line| line.starts_with(label))
        .unwrap_or_else(|| panic!("no `{label}` line in {stderr}"));
    let rest = &line[line.find(&format!("{field}: ")).unwrap() + field.len() + 2..];
    rest[..rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len())]
        .parse()
        .unwrap()
}

#[test]
fn the_kernel_jit_setting_moves_no_byte_of_a_simulation_and_stats_says_what_ran_compiled() {
    let (default, quiet) = simulate(None);
    let (off, off_stderr) = simulate(Some("off"));
    let (stats, stats_stderr) = simulate(Some("stats"));
    assert_eq!(default, off, "the compiled run is not the engine's");
    assert_eq!(default, stats, "printing statistics moved the output");
    // Only `stats` prints; `off` installs nothing to report on.
    assert!(!quiet.contains("kernel JIT"), "{quiet}");
    assert!(!off_stderr.contains("kernel JIT"), "{off_stderr}");
    if cfg!(feature = "kernel-jit") {
        assert!(
            statistic(&stats_stderr, "kernel JIT tapes:", "in_program") > 0,
            "{stats_stderr}"
        );
        assert!(
            stats_stderr.contains("kernel JIT steps:")
                && stats_stderr.contains("kernel JIT higher-order tapes:"),
            "{stats_stderr}"
        );
    } else {
        assert!(!stats_stderr.contains("kernel JIT"), "{stats_stderr}");
    }
}
