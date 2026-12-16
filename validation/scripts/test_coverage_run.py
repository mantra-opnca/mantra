#!/usr/bin/env python3
"""The concurrent coverage runner's planning (issue #431). Run by `just check`."""

import json
import tempfile
import unittest
from pathlib import Path

import coverage_run as run


def artifact(manifest, kind, name, executable, test=True):
    return json.dumps({
        "reason": "compiler-artifact",
        "package_id": f"path+file://{manifest}#0.1.0",
        "manifest_path": f"{manifest}/Cargo.toml",
        "target": {"kind": [kind], "name": name},
        "profile": {"test": test},
        "executable": executable,
    })


class Runner(unittest.TestCase):
    def test_show_env_is_read_with_its_quoting(self):
        shown = (
            "export LLVM_PROFILE_FILE='/r/target/mantra-%p-%14m.profraw'\n"
            "export RUSTC_WRAPPER=/bin/cargo-llvm-cov\n"
            "export __CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS='-Cinstrument-coverage--cfg=coverage'\n"
            "info: not a variable\n"
        )
        self.assertEqual(run.parse_env(shown), {
            "LLVM_PROFILE_FILE": "/r/target/mantra-%p-%14m.profraw",
            "RUSTC_WRAPPER": "/bin/cargo-llvm-cov",
            "__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS": "-Cinstrument-coverage--cfg=coverage",
        })

    def test_the_build_and_the_profiles_go_where_cargo_llvm_cov_reports_from(self):
        env = run.coverage_env({"PATH": "/bin"}, {"LLVM_PROFILE_FILE": "/r/target/mantra-%p-%14m.profraw"}, "/r")
        self.assertEqual(env["CARGO_TARGET_DIR"], "/r/target/llvm-cov-target")
        self.assertEqual(env["CARGO_LLVM_COV_TARGET_DIR"], "/r/target/llvm-cov-target")
        # One profile per process: the pattern keeps `%p`, so concurrent binaries never share one.
        self.assertEqual(env["LLVM_PROFILE_FILE"], "/r/target/llvm-cov-target/mantra-%p-%14m.profraw")
        self.assertEqual(env["RAYON_NUM_THREADS"], "1")
        self.assertEqual(env["PATH"], "/bin")

    def test_only_test_binaries_are_run_each_once_with_its_package_directory(self):
        messages = "\n".join([
            artifact("/r/crates/mantra-data", "lib", "mantra_data", "/t/deps/mantra_data-1"),
            artifact("/r/crates/mantra-data", "test", "record_values", "/t/deps/record_values-2"),
            # The plain binary integration tests run is built, not run.
            artifact("/r/crates/mantra-cli", "bin", "mantra", "/t/debug/mantra", test=False),
            artifact("/r/crates/mantra-cli", "bin", "mantra", "/t/deps/mantra-3"),
            artifact("/r/crates/mantra-data", "test", "record_values", "/t/deps/record_values-2"),
            json.dumps({"reason": "build-finished", "success": True}),
            "running 12 tests",
        ])
        found = run.executables(messages)
        self.assertEqual([(b["name"], b["executable"], b["cwd"]) for b in found], [
            ("mantra-data::lib", "/t/deps/mantra_data-1", "/r/crates/mantra-data"),
            ("mantra-data::record_values", "/t/deps/record_values-2", "/r/crates/mantra-data"),
            ("mantra-cli::mantra", "/t/deps/mantra-3", "/r/crates/mantra-cli"),
        ])

    def test_the_slowest_start_first_and_an_untimed_binary_before_every_timed_one(self):
        binaries = [{"name": n} for n in ["quick", "slow", "new", "middle"]]
        previous = {"quick": 2.0, "slow": 900.0, "middle": 60.0, "gone": 5000.0}
        self.assertEqual([b["name"] for b in run.plan(binaries, previous)], ["new", "slow", "middle", "quick"])

    def test_previous_times_come_from_the_last_run_else_the_committed_report(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            self.assertEqual(run.previous_times(root), {})
            report = root / run.REPORT
            report.parent.mkdir(parents=True)
            report.write_bytes(json.dumps({"binaries": [{"name": "a", "seconds": 3.0, "status": 0}]}).encode())
            self.assertEqual(run.previous_times(root), {"a": 3.0})
            times = root / run.TIMES
            times.parent.mkdir(parents=True)
            times.write_bytes(json.dumps({"binaries": [{"name": "a", "seconds": 7.5, "status": 0}]}).encode())
            self.assertEqual(run.previous_times(root), {"a": 7.5})

    def test_the_build_is_the_workspace_s_unless_packages_are_named(self):
        self.assertIn("--workspace", run.build_command([]))
        command = run.build_command(["mantra-data", "mantra-jobs"])
        self.assertNotIn("--workspace", command)
        self.assertEqual(command[3:7], ["-p", "mantra-data", "-p", "mantra-jobs"])
        for flag in ("--lib", "--bins", "--tests", "--no-run"):
            self.assertIn(flag, command)

    def test_a_failing_binary_is_reported_with_its_status(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "fails.sh"
            script.write_bytes(b"#!/bin/sh\necho \"$@\" $RAYON_NUM_THREADS $CARGO_MANIFEST_DIR\nexit 3\n")
            script.chmod(0o755)
            record, output = run.run_one(
                {"name": "x::y", "executable": str(script), "cwd": directory},
                {"PATH": "/bin:/usr/bin", "RAYON_NUM_THREADS": "1"},
                ["slow_one"],
            )
            self.assertEqual((record["name"], record["status"]), ("x::y", 3))
            self.assertEqual(output.decode().split(), ["--skip", "slow_one", "1", directory])


if __name__ == "__main__":
    unittest.main()
