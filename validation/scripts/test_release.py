#!/usr/bin/env python3
"""Tests of `release.py` and of the readers the prologue and `--check-plan` take its lines with
(issue #374)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_validation_examples  # noqa: E402
import release  # noqa: E402
import run_validation  # noqa: E402


class ReleaseCommands(unittest.TestCase):
    def test_outside_validation_a_line_is_the_cargo_line_it_replaced(self):
        command = release.parse(["test", "-p", "mantra-engine", "--test", "a", "--test", "b", "--", "--ignored"])
        self.assertEqual(release.cargo_commands(*command),
                         [["cargo", "test", "-q", "--release", "-p", "mantra-engine", "--test", "a", "--test", "b",
                           "--", "--ignored"]])
        command = release.parse(["test", "-p", "mantra-engine", "--lib", "--", "module::tests"])
        self.assertEqual(release.cargo_commands(*command)[0][-3:], ["--lib", "--", "module::tests"])

    def test_a_malformed_line_is_refused(self):
        for argv in (["run", "-p", "x"], ["test", "-p", "x"], ["build", "-p", "x", "--test", "t"],
                     ["build", "-p", "x", "--", "arg"]):
            with self.assertRaises(SystemExit, msg=argv):
                release.parse(argv)

    def test_under_validation_a_line_runs_the_prebuilt_target(self):
        with tempfile.TemporaryDirectory() as scratch:
            binary = Path(scratch) / "mantra"
            example = Path(scratch) / "curvature_evidence"
            test = Path(scratch) / "suite-0123"
            for path in (binary, example, test):
                path.write_bytes(b"")
            manifest = {"bins": {"mantra-cli": {"mantra": str(binary)}},
                        "examples": {"curvature_evidence": str(example)},
                        "tests": {"mantra-engine/suite": str(test), "mantra-engine/lib": str(test)},
                        "packages": {"mantra-engine": "/crates/mantra-engine"}}
            self.assertEqual(release.prebuilt_commands(manifest, *release.parse(["build", "-p", "mantra-cli"])), [])
            [(argv, cwd, env)] = release.prebuilt_commands(
                manifest, *release.parse(["run", "-p", "m", "--example", "curvature_evidence", "--", "x"]))
            self.assertEqual((argv, cwd, env), ([str(example), "x"], None, None))
            runs = release.prebuilt_commands(
                manifest, *release.parse(["test", "-p", "mantra-engine", "--test", "suite", "--lib", "--", "f"]))
            self.assertEqual([run[0] for run in runs], [[str(test), "f"], [str(test), "f"]])
            self.assertEqual({run[1] for run in runs}, {"/crates/mantra-engine"})
            self.assertEqual(runs[0][2]["CARGO_MANIFEST_DIR"], "/crates/mantra-engine")
            # A target the prologue did not build is an error, never a build.
            for argv in (["build", "-p", "mantra-cli", "--bin", "other"], ["run", "-p", "m", "--example", "nope"],
                         ["test", "-p", "mantra-engine", "--test", "other"], ["test", "-p", "mantra-fit", "--lib"]):
                with self.assertRaises(SystemExit, msg=argv):
                    release.prebuilt_commands(manifest, *release.parse(argv))
            example.unlink()
            with self.assertRaises(SystemExit):
                release.prebuilt_commands(manifest, *release.parse(["run", "-p", "m", "--example", "curvature_evidence"]))


class Readers(unittest.TestCase):
    def test_the_prologue_reads_the_tests_of_recipe_lines_and_script_lists(self):
        line = "X=$PWD/validation/a python3 validation/scripts/release.py test -p mantra-engine --test a --test b"
        script = '[sys.executable, str(HERE / "release.py"), "test", "-p", "mantra-design", "--test", "sampling",\n'
        lib = "python3 validation/scripts/release.py test -p mantra-engine --lib -- module::tests"
        self.assertEqual(build_validation_examples.tests_named("\n".join([line, script, lib])),
                         {("mantra-engine", "a"), ("mantra-engine", "b"), ("mantra-design", "sampling"),
                          ("mantra-engine", "lib")})

    def test_the_package_name_is_read_from_either_id_form(self):
        name = build_validation_examples.package_name
        self.assertEqual(name("path+file:///w/crates/mantra-cli#0.1.0"), "mantra-cli")
        self.assertEqual(name("path+file:///w/crates/cli#mantra-cli@0.1.0"), "mantra-cli")
        self.assertEqual(name("mantra-cli 0.1.0 (path+file:///w/crates/mantra-cli)"), "mantra-cli")

    def test_check_plan_finds_cargo_in_lines_recipes_and_scripts(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "validation/scripts").mkdir(parents=True)
            (root / "validation/scripts/study.py").write_bytes(b'subprocess.run(["cargo", "run", "-p", "x"])\n')
            (root / "validation/scripts/release.py").write_bytes(b'["cargo", "build"]\n')
            dumped = {"recipes": {
                "inner": {"parameters": [], "dependencies": [], "body": [["cargo build --release -p mantra-cli"]]},
                "clean": {"parameters": [], "dependencies": [], "body": [["python3 validation/scripts/release.py build -p m"]]},
            }}
            found = run_validation.raw_cargo(root, dumped, [
                "X=1 cargo test -q --release -p e --test t",
                "just inner",
                "just clean",
                "python3 validation/scripts/study.py .",
                "cargo +1.98.0 --locked run -p x",
                "echo cargo",
            ])
            self.assertEqual([where for where, _ in found],
                             ["validation-serial", "recipe `inner`", "validation-serial",
                              "validation/scripts/study.py:1"])


if __name__ == "__main__":
    unittest.main()
