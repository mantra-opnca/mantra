#!/usr/bin/env python3
"""Tests of the validation gate (`compare_validation_reports.py --begin/--gate`, issue #174), each in a
throwaway git repository. Run by `just check`."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("compare_validation_reports.py")


def run(root, *arguments):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root), *arguments], capture_output=True, text=True
    )


def git(root, *arguments):
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


class Gate(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        git(self.root, "init", "-q")
        git(self.root, "config", "user.email", "gate@test")
        git(self.root, "config", "user.name", "gate")
        # The repository's own rule (issue #294): text is LF in every working tree.
        self.write(".gitattributes", "* text=auto eol=lf\n*.csv -text\n")
        self.write("validation/study/reports/fit.json", {"estimate": 1.5, "wall_seconds": 3.0})
        self.write("validation/study/README.md", "estimate 1.5\n")
        self.write("validation/other/reports/table.json", {"rows": [1, 2]})
        self.write(
            "validation/other/figure.svg",
            '<svg><dc:date>2026-01-01</dc:date><path id="m1a2b3c4d5e"/><use href="#m1a2b3c4d5e"/></svg>',
        )
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "evidence")

    def tearDown(self):
        self.directory.cleanup()

    def write(self, path, content):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((content if isinstance(content, str) else json.dumps(content)).encode())

    def text(self, path):
        return (self.root / path).read_text()

    def begin(self):
        self.assertEqual(run(self.root, "--begin").returncode, 0)

    def test_a_run_that_moves_only_timing_passes_and_is_put_back(self):
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.5, "wall_seconds": 9.0})
        self.write("validation/study/README.md", "estimate 1.5 (9 s)\n")
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.assertIn('"wall_seconds": 3.0', self.text("validation/study/reports/fit.json"))
        self.assertEqual(self.text("validation/study/README.md"), "estimate 1.5\n")

    def test_a_moved_estimate_fails_and_is_left_for_the_user(self):
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.6, "wall_seconds": 3.0})
        self.write("validation/study/README.md", "estimate 1.6\n")
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 1)
        self.assertIn("/estimate: 1.5 -> 1.6", gate.stdout)
        self.assertIn("validation/study/README.md", gate.stdout)
        self.assertIn("1.6", self.text("validation/study/reports/fit.json"))

    def test_a_new_or_deleted_report_fails(self):
        self.begin()
        self.write("validation/study/reports/new.json", {"x": 1})
        (self.root / "validation/other/reports/table.json").unlink()
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 1)
        self.assertIn("validation/study/reports/new.json", gate.stdout)
        self.assertIn("validation/other/reports/table.json", gate.stdout)

    def test_a_derived_file_whose_study_moved_no_report_fails(self):
        self.begin()
        self.write("validation/study/README.md", "estimate 1.5, retyped\n")
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 1)
        self.assertIn("no report of its study moved", gate.stdout)

    def test_an_svg_differs_only_by_its_date_and_ids(self):
        self.begin()
        self.write(
            "validation/other/figure.svg",
            '<svg><dc:date>2026-10-16</dc:date><path id="m9f8e7d6c5b"/><use href="#m9f8e7d6c5b"/></svg>',
        )
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout)
        self.assertIn("2026-01-01", self.text("validation/other/figure.svg"))
        self.write("validation/other/figure.svg", '<svg><path id="m1a2b3c4d5e" d="M 1 2"/></svg>')
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def test_a_text_file_written_with_crlf_is_the_committed_file_but_a_csv_is_its_bytes(self):
        self.write("validation/other/rows.csv", "a,b\r\n1,2\r\n")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "a csv")
        self.begin()
        self.write("validation/study/README.md", "estimate 1.5\r\n")
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout)
        self.assertEqual((self.root / "validation/study/README.md").read_bytes(), b"estimate 1.5\n")
        self.begin()
        self.write("validation/other/rows.csv", "a,b\n1,2\n")
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def declare_platform(self, os_name):
        self.write("validation/evidence_platform.json", {"os": os_name, "arch": "nowhere"})
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "platform")

    def test_off_the_evidence_platform_moved_numbers_are_put_back_but_a_changed_string_fails(self):
        self.declare_platform("elsewhere")
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.5000001, "wall_seconds": 3.0})
        self.write("validation/study/README.md", "estimate 1.5000001\n")
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.assertIn("moved only in numbers", gate.stdout)
        self.assertIn('"estimate": 1.5,', self.text("validation/study/reports/fit.json"))
        self.assertEqual(self.text("validation/study/README.md"), "estimate 1.5\n")
        self.begin()
        self.write("validation/other/reports/table.json", {"rows": [1, 2], "label": "moved"})
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def test_off_the_evidence_platform_a_digest_of_numbers_and_a_sentence_of_numbers_move_with_them(self):
        self.declare_platform("elsewhere")
        self.write("validation/study/reports/fit.json", {
            "estimate": 1.5, "fitted_model_hash": "a" * 64, "note": "8 of 8 subjects did not converge"})
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "digest")
        self.begin()
        self.write("validation/study/reports/fit.json", {
            "estimate": 1.5000001, "fitted_model_hash": "b" * 64, "note": "5 of 8 subjects did not converge"})
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.begin()
        self.write("validation/study/reports/fit.json", {
            "estimate": 1.5, "fitted_model_hash": "a" * 64, "note": "8 of 8 subjects converged"})
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def test_on_the_evidence_platform_a_moved_number_still_fails(self):
        self.declare_platform("never-this-one")
        # Declare this very platform: the gate holds it to the bits.
        sys.path.insert(0, str(SCRIPT.parent))
        import evidence_platform
        os_name, arch = evidence_platform.current().split("-", 1)
        self.write("validation/evidence_platform.json", {"os": os_name, "arch": arch})
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "this platform")
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.5000001, "wall_seconds": 3.0})
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def test_prefixed_svg_ids_and_rounding_floor_numbers_are_noise(self):
        self.write(
            "validation/other/figure.svg",
            '<svg><path id="C0_0_3d9b6601fa"/><use href="#C0_0_3d9b6601fa"/></svg>',
        )
        self.write("validation/other/reports/table.json", {"rows": [1, 2], "error": 2.0e-16, "us_per_eval": 7.0})
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "more")
        self.begin()
        self.write(
            "validation/other/figure.svg",
            '<svg><path id="C0_0_91275eba1d"/><use href="#C0_0_91275eba1d"/></svg>',
        )
        self.write("validation/other/reports/table.json", {"rows": [1, 2], "error": 2.5e-16, "us_per_eval": 9.0})
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        # A number above the floor is not noise.
        self.write("validation/other/reports/table.json", {"rows": [1, 2], "error": 2.0e-9, "us_per_eval": 7.0})
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def test_the_threads_a_run_was_given_are_noise_but_a_sweeps_are_not(self):
        self.write(
            "validation/other/reports/table.json",
            {"provenance": {"threads": 14}, "sweep": [{"threads": 1, "step": 2.0}, {"threads": 4, "step": 1.0}]},
        )
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "threads")
        self.begin()
        self.write(
            "validation/other/reports/table.json",
            {"provenance": {"threads": 2}, "sweep": [{"threads": 1, "step": 2.0}, {"threads": 4, "step": 1.0}]},
        )
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        # A study that sweeps threads and changes the sweep has changed its design.
        self.write(
            "validation/other/reports/table.json",
            {"provenance": {"threads": 14}, "sweep": [{"threads": 1, "step": 2.0}, {"threads": 8, "step": 1.0}]},
        )
        self.assertEqual(run(self.root, "--gate").returncode, 1)

    def test_a_change_to_a_script_is_not_evidence(self):
        self.begin()
        self.write("validation/scripts/render.py", "print(1)\n")
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.assertIn("0 moved in substance", gate.stdout)

    def test_the_users_own_changes_are_neither_judged_nor_discarded(self):
        # Uncommitted before the run: an edited report, and a new file.
        self.write("validation/study/reports/fit.json", {"estimate": 2.0, "wall_seconds": 3.0})
        self.write("validation/study/notes.md", "draft\n")
        self.begin()
        # The run rewrites the edited report with new timing only, and leaves the note alone.
        self.write("validation/study/reports/fit.json", {"estimate": 2.0, "wall_seconds": 7.0})
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        # Put back as the user had it, not as HEAD has it.
        self.assertEqual(
            json.loads(self.text("validation/study/reports/fit.json")),
            {"estimate": 2.0, "wall_seconds": 3.0},
        )
        self.assertEqual(self.text("validation/study/notes.md"), "draft\n")

    def test_dry_run_restores_nothing(self):
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.5, "wall_seconds": 9.0})
        self.assertEqual(run(self.root, "--gate", "--dry-run").returncode, 0)
        self.assertIn('"wall_seconds": 9.0', self.text("validation/study/reports/fit.json"))

    def test_a_run_during_which_head_moved_is_refused(self):
        self.begin()
        self.write("validation/other/reports/table.json", {"rows": [1, 2, 3]})
        git(self.root, "commit", "-q", "-am", "moved")
        gate = run(self.root, "--gate")
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("HEAD moved", gate.stderr)

    def test_a_study_that_moved_in_substance_is_kept_whole(self):
        # Issue #321: a page rendered from a report that moved at the rounding floor stays with it.
        self.write("validation/study/reports/table.json", {"error": 2.0e-16, "wall_seconds": 1.0})
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "table")
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.5, "gained": True, "wall_seconds": 3.0})
        self.write("validation/study/reports/table.json", {"error": 2.5e-16, "wall_seconds": 2.0})
        self.write("validation/study/README.md", "estimate 1.5, error 2.5e-16\n")
        self.write("validation/other/reports/table.json", {"rows": [1, 2], "wall_seconds": 4.0})
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 1)
        self.assertIn("1 file(s) that moved only in noise were kept with their study", gate.stdout)
        self.assertIn("validation/study", gate.stdout)
        self.assertEqual(json.loads(self.text("validation/study/reports/table.json")), {"error": 2.5e-16, "wall_seconds": 2.0})
        self.assertEqual(self.text("validation/study/README.md"), "estimate 1.5, error 2.5e-16\n")
        # Another study's noise is still put back.
        self.assertEqual(json.loads(self.text("validation/other/reports/table.json")), {"rows": [1, 2]})

    def test_a_held_index_lock_fails_by_name_and_puts_nothing_back(self):
        self.begin()
        self.write("validation/study/reports/fit.json", {"estimate": 1.5, "wall_seconds": 9.0})
        lock = self.root / ".git" / "index.lock"
        lock.write_bytes(b"")
        gate = run(self.root, "--gate")
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("index.lock exists", gate.stderr)
        self.assertNotIn("Traceback", gate.stderr)
        self.assertIn('"wall_seconds": 9.0', self.text("validation/study/reports/fit.json"))
        # The begin record stays: with the lock gone the gate reruns and puts the noise back.
        lock.unlink()
        gate = run(self.root, "--gate")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.assertIn('"wall_seconds": 3.0', self.text("validation/study/reports/fit.json"))

    def test_the_gate_needs_a_begin(self):
        gate = run(self.root, "--gate")
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("no --begin record", gate.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
