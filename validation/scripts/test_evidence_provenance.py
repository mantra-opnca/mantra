#!/usr/bin/env python3
"""`evidence_provenance.py` and its Rust twin (issue #279)."""

import json
import re
import subprocess
import sys
import tempfile
import os
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[2]


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def repository(root):
    """A committed tree with one file of each kind the rule distinguishes."""
    root = Path(root)
    git(root, "init", "-q")
    for path in (
        "crates/a/src/lib.rs",
        "fixtures/model.json",
        "validation/study/fixtures/events.json",
        "validation/study/reports/report.json",
        "validation/scripts/study.py",
        "README.md",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes("committed\n".encode())
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "tree")
    return root


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        # A test run inside a validation run would otherwise read that run's pin.
        unpinned = mock.patch.dict(os.environ)
        unpinned.start()
        self.addCleanup(unpinned.stop)
        os.environ.pop(evidence_provenance.PIN_VARIABLE, None)

    def test_a_clean_tree_is_stamped_with_its_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = repository(directory)
            self.assertEqual(
                evidence_provenance.provenance(root),
                {"head": git(root, "rev-parse", "HEAD"), "working_tree_dirty": False},
            )

    def test_an_edit_to_code_a_fixture_or_an_untracked_source_file_is_dirty(self):
        for path in ("crates/a/src/lib.rs", "fixtures/model.json", "validation/study/fixtures/events.json", "crates/a/src/new.rs"):
            with tempfile.TemporaryDirectory() as directory:
                root = repository(directory)
                (root / path).write_bytes("changed\n".encode())
                self.assertIs(evidence_provenance.provenance(root, scripts=False)["working_tree_dirty"], True, path)

    def test_a_report_or_a_page_written_by_the_study_itself_is_not(self):
        # The whole tree would be the wrong test: the first run's own report would make the second dirty.
        for path in ("validation/study/reports/report.json", "validation/study/reports/new.json", "README.md"):
            with tempfile.TemporaryDirectory() as directory:
                root = repository(directory)
                (root / path).write_bytes("changed\n".encode())
                self.assertIs(evidence_provenance.provenance(root)["working_tree_dirty"], False, path)

    def test_a_script_counts_for_a_study_a_script_computes_and_not_for_a_rust_example(self):
        with tempfile.TemporaryDirectory() as directory:
            root = repository(directory)
            (root / "validation/scripts/study.py").write_bytes("changed\n".encode())
            self.assertIs(evidence_provenance.provenance(root)["working_tree_dirty"], True)
            self.assertIs(evidence_provenance.provenance(root, scripts=False)["working_tree_dirty"], False)

    def test_outside_a_repository_both_fields_are_null(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(evidence_provenance.provenance(directory), {"head": None, "working_tree_dirty": None})

    def test_the_stamp_is_read_back_and_an_unstamped_report_has_none(self):
        with tempfile.TemporaryDirectory() as directory:
            root = repository(directory)
            report = root / "validation/study/reports/report.json"
            report.write_bytes(json.dumps(evidence_provenance.stamp({"rows": []}, root)).encode())
            self.assertEqual(evidence_provenance.read_stamp(report), (git(root, "rev-parse", "HEAD"), False))
            report.write_bytes(json.dumps({"rows": [], "head": "of a table"}).encode())
            self.assertIsNone(evidence_provenance.read_stamp(report))

    def test_a_validation_runs_pin_answers_for_every_study_it_runs(self):
        # Issue #321: the tree the run started from, not what a sibling study is rewriting mid-run.
        with tempfile.TemporaryDirectory() as directory:
            root = repository(directory)
            head = git(root, "rev-parse", "HEAD")
            (root / "validation/scripts/study.py").write_bytes("changed\n".encode())
            pin = evidence_provenance.pin(root)
            self.assertEqual(json.loads(pin), {"root": str(root.resolve()), "head": head,
                                               "working_tree_dirty": {"code": False, "scripts": True}})
            (root / "validation/study/fixtures/events.json").write_bytes("rewritten by a sibling\n".encode())
            os.environ[evidence_provenance.PIN_VARIABLE] = pin
            self.assertEqual(evidence_provenance.provenance(root), {"head": head, "working_tree_dirty": True})
            self.assertEqual(evidence_provenance.provenance(root, scripts=False), {"head": head, "working_tree_dirty": False})
            # Git itself still sees the rewrite; a pin that is not one, or another tree's, is ignored.
            self.assertIs(evidence_provenance.from_git(root, scripts=False)["working_tree_dirty"], True)
            with tempfile.TemporaryDirectory() as other:
                other = repository(other)
                self.assertEqual(evidence_provenance.provenance(other), evidence_provenance.from_git(other))
                # The pin says this tree's scripts are dirty; the other tree's are not.
                self.assertIs(evidence_provenance.provenance(other)["working_tree_dirty"], False)
            for malformed in ("", "not json", '{"head": "x", "working_tree_dirty": true}', '{"head": 1, "working_tree_dirty": {"code": false, "scripts": false}}'):
                os.environ[evidence_provenance.PIN_VARIABLE] = malformed
                self.assertIs(evidence_provenance.provenance(root, scripts=False)["working_tree_dirty"], True, malformed)

    def test_asking_never_takes_the_index_lock(self):
        # `git status` refreshes the index under its lock unless told not to; concurrent studies collided on it.
        with tempfile.TemporaryDirectory() as directory:
            root = repository(directory)
            calls = []
            real = subprocess.run
            with mock.patch.object(evidence_provenance.subprocess, "run",
                                   side_effect=lambda argv, **kw: calls.append(argv) or real(argv, **kw)):
                self.assertEqual(evidence_provenance.from_git(root)["working_tree_dirty"], False)
            self.assertEqual(len(calls), 2)
            for argv in calls:
                self.assertIn("--no-optional-locks", argv[: argv.index("rev-parse" if "rev-parse" in argv else "status")])

    def test_the_rust_helper_reads_the_same_pin_and_asks_git_the_same_way(self):
        source = (REPOSITORY / "crates/support/evidence_provenance.rs").read_text()
        self.assertIn(f'pub const PIN_VARIABLE: &str = "{evidence_provenance.PIN_VARIABLE}";', source)
        self.assertIn('.get("working_tree_dirty")?.get("code")?', source)
        self.assertIn('value.get("root")?', source)
        self.assertIn('.arg("--no-optional-locks")', source)

    def test_the_rust_helper_looks_at_the_same_paths(self):
        source = (REPOSITORY / "crates/support/evidence_provenance.rs").read_text()
        body = re.search(r"pub const CODE_PATHS: \[&str; (\d+)\] = \[(.*?)\];", source, re.S)
        self.assertIsNotNone(body)
        paths = tuple(re.findall(r'"([^"]*)"', body.group(2)))
        self.assertEqual(int(body.group(1)), len(paths))
        self.assertEqual(paths, evidence_provenance.CODE_PATHS)


if __name__ == "__main__":
    unittest.main()
