#!/usr/bin/env python3
"""`evidence_provenance.py` and its Rust twin (issue #279)."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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

    def test_the_rust_helper_looks_at_the_same_paths(self):
        source = (REPOSITORY / "crates/support/evidence_provenance.rs").read_text()
        body = re.search(r"pub const CODE_PATHS: \[&str; (\d+)\] = \[(.*?)\];", source, re.S)
        self.assertIsNotNone(body)
        paths = tuple(re.findall(r'"([^"]*)"', body.group(2)))
        self.assertEqual(int(body.group(1)), len(paths))
        self.assertEqual(paths, evidence_provenance.CODE_PATHS)


if __name__ == "__main__":
    unittest.main()
