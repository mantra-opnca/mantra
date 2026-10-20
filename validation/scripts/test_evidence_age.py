#!/usr/bin/env python3
"""`evidence_age.py` (issue #279): which revision a report is dated to, and which reports are on demand."""

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_age  # noqa: E402
import evidence_provenance  # noqa: E402


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def commit(root, message, files):
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(text.encode())
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    return git(root, "rev-parse", "HEAD")


def source_commit(root, n):
    return commit(root, f"source {n}", {"crates/a/src/lib.rs": f"// {n}\n"})


class AgeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        git(self.root, "init", "-q")

    def tearDown(self):
        self.directory.cleanup()

    def age(self, name):
        rows = {row[2]: row for row in evidence_age.rows(self.root, include_every_commit=True)}
        since, _, _, revision, how, _, _ = rows[name]
        return since, revision, how

    def test_an_unstamped_report_is_dated_to_the_last_commit_that_changed_its_content(self):
        first = commit(self.root, "study", {"validation/study/reports/old.json": '{"rows": [1]}', "crates/a/src/lib.rs": "// 0\n"})
        source_commit(self.root, 1)
        source_commit(self.root, 2)
        # A commit that touches no source does not age a report.
        commit(self.root, "docs", {"README.md": "docs\n"})
        self.assertEqual(self.age("reports/old.json"), (2, first[:10], "last commit to the file"))

    def test_a_pure_rename_does_not_make_a_report_new(self):
        first = commit(self.root, "study", {"validation/study/reports/spike.json": json.dumps({"rows": list(range(40))}), "crates/a/src/lib.rs": "// 0\n"})
        source_commit(self.root, 1)
        git(self.root, "mv", "validation/study/reports/spike.json", "validation/study/reports/spike_history.json")
        git(self.root, "commit", "-q", "-m", "keep the old run under its own name")
        source_commit(self.root, 2)
        self.assertEqual(self.age("reports/spike_history.json"), (2, first[:10], "last commit to the file"))

    def test_a_stamp_dates_a_report_to_the_code_it_ran_at_not_to_the_commit_that_added_it(self):
        commit(self.root, "code", {"crates/a/src/lib.rs": "// 0\n"})
        ran_at = git(self.root, "rev-parse", "HEAD")
        report = evidence_provenance.stamp({"rows": []}, self.root)
        source_commit(self.root, 1)
        commit(self.root, "report", {"validation/study/reports/stamped.json": json.dumps(report)})
        self.assertEqual(self.age("reports/stamped.json"), (1, ran_at[:10], "stamped"))

    def test_an_older_study_s_own_revision_field_is_used_and_a_table_column_named_head_is_not(self):
        base = commit(self.root, "code", {"crates/a/src/lib.rs": "// 0\n"})
        source_commit(self.root, 1)
        added = commit(self.root, "reports", {
            "validation/study/reports/legacy.json": json.dumps({"commit": base[:8], "rows": []}),
            "validation/study/reports/table.json": json.dumps({"head": "of the table", "rows": []}),
        })
        self.assertEqual(self.age("reports/legacy.json"), (1, base[:10], "own revision field"))
        self.assertEqual(self.age("reports/table.json"), (0, added[:10], "last commit to the file"))

    def test_what_a_validation_run_wrote_is_every_commit_and_the_rest_is_on_demand(self):
        commit(self.root, "tree", {
            "validation/a/reports/rerun.json": "{}",
            "validation/a/reports/on_demand.json": "{}",
            "validation/a/fixtures/input.json": "{}",
            "validation/a/README.md": "page\n",
            "crates/a/src/lib.rs": "// 0\n",
        })
        time.sleep(0.02)
        evidence_age.begin_validation(self.root)
        time.sleep(0.02)
        # What the recipe does: rewrites a report (identically), a fixture and a page, and adds a new report.
        for path in ("validation/a/reports/rerun.json", "validation/a/fixtures/input.json", "validation/a/README.md", "validation/a/reports/new_smoke.json"):
            (self.root / path).write_bytes("{}".encode())
        evidence_age.record_validation(self.root)
        listed = (self.root / evidence_age.EVERY_COMMIT).read_text().split()
        self.assertEqual(listed, ["validation/a/reports/new_smoke.json", "validation/a/reports/rerun.json"])
        on_demand = [row[2] for row in evidence_age.rows(self.root)]
        self.assertEqual(on_demand, ["reports/on_demand.json"])

    def test_recording_without_a_run_to_close_is_refused(self):
        commit(self.root, "tree", {"validation/a/reports/r.json": "{}"})
        with self.assertRaises(SystemExit):
            evidence_age.record_validation(self.root)


if __name__ == "__main__":
    unittest.main()
