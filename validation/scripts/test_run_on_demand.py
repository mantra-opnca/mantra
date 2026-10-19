#!/usr/bin/env python3
"""`run_on_demand.py` in a throwaway repository (issue #174). Run by `just check`."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
JUSTFILE = """study:
    mkdir -p validation/x/reports
    echo '{"value": 1}' > validation/x/reports/a.json

broken:
    false

slow:
    sleep 30

gate:
    mkdir -p validation/x/reports
    echo '{"value": 2}' > validation/x/reports/gate.json
    false
"""


def git(root, *arguments):
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


class RunOnDemand(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        scripts = self.root / "validation" / "scripts"
        scripts.mkdir(parents=True)
        for name in ("evidence_age.py", "evidence_provenance.py", "render_all.py", "run_on_demand.py"):
            shutil.copy(SCRIPTS / name, scripts / name)
        (self.root / "validation" / "renderers.json").write_bytes("[]\n".encode())
        (self.root / "validation" / "on_demand.json").write_bytes(json.dumps({
            "classes": {"core": "", "record": "", "heavy": ""}, "not_studies": [],
            "recipes": {
                "study": {"class": "core"},
                "broken": {"class": "record"},
                "slow": {"class": "heavy"},
                "gate": {"class": "core", "known_gate_failure": "fails by design"},
            }}).encode())
        (self.root / "justfile").write_bytes(JUSTFILE.encode())
        # Importing the copied scripts writes bytecode beside them unless the interpreter keeps
        # it elsewhere (Apple's does); it is not a change to the tree.
        (self.root / ".gitignore").write_bytes("__pycache__/\n".encode())
        git(self.root, "init", "-q")
        git(self.root, "config", "user.email", "t@test")
        git(self.root, "config", "user.name", "t")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "start")

    def tearDown(self):
        self.directory.cleanup()

    def run_on_demand(self, *arguments):
        return subprocess.run(
            [sys.executable, str(self.root / "validation/scripts/run_on_demand.py"), str(self.root), *arguments],
            capture_output=True, text=True,
        )

    def head(self):
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True).stdout.strip()

    def test_a_recipe_run_is_recorded_against_the_revision_it_ran_at(self):
        done = self.run_on_demand("study")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        provenance = json.loads((self.root / "validation/provenance.json").read_text())
        entry = provenance["reports"]["validation/x/reports/a.json"]
        self.assertEqual((entry["head"], entry["recipe"], entry["working_tree_dirty"]), (self.head(), "study", False))
        recipes = json.loads((self.root / "validation/recipes.json").read_text())["recipes"]
        self.assertEqual(recipes["study"]["reports"], ["validation/x/reports/a.json"])

    def test_a_page_that_will_not_render_is_reported_and_the_reports_are_still_recorded(self):
        (self.root / "validation" / "scripts" / "render_stub.py").write_bytes("import sys\nsys.exit('contradicts the page')\n".encode())
        (self.root / "validation" / "renderers.json").write_bytes('[{"script": "render_stub.py", "args": [], "write": true}]\n'.encode())
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "renderer")
        done = self.run_on_demand("study")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("PAGES NOT RENDERED", done.stdout)
        provenance = json.loads((self.root / "validation/provenance.json").read_text())
        self.assertIn("validation/x/reports/a.json", provenance["reports"])

    def test_a_recipe_that_runs_past_the_timeout_is_killed_and_counted_failed(self):
        done = self.run_on_demand("slow", "--timeout", "1")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("FAIL slow (exit timeout)", done.stdout)
        self.assertFalse((self.root / "validation/provenance.json").exists())

    def test_a_class_selects_its_recipes_and_a_budget_keeps_the_sweep_short(self):
        listed = self.run_on_demand("--class", "core", "--dry-run").stdout
        self.assertIn("gate, study", listed)
        self.assertNotIn("broken", listed)
        self.assertNotIn("slow", listed)
        # nothing has run, so each counts as five minutes: a budget of seven keeps one
        short = self.run_on_demand("--class", "core", "--budget", "7", "--dry-run").stdout
        self.assertIn("1 recipes of class core", short)

    def test_a_gate_that_fails_by_design_still_records_its_reports(self):
        done = self.run_on_demand("gate")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("its documented gate fails", done.stdout)
        provenance = json.loads((self.root / "validation/provenance.json").read_text())
        self.assertIn("validation/x/reports/gate.json", provenance["reports"])
        # a gate that fails and is not documented stays a failure
        self.assertNotEqual(self.run_on_demand("broken").returncode, 0)

    def test_a_tree_with_uncommitted_code_is_refused(self):
        script = self.root / "validation" / "scripts" / "render_all.py"
        script.write_bytes((script.read_text() + "\n# edited\n").encode())
        done = self.run_on_demand("study")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("uncommitted changes", done.stderr)
        self.assertFalse((self.root / "validation/provenance.json").exists())

    def test_a_failing_recipe_records_nothing(self):
        done = self.run_on_demand("broken")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("FAIL broken", done.stdout)
        self.assertFalse((self.root / "validation/provenance.json").exists())

    def test_the_second_run_is_dated_by_the_sidecar(self):
        self.assertEqual(self.run_on_demand("study").returncode, 0)
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "reports")
        import importlib.util
        spec = importlib.util.spec_from_file_location("age", self.root / "validation/scripts/evidence_age.py")
        age = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(self.root / "validation/scripts"))
        spec.loader.exec_module(age)
        recorded = age.sidecar_revisions(self.root)
        self.assertEqual(recorded["validation/x/reports/a.json"], subprocess.run(
            ["git", "rev-parse", "HEAD~1"], cwd=self.root, capture_output=True, text=True).stdout.strip())


if __name__ == "__main__":
    unittest.main()
