#!/usr/bin/env python3
"""Tests of the example library's harness: each case is a library the gate must refuse, or a comparison
it must flag. They need no binary; `just examples-check` runs them first."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import examples as ex  # noqa: E402

RUNNABLE = """\
schema = "mantra.example/v1"
slug = "{slug}"
title = "A title"
section = "s"
summary = "A summary"
maturity = "runnable"
provenance = "inspired"
model = "model.json"
events = "events.json"

[[references]]
citation = "Someone. A paper. 2001."
doi = "10.1000/xyz"

[data]
kind = "synthetic"
license = "repository"
generator = "none"

[[workflows]]
name = "evaluate"
tier = "quick"
args = ["evaluate-population", "{{model}}", "{{events}}", "--output", "{{out}}"]
rtol = 1e-8
atol = 1e-10
"""


class Library:
    """A throwaway library with the harness pointed at it."""

    def __init__(self, sections):
        self.tmp = tempfile.TemporaryDirectory()
        self.models = Path(self.tmp.name) / "models"
        self.models.mkdir()
        lines = ['schema = "mantra.example-catalog/v1"']
        for sid, slugs in sections.items():
            lines += ["[[section]]", f'id = "{sid}"', 'title = "T"', f"examples = {json.dumps(slugs)}"]
        (self.models / "catalog.toml").write_text("\n".join(lines) + "\n")
        self.saved = (ex.MODELS, ex.CATALOG)
        ex.MODELS, ex.CATALOG = self.models, self.models / "catalog.toml"

    def example(self, slug, text=None, files=("README.md", "model.json", "events.json", "expected/evaluate.json")):
        directory = self.models / slug
        (directory / "expected").mkdir(parents=True, exist_ok=True)
        (directory / "example.toml").write_text(text if text is not None else RUNNABLE.format(slug=slug))
        for name in files:
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_text("{}")
        return directory

    def problems(self):
        return ex.load_all()[2]

    def close(self):
        ex.MODELS, ex.CATALOG = self.saved
        self.tmp.cleanup()


class MetadataGate(unittest.TestCase):
    def library(self, sections):
        library = Library(sections)
        self.addCleanup(library.close)
        return library

    def assertRefused(self, library, fragment):
        problems = library.problems()
        self.assertTrue(any(fragment in p for p in problems), f"{fragment!r} not in {problems}")

    def test_a_complete_example_passes(self):
        library = self.library({"s": ["a"]})
        library.example("a")
        self.assertEqual(library.problems(), [])

    def test_duplicate_slug(self):
        library = self.library({"s": ["a"], "t": ["a"]})
        library.example("a")
        self.assertRefused(library, "duplicate slug 'a'")

    def test_unlisted_directory(self):
        library = self.library({"s": ["a"]})
        library.example("a")
        library.example("b")
        self.assertRefused(library, "examples/models/b/ is not listed")

    def test_listed_without_directory(self):
        library = self.library({"s": ["a", "ghost"]})
        library.example("a")
        self.assertRefused(library, "'ghost' is listed but")

    def test_slug_differs_from_directory(self):
        library = self.library({"s": ["a"]})
        library.example("a", RUNNABLE.format(slug="other"))
        self.assertRefused(library, "differs from its directory")

    def test_missing_declared_file(self):
        library = self.library({"s": ["a"]})
        library.example("a", files=("README.md", "events.json", "expected/evaluate.json"))
        self.assertRefused(library, "model file model.json does not exist")

    def test_missing_expectation(self):
        library = self.library({"s": ["a"]})
        library.example("a", files=("README.md", "model.json", "events.json"))
        self.assertRefused(library, "expected/evaluate.json is missing")

    def test_invalid_maturity_and_provenance(self):
        library = self.library({"s": ["a"]})
        text = RUNNABLE.format(slug="a").replace('"runnable"', '"works"').replace('"inspired"', '"copied"')
        library.example("a", text)
        self.assertRefused(library, "maturity 'works'")
        self.assertRefused(library, "provenance 'copied'")

    def test_blocked_needs_reason_and_issue(self):
        library = self.library({"s": ["a"]})
        library.example("a", textwrap.dedent("""\
            schema = "mantra.example/v1"
            slug = "a"
            title = "T"
            section = "s"
            summary = "S"
            maturity = "blocked"
            provenance = "inspired"
            [[references]]
            citation = "C."
            """), files=("README.md",))
        self.assertRefused(library, "needs blocked_reason")
        self.assertRefused(library, "needs blocking_issues")

    def test_unknown_placeholder(self):
        library = self.library({"s": ["a"]})
        library.example("a", RUNNABLE.format(slug="a").replace("{out}", "{output}"))
        self.assertRefused(library, "unknown placeholder {output}")

    def test_quick_workflow_cannot_read_a_full_one(self):
        library = self.library({"s": ["a"]})
        text = RUNNABLE.format(slug="a").replace('tier = "quick"', 'tier = "full"') + textwrap.dedent("""
            [[workflows]]
            name = "again"
            tier = "quick"
            args = ["simulate", "{model}", "{events}", "--fit", "{evaluate.out}"]
            rtol = 0.0
            atol = 0.0
            """)
        library.example("a", text, files=("README.md", "model.json", "events.json", "expected/evaluate.json",
                                           "expected/again.json"))
        self.assertRefused(library, "quick workflow again reads the full workflow evaluate")

    def test_unknown_key_and_undeclared_tolerance(self):
        library = self.library({"s": ["a"]})
        library.example("a", RUNNABLE.format(slug="a").replace("rtol = 1e-8\n", "").replace(
            'tier = "quick"', 'tier = "quick"\ncolour = "red"'))
        self.assertRefused(library, "unknown key 'colour'")
        self.assertRefused(library, "rtol must be declared")

    def test_a_declared_timeout_must_be_a_positive_whole_number(self):
        for value in ("0", "-5", "12.5", '"long"', "true"):
            library = self.library({"s": ["a"]})
            library.example("a", RUNNABLE.format(slug="a").replace(
                'tier = "quick"', f'tier = "quick"\ntimeout = {value}'))
            self.assertRefused(library, "timeout must be a positive whole number of seconds")
        library = self.library({"s": ["a"]})
        library.example("a", RUNNABLE.format(slug="a").replace('tier = "quick"', 'tier = "quick"\ntimeout = 3600'))
        self.assertEqual(library.problems(), [])

    def test_stale_expectation(self):
        library = self.library({"s": ["a"]})
        library.example("a", files=("README.md", "model.json", "events.json", "expected/evaluate.json",
                                    "expected/gone.json"))
        self.assertRefused(library, "expected/gone.json belongs to no workflow")

    def test_figure_workflows(self):
        figure = RUNNABLE + """
[[workflows]]
name = "drawing"
tier = "quick"
args = ["plot", "render", "{{evaluate.out}}", "--format", "svg", "--output", "{{out}}"]
figure = "{path}"
"""
        files = ("README.md", "model.json", "events.json", "expected/evaluate.json")
        library = self.library({"s": ["a", "b", "c"]})
        library.example("a", figure.format(slug="a", path="figures/check.svg"),
                        files=files + ("figures/check.svg",))
        library.example("b", figure.format(slug="b", path="figures/check.svg"), files=files)
        library.example("c", figure.format(slug="c", path="check.pdf"), files=files + ("figures/old.svg",))
        problems = library.problems()
        self.assertFalse([p for p in problems if p.startswith("a:")], problems)
        self.assertRefused(library, "b: workflow drawing: figures/check.svg is missing (run refresh)")
        self.assertRefused(library, "c: workflow drawing: figure must be figures/<name>.svg or .png")
        self.assertRefused(library, "c: figures/old.svg belongs to no workflow")

    def test_a_malformed_doi(self):
        library = self.library({"s": ["a"]})
        library.example("a", RUNNABLE.format(slug="a").replace('"10.1000/xyz"', '"https://doi.org/10.1000/xyz"'))
        self.assertRefused(library, "is not a DOI")


class Comparison(unittest.TestCase):
    def test_within_and_beyond_tolerance(self):
        expected = {"objective": 100.0, "estimates": {"CL": [1.0, 2.0]}, "converged": True}
        within = {"objective": 100.0 + 1e-7, "estimates": {"CL": [1.0, 2.0 + 1e-9]}, "converged": True}
        self.assertEqual(ex.compare(expected, within, 1e-8, 1e-10), [])
        beyond = {"objective": 100.1, "estimates": {"CL": [1.0, 2.0]}, "converged": False}
        found = ex.compare(expected, beyond, 1e-8, 1e-10)
        self.assertTrue(any("$.objective" in f for f in found))
        self.assertTrue(any("$.converged" in f for f in found))

    def test_shape_changes_are_flagged(self):
        self.assertTrue(ex.compare({"a": [1, 2]}, {"a": [1]}, 0, 0))
        self.assertTrue(ex.compare({"a": 1}, {"a": 1, "b": 2}, 0, 0))
        self.assertTrue(ex.compare({"a": "x"}, {"a": "y"}, 1, 1))

    def test_volatile_fields_are_dropped(self):
        stripped = ex.strip_volatile({"objective": 1.0, "elapsed_seconds": 3.2, "provenance": {"threads": 8},
                                      "timestamp": "now"})
        self.assertEqual(stripped, {"objective": 1.0, "provenance": {}})

    def test_lookup_selectors(self):
        document = {"rows": [{"id": "CL", "value": 3.0}, {"id": "V", "value": 20.0}]}
        self.assertEqual(ex.lookup(document, "rows[1].value"), 20.0)
        self.assertEqual(ex.lookup(document, "rows[*].value"), [3.0, 20.0])
        self.assertEqual(ex.lookup(document, "rows[id=CL].value"), [3.0])


class Data(unittest.TestCase):
    def test_lloq_round_trip(self):
        events = {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h"}, "records": [
            {"subject": "a", "time": 1.0, "order": None, "source_row": 0, "kind": "observation", "value": 0.05},
            {"subject": "a", "time": 2.0, "order": None, "source_row": 1, "kind": "observation", "value": 3.0},
            {"subject": "a", "time": 3.0, "order": None, "source_row": 2, "kind": "censored_observation",
             "direction": "right", "uloq": 9.0},
        ]}
        censored = json.loads(json.dumps(events))
        ex.apply_lloq(censored, {"*": 0.1})
        self.assertEqual(censored["records"][0], {"subject": "a", "time": 1.0, "order": None, "source_row": 0,
                                                  "kind": "censored_observation", "lloq": 0.1})
        design = ex.as_design(censored, {"*": 0.1})
        self.assertEqual(design["records"][0]["kind"], "observation")
        self.assertEqual(design["records"][2]["kind"], "censored_observation", "a right-censored record stays")

    def test_uloq_writes_and_reverts_a_right_censored_record(self):
        events = {"records": [{"kind": "observation", "value": 400.0}, {"kind": "observation", "value": 30.0}]}
        ex.apply_lloq(events, {}, {"*": 364.0})
        self.assertEqual(events["records"][0], {"kind": "censored_observation", "direction": "right", "uloq": 364.0})
        self.assertEqual(events["records"][1], {"kind": "observation", "value": 30.0})
        design = ex.as_design(events, {}, {"*": 364.0})
        self.assertEqual(design["records"][0], {"kind": "observation", "value": 0.0})

    def test_events_are_written_one_record_per_line(self):
        text = ex.dump_events({"schema_version": "v", "records": [{"a": 1}, {"b": 2}]})
        self.assertEqual(text, '{\n  "schema_version": "v",\n  "records": [\n    {"a": 1},\n    {"b": 2}\n  ]\n}\n')
        self.assertEqual(json.loads(text)["records"], [{"a": 1}, {"b": 2}])


if __name__ == "__main__":
    unittest.main(verbosity=1)
