#!/usr/bin/env python3
"""The coverage ratchet holds a floor, raises it and never lowers it (issue #174). Run by `just check`."""

import tempfile
import unittest
from pathlib import Path

import coverage_ratchet as ratchet


def report(**crates):
    return {"crates": {name: {"lines": {"percent": percent}} for name, percent in crates.items()}}


class Ratchet(unittest.TestCase):
    def test_a_crate_below_its_floor_fails_and_one_within_the_slack_passes(self):
        floors = {"crates": {"a": 95.0, "b": 95.0, "c": 98.01}}
        # `c` is exactly the slack below its floor: a float subtraction must not turn that into
        # a failure (98.01 - 0.1 is 97.91000000000001).
        below, missing = ratchet.check(report(a=94.95, b=94.0, c=97.91), floors)
        self.assertEqual([crate for crate, *_ in below], ["b"])
        self.assertEqual(missing, [])

    def test_a_crate_with_no_floor_is_named(self):
        below, missing = ratchet.check(report(a=99.0), {"crates": {}})
        self.assertEqual((below, missing), ([], ["a"]))

    def test_update_raises_a_floor_and_never_lowers_one(self):
        floors = {"crates": {"a": 92.0, "b": 97.0}}
        new = ratchet.updated(report(a=93.456, b=95.0, c=91.0), floors)
        self.assertEqual(new["crates"], {"a": 93.45, "b": 97.0, "c": 91.0})

    def test_a_floor_the_report_does_not_measure_is_named_and_kept_by_update(self):
        floors = {"crates": {"a": 92.0, "gone": 99.0}}
        self.assertEqual(ratchet.unmeasured(report(a=93.0), floors), ["gone"])
        new = ratchet.updated(report(a=93.0), floors)
        self.assertEqual(new["crates"], {"a": 93.0, "gone": 99.0})

    def test_a_crate_directory_with_no_floor_and_no_reason_is_named(self):
        floors = {"crates": {"a": 95.0}, ratchet.NO_LINES: {"api": "re-exports only"}}
        self.assertEqual(ratchet.unfloored(["a", "api", "new"], floors), (["new"], []))

    def test_a_reason_that_names_no_crate_is_named(self):
        floors = {"crates": {"a": 95.0}, ratchet.NO_LINES: {"gone": "re-exports only"}}
        self.assertEqual(ratchet.unfloored(["a"], floors), ([], ["gone"]))

    def test_the_workspace_crates_are_the_directories_with_a_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["mantra-b", "mantra-a"]:
                (root / "crates" / name).mkdir(parents=True)
                (root / "crates" / name / "Cargo.toml").write_bytes(b"")
            (root / "crates" / "support").mkdir()
            (root / "crates" / "support" / "shared.rs").write_bytes(b"")
            self.assertEqual(ratchet.workspace_crates(root), ["mantra-a", "mantra-b"])

    def test_update_keeps_the_reasons(self):
        floors = {"crates": {"a": 92.0}, ratchet.NO_LINES: {"api": "re-exports only"}}
        new = ratchet.updated(report(a=93.0), floors)
        self.assertEqual(new[ratchet.NO_LINES], {"api": "re-exports only"})

    def test_the_floor_is_never_below_the_minimum(self):
        new = ratchet.updated(report(a=80.0), {"crates": {}})
        self.assertEqual(new["crates"]["a"], ratchet.MINIMUM)

    def test_a_crate_that_needs_a_device_is_held_to_its_floor_and_not_to_the_minimum(self):
        floors = {"crates": {"a": 92.0, "card": 60.0}, ratchet.DEVICE: {"card": "runs on a card"}}
        self.assertEqual(ratchet.under_minimum(report(a=89.0, card=61.0), floors), ["a"])
        self.assertEqual(ratchet.check(report(a=92.0, card=59.0), floors)[0], [("card", 59.0, 60.0)])
        new = ratchet.updated(report(a=93.0, card=61.0), floors)
        self.assertEqual((new["crates"], new[ratchet.DEVICE]), ({"a": 93.0, "card": 61.0}, floors[ratchet.DEVICE]))
        self.assertEqual(ratchet.unfloored(["a"], floors), ([], ["card"]))


if __name__ == "__main__":
    unittest.main()
