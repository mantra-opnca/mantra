#!/usr/bin/env python3
"""Each conservation rule fails on the denominator it is about (issue #345)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_denominator_conservation import violation, violations  # noqa: E402


class Conservation(unittest.TestCase):
    def test_every_shape_conserves_and_a_dropped_failure_is_named(self):
        cases = [
            ({"requested": 4, "evaluated": 4, "successful": 3, "failed": 1}, "draw count"),
            ({"requested": 4, "succeeded": 3, "failed": 1}, "stage count"),
            (
                {"requested": 4, "evaluated": 3, "failed": 1, "not_ok": 1, "summarised": 2},
                "design denominators",
            ),
            (
                {
                    "requested": 5,
                    "evaluated": 5,
                    "successful": 3,
                    "outside_declared_domain": 1,
                    "evaluation_failed": 1,
                    "evaluation_failure_fraction": 0.2,
                    "outside_domain_fraction": 0.2,
                },
                "SIR candidates",
            ),
        ]
        for good, name in cases:
            self.assertIsNone(violation(good), name)
            bad = dict(good)
            key = "failed" if "failed" in bad else "evaluation_failed"
            bad[key] -= 1
            self.assertIn(name, violation(bad) or "", name)

    def test_the_bounds_hold_too(self):
        self.assertIn(
            "evaluated > requested",
            violation({"requested": 2, "evaluated": 3, "successful": 3, "failed": 0}),
        )
        self.assertIn(
            "not_ok > evaluated",
            violation({"requested": 2, "evaluated": 2, "failed": 0, "not_ok": 3, "summarised": 2}),
        )
        sir = {
            "requested": 2,
            "evaluated": 2,
            "successful": 2,
            "outside_declared_domain": 0,
            "evaluation_failed": 0,
            "unconverged": 3,
        }
        self.assertIn("unconverged > successful", violation(sir))

    def test_a_nested_violation_is_located_and_other_objects_are_ignored(self):
        document = {
            "name": "x",
            "stages": [{"subjects": {"requested": 3, "succeeded": 1, "failed": 1}}],
            "other": {"requested": 1, "failed": 0},
        }
        found, read = violations(document)
        self.assertEqual(read, 1)
        self.assertEqual(found, [("/stages/0/subjects", "stage count: requested != succeeded + failed")])


if __name__ == "__main__":
    unittest.main()
