#!/usr/bin/env python3
"""Tests of the validation plan's one ordering rule, its check and its update (issue #499)."""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_validation as plan_of  # noqa: E402

MAKE_A = "make validation/a"
READ_A = "verify validation/a"
MAKE_B = "make validation/b"
AGAIN_A = "refresh validation/a"
LINES = [MAKE_A, READ_A, MAKE_B, AGAIN_A]


def footprint(lines=LINES):
    writes = {MAKE_A: ["validation/a/r.json"], MAKE_B: ["validation/b/r.json"], AGAIN_A: ["validation/a/r.json"]}
    return {"lines": [{"command": line, "seconds": 1.0, "writes": writes.get(line, [])} for line in lines]}


class Plan(unittest.TestCase):
    def setUp(self):
        self.plan = plan_of.build_plan(LINES, footprint())

    def test_a_line_waits_for_the_writer_and_a_writer_for_its_readers(self):
        self.assertEqual([node["after"] for node in self.plan["nodes"]], [[], [0], [], [0, 1]])
        self.assertEqual(plan_of.order_faults(self.plan), [])

    def test_an_order_kept_through_another_node_is_no_fault(self):
        self.plan["nodes"][3]["after"] = [1]
        self.assertEqual(plan_of.order_faults(self.plan), [])

    def test_a_stale_index_a_forward_wait_and_an_unrecorded_write_are_faults(self):
        stale = copy.deepcopy(self.plan)
        stale["nodes"][1]["after"] = []
        self.assertIn(f"`{READ_A}` does not wait for `{MAKE_A}`", plan_of.order_faults(stale))
        forward = copy.deepcopy(self.plan)
        forward["nodes"][1]["after"] = [0, 2]
        self.assertIn("not before it", plan_of.order_faults(forward)[0])
        del self.plan["nodes"][2]["writes"]
        self.assertIn("do not record", plan_of.order_faults(self.plan)[0])

    def test_a_node_put_in_without_shifting_is_caught_and_update_shifts(self):
        new = "make validation/c"
        lines = [new, *LINES]
        by_hand = copy.deepcopy(self.plan)
        by_hand["nodes"].insert(0, {"command": new, "seconds": 0.0, "writes": ["validation/c"], "after": []})
        self.assertTrue(plan_of.order_faults(by_hand))
        updated = plan_of.update_plan(self.plan, lines, {new: {"validation/c"}})
        self.assertEqual([node["after"] for node in updated["nodes"]], [[], [], [1], [], [1, 2]])
        self.assertEqual(plan_of.order_faults(updated), [])
        with self.assertRaises(SystemExit):
            plan_of.update_plan(self.plan, lines, {})
        with self.assertRaises(SystemExit):
            plan_of.update_plan(self.plan, LINES, {new: set()})

    def test_a_moved_line_does_not_match_and_an_unaudited_one_is_refused(self):
        self.assertTrue(plan_of.plan_matches(self.plan, LINES))
        self.assertFalse(plan_of.plan_matches(self.plan, [MAKE_B, MAKE_A, READ_A, AGAIN_A]))
        with self.assertRaises(SystemExit):
            plan_of.build_plan(LINES, footprint(LINES[:2]))


if __name__ == "__main__":
    unittest.main()
