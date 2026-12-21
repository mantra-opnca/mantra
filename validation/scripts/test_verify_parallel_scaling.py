#!/usr/bin/env python3
"""Unit tests for the Amdahl timing-model fit used by the validation gate."""

import importlib.util
import pathlib
import unittest


SCRIPT = pathlib.Path(__file__).with_name("verify_parallel_scaling.py")
SPEC = importlib.util.spec_from_file_location("verify_parallel_scaling", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AmdahlFitTests(unittest.TestCase):
    def test_recovers_exact_parallel_fraction(self):
        parallel_fraction = 0.97
        scaling = [
            {
                "threads": threads,
                "closure_time_s": (1.0 - parallel_fraction) + parallel_fraction / threads,
            }
            for threads in (1, 2, 4, 8, 14)
        ]
        fit = MODULE.fit_amdahl(scaling)
        self.assertAlmostEqual(fit["parallel_fraction"], parallel_fraction, places=12)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=12)

    @staticmethod
    def curve(serial, parallel):
        return [{"threads": threads, "closure_time_s": serial + parallel / threads}
                for threads in (1, 2, 4, 8, 14)]

    def test_faster_parallel_work_passes_where_a_fraction_floor_would_fail(self):
        # The same serial time around parallel work made twice as cheap: nothing about scaling
        # got worse, and the parallel fraction falls under 0.95 all the same.
        before = MODULE.fit_amdahl(self.curve(0.06, 1.70))
        after = MODULE.fit_amdahl(self.curve(0.06, 0.85))
        self.assertGreater(before["parallel_fraction"], 0.95)
        self.assertLess(after["parallel_fraction"], 0.95)
        self.assertTrue(MODULE.serial_time_check(before)["passed"])
        self.assertTrue(MODULE.serial_time_check(after)["passed"])

    def test_a_new_serial_section_fails(self):
        # Control: 40 ms of new serial work on the same parallel work is over the bound.
        fit = MODULE.fit_amdahl(self.curve(0.06 + 0.04, 1.20))
        check = MODULE.serial_time_check(fit)
        self.assertFalse(check["passed"])
        self.assertAlmostEqual(check["serial_time_s"], 0.10, places=12)

    def test_fits_the_report_times_by_key(self):
        scaling = [{"threads": threads, "closure_time_s": 1.0,
                    "closure_report_time_s": 0.2 + 1.0 / threads} for threads in (1, 2, 4)]
        fit = MODULE.fit_amdahl(scaling, key="closure_report_time_s")
        self.assertAlmostEqual(fit["serial_time_s"], 0.2, places=12)

    @staticmethod
    def optimizer_row(name, serial, parallel, threads=14):
        single = serial + parallel
        all_threads = serial + parallel / threads
        return {"optimizer": name, "single_core_wall_clock_s": single,
                "parallel_wall_clock_s": all_threads, "parallel_threads": threads,
                "parallel_speedup": single / all_threads, "objective_absolute_diff": 0.0}

    def test_an_optimizer_step_made_cheaper_passes_where_the_speedup_floor_failed(self):
        # `euclidean` at its recorded serial time, with the parallel work its one-thread time
        # held before issue #17's stage 3 (2.431 s in all) and after (1.324 s in all): the
        # speed-up falls under the old 5.0x floor and nothing got worse.
        serial = MODULE.OPTIMIZER_SERIAL_TIME_AT_3A203992_S["euclidean"]
        before = MODULE.optimizer_check(self.optimizer_row("euclidean", serial, 2.431 - serial))
        after = MODULE.optimizer_check(self.optimizer_row("euclidean", serial, 1.324 - serial))
        self.assertGreater(before["speedup"], 5.0)
        self.assertLess(after["speedup"], 5.0)
        self.assertTrue(before["passed"])
        self.assertTrue(after["passed"])
        self.assertAlmostEqual(after["implied_serial_time_s"], serial, places=12)

    def test_an_optimizer_step_with_new_serial_work_fails(self):
        # Control: 30% more serial time is over the 1.25x bound, whatever the speed-up.
        serial = MODULE.OPTIMIZER_SERIAL_TIME_AT_3A203992_S["rtr"]
        check = MODULE.optimizer_check(self.optimizer_row("rtr", 1.3 * serial, 3.5))
        self.assertGreater(check["speedup"], 5.0)
        self.assertFalse(check["passed"])

    def test_an_optimizer_that_disagrees_with_one_thread_fails(self):
        row = self.optimizer_row("rtr", 0.1, 3.5)
        row["objective_absolute_diff"] = 1e-9
        self.assertFalse(MODULE.optimizer_check(row)["passed"])

    def test_an_optimizer_with_no_recorded_serial_time_fails(self):
        check = MODULE.optimizer_check(self.optimizer_row("a-new-optimizer", 0.01, 3.5))
        self.assertIsNone(check["maximum_serial_time_s"])
        self.assertFalse(check["passed"])

    def test_a_row_added_later_is_held_to_the_margin_over_its_own_first_timing(self):
        # A configuration that did not exist at 3a203992 is not passed for want of a timing
        # there, and is not judged against another row's either.
        for name, serial in MODULE.OPTIMIZER_SERIAL_TIME_WHEN_ADDED_S.items():
            self.assertNotIn(name, MODULE.OPTIMIZER_SERIAL_TIME_AT_3A203992_S)
            self.assertTrue(MODULE.optimizer_check(self.optimizer_row(name, serial, 0.4))["passed"], name)
            self.assertFalse(MODULE.optimizer_check(self.optimizer_row(name, 1.3 * serial, 0.4))["passed"], name)

    def test_every_catalog_optimizer_has_a_recorded_serial_time(self):
        import sys
        sys.path.insert(0, str(SCRIPT.parent))
        import optimizer_catalog
        optimizer_catalog.require_accounted_for(
            list(MODULE.OPTIMIZER_SERIAL_TIME_AT_3A203992_S) + list(MODULE.OPTIMIZER_SERIAL_TIME_WHEN_ADDED_S),
            excluded={**optimizer_catalog.penalized_exclusions(),
                  **optimizer_catalog.experimental_exclusions()},
            what="the recorded serial times")

    def test_rejects_nonpositive_timings(self):
        with self.assertRaises(ValueError):
            MODULE.fit_amdahl([
                {"threads": 1, "closure_time_s": 1.0},
                {"threads": 2, "closure_time_s": 0.0},
            ])


if __name__ == "__main__":
    unittest.main()
