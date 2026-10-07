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

    def test_rejects_nonpositive_timings(self):
        with self.assertRaises(ValueError):
            MODULE.fit_amdahl([
                {"threads": 1, "closure_time_s": 1.0},
                {"threads": 2, "closure_time_s": 0.0},
            ])


if __name__ == "__main__":
    unittest.main()
