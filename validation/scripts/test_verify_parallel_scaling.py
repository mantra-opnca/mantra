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

    def test_rejects_nonpositive_timings(self):
        with self.assertRaises(ValueError):
            MODULE.fit_amdahl([
                {"threads": 1, "closure_time_s": 1.0},
                {"threads": 2, "closure_time_s": 0.0},
            ])


if __name__ == "__main__":
    unittest.main()
