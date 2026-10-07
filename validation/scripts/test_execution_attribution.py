#!/usr/bin/env python3
"""The phase a sampled stack of a fit is put in (`execution_attribution.py`)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from execution_attribution import phase  # noqa: E402

# Frames as `sample(1)` prints them for the default optimizer, innermost first.
DRIVER = "_RNvNtCs7w5lN9FZGcs_10mantra_fit3rtr27fit_rtr_with_hessian_action"
COMMIT = "_RNvNtCs7w5lN9FZGcs_10mantra_fit3rtr25full_gradient_and_hessian"
CLOSURE = ("_RNvNtCsfohUGI0wuQz_18mantra_information34population_conditional_nll_closure"
           "35laplace_closure_without_omega_reads")
JET = "_RNvCsguMYSkMVISX_13mantra_engine47conditional_nll_joint_derivatives_through_order"
HVP_APPLY = ("_RNvMs_NtCsfohUGI0wuQz_18mantra_information22laplace_hessian_vector"
             "NtB4_37PopulationLaplaceHessianVectorOperator5apply")
HVP_JET = "_RNvCsguMYSkMVISX_13mantra_engine39conditional_nll_joint_hessian_vector_jet"
METRIC = "_RNvNtCs7w5lN9FZGcs_10mantra_fit13metric_blocks33omega_expected_information_metric"
TRIAL = "_RNvCsguMYSkMVISX_13mantra_engine39evaluate_population_with_predicted_seed"


def stack(*symbols):
    return [(symbol, "mantra") for symbol in symbols]


class PhaseTests(unittest.TestCase):
    def test_the_optimizer_entry_point_does_not_name_a_phase(self):
        # The defect this guards: `fit_rtr_with_hessian_action` is on every stack of the fit, and
        # a pattern that matched it made the closure, the trial evaluations and the driver all
        # Hessian-vector products.
        self.assertEqual(phase(stack(JET, CLOSURE, COMMIT, DRIVER)),
                         "Laplace closure: gradient and Hessian")
        self.assertEqual(phase(stack(TRIAL, DRIVER)), "objective evaluation and mode search")
        self.assertEqual(phase(stack(DRIVER)), "fit driver")

    def test_a_hessian_vector_product_is_named_by_its_own_frames(self):
        self.assertEqual(phase(stack(HVP_JET, HVP_APPLY, DRIVER)), "Hessian-vector products")
        self.assertEqual(phase(stack(HVP_APPLY, DRIVER)), "Hessian-vector products")

    def test_the_metric_claims_its_samples_before_the_closure_it_calls(self):
        self.assertEqual(phase(stack(CLOSURE, METRIC, DRIVER)), "metric: expected information")

    def test_a_stack_outside_a_fit_is_reported_as_such(self):
        self.assertEqual(phase(stack("_main")), "outside the fit")


if __name__ == "__main__":
    unittest.main()
