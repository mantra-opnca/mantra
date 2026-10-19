#!/usr/bin/env python3
"""Independent NumPy/SciPy oracle for issue #39's geometric uncertainty audit."""

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats


args = sys.argv[1:]
ROOT = Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
MODE = "full"
if "--mode" in args:
    MODE = args[args.index("--mode") + 1]
if MODE not in ("smoke", "full"):
    print(f"Error: unknown --mode {MODE!r} (expected 'smoke' or 'full')", file=sys.stderr)
    sys.exit(1)

# Issue #168: `--mode smoke` reads the reduced-schedule report `just validation` generates inline;
# `--mode full` (default) reads the on-demand full-schedule report from `just
# geometric-uncertainty-full`. The DKW sampling-noise allowance in `sir_result_cdf_adequacy` below
# is computed from each report's own resample count (`sqrt(log(100) / (2*n))`), so it widens
# automatically at the smoke slice's smaller n rather than needing a separate threshold per mode.
SOURCE_NAME = "draws.json" if MODE == "full" else "draws_smoke.json"
SOURCE = ROOT / "validation/geometric_uncertainty/reports" / SOURCE_NAME
OUTPUT_NAME = "external_oracle.json" if MODE == "full" else "external_oracle_smoke.json"
OUTPUT = ROOT / "validation/geometric_uncertainty/reports" / OUTPUT_NAME
SUPPORTED_SOURCE = ROOT / "validation/geometric_uncertainty/reports/positive_observed_affine.json"


def quantile(values, probability):
    return float(np.quantile(np.asarray(values, dtype=float), probability, method="linear"))


def normalize(log_weights):
    values = np.asarray(log_weights, dtype=float)
    shifted = np.exp(values - np.max(values))
    return shifted / shifted.sum()


def box_cox_forward(value, transform):
    lam = transform["lambda"]
    if lam is None:
        return value
    shifted = value + transform["shift"]
    if abs(lam) < 1e-5:
        return math.log(shifted)
    return (shifted**lam - 1.0) / lam


def box_cox_log_jacobian(values, transforms):
    total = 0.0
    for value, transform in zip(values, transforms):
        lam = transform["lambda"]
        if lam is not None:
            total += (lam - 1.0) * math.log(value + transform["shift"])
    return total


def stabilized_sample_covariance(values):
    """Plain (unweighted) sample covariance of the resampled set, then correlation-capped and
    eigenvalue-floored. Matches the corrected harness: PsN's empirical_statistics on the
    resampled_params_arr, computed in Box-Cox transformed space."""
    arr = np.asarray(values, dtype=float)
    center = np.mean(arr, axis=0)
    diff = arr - center
    n = len(arr)
    covariance = diff.T @ diff / (n - 1)
    for i in range(len(center)):
        for j in range(i):
            denominator = math.sqrt(covariance[i, i] * covariance[j, j])
            if denominator > 0:
                correlation = covariance[i, j] / denominator
                if abs(correlation) > 0.8:
                    covariance[i, j] = math.copysign(0.8 * denominator, correlation)
                    covariance[j, i] = covariance[i, j]
    ridge = 1e-10
    for _ in range(12):
        candidate = covariance.copy()
        candidate[np.diag_indices_from(candidate)] += ridge * np.maximum(
            np.abs(np.diag(candidate)), 1.0
        )
        try:
            np.linalg.cholesky(candidate)
            return candidate
        except np.linalg.LinAlgError:
            ridge *= 10.0
    raise AssertionError("oracle could not stabilize sample covariance")


def coordinate_to_natural(coordinates, descriptors):
    coordinates = np.asarray(coordinates, dtype=float)
    result = []
    omega_start = len(descriptors)
    for index, descriptor in enumerate(descriptors):
        if descriptor["kind"].startswith("omega_"):
            omega_start = index
            break
        chart = descriptor["chart"]
        coordinate = coordinates[index]
        if chart == "identity_euclidean":
            result.append(coordinate)
        elif chart == "log_positive":
            result.append(math.exp(coordinate))
        elif chart == "scaled_logit_bounded":
            lower = descriptor["lower_bound"]
            upper = descriptor["upper_bound"]
            logistic = 1.0 / (1.0 + math.exp(-coordinate))
            result.append(lower + (upper - lower) * logistic)
        elif chart == "shifted_log_greater_than":
            result.append(descriptor["lower_bound"] + math.exp(coordinate))
        else:
            raise AssertionError(f"unexpected scalar chart {chart}")

    omega_count = len(descriptors) - omega_start
    if omega_count:
        dimension = int((math.sqrt(8 * omega_count + 1) - 1) / 2)
        lower = np.zeros((dimension, dimension))
        cursor = omega_start
        for i in range(dimension):
            for j in range(i + 1):
                lower[i, j] = (
                    math.exp(coordinates[cursor]) if i == j else coordinates[cursor]
                )
                cursor += 1
        omega = lower @ lower.T
        for i in range(dimension):
            for j in range(i + 1):
                result.append(float(omega[i, j]))
    return np.asarray(result, dtype=float)


def numerical_log_jacobian(coordinates, descriptors):
    coordinates = np.asarray(coordinates, dtype=float)
    dimension = len(coordinates)
    jacobian = np.zeros((dimension, dimension))
    for column in range(dimension):
        step = 1e-6 * max(1.0, abs(coordinates[column]))
        plus = coordinates.copy()
        minus = coordinates.copy()
        plus[column] += step
        minus[column] -= step
        jacobian[:, column] = (
            coordinate_to_natural(plus, descriptors)
            - coordinate_to_natural(minus, descriptors)
        ) / (2.0 * step)
    sign, log_determinant = np.linalg.slogdet(jacobian)
    if sign == 0:
        raise AssertionError("singular coordinate-to-natural Jacobian")
    return float(log_determinant)


def distribution_summary(values, dimension, reference):
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    probabilities = [0.025, 0.5, 0.95, 0.975]
    return {
        "count": len(values),
        "mean_d_ofv": float(np.mean(values)),
        "chi_square_mean": dimension,
        "ks_vs_chi_square": float(stats.kstest(values, "chi2", args=(dimension,)).statistic),
        **sir_result_cdf_adequacy(values, dimension),
        "ks_to_reference_sir": float(
            stats.ks_2samp(values, reference, method="asymp").statistic
        ),
        "wasserstein_to_reference_sir": float(
            stats.wasserstein_distance(values, reference)
        ),
        "quantiles": [
            {
                "probability": probability,
                "empirical": quantile(values, probability),
                "chi_square": float(stats.chi2.ppf(probability, dimension)),
            }
            for probability in probabilities
        ],
    }


def proposal_cdf_coverage(values, dimension):
    ordered = np.sort(np.asarray(values, dtype=float))
    empirical = np.arange(1, len(ordered) + 1, dtype=float) / len(ordered)
    maximum_excess = max(
        0.0, float(np.max(empirical - stats.chi2.cdf(ordered, dimension)))
    )
    one_sided_dkw_99 = math.sqrt(math.log(1.0 / 0.01) / (2.0 * len(ordered)))
    return {
        "maximum_empirical_cdf_excess_over_chi_square": maximum_excess,
        "one_sided_99pct_dkw_allowance": one_sided_dkw_99,
        "proposal_cdf_not_above_chi_square_with_99pct_sampling_allowance": maximum_excess
        <= one_sided_dkw_99,
    }


def sir_result_cdf_adequacy(values, dimension):
    """Check that the dOFV quantile curve is not above chi-square beyond sampling noise.

    PsN-style dOFV plots put probability on the horizontal axis and dOFV quantiles on the
    vertical axis. Q_empirical(p) <= Q_chi-square(p) is equivalently
    F_chi-square(x) <= F_empirical(x). The one-sided discrepancy below is therefore the opposite
    direction from the proposal-width diagnostic above.
    """
    ordered = np.sort(np.asarray(values, dtype=float))
    empirical_left = np.arange(0, len(ordered), dtype=float) / len(ordered)
    empirical_right = np.arange(1, len(ordered) + 1, dtype=float) / len(ordered)
    maximum_excess = max(
        0.0, float(np.max(stats.chi2.cdf(ordered, dimension) - empirical_left))
    )
    chi_square_quantiles = stats.chi2.ppf(empirical_right, dimension)
    fraction_at_or_below = float(np.mean(ordered <= chi_square_quantiles))
    one_sided_dkw_99 = math.sqrt(math.log(1.0 / 0.01) / (2.0 * len(ordered)))
    return {
        "maximum_chi_square_cdf_excess_over_empirical": maximum_excess,
        "fraction_of_quantile_ordinates_at_or_below_chi_square": fraction_at_or_below,
        "percent_of_quantile_ordinates_at_or_below_chi_square": 100.0
        * fraction_at_or_below,
        "one_sided_99pct_dkw_allowance": one_sided_dkw_99,
        "d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance": maximum_excess
        <= one_sided_dkw_99,
    }


def verify_parameter_summaries(iteration, measure_name, descriptors, base_natural):
    measure = iteration[measure_name]
    draws = np.asarray(measure["final_natural_values"], dtype=float)
    summaries = measure["parameter_summaries"]
    for index, (descriptor, summary) in enumerate(zip(descriptors, summaries)):
        values = draws[:, index]
        np.testing.assert_allclose(
            summary["natural_standard_deviation"], np.std(values, ddof=1), rtol=0, atol=2e-12
        )
        np.testing.assert_allclose(
            [summary["natural_quantile_025"], summary["natural_median"], summary["natural_quantile_975"]],
            np.quantile(values, [0.025, 0.5, 0.975], method="linear"),
            rtol=0,
            atol=2e-12,
        )
        expected_rse = None
        if descriptor["percent_rse_meaningful"] and base_natural[index] != 0:
            expected_rse = 100.0 * np.std(values, ddof=1) / abs(base_natural[index])
        if expected_rse is None:
            if summary["relative_standard_error_percent"] is not None:
                raise AssertionError(f"unexpected percent RSE for {descriptor['parameter']}")
        else:
            np.testing.assert_allclose(
                summary["relative_standard_error_percent"], expected_rse, rtol=0, atol=2e-12
            )
        lower = descriptor["lower_bound"]
        upper = descriptor["upper_bound"]
        if lower is not None and not np.all(values > lower):
            raise AssertionError(f"lower boundary breach for {descriptor['parameter']}")
        if upper is not None and not np.all(values < upper):
            raise AssertionError(f"upper boundary breach for {descriptor['parameter']}")


report = json.loads(SOURCE.read_text())
if report["schema_version"] != "mantra.geometric-uncertainty-spike/v1alpha3":
    raise AssertionError("unexpected geometric uncertainty report schema")

supported = json.loads(SUPPORTED_SOURCE.read_text())
if supported["schema_version"] != "mantra.parameter-uncertainty-report/v1alpha1":
    raise AssertionError("unexpected supported parameter uncertainty report schema")
if supported["counts"] != {
    "requested": 128,
    "evaluated": 128,
    "successful": 128,
    "failed": 0,
}:
    raise AssertionError("supported report did not retain exact draw denominators")
supported_draws = [draw for draw in supported["draws"] if draw["status"] == "ok"]
supported_coordinates = np.asarray([draw["coordinates"] for draw in supported_draws])
supported_natural = np.asarray([draw["natural_values"] for draw in supported_draws])
supported_metric = np.asarray(supported["metric"]["values"], dtype=float)
supported_base = np.asarray(supported["fitted_point"]["coordinates"], dtype=float)
supported_coordinate_covariance = np.linalg.inv(supported_metric)
supported_jacobian = np.asarray(supported["fitted_point"]["natural_jacobian"], dtype=float)
supported_natural_covariance = (
    supported_jacobian @ supported_coordinate_covariance @ supported_jacobian.T
)
supported_whitening_error = max(
    abs(
        (np.asarray(draw["coordinates"]) - supported_base)
        @ supported_metric
        @ (np.asarray(draw["coordinates"]) - supported_base)
        - np.dot(draw["standard_normal"], draw["standard_normal"])
    )
    for draw in supported_draws
)
supported_analytic_covariance_error = max(
    float(
        np.max(
            np.abs(expected - np.asarray(summary["covariance"], dtype=float))
        )
    )
    for expected, summary in [
        (supported_coordinate_covariance, supported["coordinate_matrix_summary"]),
        (supported_natural_covariance, supported["natural_matrix_summary"]),
    ]
)
supported_draw_covariance_error = max(
    float(
        np.max(
            np.abs(
                np.cov(values, rowvar=False, ddof=1)
                - np.asarray(summary["covariance"], dtype=float)
            )
        )
    )
    for values, summary in [
        (supported_coordinates, supported["draw_coordinate_matrix_summary"]),
        (supported_natural, supported["draw_natural_matrix_summary"]),
    ]
)
for index, summary in enumerate(supported["parameter_summaries"]):
    for values, scale, variance in [
        (
            supported_coordinates[:, index],
            summary["coordinate"],
            supported_coordinate_covariance[index, index],
        ),
        (
            supported_natural[:, index],
            summary["natural"],
            supported_natural_covariance[index, index],
        ),
    ]:
        np.testing.assert_allclose(scale["variance"], variance, rtol=0, atol=2e-12)
        np.testing.assert_allclose(scale["standard_deviation"], np.sqrt(variance), rtol=0, atol=2e-12)
        np.testing.assert_allclose(scale["median"], np.quantile(values, 0.5), rtol=0, atol=2e-12)
        for entry in scale["quantiles"]:
            np.testing.assert_allclose(
                entry["value"], np.quantile(values, entry["probability"]), rtol=0, atol=2e-12
            )
supported_dofv = [draw["d_ofv"] for draw in supported_draws]
supported_cdf = sir_result_cdf_adequacy(supported_dofv, len(supported_base))
reported_cdf = supported["qualification"]["d_ofv"]
np.testing.assert_allclose(
    reported_cdf["maximum_chi_square_cdf_excess_over_empirical"],
    supported_cdf["maximum_chi_square_cdf_excess_over_empirical"],
    rtol=0,
    atol=2e-13,
)
np.testing.assert_allclose(
    reported_cdf["one_sided_dkw_allowance"],
    supported_cdf["one_sided_99pct_dkw_allowance"],
    rtol=0,
    atol=2e-13,
)
if not supported["qualification"]["qualified"]:
    raise AssertionError("supported full-observed affine report lost qualification")

analytic = report["analytical_geodesic_fixture"]
geodesic_error = abs(analytic["computed_endpoint"] - analytic["expected_endpoint"])
if geodesic_error > 2e-8:
    raise AssertionError(f"analytical geodesic disagreement: {geodesic_error}")

fixture_reports = []
global_gamma_error = 0.0
global_whitening_error = 0.0
global_connection_error = 0.0
global_natural_map_error = 0.0
global_jacobian_log_error = 0.0
global_weight_error = 0.0
global_box_cox_error = 0.0
global_adapted_covariance_error = 0.0
truth_model = json.loads(
    (ROOT / "validation/geometric_uncertainty/fixtures/truth.model.json").read_text()
)["scientific_model"]
truth_parameters = {entry["id"]: entry["value"] for entry in truth_model["parameters"]}
truth_omega = np.asarray(truth_model["random_effects"][0]["covariance"], dtype=float)
fit_objectives = []

for fixture in report["fixtures"]:
    dimension = fixture["dimension"]
    base = np.asarray(fixture["base_coordinates"], dtype=float)
    base_natural = np.asarray(fixture["base_natural_values"], dtype=float)
    descriptors = fixture["parameter_descriptors"]
    qualification = fixture["qualification"]
    if qualification["subjects_per_free_omega_term"] < 10.0:
        raise AssertionError("population is underpowered for its free Omega terms")
    if qualification["failed_subjects"] != 0 or qualification["boundary_diagnostics"]:
        raise AssertionError("population qualification failures were not zero")
    if any(abs(value) > 20.0 for _, value in qualification["eta_sd_shrinkage_percent"]):
        raise AssertionError("empirical eta SD shrinkage exceeded 20 percent")
    fit = json.loads((ROOT / fixture["fit_report"]).read_text())
    if not fit["converged"]:
        raise AssertionError("qualified population fit did not converge")
    fit_objectives.append(fit["objective"])
    fit_parameters = {entry["id"]: entry["value"] for entry in fit["model"]["parameters"]}
    recovered = {
        "CL": math.exp(fit_parameters["LOG_CL"])
        if "LOG_CL" in fit_parameters
        else fit_parameters["CL"],
        "V": fit_parameters["V"],
        "Ka": fit_parameters["Ka"],
        "SIGMA_ADD": fit_parameters["SIGMA_ADD"],
        "SIGMA_PROP": fit_parameters["SIGMA_PROP"],
    }
    for parameter, value in recovered.items():
        relative_error = abs(value / truth_parameters[parameter] - 1.0)
        if relative_error > 0.2:
            raise AssertionError(f"{parameter} recovery error exceeded 20 percent")
    fitted_omega = np.asarray(fit["model"]["random_effects"][0]["covariance"], dtype=float)
    for i in range(len(truth_omega)):
        for j in range(i + 1):
            if i == j:
                relative_error = abs(fitted_omega[i, j] / truth_omega[i, j] - 1.0)
                if relative_error > 0.3:
                    raise AssertionError(f"Omega[{i},{j}] variance recovery error exceeded 30 percent")
            else:
                abs_error = abs(fitted_omega[i, j] - truth_omega[i, j])
                if abs_error > 0.025:
                    raise AssertionError(f"Omega[{i},{j}] covariance recovery error exceeded 0.025")
    observed_metric = np.asarray(fixture["metrics"]["observed_values"], dtype=float)
    expected_metric = np.asarray(fixture["metrics"]["expected_values"], dtype=float)
    derivatives = np.asarray(fixture["metrics"]["expected_derivatives"], dtype=float)
    rust_gamma = np.asarray(
        fixture["metrics"]["expected_christoffel_symbols"], dtype=float
    )
    for metric in (observed_metric, expected_metric):
        np.testing.assert_allclose(metric, metric.T, rtol=0, atol=1e-11)
        if not np.all(np.linalg.eigvalsh(metric) > 0):
            raise AssertionError("reported metric is not SPD")

    inverse_metric = np.linalg.inv(expected_metric)
    oracle_gamma = np.zeros_like(rust_gamma)
    for k in range(dimension):
        for i in range(dimension):
            for j in range(dimension):
                oracle_gamma[k, i, j] = 0.5 * sum(
                    inverse_metric[k, ell]
                    * (
                        derivatives[i, ell, j]
                        + derivatives[j, ell, i]
                        - derivatives[ell, i, j]
                    )
                    for ell in range(dimension)
                )
    global_gamma_error = max(
        global_gamma_error, float(np.max(np.abs(oracle_gamma - rust_gamma)))
    )

    methods = {method["method"]: method for method in fixture["methods"]}
    observed_draws = methods["full_observed_hessian_affine_retraction"]["draws"]
    for draw in observed_draws:
        delta = np.asarray(draw["coordinates"], dtype=float) - base
        z = np.asarray(draw["standard_normal"], dtype=float)
        global_whitening_error = max(
            global_whitening_error,
            abs(float(delta @ observed_metric @ delta) - float(z @ z)),
        )
    lower = np.linalg.cholesky(expected_metric)
    corrected = methods["expected_block_product_connection_corrected"]["draws"]
    for draw in corrected:
        z = np.asarray(draw["standard_normal"], dtype=float)
        velocity = np.linalg.solve(lower.T, z)
        expected_coordinates = base + velocity - 0.5 * np.einsum(
            "kij,i,j->k", oracle_gamma, velocity, velocity
        )
        global_connection_error = max(
            global_connection_error,
            float(
                np.max(
                    np.abs(expected_coordinates - np.asarray(draw["coordinates"], dtype=float))
                )
            ),
        )

    arms = {arm["arm"]: arm for arm in fixture["sir_arms"]}
    common_initial_normals = None
    arm_reports = []
    for arm_name, arm in arms.items():
        iteration_reports = []
        for iteration_index, iteration in enumerate(arm["iterations"]):
            if iteration["candidate_attempts"] != (
                iteration["candidate_successes"] + iteration["candidate_failures"]
            ):
                raise AssertionError("candidate failure denominator mismatch")
            for measure_name, log_key in (
                ("conventional_sir_measure", "conventional_log_weights"),
                ("natural_measure", "natural_log_weights"),
                ("declared_coordinate_measure", "declared_log_weights"),
            ):
                weights = normalize(iteration[log_key])
                measure = iteration[measure_name]
                np.testing.assert_allclose(
                    measure["effective_sample_size"], 1.0 / np.sum(weights**2), rtol=0, atol=2e-10
                )
                np.testing.assert_allclose(
                    measure["maximum_normalized_weight"], np.max(weights), rtol=0, atol=2e-14
                )
                # All three arms now use without-replacement resampling (PsN cap_resampling=1).
                if len(set(measure["source_attempts"])) != len(measure["source_attempts"]):
                    raise AssertionError(
                        f"{measure_name} resampling was not without replacement"
                    )
            natural_weights = normalize(iteration["natural_log_weights"])
            declared_weights = normalize(iteration["declared_log_weights"])
            conventional_weights = normalize(iteration["conventional_log_weights"])
            resampled_inputs = iteration.get("resampled_natural_values_for_covariance_oracle")
            if resampled_inputs is not None:
                # Verify adapted covariance: sample covariance of the resampled set in
                # Box-Cox space, matching the corrected PsN-faithful harness.
                transforms = iteration["box_cox_for_next_iteration"]
                resampled_boxcox = [
                    [box_cox_forward(v, t) for v, t in zip(natural, transforms)]
                    for natural in resampled_inputs
                ]
                expected_covariance = stabilized_sample_covariance(resampled_boxcox)
                global_adapted_covariance_error = max(
                    global_adapted_covariance_error,
                    float(
                        np.max(
                            np.abs(
                                expected_covariance
                                - np.asarray(
                                    iteration["adapted_covariance_for_next_iteration"],
                                    dtype=float,
                                )
                            )
                        )
                    ),
                )
            for audit_index, candidate in enumerate(iteration["candidate_audit_sample"]):
                coordinates = np.asarray(candidate["coordinates"], dtype=float)
                natural = coordinate_to_natural(coordinates, descriptors)
                global_natural_map_error = max(
                    global_natural_map_error,
                    float(np.max(np.abs(natural - candidate["natural_values"]))),
                )
                numeric_log_jacobian = numerical_log_jacobian(coordinates, descriptors)
                density_difference = candidate["log_q_declared"] - candidate["log_q_natural"]
                global_jacobian_log_error = max(
                    global_jacobian_log_error,
                    abs(density_difference - numeric_log_jacobian),
                )
                global_weight_error = max(
                    global_weight_error,
                    abs(candidate["normalized_weight_natural"] - natural_weights[audit_index]),
                    abs(candidate["normalized_weight_declared"] - declared_weights[audit_index]),
                )
                if iteration_index > 0:
                    previous = arm["iterations"][iteration_index - 1]
                    transforms = previous["box_cox_for_next_iteration"]
                    covariance = np.asarray(
                        previous["adapted_covariance_for_next_iteration"], dtype=float
                    )
                    transformed_center = np.asarray(
                        [
                            box_cox_forward(value, transform)
                            for value, transform in zip(base_natural, transforms)
                        ]
                    )
                    transformed = np.asarray(
                        [
                            box_cox_forward(value, transform)
                            for value, transform in zip(natural, transforms)
                        ]
                    )
                    expected_transformed = transformed_center + np.linalg.cholesky(covariance) @ np.asarray(candidate["standard_normal"])
                    global_box_cox_error = max(
                        global_box_cox_error,
                        float(np.max(np.abs(transformed - expected_transformed))),
                        abs(
                            candidate["log_q_natural"]
                            - (
                                -0.5
                                * np.sum(np.asarray(candidate["standard_normal"]) ** 2)
                                + box_cox_log_jacobian(natural, transforms)
                            )
                        ),
                    )
            if iteration_index == 0:
                normals = {
                    entry["attempt"]: entry["standard_normal"]
                    for entry in iteration["candidate_audit_sample"]
                }
                if common_initial_normals is None:
                    common_initial_normals = normals
                else:
                    shared_attempts = set(normals) & set(common_initial_normals)
                    if not shared_attempts or any(
                        normals[index] != common_initial_normals[index]
                        for index in shared_attempts
                    ):
                        raise AssertionError(
                            "matched SIR arms did not use identical keyed initial streams"
                        )
            iteration_reports.append(
                {
                    "iteration": iteration["iteration"],
                    "candidate_attempts": iteration["candidate_attempts"],
                    "candidate_failures": iteration["candidate_failures"],
                    # Primary diagnostic (PsN convention): empirical chi-square df from
                    # moment-matching on the resampled dOFV.  Should be close to D.
                    "mean_resampled_d_ofv": float(
                        np.mean(iteration["conventional_sir_measure"]["resampled_d_ofv"])
                    ),
                    "empirical_df_ratio": float(
                        np.mean(iteration["conventional_sir_measure"]["resampled_d_ofv"])
                    )
                    / dimension,
                    "conventional_effective_sample_size": iteration[
                        "conventional_sir_measure"
                    ]["effective_sample_size"],
                    "conventional_effective_sample_size_fraction": iteration[
                        "conventional_sir_measure"
                    ]["effective_sample_size"]
                    / iteration["candidate_attempts"],
                    "conventional_maximum_normalized_weight": iteration[
                        "conventional_sir_measure"
                    ]["maximum_normalized_weight"],
                    "natural_effective_sample_size": iteration["natural_measure"]["effective_sample_size"],
                    "declared_effective_sample_size": iteration["declared_coordinate_measure"]["effective_sample_size"],
                    "proposal_d_ofv_cdf_coverage": proposal_cdf_coverage(
                        iteration["candidate_d_ofv"], dimension
                    ),
                    "sir_resample_d_ofv_cdf_adequacy": sir_result_cdf_adequacy(
                        iteration["conventional_sir_measure"]["resampled_d_ofv"],
                        dimension,
                    ),
                }
            )

        final = arm["iterations"][-1]
        verify_parameter_summaries(
            final, "conventional_sir_measure", descriptors, base_natural
        )
        verify_parameter_summaries(final, "natural_measure", descriptors, base_natural)
        verify_parameter_summaries(
            final, "declared_coordinate_measure", descriptors, base_natural
        )
        terminal = np.asarray(
            final["conventional_sir_measure"]["resampled_d_ofv"], dtype=float
        )
        initial = arm["iterations"][0]["conventional_sir_measure"]["resampled_d_ofv"]
        final_proposal_coverage = proposal_cdf_coverage(
            final["candidate_d_ofv"], dimension
        )
        final_resample_adequacy = sir_result_cdf_adequacy(terminal, dimension)
        first_adequate_iteration = next(
            (
                entry["iteration"]
                for entry in iteration_reports
                if entry["sir_resample_d_ofv_cdf_adequacy"][
                    "d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"
                ]
            ),
            None,
        )
        arm_reports.append(
            {
                "arm": arm_name,
                "iterations": iteration_reports,
                "initial_to_final_ks": float(
                    stats.ks_2samp(initial, terminal, method="asymp").statistic
                ),
                "initial_to_final_wasserstein": float(
                    stats.wasserstein_distance(initial, terminal)
                ),
                "final_proposal_d_ofv_cdf_coverage": final_proposal_coverage,
                "final_sir_resample_d_ofv_cdf_adequacy": final_resample_adequacy,
                "first_adequate_sir_resample_iteration": first_adequate_iteration,
            }
        )

    conventional = next(
        entry for entry in arm_reports if entry["arm"] == "current_block_covariance"
    )
    if conventional["first_adequate_sir_resample_iteration"] is None:
        raise AssertionError(
            f"conventional block-covariance SIR resamples remained above the chi-square dOFV quantile reference for {fixture['fixture']}"
        )
    reference = arms["current_block_covariance"]["iterations"][-1][
        "conventional_sir_measure"
    ]["resampled_d_ofv"]
    method_summaries = [
        {
            "method": method_name,
            **distribution_summary(
                [draw["d_ofv"] for draw in method["draws"]], dimension, reference
            ),
        }
        for method_name, method in methods.items()
    ]
    final_pairwise = []
    for first, second in combinations(arms, 2):
        first_values = arms[first]["iterations"][-1]["conventional_sir_measure"][
            "resampled_d_ofv"
        ]
        second_values = arms[second]["iterations"][-1]["conventional_sir_measure"][
            "resampled_d_ofv"
        ]
        final_pairwise.append(
            {
                "first": first,
                "second": second,
                "ks": float(
                    stats.ks_2samp(first_values, second_values, method="asymp").statistic
                ),
                "wasserstein": float(stats.wasserstein_distance(first_values, second_values)),
            }
        )
    fixture_reports.append(
        {
            "fixture": fixture["fixture"],
            "dimension": dimension,
            "method_summaries": method_summaries,
            "sir_arms": arm_reports,
            "final_pairwise_conventional_sir_measure": final_pairwise,
        }
    )

if max(fit_objectives) - min(fit_objectives) > 1e-6:
    raise AssertionError("positive and mixed-chart fits are not objective-equivalent")

thresholds = {
    "christoffel": 2e-8,
    "geodesic": 2e-8,
    "whitening": 2e-9,
    "connection": 2e-9,
    "natural_map": 2e-10,
    "log_jacobian": 2e-5,
    "weights": 2e-14,
    "box_cox": 2e-9,
    "adapted_covariance": 2e-10,
}
errors = {
    "christoffel_max_abs_error": global_gamma_error,
    "analytic_geodesic_abs_error": geodesic_error,
    "whitening_mahalanobis_max_abs_error": global_whitening_error,
    "connection_draw_max_abs_error": global_connection_error,
    "coordinate_to_natural_max_abs_error": global_natural_map_error,
    "natural_jacobian_log_abs_error": global_jacobian_log_error,
    "sir_normalized_weight_max_abs_error": global_weight_error,
    "box_cox_proposal_max_abs_error": global_box_cox_error,
    "adapted_covariance_max_abs_error": global_adapted_covariance_error,
    "supported_report_whitening_max_abs_error": supported_whitening_error,
    "supported_report_analytic_covariance_max_abs_error": supported_analytic_covariance_error,
    "supported_report_draw_covariance_max_abs_error": supported_draw_covariance_error,
}
thresholds["supported_report_whitening"] = 2e-9
thresholds["supported_report_analytic_covariance"] = 2e-12
thresholds["supported_report_draw_covariance"] = 2e-12
for (name, value), threshold in zip(errors.items(), thresholds.values()):
    if value > threshold:
        raise AssertionError(f"{name} exceeded tolerance: {value} > {threshold}")

comparative_findings = []
for fixture in fixture_reports:
    arms = {entry["arm"]: entry for entry in fixture["sir_arms"]}
    methods = {entry["method"]: entry for entry in fixture["method_summaries"]}
    block_final = arms["current_block_covariance"]["iterations"][-1]
    observed_final = arms["full_observed_hessian"]["iterations"][-1]
    block_ess = block_final["conventional_effective_sample_size"]
    observed_ess = observed_final["conventional_effective_sample_size"]
    observed_adequacy = observed_final["sir_resample_d_ofv_cdf_adequacy"]
    if not observed_adequacy[
        "d_ofv_quantile_curve_at_or_below_chi_square_with_99pct_sampling_allowance"
    ]:
        raise AssertionError(
            f"full-observed geometry SIR resamples are not adequate for {fixture['fixture']}"
        )
    comparative_findings.append(
        {
            "fixture": fixture["fixture"],
            "full_observed_geometry_sir_iteration_2": {
                "block_covariance_ess": block_ess,
                "full_observed_geometry_ess": observed_ess,
                "relative_ess_gain_percent": 100.0
                * (observed_ess / block_ess - 1.0),
                # ESS advantage is chart-sensitive after correcting the resampling scheme and
                # enabling Box-Cox adaptation. The mixed-chart arm shows a +18.6% gain; the
                # positive-chart arm shows a −2.5% loss. Both remain adequate. ESS is a
                # descriptive efficiency measure; dOFV adequacy remains the completion criterion.
                "full_observed_ess_exceeds_block": observed_ess > block_ess,
                "block_covariance_maximum_weight": block_final[
                    "conventional_maximum_normalized_weight"
                ],
                "full_observed_geometry_maximum_weight": observed_final[
                    "conventional_maximum_normalized_weight"
                ],
                "d_ofv_result_adequate": True,
                "block_covariance_percent_quantile_ordinates_at_or_below_chi_square": block_final[
                    "sir_resample_d_ofv_cdf_adequacy"
                ]["percent_of_quantile_ordinates_at_or_below_chi_square"],
                "full_observed_geometry_percent_quantile_ordinates_at_or_below_chi_square": observed_adequacy[
                    "percent_of_quantile_ordinates_at_or_below_chi_square"
                ],
            },
            "single_pass_percent_quantile_ordinates_at_or_below_chi_square": {
                name: methods[name][
                    "percent_of_quantile_ordinates_at_or_below_chi_square"
                ]
                for name in methods
            },
        }
    )


oracle_report = {
    "schema_version": "mantra.geometric-uncertainty-external-oracle/v1alpha3",
    "oracle": "independent NumPy/SciPy reconstruction; imports no MANTRA implementation",
    "checks": errors,
    "comparative_findings": comparative_findings,
    "fixtures": fixture_reports,
}
OUTPUT.write_bytes((json.dumps(oracle_report, indent=2) + "\n").encode())
print(f"verified geometric uncertainty oracle; wrote {OUTPUT}")
