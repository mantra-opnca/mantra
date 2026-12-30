#!/usr/bin/env python3
"""Issue #191 kappa-transform truth-recovery study: fits every arm of
`generate_kappa_transforms_truth_recovery.py` and checks that a transform declared on an
occasion-level kappa absorbs the shape the identity model leaves in the kappa EBEs.

Deliberately NOT part of `just validation` (the SHASH occasion fit runs a few hundred outer
iterations; ~2 minutes in total). Run via `just validation-kappa-transforms`, or:

    python3 validation/scripts/generate_kappa_transforms_truth_recovery.py .
    python3 validation/scripts/verify_kappa_transforms_truth_recovery.py .

Arms (same simulated data throughout):
- identity, declared shash, declared tukey_g_h: `mantra fit` on the occasion-level plan (occasion-level kappa).
- lumped_declared_shash: the same model as `iov_lumped` with the same shash on every group eta,
  `mantra fit --optimizer rtr`. A different representation of one scientific model.

Checks, each of which fails under a plausible wrong implementation:
1. The identity fit's raw kappa EBEs reject Gaussianity (the problem issue #80's diagnostic
   flags) -- otherwise the scenario proves nothing.
2. Each declared fit's raw kappa EBEs do NOT reject it: the shape moved into the fitted shape
   parameters. A transform that were dropped, or applied to the wrong leaf, could not do this.
3. Each declared fit improves the objective over identity by a margin far beyond noise.
4. Median-CL recovery: the population median of CL_i is CL * exp(T(0)) (T(0) = 0 for tukey_g_h,
   sinh(epsilon/delta) for shash); it is compared with the generator's median, not with CL.
5. The occasion SHASH fit and the `iov_lumped` SHASH fit agree on the objective and on the
   identifiable combinations (they are one model).
6. `--fixed-effect-metric auto` switched to conditional Gauss-Newton and said so (issue #191): the
   latent=0 metric block is blind to a kappa transform's shape parameters.
7. `mantra diagnostics --enable-shash` (an independent CLI evaluation) agrees with the fit's own
   embedded diagnostic about which side of the Gaussianity threshold each fit falls on.
8. The occasion fit's default parameter uncertainty (expected-block-product geometry metric) is
   finite and sensible for every parameter, shape parameters included, and its fixed-effect block
   is the linearized marginal law's information at each unit's joint conditional mode (issue #330). Before the uncertainty metric used the same conditional fallback, a
   `tukey_g_h` shape parameter's metric row was the ridge alone (`1e-6`), giving a coordinate
   variance of `1e6`, and shash's `CL` a standard deviation of ~18 -- an SD that is checked here to
   be below 5 (about 2.5 since issue #330's fixed block, on the `CL`-`epsilon` ridge). The report's `status` is `ok` for every arm that met its gradient tolerance: `Auto`'s switch note says how the
   fit's own metric was built, so it is `fit_metric_provenance`, not a boundary diagnostic, and
   does not unqualify the report (issue #390; before it, the declared arms were `warning`). An arm
   that ended where the objective resolves no further decrease (issue #408's fresh re-evaluation)
   says so in its one boundary diagnostic, and that alone makes its report a `warning`.
"""

import json
import math
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FIXTURES = ROOT / "validation" / "random_effect_transforms" / "kappa" / "fixtures"
REPORTS = ROOT / "validation" / "random_effect_transforms" / "kappa" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
CLI = ["cargo", "run", "-q", "--release", "-p", "mantra-cli", "--"]
OCCASION_MAX_ITERATIONS = 500
LUMPED_MAX_ITERATIONS = 300
ALPHA = 0.05


def run_cli(args):
    result = subprocess.run([*CLI, *args], cwd=ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"CLI failed ({' '.join(args)}):\n{result.stderr}")
    return result.stdout


def fit_occasion(name):
    output = REPORTS / f"fit_occasion_{name}.json"
    run_cli([
        "fit", str(FIXTURES / f"{name}.model.json"), str(FIXTURES / "events.json"),
        "--max-iterations", str(OCCASION_MAX_ITERATIONS), "--output", str(output),
    ])
    return json.loads(output.read_text())


def fit_lumped(name):
    output = REPORTS / f"fit_{name}.json"
    run_cli([
        "fit", str(FIXTURES / f"{name}.model.json"), str(FIXTURES / "events.json"),
        "--optimizer", "rtr", "--max-iterations", str(LUMPED_MAX_ITERATIONS), "--output", str(output),
    ])
    return json.loads(output.read_text())


def parameter(model, identifier):
    return next(p["value"] for p in model["parameters"] if p["id"] == identifier)


def kappa_shape(report):
    """The embedded `kappa_shape` entry for KAPPA_CL: (score p, classification)."""
    entries = report["diagnostics"]["kappa_shrinkage"]["kappa_shape"]
    (entry,) = [e for e in entries if e["name"] == "KAPPA_CL"]
    assert entry.get("shash_failure") is None, entry.get("shash_failure")
    return entry["shash"]["score_p_value"], entry["shash"]["diagnostic_classification"], entry["estimated_count"]


def cli_diagnostics_score_p(fitted, name):
    model_path = REPORTS / f"fitted_{name}.model.json"
    model_path.write_bytes(json.dumps({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": fitted["model"],
        "data_bindings": [],
        "capability_requirements": ["pk.one_compartment", "route.iv_bolus", "iiv.lognormal"],
        "extensions": {},
    }, indent=2).encode())
    output = REPORTS / f"diagnostics_{name}.json"
    run_cli(["diagnostics", str(model_path), str(FIXTURES / "events.json"), "--enable-shash", "--output", str(output)])
    report = json.loads(output.read_text())
    (entry,) = [e for e in report["kappa_shrinkage"]["kappa_shape"] if e["name"] == "KAPPA_CL"]
    return entry["shash"]["score_p_value"]


def shash_median(epsilon, delta):
    return math.sinh(epsilon / delta)


def main():
    truth = json.loads((FIXTURES / "truth.json").read_text())
    generator = truth["generator"]
    median_cl = truth["median_cl"]
    findings = {"truth": {k: truth[k] for k in ("subject_count", "occasions_per_subject", "truth", "omega_v", "pi_cl", "generator", "median_cl")}}

    identity = fit_occasion("identity")
    shash = fit_occasion("declared_shash")
    tukey = fit_occasion("declared_tukey_g_h")
    lumped = fit_lumped("lumped_declared_shash")

    rows = {}
    for name, report in (("identity", identity), ("declared_shash", shash), ("declared_tukey_g_h", tukey)):
        p_value, classification, count = kappa_shape(report)
        rows[name] = {
            "objective": report["objective"],
            "converged": report["converged"],
            "iterations": len(report["iterations"]),
            "final_gradient_norm": report["iterations"][-1]["gradient_norm"],
            "kappa_shash_score_p_value": p_value,
            "kappa_shash_classification": classification,
            "estimated_kappa_count": count,
            "parameters": {p["id"]: p["value"] for p in report["model"]["parameters"]},
            "pi": report["model"]["random_effects"][1]["covariance"][0][0],
            "boundary_diagnostics": report["boundary_diagnostics"],
            "fit_metric_provenance": report.get("fit_metric_provenance", []),
        }

    # 1. Identity leaves the shape in the kappa EBEs.
    assert rows["identity"]["kappa_shash_score_p_value"] < ALPHA, rows["identity"]
    # 2. Declared transforms absorb it.
    for name in ("declared_shash", "declared_tukey_g_h"):
        assert rows[name]["kappa_shash_score_p_value"] >= ALPHA, (name, rows[name])
    # 3. Objective improvement (LaplaceContinuous is a -2 log-likelihood-scale value).
    for name in ("declared_shash", "declared_tukey_g_h"):
        improvement = rows["identity"]["objective"] - rows[name]["objective"]
        rows[name]["objective_improvement_over_identity"] = improvement
        assert improvement > 20.0, (name, improvement)
    # 4. Median-CL recovery.
    shash_params = rows["declared_shash"]["parameters"]
    shash_median_cl = shash_params["CL"] * math.exp(shash_median(shash_params["KAPPA_CL_EPSILON"], shash_params["KAPPA_CL_DELTA"]))
    tukey_median_cl = rows["declared_tukey_g_h"]["parameters"]["CL"]
    rows["declared_shash"]["median_cl"] = shash_median_cl
    rows["declared_tukey_g_h"]["median_cl"] = tukey_median_cl
    for name, value in (("declared_shash", shash_median_cl), ("declared_tukey_g_h", tukey_median_cl)):
        relative_error = value / median_cl - 1.0
        rows[name]["median_cl_relative_error"] = relative_error
        assert abs(relative_error) < 0.10, (name, value, median_cl)
    # 5. Occasion vs iov_lumped representation of one model.
    lumped_params = {p["id"]: p["value"] for p in lumped["model"]["parameters"]}
    lumped_median_cl = lumped_params["CL"] * math.exp(shash_median(lumped_params["KAPPA_CL_EPSILON"], lumped_params["KAPPA_CL_DELTA"]))
    rows["lumped_declared_shash"] = {
        "objective": lumped["objective"],
        "converged": lumped["converged"],
        "iterations": len(lumped["iterations"]),
        "parameters": lumped_params,
        "median_cl": lumped_median_cl,
        "median_cl_relative_error": lumped_median_cl / median_cl - 1.0,
        "boundary_diagnostics": lumped["boundary_diagnostics"],
    }
    assert lumped["converged"], rows["lumped_declared_shash"]
    assert abs(rows["lumped_declared_shash"]["median_cl_relative_error"]) < 0.10
    assert abs(rows["declared_shash"]["objective"] - lumped["objective"]) < 1.0, (rows["declared_shash"]["objective"], lumped["objective"])
    assert abs(shash_median_cl / lumped_median_cl - 1.0) < 0.05
    # 6. Auto switched, and said so.
    for name in ("declared_shash", "declared_tukey_g_h"):
        assert any("fixed_effect_metric = Auto replaced" in line for line in rows[name]["fit_metric_provenance"]), rows[name]["fit_metric_provenance"]
        assert not any("fixed_effect_metric = Auto replaced" in line for line in rows[name]["boundary_diagnostics"]), rows[name]["boundary_diagnostics"]
    assert not any("fixed_effect_metric = Auto replaced" in line for line in rows["identity"]["fit_metric_provenance"])
    # 7. Independent CLI evaluation agrees on which side of the threshold each fit is on.
    for name, report in (("identity", identity), ("declared_shash", shash), ("declared_tukey_g_h", tukey)):
        cli_p = cli_diagnostics_score_p(report, name)
        rows[name]["cli_diagnostics_score_p_value"] = cli_p
        assert (cli_p < ALPHA) == (rows[name]["kappa_shash_score_p_value"] < ALPHA), (name, cli_p, rows[name]["kappa_shash_score_p_value"])

    # 8. Parameter uncertainty.
    for name, report in (("identity", identity), ("declared_shash", shash), ("declared_tukey_g_h", tukey)):
        uncertainty = report["uncertainty"]
        assert uncertainty is not None, name
        summaries = {ps["descriptor"]["parameter"]: ps["natural"] for ps in uncertainty["parameter_summaries"]}
        for parameter_name, summary in summaries.items():
            sd = summary["standard_deviation"]
            assert math.isfinite(sd) and sd > 0.0, (name, parameter_name, sd)
        expectation = uncertainty["provenance"]["metric"]["expectation"]
        # Issue #330: every arm's fixed block is the linearized marginal law's information at each
        # unit's own joint conditional mode, which carries the random effects' variance; the fit's
        # own metric (step 6) is what differs between the arms.
        assert "dmu^T V^-1 dmu at each unit's own joint conditional mode" in expectation, (name, expectation)
        at_resolution = bool(report.get("stopped_at_noise_floor"))
        diagnostics = rows[name]["boundary_diagnostics"]
        assert len(diagnostics) == int(at_resolution), (name, diagnostics)
        assert uncertainty["status"] == ("warning" if at_resolution else "ok"), (name, uncertainty["status"])
        rows[name]["stopped_at_objective_resolution"] = at_resolution
        rows[name]["uncertainty"] = {
            "status": uncertainty["status"],
            "qualified": uncertainty["qualification"]["qualified"],
            "fixed_block": "linearized_marginal_at_conditional_modes",
            "natural_standard_deviations": {k: v["standard_deviation"] for k, v in summaries.items()},
        }
    tukey_sd = rows["declared_tukey_g_h"]["uncertainty"]["natural_standard_deviations"]
    assert tukey_sd["KAPPA_CL_G"] < 0.1 and tukey_sd["KAPPA_CL_H"] < 0.1, tukey_sd
    shash_sd = rows["declared_shash"]["uncertainty"]["natural_standard_deviations"]
    assert shash_sd["KAPPA_CL_EPSILON"] < 0.5 and shash_sd["KAPPA_CL_DELTA"] < 0.5, shash_sd
    # The ridge-alone failure gave shash's `CL` an SD of ~18. Since issue #330 the fixed block
    # carries the random effects' variance, which widens every arm's `CL` SD about 5-6x (identity
    # 0.064 -> 0.37); shash's sits on the `CL`-`epsilon` ridge (correlation ~ -1) at ~2.5.
    assert shash_sd["CL"] < 5.0, shash_sd

    findings["arms"] = rows
    findings["notes"] = {
        "shash_generator_median_shift": shash_median(generator["epsilon"], generator["delta"]),
        "occasion_shash_converged": shash["converged"],
    }
    (REPORTS / "truth_recovery_summary.json").write_bytes((json.dumps(findings, indent=2) + "\n").encode())
    for name, row in rows.items():
        print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if k in ("objective", "converged", "iterations", "kappa_shash_score_p_value", "median_cl_relative_error")})
    print("kappa transform truth-recovery study: all checks passed")


if __name__ == "__main__":
    main()
