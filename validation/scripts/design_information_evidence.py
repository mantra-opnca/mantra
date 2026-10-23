#!/usr/bin/env python3
"""Evidence for the design information operators (issue #49).

`python3 validation/scripts/design_information_evidence.py .` regenerates the fixtures and the
independent oracle (`design_information_oracle.py`), runs the real `mantra design-sampling` CLI in
`evaluate_only` mode on every fixture under each operator, and writes
`validation/design_information/reports/comparison.json` and the figures. The README's tables are
rendered from the report by `render_design_information.py`, which also fails when a number the page
states no longer holds.

Checks:

* the first-order Fisher-Rao information, both variants, cell by cell against the oracle;
* the D-criterion's exact time derivative (mantra's observation-rate plan and dual numbers) against
  the oracle's `tr(F^-1 dF/dt)` from closed-form matrix differentials;
* on the linear mixed model, where the FO law is the exact marginal law, the FO information against
  the exact Fisher information in closed form, and the Laplace expected information's two forms
  against it as z-scores in their own Monte Carlo standard errors;
* on the oral model, the Laplace expected information beside the FO one (the two are different
  quantities; the difference is reported, not tested against zero).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/design_information"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
for d in (REP, ASSETS, REQ):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "generate_design_information_fixtures.py"), str(ROOT)], check=True)
subprocess.run([sys.executable, str(HERE / "design_information_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())

CASES = {
    "oral_combined": ("oral_combined.model.json", "oral.events.json"),
    "oral_proportional": ("oral_proportional.model.json", "oral.events.json"),
    "oral_lognormal": ("oral_lognormal.model.json", "oral.events.json"),
    "lmm": ("lmm.model.json", "lmm.events.json"),
}
LAPLACE_DRAWS = {"lmm": 400, "oral_combined": 200}


def design_request(case, operator):
    model = json.loads((FIX / CASES[case][0]).read_text())
    events = json.loads((FIX / CASES[case][1]).read_text())
    sm = model["scientific_model"]
    values = {p["id"]: p["value"] for p in sm["parameters"]}
    omega = sm["random_effects"][0]["covariance"]
    groups = []
    for subject in sorted({r["subject"] for r in events["records"]}, key=lambda s: int(s.split("-")[1])):
        times = [r["time"] for r in events["records"] if r["subject"] == subject and r["kind"] == "observation"]
        groups.append({"id": subject, "subjects": [subject],
                       "samples": [{"id": f"{subject}/{i + 1}", "time": t} for i, t in enumerate(times)]})
    fixed = [p for p in sm["parameters"] if p["role"] == "structural"]
    residual = [p for p in sm["parameters"] if p["role"] == "residual"]
    label = lambda p: (f"log_{p['id']}" if p["domain"] in ("positive", "nonnegative") else p["id"])
    coordinates = [{"label": label(p), "natural_value": p["value"]} for p in fixed]
    coordinates += [{"label": f"log_{p['id']}", "natural_value": p["value"]} for p in residual]
    for a in range(len(omega)):
        for b in range(a + 1):
            coordinates.append({"label": f"omega_log_cholesky_{a}_{b}", "natural_value": omega[a][b]})
    request = {
        "schema_version": "mantra.experimental-design-request/v1alpha2",
        "information": {"operator": operator, "local_point": {"coordinates": coordinates}},
        "design": {"horizon": {"start": 0.0, "end": 30.0}, "groups": groups},
        "search": {"mode": {"kind": "evaluate_only", "designs": []}, "starts": 1, "seed": 1,
                   "max_iterations": 1, "gradient_tolerance": 1e-6, "start_spread": 1.0},
    }
    return request, values


def run(case, name, operator):
    request, _ = design_request(case, operator)
    path = REQ / f"{case}.{name}.design-request.json"
    path.write_bytes((json.dumps(request, indent=1) + "\n").encode())
    out = REP / f"{case}.{name}.design-report.json"
    subprocess.run([str(ROOT / "target/release/mantra"), "design-sampling", str(FIX / CASES[case][0]),
                    str(FIX / CASES[case][1]), str(path), "--output", str(out)], check=True, cwd=ROOT)
    return json.loads(out.read_text())


def max_rel(a, b):
    a, b = np.array(a), np.array(b)
    scale = max(1.0, np.max(np.abs(b)))
    return float(np.max(np.abs(a - b)) / scale)


comparison = {"first_order": {}, "time_derivatives": {}, "laplace": {}}
reports = {}
for case in CASES:
    for variant in ["full", "block_diagonal"]:
        report = run(case, f"first_order_{variant}", {"kind": "first_order_fisher_rao", "variant": variant})
        reports[(case, variant)] = report
        mantra = report["baseline"]["worlds"][0]["information"]
        reference = oracle["fixtures"][case]["variants"][variant]["information"]
        comparison["first_order"][f"{case}/{variant}"] = {
            "parameters": report["information"]["parameters"],
            "max_relative_difference": max_rel(mantra, reference),
            "dimension": len(reference),
        }
        # The D-criterion's derivative in each sample's time: tr(F^-1 dF/dt) with the oracle's dF.
        F = np.array(reference)
        Finv = np.linalg.inv(F)
        rows = {(d["subject"], d["time"]): np.array(d["values"])
                for d in oracle["fixtures"][case]["variants"][variant]["time_derivatives"]}
        model_events = json.loads((FIX / CASES[case][1]).read_text())
        checks = []
        for check in report["time_derivative_check"]:
            group, sample = check["coordinate"].split(":")
            index = int(sample.split("/")[1]) - 1
            times = [r["time"] for r in model_events["records"] if r["subject"] == group and r["kind"] == "observation"]
            want = float(np.trace(Finv @ rows[(group, times[index])]))
            got = check["declared"]
            fd = check["central_differences"][-2][1]
            checks.append({"coordinate": check["coordinate"], "mantra_exact": got, "oracle": want,
                           "mantra_central_difference_1e-4": fd,
                           "relative_difference": abs(got - want) / max(1e-12, abs(want))})
        comparison["time_derivatives"][f"{case}/{variant}"] = {
            "max_relative_difference": max(c["relative_difference"] for c in checks),
            "checks": checks,
        }

lmm = oracle["fixtures"]["lmm"]
exact = np.array(lmm["exact_marginal_information"])
comparison["lmm_exact"] = {
    "first_order_full_vs_exact": max_rel(reports[("lmm", "full")]["baseline"]["worlds"][0]["information"], exact),
    "first_order_block_diagonal_vs_exact": max_rel(reports[("lmm", "block_diagonal")]["baseline"]["worlds"][0]["information"], exact),
}
for case, draws in LAPLACE_DRAWS.items():
    report = run(case, "laplace", {"kind": "laplace_expected", "form": "score_outer_product",
                                   "draws": {"virtual_subjects": draws, "seed": 49}})
    totals = report["baseline"]["worlds"][0]["laplace"]
    entry = {"virtual_subjects_per_subject": draws, "parameters": report["information"]["parameters"]}
    first_order = np.array(reports[(case, "full")]["baseline"]["worlds"][0]["information"])
    for form, values, errors in [("score_outer_product", "score_outer_product", "score_outer_product_standard_error"),
                                 ("expected_observed_hessian", "expected_observed_hessian", "expected_observed_hessian_standard_error")]:
        value, se = np.array(totals[values]), np.array(totals[errors])
        target = exact if case == "lmm" else first_order
        # A cell whose draws all agree to rounding (a linear model's fixed-effect block of the
        # Hessian) has no Monte Carlo error to divide by: it is compared directly instead.
        floor = 1e-9 * np.max(np.abs(target))
        random = se > floor
        upper = np.triu_indices(len(value))
        z = np.where(random, (value - target) / np.where(random, se, 1.0), 0.0)
        deterministic = [float(abs(value[i, j] - target[i, j]) / max(1.0, abs(target[i, j])))
                         for i, j in zip(*upper) if not random[i, j]]
        entry[form] = {
            "value": value.tolist(), "standard_error": se.tolist(),
            "z_scores": [float(z[i, j]) for i, j in zip(*upper) if random[i, j]],
            "max_abs_z": float(max(abs(z[i, j]) for i, j in zip(*upper) if random[i, j])),
            "deterministic_cells": len(deterministic),
            "deterministic_max_relative_difference": max(deterministic) if deterministic else None,
            "diagonal_relative_to_first_order": (np.diag(value) / np.diag(first_order)).tolist(),
        }
    entry["target"] = "exact marginal Fisher information" if case == "lmm" else "first-order Fisher-Rao (full), shown beside it"
    comparison["laplace"][case] = entry

(REP / "comparison.json").write_bytes((json.dumps(comparison, indent=1) + "\n").encode())

# Figures.
style.use()
fig, ax = plt.subplots(figsize=(7.5, 3.6))
labels = list(comparison["first_order"])
ax.bar(np.arange(len(labels)) - 0.2, [max(comparison["first_order"][k]["max_relative_difference"], 1e-17) for k in labels], 0.4, label="information")
ax.bar(np.arange(len(labels)) + 0.2, [max(comparison["time_derivatives"][k]["max_relative_difference"], 1e-17) for k in labels], 0.4, label="d ln det / dt")
ax.set_yscale("log")
ax.set_xticks(np.arange(len(labels)), [k.replace("/", "\n") for k in labels], fontsize=7, rotation=30, ha="right")
ax.set_ylabel("max relative difference to the oracle")
ax.set_title("FO Fisher-Rao information and its exact time derivative vs the oracle", fontsize=10)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ASSETS / "first_order_agreement.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
for ax, form in zip(axes, ["score_outer_product", "expected_observed_hessian"]):
    z = comparison["laplace"]["lmm"][form]["z_scores"]
    ax.hist(z, bins=np.linspace(-4, 4, 17))
    ax.set_title(form.replace("_", " "), fontsize=9)
    ax.set_xlabel("(Laplace MC - exact) / MC SE")
axes[0].set_ylabel("cells")
fig.suptitle("Linear mixed model: Laplace expected information against the exact Fisher information", fontsize=9)
fig.tight_layout()
fig.savefig(ASSETS / "laplace_lmm_z_scores.png", dpi=130)
plt.close(fig)
print("wrote", REP / "comparison.json")
