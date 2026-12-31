#!/usr/bin/env python3
"""Evidence for the design criteria (issue #49).

`python3 validation/scripts/design_criteria_evidence.py .` runs the independent oracle
(`design_criteria_oracle.py`), then the real `mantra design-sampling` CLI on the oral model with
combined error (first-order Fisher-Rao information, one template subject at group size 24, four
samples in (0, 24)) under each criterion, and writes `validation/design_criteria/reports/comparison.json`
and a figure. The README's tables are rendered by `render_design_criteria.py`.

Each criterion -- D, Ds (the Schur complement over the variance coordinates), the principal block,
A with an identity weight, c for log CL and for the typical AUC over [0, 24] (a derived-metric
estimand), D in the natural chart, and A in the natural chart with an identity weight and with the
operator chart's identity weight transformed dually (`J^-T W J^-1`) -- is compared at the baseline
(value and exact time gradient) and at its optimum (times and value) with the oracle. Chart
invariance: the D-optimal design is the same in both charts and the two criteria differ by the
constant `2 ln |det J|`; the A-optimal design moves with an untransformed weight and does not with the
transformed one. Singularity: two samples for eleven coordinates are not evaluable by default, and
the pseudo-inverse and ridge policies say what they did.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
from request_targets import omega_point, parameter

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/design_criteria"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
for d in (FIX, REP, ASSETS, REQ):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "design_criteria_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())
BASELINE = oracle["baseline"]

# Fixtures: the oral combined-error model and one subject's template at the baseline and at two samples.
model = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())
(FIX / "oral_combined.model.json").write_bytes((json.dumps(model, indent=2) + "\n").encode())


def events(times):
    records = [{"subject": "subject-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                "administration": "extravascular", "amount": 100.0}]
    for i, t in enumerate(times):
        records.append({"subject": "subject-1", "time": t, "order": None, "source_row": i + 1,
                        "kind": "observation", "value": 1.0})
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records}


(FIX / "oral_four.events.json").write_bytes((json.dumps(events(BASELINE), indent=2) + "\n").encode())
(FIX / "oral_two.events.json").write_bytes((json.dumps(events([2.0, 8.0]), indent=2) + "\n").encode())

sm = model["scientific_model"]
values = {p["id"]: p["value"] for p in sm["parameters"]}
omega = sm["random_effects"][0]["covariance"]
coordinates = [{"target": parameter(k), "natural_value": values[k]} for k in ("CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP")]
coordinates += omega_point(sm["random_effects"][0])
FIXED = ["log_CL", "log_V", "log_Ka"]
AUC = {
    "schema_version": "mantra.derived-metric-request/v1alpha1",
    "target": {"endpoint": "DV"},
    "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                   "event_side": "after", "end_event_side": "before"},
    "metrics": [{"id": "auc", "kind": "integral"}],
    "population": {"kind": "typical"},
}


def request(spec, times, mode="optimize", singularity=None, reference=None):
    chart, treatment, base = spec["chart"], spec["treatment"], spec["base"]
    # Every criterion's interest is the three structural parameters, on the operator's scale or
    # their own (`chart`).
    interest = [parameter(k) for k in ("CL", "V", "Ka")] if spec["interest"] else None
    parameters = {"chart": chart, "treatment": {"treatment": {"full": "full", "schur": "schur_complement",
                                                              "principal": "principal_block"}[treatment]}}
    if interest:
        parameters["treatment"]["interest"] = interest
    if base == "d":
        criterion = {"kind": "d"}
    elif base == "a":
        criterion = {"kind": "a", "weight": {"targets": interest, "values": spec["weight"]}}
    elif spec.get("estimand"):
        criterion = {"kind": "c", "contrast": {"source": "estimand", "estimand": spec["estimand"]}}
    else:
        criterion = {"kind": "c", "contrast": {"source": "explicit", "targets": interest, "values": spec["contrast"]}}
    samples = [{"id": f"s{i + 1}", "time": t} for i, t in enumerate(times)]
    out = {
        "schema_version": "mantra.experimental-design-request/v1alpha3",
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                        "local_point": {"coordinates": coordinates}},
        "parameters": parameters,
        "criterion": criterion,
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": samples}]},
        "search": {"mode": {"kind": "evaluate_only", "designs": []} if mode == "evaluate" else {"kind": "optimize"},
                   "starts": 8, "seed": 20261023, "max_iterations": 200, "gradient_tolerance": 1e-9,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
    }
    if singularity:
        out["singularity"] = singularity
    if reference:
        out["references"] = [{"kind": "analytical", "source": "validation/scripts/design_criteria_oracle.py (sympy, scipy BFGS)",
                              "design": {"id": "oracle_optimum", "groups": [{"group": "g", "times": {f"s{i + 1}": t for i, t in enumerate(reference["times"])}}]},
                              "criterion_value": reference["value"]}]
    return out


def run(name, req, events_file):
    path = REQ / f"{name}.design-request.json"
    path.write_bytes((json.dumps(req, indent=1) + "\n").encode())
    out = REP / f"{name}.design-report.json"
    result = subprocess.run([str(ROOT / "target/release/mantra"), "design-sampling", str(FIX / "oral_combined.model.json"),
                             str(FIX / events_file), str(path), "--output", str(out)], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        return {"error": result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "failed"}
    return json.loads(out.read_text())


def times_of(design):
    return [design["groups"][0]["times"][f"s{i + 1}"] for i in range(len(design["groups"][0]["times"]))]


comparison = {"cases": {}}
for name, case in oracle["cases"].items():
    spec = dict(case["spec"])
    if name in ("c_auc", "c_auc_natural"):
        spec["estimand"] = {"kind": "derived_metric", "request": AUC, "metric": "auc", "subject": "subject-1",
                            "unit": "mg.h/L", "step": 1e-4}
    optimum = case.get("optimum")
    report = run(name, request(spec, BASELINE, mode="optimize" if optimum else "evaluate", reference=optimum), "oral_four.events.json")
    baseline_gradient = [c["declared"] for c in report["time_derivative_check"]]
    entry = {
        "baseline_value": report["baseline"]["value"],
        "oracle_baseline_value": case["baseline_value"],
        "baseline_value_difference": abs(report["baseline"]["value"] - case["baseline_value"]),
        "baseline_gradient": baseline_gradient,
        "oracle_baseline_gradient": case["baseline_gradient"],
        "baseline_gradient_max_relative_difference": max(
            abs(a - b) / max(1e-12, abs(b)) for a, b in zip(baseline_gradient, case["baseline_gradient"])),
    }
    term = report["criterion"]["terms"][0]
    if term.get("contrast"):
        entry["contrast"] = term["contrast"]
        entry["contrast_provenance"] = term.get("contrast_provenance")
    if optimum:
        selected = report["selected"]
        times = times_of(selected["design"])
        entry.update({
            "selected_times": times, "oracle_times": optimum["times"],
            "max_abs_time_difference": max(abs(a - b) for a, b in zip(times, optimum["times"])),
            "selected_value": selected["value"], "oracle_value": optimum["value"],
            "selected_minus_oracle": selected["value"] - optimum["value"],
            "agreeing_starts": report["search"]["branches"][0]["agreeing_starts"],
            "starts": len(report["search"]["branches"][0]["starts"]),
            "converged": report["search"]["branches"][0]["starts"][report["search"]["branches"][0]["best_start"]]["converged"],
        })
    comparison["cases"][name] = entry
    if name == "c_auc_natural":
        entry["oracle_contrast"] = case["spec"]["contrast"]
        entry["contrast_max_relative_difference"] = max(abs(a - b) / max(1e-12, abs(b)) for a, b in zip(entry["contrast"], case["spec"]["contrast"]))
    if name == "c_auc":
        oracle_c = oracle["auc_0_24"]["gradient_log_fixed"]
        entry["oracle_contrast"] = oracle_c
        entry["contrast_max_relative_difference"] = max(abs(a - b) / max(1e-12, abs(b)) for a, b in zip(entry["contrast"], oracle_c))

# Chart invariance.
d_op, d_nat = comparison["cases"]["d_full"], comparison["cases"]["d_full_natural"]
a_op = comparison["cases"]["a_fixed"]
a_id, a_tr = comparison["cases"]["a_fixed_natural_identity"], comparison["cases"]["a_fixed_natural_transformed"]
comparison["chart_invariance"] = {
    "d_times_operator_vs_natural": max(abs(a - b) for a, b in zip(d_op["selected_times"], d_nat["selected_times"])),
    "d_value_offset": d_nat["selected_value"] - d_op["selected_value"],
    "d_baseline_value_offset": d_nat["baseline_value"] - d_op["baseline_value"],
    "two_log_abs_det_jacobian": -2.0 * oracle["natural_jacobian_log_abs_det"],
    "a_times_operator_vs_natural_transformed": max(abs(a - b) for a, b in zip(a_op["selected_times"], a_tr["selected_times"])),
    "a_times_operator_vs_natural_identity": max(abs(a - b) for a, b in zip(a_op["selected_times"], a_id["selected_times"])),
}
cases = comparison["cases"]
comparison["chart_invariance"].update({
    "c_times_operator_vs_natural_transformed": max(abs(a - b) for a, b in zip(cases["c_sum_operator"]["selected_times"], cases["c_sum_natural_transformed"]["selected_times"])),
    "c_times_operator_vs_natural_identity": max(abs(a - b) for a, b in zip(cases["c_sum_operator"]["selected_times"], cases["c_sum_natural_identity"]["selected_times"])),
    "c_auc_times_operator_vs_natural": max(abs(a - b) for a, b in zip(cases["c_auc"]["selected_times"], cases["c_auc_natural"]["selected_times"])),
})

# Singularity: two samples for eleven coordinates.
d_full = oracle["cases"]["d_full"]["spec"]
singular = {}
for label, policy in [("non_evaluable", None), ("pseudo_inverse", {"policy": "pseudo_inverse", "rank_tolerance": 1e-10}),
                      ("ridge", {"policy": "ridge", "ridge": 1e-6})]:
    report = run(f"two_samples_{label}", request(d_full, [2.0, 8.0], mode="evaluate", singularity=policy), "oral_two.events.json")
    world = report["baseline"]["worlds"][0] if report["baseline"]["worlds"] else {}
    term = (world.get("terms") or [{}])[0].get("at") or {}
    singular[label] = {"status": report["baseline"]["status"], "message": report["baseline"].get("message"),
                       "value": report["baseline"].get("value"), "rank": term.get("rank"),
                       "regularization": term.get("regularization")}
singular["oracle_rank"] = oracle["two_samples"]["rank_at_1e-10"]
comparison["singularity"] = singular
(REP / "comparison.json").write_bytes((json.dumps(comparison, indent=1) + "\n").encode())

style.use()
fig, ax = plt.subplots(figsize=(7.5, 3.8))
names = [n for n, e in comparison["cases"].items() if "selected_times" in e]
for k, name in enumerate(names):
    e = comparison["cases"][name]
    ax.scatter(e["selected_times"], [k] * 4, marker="o", s=40, color=style.TEAL, label="mantra" if k == 0 else None)
    ax.scatter(e["oracle_times"], [k] * 4, marker="x", s=60, color=style.ORANGE, label="oracle" if k == 0 else None)
ax.set_yticks(range(len(names)), names, fontsize=7)
ax.set_xlabel("optimal sampling time (h)")
ax.set_xlim(-0.5, 24.5)
ax.set_title("Optimal four-sample designs per criterion: mantra vs the oracle", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(ASSETS / "optima.png", dpi=130)
plt.close(fig)
print("wrote", REP / "comparison.json")
