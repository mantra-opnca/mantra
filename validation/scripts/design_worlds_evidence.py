#!/usr/bin/env python3
"""Evidence for the aggregation of a design criterion over worlds (issue #49).

`python3 validation/scripts/design_worlds_evidence.py .` runs the independent oracle
(`design_worlds_oracle.py`) and the real `mantra design-sampling` CLI on the oral combined-error model
(first-order Fisher-Rao information, one template subject at group size 24, four samples in (0, 24) h)
under each rule: local, Bayesian expected utility and the criterion of the expected information over a
3 x 3 Gauss-Hermite rule on (log CL, log Ka), robust minimax efficiency over three Ka scenarios with
computed references, CVaR of the worst quarter of the quadrature worlds, and a compound of D and c on
log CL. Each is compared at the baseline (value, exact time gradient) and at its optimum (value, times).

Writes `validation/design_worlds/reports/comparison.json` and a figure; the README's tables are
rendered by `render_design_worlds.py`.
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
import design_worlds_oracle  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/design_worlds"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
for d in (FIX, REP, ASSETS, REQ):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "design_worlds_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())
BASELINE = oracle["baseline"]
model = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())
(FIX / "oral_combined.model.json").write_bytes((json.dumps(model, indent=2) + "\n").encode())
records = [{"subject": "subject-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
            "administration": "extravascular", "amount": 100.0}]
records += [{"subject": "subject-1", "time": t, "order": None, "source_row": i + 1, "kind": "observation", "value": 1.0}
            for i, t in enumerate(BASELINE)]
(FIX / "oral_four.events.json").write_bytes((json.dumps(
    {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
     "records": records}, indent=2) + "\n").encode())
sm = model["scientific_model"]
values = {p["id"]: p["value"] for p in sm["parameters"]}
omega = sm["random_effects"][0]["covariance"]
coordinates = [{"label": f"log_{k}", "natural_value": values[k]} for k in ("CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP")]
coordinates += [{"label": f"omega_log_cholesky_{a}_{b}", "natural_value": omega[a][b]} for a in range(3) for b in range(a + 1)]
FIXED = ["log_CL", "log_V", "log_Ka"]
QUADRATURE = {"source": "quadrature", "coordinates": [{"parameter": "CL", "sd": 0.3}, {"parameter": "Ka", "sd": 0.5}],
              "nodes_per_dimension": 3}
SCENARIOS = {"source": "scenarios", "scenarios": [
    {"id": w["id"], "weight": w["weight"], "parameters": {"Ka": w["Ka"]}} for w in oracle["scenario_worlds"]]}
C_LOG_CL = {"kind": "c", "contrast": {"source": "explicit", "labels": FIXED, "values": [1.0, 0.0, 0.0]}}
CASES = {
    "local": {"uncertainty": {"kind": "local"}},
    "bayesian_expected_utility": {"uncertainty": {"kind": "bayesian", "worlds": QUADRATURE}},
    "bayesian_criterion_of_expected_information": {"uncertainty": {
        "kind": "bayesian", "worlds": QUADRATURE, "formulation": "criterion_of_expected_information"}},
    "robust_minimax_efficiency": {"uncertainty": {
        "kind": "robust", "worlds": SCENARIOS, "rule": {"rule": "minimax_efficiency", "references": {"kind": "computed"}},
        "surrogate": {"kind": "soft_minimum", "temperature": 0.001}}},
    "robust_cvar": {"uncertainty": {"kind": "robust", "worlds": QUADRATURE, "rule": {"rule": "cvar", "alpha": 0.25},
                                     "surrogate": {"kind": "smoothed_tail", "temperature": 0.001}}},
    "compound": {"criterion": {"kind": "compound", "components": [
        {"id": "d", "criterion": {"kind": "d"}, "weight": 0.5, "reference": {"kind": "own_optimum"}},
        {"id": "c_log_cl", "criterion": C_LOG_CL, "weight": 0.5, "reference": {"kind": "own_optimum"},
         "treatment": {"treatment": "schur_complement", "interest": FIXED}}]}},
}


def request(case):
    out = {
        "schema_version": "mantra.experimental-design-request/v1alpha2",
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                        "local_point": {"coordinates": coordinates}},
        "criterion": case.get("criterion", {"kind": "d"}),
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24,
                               "samples": [{"id": f"s{i + 1}", "time": t} for i, t in enumerate(BASELINE)]}]},
        "search": {"starts": 8, "seed": 20261023, "max_iterations": 300, "gradient_tolerance": 1e-9,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
    }
    if "uncertainty" in case:
        out["uncertainty"] = case["uncertainty"]
    return out


comparison = {}
for name, case in CASES.items():
    path = REQ / f"{name}.design-request.json"
    path.write_bytes((json.dumps(request(case), indent=1) + "\n").encode())
    out = REP / f"{name}.design-report.json"
    subprocess.run([str(ROOT / "target/release/mantra"), "design-sampling", str(FIX / "oral_combined.model.json"),
                    str(FIX / "oral_four.events.json"), str(path), "--output", str(out)], check=True, cwd=ROOT)
    report = json.loads(out.read_text())
    o = oracle["cases"][name]
    baseline = report["baseline"]
    gradient = [dict(baseline.get("gradient", [])).get(f"g:s{i + 1}") for i in range(4)]
    selected = report["selected"]
    times = [selected["design"]["groups"][0]["times"][f"s{i + 1}"] for i in range(4)]
    entry = {
        "worlds": len(baseline["worlds"]),
        "aggregation": report["criterion"]["aggregation"],
        "baseline_value": baseline["value"],
        "oracle_baseline_value": o["baseline_value"],
        "baseline_value_difference": abs(baseline["value"] - o["baseline_value"]),
        "selected_value": selected["value"],
        "selected_times": times,
        "oracle_value": o["optimum"]["value"],
        "oracle_times": o["optimum"]["times"],
        "value_gap": o["optimum"]["value"] - selected["value"],
        "max_abs_time_difference": max(abs(a - b) for a, b in zip(times, o["optimum"]["times"])),
    }
    if "baseline_surrogate" in o:
        # The search climbs the surrogate: its value and time gradient at the baseline.
        su = o["baseline_surrogate"]
        # The report omits the surrogate where it equals the exact value.
        entry["surrogate_value_difference"] = abs(baseline.get("search_value", baseline["value"]) - su["value"])
        entry["max_abs_gradient_difference"] = max(abs(a - b) for a, b in zip(gradient, su["gradient"]))
        entry["max_abs_gradient"] = max(abs(b) for b in su["gradient"])
    if "baseline_gradient" in o:
        entry["max_abs_gradient_difference"] = max(abs(a - b) for a, b in zip(gradient, o["baseline_gradient"]))
        entry["max_abs_gradient"] = max(abs(b) for b in o["baseline_gradient"])
    if name == "robust_cvar":
        # mantra's selected design scored by the oracle's own Rockafellar-Uryasev value.
        entry["oracle_value_at_selected"] = design_worlds_oracle.evaluate(name, times)
        entry["selected_value_difference"] = abs(entry["oracle_value_at_selected"] - selected["value"])
        entry["temperature"] = 0.001
        entry["surrogate_bound"] = 0.001 * np.log(2) / 0.25
    if name == "robust_minimax_efficiency":
        refs = {r["world"]: r["value"] for r in report["worlds"]["reference_optima"]}
        entry["references"] = refs
        entry["oracle_references"] = {w["id"]: r["value"] for w, r in zip(oracle["scenario_worlds"], oracle["minimax_references"])}
        entry["max_abs_reference_difference"] = max(abs(refs[k] - v) for k, v in entry["oracle_references"].items())
        entry["temperature"] = 0.001
        entry["surrogate_bound"] = 0.001 * np.log(3)
        entry["selected_efficiencies"] = {w["world"]: w["value"] for w in selected["worlds"]}
    if name == "compound":
        refs = {r["of"]: r["value"] for r in report["worlds"]["reference_optima"]}
        entry["references"] = refs
        entry["oracle_references"] = oracle["compound_references"]
        entry["max_abs_reference_difference"] = max(abs(refs[k] - v) for k, v in oracle["compound_references"].items())
    comparison[name] = entry
(REP / "comparison.json").write_bytes((json.dumps(comparison, indent=1) + "\n").encode())

style.use()
fig, ax = plt.subplots(figsize=(8.5, 3.6))
for row, (name, e) in enumerate(comparison.items()):
    ax.scatter(e["selected_times"], [row] * 4, s=40, label="mantra" if row == 0 else None, zorder=3, color=style.TEAL)
    ax.scatter(e["oracle_times"], [row] * 4, s=60, marker="x", label="oracle" if row == 0 else None, zorder=4, color=style.ORANGE)
ax.set_yticks(range(len(comparison)), list(comparison))
ax.set_xlabel("sampling time (h)")
ax.set_xlim(0, 24)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
ax.set_title("Optimal designs under each aggregation rule: mantra vs the oracle", fontsize=10)
fig.tight_layout()
fig.savefig(ASSETS / "world_optima.png", dpi=130)
plt.close(fig)
print("wrote", REP / "comparison.json")
