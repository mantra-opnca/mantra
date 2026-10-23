#!/usr/bin/env python3
"""Evidence for the design space's constraints (issue #49).

`python3 validation/scripts/design_constraints_evidence.py .` runs the independent oracle
(`design_constraints_oracle.py`) on the scenarios of `design_constraints_scenarios.json`, then the
real `mantra design-sampling` CLI on the same scenarios (D-criterion, first-order Fisher-Rao
information of the oral combined-error model, one template subject at group size 24), and writes
`validation/design_constraints/reports/comparison.json` and a figure. The README's tables are
rendered by `render_design_constraints.py`.

mantra's windows and horizon are open sets: where the oracle's optimum sits on a closed window edge,
mantra approaches it from inside, reports the constraint active and pressed (a supremum), and its value
is below the oracle's by the approach's shortfall. Every emitted exact design is checked to compile as a
canonical event document, and every selected time against its windows and spacing.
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

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/design_constraints"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
for d in (FIX, REP, ASSETS, REQ):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "design_constraints_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())
scenarios = json.loads((HERE / "design_constraints_scenarios.json").read_text())
model = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())
(FIX / "oral_combined.model.json").write_bytes((json.dumps(model, indent=2) + "\n").encode())
sm = model["scientific_model"]
values = {p["id"]: p["value"] for p in sm["parameters"]}
omega = sm["random_effects"][0]["covariance"]
coordinates = [{"label": f"log_{k}", "natural_value": values[k]} for k in ("CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP")]
coordinates += [{"label": f"omega_log_cholesky_{a}_{b}", "natural_value": omega[a][b]} for a in range(3) for b in range(a + 1)]


def events(times):
    records = [{"subject": "subject-1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                "administration": "extravascular", "amount": 100.0}]
    for i, t in enumerate(times):
        records.append({"subject": "subject-1", "time": t, "order": None, "source_row": i + 1,
                        "kind": "observation", "value": 1.0})
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records}


def request(spec):
    samples = []
    for s in spec["samples"]:
        sample = {"id": s["id"], "time": s["time"], "role": s.get("role", "movable"), "cost": s.get("cost", 0.0)}
        if s.get("windows"):
            sample["windows"] = s["windows"]
        samples.append(sample)
    design = {"horizon": {"start": spec["horizon"][0], "end": spec["horizon"][1]},
              "groups": [{"id": "g", "subjects": ["subject-1"], "size": 24, "samples": samples}],
              "min_spacing": spec.get("min_spacing", 0.0)}
    if spec.get("budget") is not None:
        design["budget"] = {"total": spec["budget"]}
    if spec.get("grid"):
        design["grid"] = {"times": spec["grid"], "neighbours": 2}
    return {
        "schema_version": "mantra.experimental-design-request/v1alpha2",
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                        "local_point": {"coordinates": coordinates}},
        "design": design,
        "search": {"starts": 6, "seed": 20261023, "max_iterations": 300, "gradient_tolerance": 1e-8,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
    }


def run(name, spec):
    times = [s["time"] for s in spec["samples"]]
    events_path = FIX / f"{name}.events.json"
    events_path.write_bytes((json.dumps(events(times), indent=2) + "\n").encode())
    path = REQ / f"{name}.design-request.json"
    path.write_bytes((json.dumps(request(spec), indent=1) + "\n").encode())
    out = REP / f"{name}.design-report.json"
    subprocess.run([str(ROOT / "target/release/mantra"), "design-sampling", str(FIX / "oral_combined.model.json"),
                    str(events_path), str(path), "--output", str(out)], check=True, cwd=ROOT)
    return json.loads(out.read_text())


def feasible(spec, design):
    """The selected design against the scenario's open windows, horizon and spacing."""
    h = spec["horizon"]
    times = design["groups"][0]["times"]
    problems = []
    for s in spec["samples"]:
        if s["id"] not in times:
            continue
        t = times[s["id"]]
        if s.get("role") == "fixed":
            if t != s["time"]:
                problems.append(f"{s['id']} moved")
            continue
        if not (h[0] < t < h[1]):
            problems.append(f"{s['id']} outside the horizon")
        if s.get("windows") and not any(w[0] < t < w[1] for w in s["windows"]):
            problems.append(f"{s['id']} outside its windows")
    taken = sorted((times[s["id"]], s) for s in spec["samples"] if s["id"] in times)
    for (ta, a), (tb, b) in zip(taken, taken[1:]):
        if a.get("role") == "fixed" and b.get("role") == "fixed":
            continue
        if not tb - ta > spec.get("min_spacing", 0.0):
            problems.append(f"{a['id']}..{b['id']} spacing")
    if spec.get("grid") and any(t not in spec["grid"] for t in times.values()):
        problems.append("a time is off the grid")
    return problems


comparison = {}
for name, spec in scenarios.items():
    report = run(name, spec)
    selected = report["selected"]
    times = selected["design"]["groups"][0]["times"]
    best = oracle[name]["best"]
    entry = {
        "selected_times": times,
        "selected_value": selected["value"],
        "oracle_times": dict(zip([s["id"] for s in spec["samples"] if s["id"] in (best.get("taken") or [x["id"] for x in spec["samples"]])], best["times"])),
        "oracle_value": best["value"],
        "value_gap": best["value"] - selected["value"],
        "feasibility_problems": feasible(spec, selected["design"]),
        "pressing": (selected.get("boundary") or {}).get("pressing", []),
        "selected_branch": report["search"]["selected_branch"],
        "branches": [{"id": b["branch"]["id"], "best_value": b.get("best_value"), "failure": b.get("failure")}
                     for b in report["search"]["branches"]],
        "branch_enumeration": report["design_space"]["branch_enumeration"],
        "removed_records": report["selected_events"]["removed"],
        "cost": selected.get("cost"),
    }
    common = [k for k in entry["oracle_times"] if k in times]
    entry["max_abs_time_difference"] = max(abs(times[k] - entry["oracle_times"][k]) for k in common)
    if report.get("grid"):
        g = report["grid"]
        entry["grid"] = {"continuous_value": g["continuous_value"], "nearest_value": g["nearest_value"],
                         "selected_value": g["selected_value"], "evaluations": g["evaluations"],
                         "oracle_combinations": oracle[name]["combinations"]}
    comparison[name] = entry
(REP / "comparison.json").write_bytes((json.dumps(comparison, indent=1) + "\n").encode())

style.use()
fig, ax = plt.subplots(figsize=(7.5, 3.9))
for k, (name, e) in enumerate(comparison.items()):
    spec = scenarios[name]
    for s in spec["samples"]:
        for w in s.get("windows") or []:
            ax.plot(w, [k, k], color=style.BORDER_CARD, lw=6, solid_capstyle="butt")
    ax.scatter(list(e["selected_times"].values()), [k] * len(e["selected_times"]), color=style.TEAL, s=36,
               label="mantra" if k == 0 else None, zorder=3)
    ax.scatter(list(e["oracle_times"].values()), [k] * len(e["oracle_times"]), color=style.ORANGE, marker="x", s=55,
               label="oracle" if k == 0 else None, zorder=4)
ax.set_yticks(range(len(comparison)), list(comparison), fontsize=8)
ax.set_xlabel("sampling time (h); grey bars are the declared windows")
ax.set_title("Constrained D-optimal designs: mantra vs the oracle", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(ASSETS / "constrained_optima.png", dpi=130)
plt.close(fig)
print("wrote", REP / "comparison.json")
