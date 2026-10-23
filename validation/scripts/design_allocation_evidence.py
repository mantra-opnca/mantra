#!/usr/bin/env python3
"""Evidence for subject allocation (issue #49).

`python3 validation/scripts/design_allocation_evidence.py .` runs the independent oracle
(`design_allocation_oracle.py`) and the real `mantra design-sampling` CLI on the same three-group design
(D-criterion, first-order Fisher-Rao information of the oral combined-error model, N = 30 subjects):

* `relaxed`: the groups' schedules fixed, the allocation searched: mantra's relaxed weights (a
  probability-simplex chart on `rtr_core`) against Titterington's multiplicative algorithm, the
  directional derivatives against the equivalence theorem's `p`, the efficient rounding and the
  exchange search against every integer allocation;
* `floored`: a minimum size on the late group that binds;
* `joint`: two groups' times and their allocation searched together, against a joint scipy optimum.

Writes `validation/design_allocation/reports/comparison.json` and a figure; the README's tables are
rendered by `render_design_allocation.py`.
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
DIR = ROOT / "validation/design_allocation"
FIX, REP, ASSETS, REQ = DIR / "fixtures", DIR / "reports", DIR / "assets", DIR / "requests"
for d in (FIX, REP, ASSETS, REQ):
    d.mkdir(parents=True, exist_ok=True)

subprocess.run([sys.executable, str(HERE / "design_allocation_oracle.py"), str(ROOT)], check=True)
oracle = json.loads((REP / "oracle.json").read_text())
model = json.loads((ROOT / "validation/design_information/fixtures/oral_combined.model.json").read_text())
(FIX / "oral_combined.model.json").write_bytes((json.dumps(model, indent=2) + "\n").encode())
sm = model["scientific_model"]
values = {p["id"]: p["value"] for p in sm["parameters"]}
omega = sm["random_effects"][0]["covariance"]
coordinates = [{"label": f"log_{k}", "natural_value": values[k]} for k in ("CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP")]
coordinates += [{"label": f"omega_log_cholesky_{a}_{b}", "natural_value": omega[a][b]} for a in range(3) for b in range(a + 1)]


def events(schedules):
    records, row = [], 0
    for subject, times in schedules.items():
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": 100.0}); row += 1
        for t in times:
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 1.0}); row += 1
    return {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records}


def request(groups, role, floors, sizes):
    return {
        "schema_version": "mantra.experimental-design-request/v1alpha2",
        "information": {"operator": {"kind": "first_order_fisher_rao", "variant": "full"},
                        "local_point": {"coordinates": coordinates}},
        "design": {"horizon": {"start": 0.0, "end": 24.0},
                   "groups": [{"id": g, "subjects": [g], "size": sizes[g], "min_size": floors.get(g, 0),
                               "samples": [{"id": f"{g}{i + 1}", "time": t, "role": role} for i, t in enumerate(times)]}
                              for g, times in groups.items()],
                   "allocation": {"total_subjects": oracle["total_subjects"], "rounding": "efficient_rounding",
                                  "integer_search": {"exchange": True, "exhaustive_limit": 2000}}},
        "search": {"starts": 6, "seed": 20261023, "max_iterations": 400, "gradient_tolerance": 1e-10,
                   "start_spread": 1.0, "comparators": {"grid_points": 0, "grid_limit": 1, "euclidean": False}},
    }


def run(name, groups, role, floors, sizes):
    events_path = FIX / f"{name}.events.json"
    events_path.write_bytes((json.dumps(events(groups), indent=2) + "\n").encode())
    path = REQ / f"{name}.design-request.json"
    path.write_bytes((json.dumps(request(groups, role, floors, sizes), indent=1) + "\n").encode())
    out = REP / f"{name}.design-report.json"
    subprocess.run([str(ROOT / "target/release/mantra"), "design-sampling", str(FIX / "oral_combined.model.json"),
                    str(events_path), str(path), "--output", str(out)], check=True, cwd=ROOT)
    return json.loads(out.read_text())


def sizes_of(design):
    return {g["group"]: g.get("size") for g in design["groups"]}


comparison = {}
groups = oracle["groups"]
for name, floors, relaxed_key, exhaustive_key in [("relaxed", {}, "relaxed", "exhaustive"),
                                                  ("floored", oracle["floors"], "relaxed_floored", "exhaustive_floored")]:
    report = run(name, groups, "fixed", floors, {"early": 10, "middle": 10, "late": 10})
    allocation = report["allocation"]
    names = allocation["groups"]
    o_relaxed, o_exact = oracle[relaxed_key], oracle[exhaustive_key]
    mantra_w = dict(zip(names, allocation["relaxed_weights"]))
    entry = {
        "relaxed_weights": mantra_w,
        "oracle_weights": o_relaxed["weights"],
        "max_abs_weight_difference": max(abs(mantra_w[g] - o_relaxed["weights"][g]) for g in names),
        "relaxed_value": allocation["relaxed_value"],
        "oracle_relaxed_value": o_relaxed["value"],
        "relaxed_value_difference": abs(allocation["relaxed_value"] - o_relaxed["value"]),
        "weight_gradient": dict(zip(names, allocation["relaxed_weight_gradient"])),
        "oracle_directional": o_relaxed["directional"],
        "kkt_spread": allocation["kkt_spread"],
        "p": o_relaxed["p"],
        "floors": floors,
        "rounded": dict(zip(names, allocation["rounded"]["sizes"])),
        "exchange_moves": len(allocation["exchange_path"]),
        "selected": dict(zip(names, allocation["selected"]["sizes"])),
        "selected_value": allocation["selected"]["value"],
        "oracle_exact": o_exact["sizes"],
        "oracle_exact_value": o_exact["value"],
        "oracle_ties": o_exact["ties"],
        "exhaustive_mantra_best": dict(zip(names, allocation["exhaustive"]["best"]["sizes"])),
        "exhaustive_count": allocation["exhaustive"]["count"],
        "exchange_reached_best": allocation["exhaustive"]["exchange_reached_best"],
        "relaxation_gap": allocation["relaxation_gap"],
        "selected_document_subjects": len({r["subject"] for r in report["selected_events"]["document"]["records"]}),
    }
    comparison[name] = entry

joint_groups = {"a": [0.5, 2.0, 8.0], "b": [1.0, 6.0, 12.0]}
report = run("joint", joint_groups, "movable", {}, {"a": 15, "b": 15})
relaxed = report["relaxed"]
o = oracle["joint"]
times = {g["group"]: sorted(g["times"].values()) for g in relaxed["design"]["groups"]}
w_a = relaxed["design"]["groups"][0]["size"] if relaxed["design"]["groups"][0].get("size") else None
allocation = report["allocation"]
comparison["joint"] = {
    "relaxed_times": times,
    "relaxed_weight_a": allocation["relaxed_weights"][0],
    "relaxed_value": relaxed["value"],
    "oracle_times": {"a": o["group_a"], "b": o["group_b"]},
    "oracle_weight_a": o["weight_a"],
    "oracle_value": o["value"],
    "value_gap": o["value"] - relaxed["value"],
    "pressing": (relaxed.get("boundary") or {}).get("pressing", []),
    "exact_sizes": allocation["selected"]["sizes"],
    "exact_value": report["selected"]["value"],
}
(REP / "comparison.json").write_bytes((json.dumps(comparison, indent=1) + "\n").encode())

style.use()
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
for ax, name in zip(axes, ["relaxed", "floored"]):
    e = comparison[name]
    names = list(e["relaxed_weights"])
    x = np.arange(len(names))
    ax.bar(x - 0.27, [e["relaxed_weights"][g] for g in names], 0.27, label="mantra relaxed")
    ax.bar(x, [e["oracle_weights"][g] for g in names], 0.27, label="oracle (multiplicative)")
    ax.bar(x + 0.27, [e["selected"][g] / 30 for g in names], 0.27, label="exact / N")
    ax.set_xticks(x, names)
    ax.set_title(f"{name}" + (f" (late >= {e['floors'].get('late', 0)})" if e["floors"] else ""), fontsize=9)
axes[0].set_ylabel("allocation weight")
axes[0].legend(fontsize=7)
fig.suptitle("Relaxed and exact allocations of N = 30 subjects to three elementary designs", fontsize=10)
fig.tight_layout()
fig.savefig(ASSETS / "allocation.png", dpi=130)
plt.close(fig)
print("wrote", REP / "comparison.json")
