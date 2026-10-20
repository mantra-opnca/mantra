#!/usr/bin/env python3
"""Independent reference for the decision-analysis validation (issue #66).

Closed-form one-compartment first-order-absorption exposure for the *typical* subject — no MANTRA
code, no shared algorithm — plus brute-force references for the discrete searches. Every check
returns rows the README tabulates; `python3 validation/scripts/decision_oracle.py .` runs them all
and exits non-zero on any disagreement.
"""
import itertools
import json
import math
import sys
from pathlib import Path

WTS = [6.0, 9.0, 12.0, 16.0, 22.0, 28.0, 35.0, 42.0, 50.0, 58.0, 64.0, 70.0]
QUAD_TOL = 1e-6  # the engine's adaptive quadrature is requested at 1e-6 relative


def params(wt):
    return 4.0 * (wt / 70.0) ** 0.75, 20.0 * wt / 70.0, 1.2


def auc(dose, wt, horizon=12.0):
    cl, v, ka = params(wt)
    ke = cl / v
    return dose * ka / (v * (ka - ke)) * ((1 - math.exp(-ke * horizon)) / ke - (1 - math.exp(-ka * horizon)) / ka)


def conc(dose, wt, t):
    cl, v, ka = params(wt)
    ke = cl / v
    return dose * ka / (v * (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))


def log_rmse(dose, wts, target):
    return math.sqrt(sum(math.log(auc(dose, w) / target) ** 2 for w in wts) / len(wts))


def crit(candidate, cid):
    return next(c for c in candidate["criteria"] if c["id"] == cid)


def rel_close(a, b, tol=QUAD_TOL):
    return abs(a - b) <= tol * max(abs(b), 1.0)


def shared_auc(report):
    rows = []
    for cand in report["candidates"]:
        d = cand["assignment"]["dose"][0]
        want = log_rmse(d, WTS, 12.0)
        got = crit(cand, "auc_target")["value"]
        rows.append({"dose": d, "engine": got, "oracle": want, "ok": rel_close(got, want)})
    best = min(rows, key=lambda r: r["oracle"])
    fine = min(((log_rmse(k * 0.05, WTS, 12.0), k * 0.05) for k in range(1, 4000)))
    selected = report["candidates"][report["selection"]["selected"]]["assignment"]["dose"][0]
    return rows, {"oracle_grid_best": best["dose"], "selected": selected,
                  "continuous_optimum": fine[1], "continuous_loss": fine[0], "grid_loss": best["oracle"],
                  "ok": selected == best["dose"] and all(r["ok"] for r in rows)}


def multi_target(report):
    rows = []
    for cand in report["candidates"]:
        d = cand["assignment"]["dose"][0]
        auc_min = min(auc(d, w) for w in WTS)
        trough = max(conc(d, w, 12.0) for w in WTS)
        cmax_mean = crit(cand, "maximize_cmax")["value"]
        feasible = auc_min >= 8.0 and trough <= 1.0
        rows.append({"dose": d, "auc_min": auc_min, "trough_max": trough,
                     "auc_margin": auc_min - 8.0, "trough_margin": 1.0 - trough, "feasible": feasible,
                     "engine_feasible": cand["feasible"], "engine_auc_min": crit(cand, "minimum_auc")["value"],
                     "engine_trough": crit(cand, "maximum_trough")["value"], "cmax_mean": cmax_mean,
                     "ok": feasible == cand["feasible"]
                     and rel_close(crit(cand, "minimum_auc")["value"], auc_min)
                     and abs(crit(cand, "maximum_trough")["value"] - trough) < 1e-6})
    best = max((r for r in rows if r["feasible"]), key=lambda r: r["cmax_mean"])
    selected = report["candidates"][report["selection"]["selected"]]["assignment"]["dose"][0]
    return rows, {"oracle_best_feasible": best["dose"], "selected": selected,
                  "tightest": report["selection"].get("tightest_constraint"),
                  "ok": selected == best["dose"] and all(r["ok"] for r in rows)}


def costs(values):
    return [[math.log(auc(d, w) / 12.0) ** 2 for w in WTS] for d in values]


def band_of(w, cuts):
    return sum(1 for c in cuts if c <= w)


def separable(report, request):
    values = request["decisions"][0]["domain"]["values"]
    cuts = request["decisions"][0]["bands"]["cutpoints"]
    c = costs(values)
    rows = []
    for b, table in enumerate(report["group_tables"]):
        members = [i for i, w in enumerate(WTS) if band_of(w, cuts) == b]
        losses = [math.sqrt(sum(c[vi][i] for i in members) / len(members)) for vi in range(len(values))]
        best = values[min(range(len(values)), key=lambda vi: losses[vi])]
        ok = table["selected_value"] == best and all(rel_close(a, o) for a, o in zip(table["loss"], losses))
        rows.append({"band": b, "subjects": len(members), "engine": table["selected_value"], "oracle": best, "ok": ok})
    return rows


def brute_force_dp(request, min_group=2, bands=4):
    values = request["decisions"][0]["domain"]["values"]
    c = costs(values)
    best = None
    for cut in itertools.combinations(range(1, len(WTS)), bands - 1):
        bounds = [0, *cut, len(WTS)]
        if any(bounds[i + 1] - bounds[i] < min_group for i in range(bands)):
            continue
        total, vals = 0.0, []
        for i in range(bands):
            sums = [sum(c[v][j] for j in range(bounds[i], bounds[i + 1])) for v in range(len(values))]
            m = min(range(len(values)), key=lambda k: sums[k])
            total += sums[m]
            vals.append(values[m])
        if best is None or total < best[0]:
            best = (total, [WTS[k] for k in cut], vals)
    return best


def band_dp(report, request):
    want = brute_force_dp(request, request["strategy"].get("min_group_size", 1))
    dp = report["band_dp"]
    return {"engine_total": dp["additive_total"], "oracle_total": want[0], "engine_cutpoints": dp["cutpoints"],
            "oracle_cutpoints": want[1], "engine_values": dp["values"], "oracle_values": want[2],
            "ok": rel_close(dp["additive_total"], want[0]) and dp["cutpoints"] == want[1]
            and dp["values"] == want[2]}


def load(root, name):
    root = Path(root)
    request = json.loads((root / f"validation/decision/fixtures/{name}.decision-request.json").read_text())
    report = json.loads((root / f"validation/decision/reports/{name}.json").read_text())
    return request, report


def main(root):
    summary = {}
    _, r = load(root, "shared_auc_target")
    summary["shared_auc_target"] = shared_auc(r)[1]
    _, r = load(root, "multi_target")
    summary["multi_target"] = multi_target(r)[1]
    q, r = load(root, "banded_separable")
    summary["banded_separable"] = {"ok": all(row["ok"] for row in separable(r, q))}
    q, r = load(root, "band_dp")
    summary["band_dp"] = band_dp(r, q)
    bad = [k for k, v in summary.items() if not v["ok"]]
    (Path(root) / "validation/decision/reports/oracle_summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    if bad:
        print("DISAGREEMENT:", bad)
        sys.exit(1)
    print("decision oracle agrees on", ", ".join(summary))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
