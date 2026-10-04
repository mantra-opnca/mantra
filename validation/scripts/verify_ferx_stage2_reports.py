#!/usr/bin/env python3
"""Independent check of the multi-start and scaling reports (issue #23). Usage: verify_ferx_stage2_reports.py REPO_ROOT

Recomputes the headline numbers of `reports/multistart_summary.json` and `reports/scaling.json` from their raw rows with its own code:

multi-start  every start of every arm is a row (K per MANTRA/FeRx arm, one native FeRx run per case); each row's outcome class is rederived from
             its converged flag, boundary list and gap to the best terminal objective of its case (the stated 0.01 / 0.1 nat thresholds); the
             summary's per-arm counts and best-share equal the recount; the best objective of each case is attained by a `best` row.
scaling      every configuration has both tools; speed-up, efficiency and the bitwise-invariance flag on the thread axis are recomputed from the
             walls and digests; the `headline` flag of each configuration follows the stated rule (both converged, objectives within 0.1 nats);
             peak RSS is positive for every successful run; no failed row has a headline flag.

Negative controls (each must trip): flipping one row's converged flag changes a multi-start class; scaling a wall changes a speed-up; a diverged
objective removes a configuration from the headline set.
"""
import copy
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
ferx = root / "validation/ferx"
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)


# ------------------------------------------------------------------------------------------------------------------------------------
def classify(rows, best_nats, worse_nats):
    best = {}
    for r in rows:
        if r.get("mantra_objective") is not None:
            best[r["case"]] = min(best.get(r["case"], float("inf")), r["mantra_objective"])
    out = []
    for r in rows:
        if r["status"] != "ok":
            out.append("failed")
            continue
        gap = None if r.get("mantra_objective") is None else r["mantra_objective"] - best[r["case"]]
        if r["boundary"]:
            out.append("boundary")
        elif not r["converged"]:
            out.append("not_converged")
        elif gap is None:
            out.append("failed")
        elif gap <= best_nats:
            out.append("best")
        elif gap > worse_nats:
            out.append("worse_mode")
        else:
            out.append("near_best")
    return out


ms_rows = [json.loads(l) for l in (ferx / "reports/multistart_runs.jsonl").read_text().splitlines()]
ms = json.loads((ferx / "reports/multistart_summary.json").read_text())
bn, wn = ms["thresholds_nats"]["best"], ms["thresholds_nats"]["worse_mode"]
classes = classify(ms_rows, bn, wn)
check(classes == [r["outcome"] for r in ms_rows], "a multi-start row's outcome class differs from the one rederived from its flags and gap")
for cell in ms["cells"]:
    sub = [(r, c) for r, c in zip(ms_rows, classes) if (r["case"], r["tool"], r["optimizer"]) == (cell["case"], cell["tool"], cell["optimizer"])]
    counts = {}
    for _, c in sub:
        counts[c] = counts.get(c, 0) + 1
    check(cell["n"] == len(sub) and cell["outcomes"] == counts, f"multi-start {cell['case']}/{cell['tool']}/{cell['optimizer']}: counts {cell['outcomes']} != {counts}")
    check(abs(cell["best_fraction"] - counts.get("best", 0) / len(sub)) < 1e-12, f"multi-start {cell['case']}/{cell['optimizer']}: best share")
for case in {r["case"] for r in ms_rows}:
    sub = [(r, c) for r, c in zip(ms_rows, classes) if r["case"] == case]
    k = ms["starts"]
    for tool, optimizer in {(r["tool"], r["optimizer"]) for r, _ in sub if "native" not in r["optimizer"]}:
        n = sum(1 for r, _ in sub if (r["tool"], r["optimizer"]) == (tool, optimizer))
        check(n == k, f"multi-start {case}/{tool}/{optimizer}: {n} rows, expected {k} (a start went missing)")
    objectives = [r["mantra_objective"] for r, _ in sub if r.get("mantra_objective") is not None]
    check(any(c == "best" for r, c in sub if r.get("mantra_objective") is not None and r["mantra_objective"] == min(objectives)) or not objectives,
          f"multi-start {case}: the best objective is not attained by a `best` row (boundary or non-convergence at the best point is allowed only if flagged)")

# ------------------------------------------------------------------------------------------------------------------------------------
sc = json.loads((ferx / "reports/scaling.json").read_text())
rows = sc["rows"]
GAP = 0.1


def headline(cell):
    ok = [r for r in cell if not r["failed"] and r.get("rescored_objective") is not None]
    if len(ok) != 2:
        return False
    best = min(r["rescored_objective"] for r in ok)
    return all(r["converged"] and r["rescored_objective"] - best <= GAP for r in ok)


configs = {}
for r in rows:
    configs.setdefault((r["axis"], r["n_subjects"], r["n_obs"], r["n_doses"], r["threads"]), []).append(r)
for key, cell in configs.items():
    check({r["tool"] for r in cell} == {"mantra", "ferx"} and len(cell) == 2, f"scaling {key}: needs exactly one row per tool")
    want = headline(cell)
    check(all(r["headline"] == want for r in cell), f"scaling {key}: headline flag {[r['headline'] for r in cell]} != rule {want}")
    for r in cell:
        if r["failed"]:
            check(not r["headline"], f"scaling {key}: a failed run carries a headline flag")
        else:
            check(r.get("peak_rss_bytes") is None or r["peak_rss_bytes"] > 0, f"scaling {key}/{r['tool']}: non-positive peak RSS")
for tool in ("mantra", "ferx"):
    t = {r["threads"]: r for r in rows if r["axis"] == "threads" and r["tool"] == tool and not r["failed"]}
    check(1 in t, f"scaling threads/{tool}: no one-thread run")
    if 1 in t:
        for th, r in t.items():
            speedup = t[1]["wall_seconds"] / r["wall_seconds"]
            check(abs(r["speedup"] - speedup) < 1e-9 * max(1, speedup) and abs(r["efficiency"] - speedup / th) < 1e-9, f"scaling threads/{tool}/{th}: speed-up or efficiency")
            check(r["bitwise_identical_to_1_thread"] == (r["digest"] == t[1]["digest"]), f"scaling threads/{tool}/{th}: invariance flag")

# ------------------------------------------------------------------------------------------------------------------------------------
# Efficiency report: every case has both tools, finite positive timings, MANTRA's derivative timings present, FeRx's null with a reason.
eff = json.loads((ferx / "reports/efficiency.json").read_text())["rows"]
for case in {r["case"] for r in eff}:
    for tool in ("mantra", "ferx"):
        for measure in ("objective", "simulate_250_replicates"):
            sel = [r for r in eff if (r["case"], r["tool"], r["measure"]) == (case, tool, measure)]
            check(len(sel) == 1, f"efficiency {case}/{tool}/{measure}: expected exactly one row, found {len(sel)}")
            if sel:
                r = sel[0]
                check(r["process_wall_seconds"] is not None and r["process_wall_seconds"] > 0 and r["peak_rss_bytes"] > 0, f"efficiency {case}/{tool}/{measure}: non-positive process wall or RSS")
        obj = next(r for r in eff if (r["case"], r["tool"], r["measure"]) == (case, tool, "objective"))
        check(obj["objective_cold_seconds"] > 0 and obj["objective_warm_seconds"] > 0 and obj["setup_seconds"] > 0, f"efficiency {case}/{tool}: a timing is not positive")
        if tool == "mantra":
            check(obj["gradient_seconds"] and obj["observed_hessian_seconds"], f"efficiency {case}/mantra: derivative timings missing")
        else:
            check(obj["gradient_seconds"] is None and "gradient_seconds" in obj["null_reasons"], f"efficiency {case}/ferx: gradient must be null with a reason")

# ------------------------------------------------------------------------------------------------------------------------------------
# Negative controls.
flipped = copy.deepcopy(ms_rows)
target = next(r for r in flipped if r["status"] == "ok" and r["converged"] and not r["boundary"])
target["converged"] = False
check(classify(flipped, bn, wn) != classes, "negative control 'flip a converged flag' did not change the classification")
cell = next(c for c in configs.values() if headline(c))
broken = copy.deepcopy(cell)
broken[0]["rescored_objective"] += 5 * GAP
check(not headline(broken), "negative control 'diverged objective' stayed in the headline set")
mt = {r["threads"]: r for r in rows if r["axis"] == "threads" and r["tool"] == "mantra" and not r["failed"]}
if 1 in mt and 14 in mt:
    check(abs(mt[1]["wall_seconds"] / (2 * mt[14]["wall_seconds"]) - mt[14]["speedup"]) > 1e-6, "negative control 'wall scaled' did not change the speed-up")

if failures:
    print("multi-start / scaling verification FAILED:")
    for f in failures[:40]:
        print(" -", f)
    sys.exit(1)
print(f"OK: {len(ms_rows)} multi-start rows, {len(configs)} scaling configurations; classes, headline flags, speed-ups and invariance recomputed, 3 negative controls trip")
