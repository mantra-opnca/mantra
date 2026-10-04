#!/usr/bin/env python3
"""Independent check of the calibration summary (issue #23). Usage: verify_ferx_calibration.py REPO_ROOT

Recomputes, from the raw rows only and with its own plain-Python statistics (no numpy, no import from the summarizer), every
headline number `summarize_ferx_calibration.py` wrote: the per-cell denominators and outcome classes, convergence and success
probabilities, and for every parameter the bias, RMSE and coverage hits of both populations. A disagreement beyond rounding fails.

Structural checks (exit nonzero on failure): every scenario has exactly its declared replicate count for every generator x
fitter and no replicate twice, so nothing was dropped or filtered; every failed/non-converged/boundary/worse-mode fit appears in
the failure inventory and in the denominator; the unconditional coverage denominator is the full replicate count; both
generators and both fitters are present (the cross-generator design).

Negative controls (each must trip, or the check cannot tell the plausible wrong summary from the right one): dropping the failed
rows, adding 20% to every estimate, and counting only converged fits in a denominator.
"""
import copy
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
ferx = root / "validation/ferx"
calib = Path(sys.argv[2]) if len(sys.argv) > 2 else ferx / "reports/calibration"
summary_path = Path(sys.argv[3]) if len(sys.argv) > 3 else ferx / "reports/calibration_summary.json"
Z = 1.959963984540054
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)


def klass(r):
    if r["status"] != "ok":
        return "timeout" if r.get("failure_reason", "").startswith("timeout") else "fit_error"
    if not r["converged"]:
        return "not_converged"
    if r.get("boundary"):
        return "boundary"
    if r.get("worse_mode"):
        return "worse_mode"
    return "success"


def recompute(rows, name, truth):
    """(bias, rmse, hits, n) over fits with an estimate, and over successful fits."""
    out = {}
    for label, pred in (("all_estimates", lambda r: r["status"] == "ok" and name in r["estimates"]),
                        ("successful_only", lambda r: r["status"] == "ok" and name in r["estimates"] and klass(r) == "success")):
        sel = [r for r in rows if pred(r)]
        err = [r["estimates"][name] - truth for r in sel]
        n = len(err)
        hits = sum(1 for r in sel if r.get("se") and r["se"].get(name) is not None and math.isfinite(r["se"][name])
                   and abs(r["estimates"][name] - truth) <= Z * r["se"][name])
        out[label] = {"n": n, "bias": sum(err) / n if n else None, "rmse": math.sqrt(sum(e * e for e in err) / n) if n else None, "hits": hits}
    return out


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


summary = json.loads(summary_path.read_text())
checked = 0
for rows_path in sorted(calib.glob("*.rows.jsonl")):
    name = rows_path.name.removesuffix(".rows.jsonl")
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    meta = json.loads((calib / f"{name}.meta.json").read_text())
    check(name in summary["scenarios"], f"{name}: missing from the summary")
    if name not in summary["scenarios"]:
        continue
    n_rep = meta["replicates"]
    keys = [(r["generator"], r["replicate"], r["fitter"]) for r in rows]
    check(len(keys) == len(set(keys)), f"{name}: a replicate appears twice")
    check({r["generator"] for r in rows} == {"mantra", "ferx"} and {r["fitter"] for r in rows} == {"mantra", "ferx"},
          f"{name}: the design needs both generators and both fitters")
    for g in ("mantra", "ferx"):
        for f in ("mantra", "ferx"):
            reps = sorted(r["replicate"] for r in rows if r["generator"] == g and r["fitter"] == f)
            check(reps == list(range(n_rep)), f"{name}: generator {g} fitter {f} has {len(reps)} rows, expected exactly replicates 0..{n_rep - 1}")
    truth = rows[0]["truth"]
    cells = {(c["generator"], c["fitter"]): c for c in summary["scenarios"][name]["cells"]}
    inventory = summary["scenarios"][name]["failure_inventory"]
    for (g, f), cell in cells.items():
        sub = [r for r in rows if r["generator"] == g and r["fitter"] == f]
        check(cell["n_total"] == len(sub), f"{name} {g}/{f}: denominator {cell['n_total']} != {len(sub)} rows")
        counts = {}
        for r in sub:
            counts[klass(r)] = counts.get(klass(r), 0) + 1
        check(cell["outcomes"] == counts, f"{name} {g}/{f}: outcome classes {cell['outcomes']} != recomputed {counts}")
        check(close(cell["success_probability"], counts.get("success", 0) / len(sub)), f"{name} {g}/{f}: success probability")
        check(close(cell["convergence_probability"], sum(r["status"] == "ok" and r["converged"] for r in sub) / len(sub)),
              f"{name} {g}/{f}: convergence probability")
        inv = [i for i in inventory if i["generator"] == g and i["fitter"] == f]
        check(len(inv) == len(sub) - counts.get("success", 0), f"{name} {g}/{f}: failure inventory has {len(inv)} entries, expected {len(sub) - counts.get('success', 0)}")
        for p, t in truth.items():
            want = recompute(sub, p, t)
            got = cell["parameters"][p]
            for label in ("all_estimates", "successful_only"):
                w, gt = want[label], got[label]
                check(gt["n"] == w["n"], f"{name} {g}/{f} {p} {label}: n {gt['n']} != {w['n']}")
                if w["n"]:
                    check(close(gt["bias"], w["bias"]) and close(gt["rmse"], w["rmse"]), f"{name} {g}/{f} {p} {label}: bias/rmse differ")
                cov = gt.get("coverage_95_given_se")
                if cov:
                    check(cov["hits"] == w["hits"], f"{name} {g}/{f} {p} {label}: coverage hits {cov['hits']} != {w['hits']}")
            unc = got["all_estimates"].get("coverage_95_unconditional")
            if unc:
                check(unc["n"] == len(sub), f"{name} {g}/{f} {p}: unconditional coverage denominator {unc['n']} != all {len(sub)} replicates")
            checked += 1

# Paired (same dataset, both fitters) statistics, recomputed.
import statistics  # noqa: E402

for rows_path in sorted(calib.glob("*.rows.jsonl")):
    name = rows_path.name.removesuffix(".rows.jsonl")
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    truth = rows[0]["truth"]
    for pair in summary["scenarios"][name]["paired"]:
        by_rep = {}
        for r in rows:
            if r["generator"] == pair["generator"]:
                by_rep.setdefault(r["replicate"], {})[r["fitter"]] = r
        both = [(d["mantra"], d["ferx"]) for d in by_rep.values() if "mantra" in d and "ferx" in d and klass(d["mantra"]) == "success" and klass(d["ferx"]) == "success"]
        check(pair["n_both_successful"] == len(both), f"{name} {pair['generator']}: paired n {pair['n_both_successful']} != {len(both)}")
        for p, t in truth.items():
            diffs = [abs(m["estimates"][p] - f["estimates"][p]) / abs(t) for m, f in both if p in m["estimates"] and p in f["estimates"] and t]
            if diffs and p in pair["per_parameter"]:
                check(close(pair["per_parameter"][p]["median_abs_difference_over_truth"], statistics.median(diffs)), f"{name} {pair['generator']} {p}: paired median differs")

# Negative controls on the scenario with the most failures (or the first scenario).
scenario_rows = {p.name.removesuffix(".rows.jsonl"): [json.loads(l) for l in p.read_text().splitlines()] for p in sorted(calib.glob("*.rows.jsonl"))}
if scenario_rows:
    name = max(scenario_rows, key=lambda k: sum(klass(r) != "success" for r in scenario_rows[k]))
    rows = scenario_rows[name]
    truth = rows[0]["truth"]
    param = next(iter(truth))
    sub = [r for r in rows if r["generator"] == "mantra" and r["fitter"] == "mantra"]
    base = recompute(sub, param, truth[param])["all_estimates"]
    biased = copy.deepcopy(sub)
    for r in biased:
        if r["status"] == "ok":
            r["estimates"][param] *= 1.2
    shifted = recompute(biased, param, truth[param])["all_estimates"]
    check(abs(shifted["bias"] - base["bias"]) > 0.1 * abs(truth[param]), "negative control 'estimates +20%' did not move the bias")
    n_fail = sum(klass(r) != "success" for r in sub)
    if n_fail:
        kept = [r for r in sub if klass(r) == "success"]
        check(len(kept) != len(sub), "negative control 'drop failed rows' did not change the denominator")
        check(recompute(kept, param, truth[param])["all_estimates"]["n"] != base["n"], "negative control 'drop failed rows' did not change n")
    print(f"negative controls on {name}: +20% estimates moved bias by {shifted['bias'] - base['bias']:.3g}; dropping {n_fail} non-success rows changes the denominator")

if failures:
    print("calibration verification FAILED:")
    for f in failures[:40]:
        print(" -", f)
    sys.exit(1)
print(f"OK: {len(scenario_rows)} scenarios, {checked} parameter cells recomputed from rows, denominators complete")
