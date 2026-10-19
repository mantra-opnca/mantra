#!/usr/bin/env python3
"""Gate A of issue #256: a cheaper curvature model for `rtr`, measured on every FeRx-comparison case.

Usage: generic_ode_rtr_curvature_256.py REPO_ROOT BASELINE_BIN EXPERIMENT_BIN [LANDED_BIN] [--repeats 3] [--tag rtr_curvature_256] [--tables-only]

BASELINE_BIN is a `mantra` built from HEAD. EXPERIMENT_BIN is the same tree with
`validation/generic_ode_speed/experiments/gate_a_curvature.patch` applied to commit 95f6d895 (`git apply`, then `cargo build --release -p mantra-cli`). The
patch adds, selected by environment variables and off by default,

* `MANTRA_LOGDET_HESSIAN=excluded`: the closure drops the Hessian of `0.5 log|H_i|` (the `d4` jet and `d2_eta_hat`) and builds the
  `GradingPolicy::Gradient` third-order jet only; the gradient is exact. `trace_product` keeps `-0.5 tr(X_b X_a)` as well.
* `MANTRA_RTR_ADAPTIVE=1` (with `excluded`): after three consecutive accepted steps whose exact gradient change the Hessian used
  predicts to worse than 10% (`||y - 0.5 (H_k + H_k+1) s|| / ||y||`), the closure switches to the exact Hessian for the rest of the fit.
* `MANTRA_RTR_SR1=1`: a symmetric-rank-one correction learned from the gradient differences (a negative result, kept for the record).

LANDED_BIN (optional) is the `mantra` with the landed `rtr_curvature` policy field (`--rtr-curvature adaptive`, commit following 95f6d895); it
adds `landed_exact` (flag absent: must equal the baseline bit for bit) and `landed_adaptive` rows, which are the same algorithm as the patch's
`adaptive` re-implemented behind the policy field without the global switch.

Variants run per case and start point (`rtr`, one thread, 300 iterations, no uncertainty): `baseline` (HEAD), `exact` (the experiment
binary with the switches off: its objective trace must equal the baseline's bit for bit), `excluded`, `adaptive`, and `excluded_sr1`.
The two `generic_ode` cases are timed `--repeats` times alternating, the rest once. Start points 1 and 3 repeated 0 and 2 in the
exploratory sweep (identical iteration counts on every case), so points 0 and 2 are run.

Writes validation/generic_ode_speed/reports/<tag>.json, <tag>_tables.md and <tag>.png.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("baseline", nargs="?")
ap.add_argument("experiment", nargs="?")
ap.add_argument("landed", nargs="?")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--tag", default="rtr_curvature_256")
ap.add_argument("--tables-only", action="store_true", help="rebuild the tables and plot from the existing report; runs no fits")
args = ap.parse_args()
root = Path(args.root).resolve()
import sys  # noqa: E402

sys.path.insert(0, str(root / "validation/scripts"))
import dashboard_style as ds  # noqa: E402

ODE_CASES = {"warfarin_ode_laplace", "mm_oral_ode"}
POINTS = [0, 2]
OBJECTIVE_GATE = 3e-6
VARIANTS = {
    "baseline": {},
    "exact": {},
    "excluded": {"MANTRA_LOGDET_HESSIAN": "excluded"},
    "adaptive": {"MANTRA_LOGDET_HESSIAN": "excluded", "MANTRA_RTR_ADAPTIVE": "1", "MANTRA_RTR_ADAPTIVE_VERBOSE": "1"},
    "excluded_sr1": {"MANTRA_LOGDET_HESSIAN": "excluded", "MANTRA_RTR_SR1": "1"},
}
LANDED_VARIANTS = {"landed_exact": [], "landed_adaptive": ["--rtr-curvature", "adaptive"]}
if args.landed:
    VARIANTS.update({v: {} for v in LANDED_VARIANTS})
rep = root / "validation/generic_ode_speed/reports"


def leaves(node, path=""):
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path, float(node)
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from leaves(v, f"{path}[{i}]")


def prepare(case_dir, point, tmp):
    template = json.loads((case_dir / "mantra/model.template.json").read_text())
    pt = json.loads((case_dir / "points.json").read_text())[point]
    sm = template["scientific_model"]
    for p in sm["parameters"]:
        if p["id"] in pt["mantra"]["parameters"]:
            p["value"] = pt["mantra"]["parameters"][p["id"]]
    sm["random_effects"][0]["covariance"] = pt["mantra"]["covariance"]
    path = tmp / f"{case_dir.name}_{point}.model.json"
    path.write_bytes(json.dumps(template).encode())
    return path


def run(variant, model, events, tmp):
    binary = args.baseline if variant == "baseline" else args.landed if variant in LANDED_VARIANTS else args.experiment
    out, tel = tmp / "fit.json", tmp / "tel.json"
    env = dict(os.environ)
    env.update(VARIANTS[variant])
    cmd = [binary, "fit", "--generic-ode-backend", "integrator", str(model), str(events), "--optimizer", "rtr", "--threads", "1", "--max-iterations", "300",
           "--no-uncertainty", "--solver-telemetry", str(tel), "--output", str(out), *LANDED_VARIANTS.get(variant, [])]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    except subprocess.TimeoutExpired:
        return None, {"error": "timeout (300 s)"}
    wall = time.perf_counter() - t0
    if res.returncode:
        message = [ln for ln in res.stderr.splitlines() if ln.startswith("Error")]
        return None, {"error": (message[0] if message else res.stderr[-200:])[:160]}
    fit = json.loads(out.read_text())
    tele = json.loads(tel.read_text())
    switch = re.search(r"ADAPTIVE switch to exact at iter=(\d+)", res.stderr)
    if switch is None:
        switch = next((m for d in fit.get("boundary_diagnostics", []) if (m := re.search(r"from iteration (\d+) on", d))), None)
    return wall, {"objective": fit["objective"], "iterations": len(fit["iterations"]), "converged": bool(fit.get("converged")),
                  "trace": [it["objective"] for it in fit["iterations"]], "params": dict(leaves(fit["model"])),
                  "solves": {o["order"]: o["solves"] for o in tele["by_order"]},
                  "rejections": sum(1 for it in fit["iterations"] if it.get("rejection_reason")),
                  "switched_at": int(switch.group(1)) if switch else None}


def param_dev(a, b):
    dev = 0.0
    for key, x in a["params"].items():
        scale = abs(x) if abs(x) >= 1e-6 else 1.0
        dev = max(dev, abs(x - b["params"][key]) / scale)
    return dev


rows = []
if args.tables_only:
    rows = json.loads((rep / f"{args.tag}.json").read_text())["rows"]
else:
    assert args.baseline and args.experiment, "BASELINE_BIN and EXPERIMENT_BIN are required unless --tables-only"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for case_dir in sorted((root / "validation/ferx/cases").iterdir()):
            if not (case_dir / "mantra/model.template.json").exists():
                continue
            events = case_dir / "mantra/events.json"
            for point in POINTS:
                model = prepare(case_dir, point, tmp)
                repeats = args.repeats if case_dir.name in ODE_CASES else 1
                walls = {v: [] for v in VARIANTS}
                results = {}
                for _ in range(repeats):
                    for v in VARIANTS:
                        wall, result = run(v, model, events, tmp)
                        if wall is not None:
                            walls[v].append(wall)
                        results[v] = result
                row = {"case": case_dir.name, "point": point, "ode": case_dir.name in ODE_CASES, "variants": {}}
                for v, result in results.items():
                    if "error" in result:
                        row["variants"][v] = {"error": result["error"]}
                        continue
                    entry = {k: result[k] for k in ("objective", "iterations", "converged", "solves", "rejections", "switched_at")}
                    entry["wall_s"] = round(statistics.median(walls[v]), 3)
                    row["variants"][v] = entry
                ok = {v for v, r in results.items() if "error" not in r}
                if {"baseline", "exact"} <= ok:
                    row["exact_matches_baseline_bits"] = results["baseline"]["trace"] == results["exact"]["trace"]
                if {"baseline", "landed_exact"} <= ok:
                    row["landed_exact_matches_baseline_bits"] = results["baseline"]["trace"] == results["landed_exact"]["trace"]
                if {"baseline", "landed_exact"} <= ok:
                    a, b = results["baseline"], results["landed_exact"]
                    common = min(len(a["trace"]), len(b["trace"]))
                    row["landed_exact_vs_baseline"] = {
                        "iterations": [a["iterations"], b["iterations"]], "converged": [a["converged"], b["converged"]],
                        "objective_shift": b["objective"] - a["objective"], "param_dev": param_dev(a, b),
                        "max_trace_diff": max((abs(x - y) for x, y in zip(a["trace"][:common], b["trace"][:common])), default=0.0)}
                if "exact" in ok:
                    for v in ok - {"baseline", "exact"}:
                        row["variants"][v]["objective_shift_vs_exact"] = results[v]["objective"] - results["exact"]["objective"]
                        row["variants"][v]["param_dev_vs_exact"] = param_dev(results["exact"], results[v])
                rows.append(row)
                bits = row.get("exact_matches_baseline_bits")
                summary = "  ".join(
                    f"{v}:{r['wall_s']}s/{r['iterations']}it/{'conv' if r['converged'] else 'NOCONV'}" if "error" not in r else f"{v}:ERR"
                    for v, r in row["variants"].items())
                print(f"{case_dir.name} p{point}: {summary}  exact==baseline bits: {bits}", flush=True)

if any("landed_adaptive" in r["variants"] for r in rows):
    VARIANTS.update({v: {} for v in LANDED_VARIANTS})
supported = [r for r in rows if "error" not in r["variants"].get("baseline", {"error": 1}) and "error" not in r["variants"].get("exact", {"error": 1})]
unsupported = [r for r in rows if r not in supported]
report = {"issue": 256, "stage": "gate A (cheaper rtr curvature)", "repeats": args.repeats, "points_run": POINTS,
          "objective_gate_nats": OBJECTIVE_GATE, "rows": rows}
if not args.tables_only:
    (rep / f"{args.tag}.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())


def cell(r):
    if "error" in r:
        return "error"
    return f"{r['wall_s']:.2f} s, {r['iterations']} it, {'yes' if r['converged'] else 'NO'}"


has_landed = any("landed_adaptive" in r["variants"] for r in rows)


def switch_cell(r):
    if "error" in r:
        return cell(r)
    return f"{cell(r)} ({r['switched_at']})" if r.get("switched_at") is not None else f"{cell(r)} (never)"


head = ["case", "point", "baseline (HEAD)", "exact", "excluded", "adaptive (switch at)", "adaptive objective shift vs exact", "excluded + SR1"]
if has_landed:
    head += ["landed exact", "landed adaptive (switch at)", "landed adaptive objective shift vs exact"]
lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
for r in supported:
    v = r["variants"]
    ad = v["adaptive"]
    cells = [r["case"], str(r["point"]), cell(v["baseline"]), cell(v["exact"]), cell(v["excluded"]), switch_cell(ad),
             f"{ad.get('objective_shift_vs_exact', float('nan')):+.1e}", cell(v["excluded_sr1"])]
    if has_landed:
        la = v["landed_adaptive"]
        cells += [cell(v["landed_exact"]), switch_cell(la), f"{la.get('objective_shift_vs_exact', float('nan')):+.1e}"]
    lines.append("| " + " | ".join(cells) + " |")
if unsupported:
    lines += ["", "Not fitted by `rtr` (same error for every variant):", "", "| case | point | reason |", "|---|---|---|"]
    for r in unsupported:
        reason = next((x["error"] for x in r["variants"].values() if "error" in x), "")
        lines.append(f"| {r['case']} | {r['point']} | {reason} |")


def totals(variant, subset):
    entries = [r["variants"][variant] for r in subset if "error" not in r["variants"].get(variant, {"error": 1})]
    return (sum(e["converged"] for e in entries), len(entries), sum(e["wall_s"] for e in entries), sum(e["iterations"] for e in entries))


lines += ["", "Totals over the fitted case/start pairs (converged / fits, wall s, iterations):", "",
          "| subset | variant | converged | wall s | iterations |", "|---|---|---|---|---|"]
for name, subset in (("generic_ode cases", [r for r in supported if r["ode"]]), ("all fitted", supported)):
    for variant in (v for v in VARIANTS if v in (subset[0]["variants"] if subset else {})):
        c, n, w, it = totals(variant, subset)
        lines.append(f"| {name} | {variant} | {c} / {n} | {w:.1f} | {it} |")
bits = [r.get("exact_matches_baseline_bits") for r in supported]
lines += ["", f"`exact` objective trace equals HEAD's bit for bit on {sum(1 for b in bits if b)} of {len(bits)} fitted pairs."]
if has_landed:
    lbits = [r.get("landed_exact_matches_baseline_bits") for r in supported]
    lines += [f"The landed build with the flag absent (`landed_exact`) equals HEAD's on {sum(1 for b in lbits if b)} of {len(lbits)}."]
    cmp = [r["landed_exact_vs_baseline"] for r in supported if "landed_exact_vs_baseline" in r]
    if cmp:
        lines += ["", f"`landed_exact` against HEAD over {len(cmp)} fitted pairs: same iteration count on {sum(1 for c in cmp if c['iterations'][0] == c['iterations'][1])}, "
                  f"same converged flag on {sum(1 for c in cmp if c['converged'][0] == c['converged'][1])}, largest |objective shift| {max(abs(c['objective_shift']) for c in cmp):.1e}, "
                  f"largest per-iteration objective difference {max(c['max_trace_diff'] for c in cmp):.1e}, largest relative parameter deviation {max(c['param_dev'] for c in cmp):.1e}."]
lines += [""]
(rep / f"{args.tag}_tables.md").write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))

fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
plotted = [r for r in supported if all("error" not in r["variants"][v] for v in ("exact", "excluded", "adaptive"))]
labels = [f"{r['case'].replace('_laplace', '').replace('warfarin', 'warf')} p{r['point']}" for r in plotted]
x = list(range(len(plotted)))
for k, (variant, color) in enumerate((("excluded", ds.SERIES[1]), ("adaptive", ds.SERIES[2]))):
    wall_ratio = [r["variants"][variant]["wall_s"] / r["variants"]["exact"]["wall_s"] for r in plotted]
    it_ratio = [r["variants"][variant]["iterations"] / r["variants"]["exact"]["iterations"] for r in plotted]
    for ax, vals in ((axes[0], wall_ratio), (axes[1], it_ratio)):
        ax.bar([i + (k - 0.5) * 0.4 for i in x], vals, 0.38, color=color, label=variant)
    for i, r in enumerate(plotted):
        if not r["variants"][variant]["converged"] and r["variants"]["exact"]["converged"]:
            axes[0].text(i + (k - 0.5) * 0.4, 0.97, "x", ha="center", va="top", color="k", fontsize=10, transform=axes[0].get_xaxis_transform())
for ax, title in ((axes[0], "wall time relative to exact (x: exact converged, this did not)"), (axes[1], "iterations relative to exact")):
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.set_xticks(x, labels, fontsize=7, rotation=90)
    ax.set_title(title, fontsize=10)
    ax.set_yscale("log")
axes[0].legend()
fig.text(0.01, 0.01, "not plotted: a variant errored (warfarin_ss_prehistory p2, adaptive)", fontsize=7)
fig.tight_layout()
fig.savefig(root / f"validation/generic_ode_speed/{args.tag}.png", dpi=130)
print("wrote", rep / f"{args.tag}.json")
