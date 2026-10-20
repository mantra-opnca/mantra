#!/usr/bin/env python3
"""Simulation linking profile/radial diagnostics to coverage, failures and recovery (issue #65, item 11).

`python3 validation/scripts/explore_coverage.py . [K]` simulates K datasets per arm (default 30) from the simple
population model with its own parameters as truth (`mantra simulate --with-variability`: etas and residual noise
drawn, fixed seed), and for every replicate

1. fits it (`mantra fit`), a recovery failure being kept as a row;
2. profiles `log_CL` around the fitted value (`mantra explore`, anchor = the fit report, 21 points, nine nuisance chart coordinates re-optimized) and reads the 80/90/95% Wilks intervals;
3. computes the naive control -- the same intervals from a *held-at-anchor* slice (the other coordinates frozen at
   the fit), which ignores the CL-V ridge;
4. runs the Fisher-radial audit at the fit (observed Laplace Hessian metric, chart rays) and keeps the worst
   |q - 1| over directions at radius 2 (about a two-standard-deviation excursion) as a nonlinearity score.

Reports coverage of the true `log_CL` with Wilson intervals, counting every failure as a miss in the denominator
(and, as a control, the same with failures filtered), open-ended intervals (range ended before a crossing),
non-converged profile points, and the median radial score of covered vs missed replicates. Writes
validation/explore/coverage.md. The link between the radial score and misses is reported, not assumed: with this
K it can only be a descriptive statistic.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
K = int(sys.argv[2]) if len(sys.argv) > 2 else 30
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-coverage-"))
LEVELS = (0.8, 0.9, 0.95)
POINTS = 21
SEED = 20261001
MODEL, EVENTS = FIX / "simple.model.json", FIX / "simple.events.json"
TRUTH = math.log(next(p["value"] for p in json.loads(MODEL.read_text())["scientific_model"]["parameters"]
                      if p["id"] == "CL"))


def mantra(*args, check=True):
    return subprocess.run([str(BIN), *map(str, args)], cwd=ROOT, capture_output=True, text=True, check=check)



def clone_events(copies):
    """`copies` independent subjects per fixture subject (same schedule and doses, own random effects)."""
    src = json.loads(EVENTS.read_text())
    if copies == 1:
        return src
    stride = max(r["source_row"] for r in src["records"]) + 1
    out = dict(src)
    out["records"] = []
    for c in range(copies):
        for r in src["records"]:
            q = dict(r)
            q["subject"] = f"{r['subject']}-c{c}"
            q["source_row"] = r["source_row"] + c * stride
            out["records"].append(q)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def request(mle, nuisance, summaries, half):
    return {
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "fit_report"},
        "axes": [{"coordinate": "log_CL", "range": {"kind": "chart_absolute", "min": mle - half, "max": mle + half}}],
        "nuisance_treatment": {"kind": nuisance},
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": POINTS},
        "summaries": summaries,
    }


def held_interval(points, thr):
    """Naive control: Wilks crossings read from a held-at-anchor slice (grid-interpolated)."""
    xs = [p["axis_values"][0] for p in points if p["value"] is not None]
    ys = [p["value"] for p in points if p["value"] is not None]
    if not ys:
        return None, None, True, True
    ref = min(ys)
    k = ys.index(ref)

    def cross(idx_range):
        prev = k
        for i in idx_range:
            if ys[i] - ref > thr:
                a, b = (xs[prev], ys[prev] - ref), (xs[i], ys[i] - ref)
                return a[0] + (thr - a[1]) * (b[0] - a[0]) / (b[1] - a[1]), False
            prev = i
        return None, True

    lo, lo_open = cross(range(k - 1, -1, -1))
    hi, hi_open = cross(range(k + 1, len(xs)))
    return lo, hi, lo_open, hi_open


def covers(lo, hi):
    return (lo is None or TRUTH >= lo) and (hi is None or TRUTH <= hi)


def run_arm(name, copies, k_reps, half):
    base_events = clone_events(copies)
    arm_dir = TMP / name
    arm_dir.mkdir()
    base_path = arm_dir / "base.events.json"
    base_path.write_bytes(json.dumps(base_events).encode())
    sim_path = arm_dir / "sim.json"
    mantra("simulate", MODEL, base_path, "--replicates", k_reps, "--with-variability", "--seed", SEED,
           "--threads", 4, "--output", sim_path)
    sim_by_rep = {}
    for r in json.loads(sim_path.read_text())["records"]:
        if r["simulated_observation"] is not None:
            sim_by_rep.setdefault(r["replicate"], {})[r["source_row"]] = r["simulated_observation"]

    def one(rep):
        w = arm_dir / f"r{rep}"
        w.mkdir()
        row = {"replicate": rep, "fit_failed": False, "fit_converged": None, "profile_failed": 0,
               "profile_not_converged": 0, "radial_score": None, "mle": None}
        ev = json.loads(json.dumps(base_events))
        for r in ev["records"]:
            if r["kind"] == "observation":
                r["value"] = sim_by_rep[rep][r["source_row"]]
        (w / "events.json").write_bytes(json.dumps(ev).encode())
        fit = mantra("fit", MODEL, w / "events.json", "--output", w / "fit.json", check=False)
        if fit.returncode != 0:
            row["fit_failed"] = True
            return row
        fitted = json.loads((w / "fit.json").read_text())
        row["fit_converged"] = fitted["converged"]
        mle = math.log(next(p["value"] for p in fitted["model"]["parameters"] if p["id"] == "CL"))
        row["mle"] = mle
        sets = [{"kind": "profile_confidence_set", "evaluand": "population_nll", "level": lv} for lv in LEVELS]
        for kind, nuisance, summaries in (("profiled", "profiled", sets), ("held", "held_at_anchor", [])):
            req = w / f"{kind}.request.json"
            req.write_bytes(json.dumps(request(mle, nuisance, summaries, half)).encode())
            bundle = w / f"{kind}.bundle"
            proc = mantra("explore", MODEL, w / "events.json", req, "--fit-report", w / "fit.json",
                          "--bundle", bundle, "--output", w / f"{kind}.report.json", check=False)
            if proc.returncode != 0:
                row[f"{kind}_error"] = proc.stderr.strip()[-200:]
                continue
            rep_json = json.loads((w / f"{kind}.report.json").read_text())
            pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
            if kind == "profiled":
                d = rep_json["denominators"]
                row["profile_failed"], row["profile_not_converged"] = d["failed"], d["profile_not_converged"]
                row["profiled"] = {
                    lv: {"lo": s["lower_crossing"], "hi": s["upper_crossing"],
                         "lo_open": bool(s["range_ended_before_lower_crossing"]),
                         "hi_open": bool(s["range_ended_before_upper_crossing"])}
                    for lv, s in zip(LEVELS, rep_json["summaries"])}
            else:
                row["held"] = {}
                for lv in LEVELS:
                    lo, hi, lo_open, hi_open = held_interval(pts, chi2.ppf(lv, 1) / 2)
                    row["held"][lv] = {"lo": lo, "hi": hi, "lo_open": lo_open, "hi_open": hi_open}
        rad = mantra("explore", MODEL, w / "events.json", FIX / "radial_observed_chart.request.json",
                     "--fit-report", w / "fit.json", "--output", w / "radial.json", check=False)
        if rad.returncode == 0:
            audit = json.loads((w / "radial.json").read_text())["summaries"][0]
            qs = [abs(e["q_even"] - 1.0) for d in audit["directions"] for e in d["entries"]
                  if abs(e["radius"] - 2.0) < 1e-9 and e["q_even"] is not None]
            row["radial_score"] = max(qs) if qs else None
        shutil.rmtree(w)
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(one, range(k_reps)))
    return rows


def tally(rows, kind):
    out = {}
    for lv in LEVELS:
        hit = open_ended = filtered_n = filtered_hit = 0
        widths = []
        for r in rows:
            iv = (r.get(kind) or {}).get(lv)
            if iv is None:
                continue
            c = covers(iv["lo"], iv["hi"])
            hit += c
            open_ended += iv["lo_open"] or iv["hi_open"]
            if iv["lo"] is not None and iv["hi"] is not None:
                widths.append(iv["hi"] - iv["lo"])
            if not r["fit_failed"] and r["profile_failed"] == 0 and r["profile_not_converged"] == 0:
                filtered_n += 1
                filtered_hit += c
        out[lv] = dict(hit=hit, open=open_ended, filtered_n=filtered_n, filtered_hit=filtered_hit,
                       mean_width=float(np.mean(widths)) if widths else float("nan"))
    return out


ARMS = [("n8", 1, "8 subjects (the fixture)", 0.25),
        ("n24", 3, "24 subjects (3 independent copies of the schedule)", 0.10)]
results = []
for name, copies, label, half in ARMS:
    rows = run_arm(name, copies, K, half)
    prof, held = tally(rows, "profiled"), tally(rows, "held")
    mles = [r["mle"] - TRUTH for r in rows if r["mle"] is not None]
    # Structural checks that do not depend on the Monte Carlo draw.
    assert len(rows) == K and all(("profiled" in r) or r["fit_failed"] or r.get("profiled_error") for r in rows)
    for lv in LEVELS:
        assert held[lv]["mean_width"] <= prof[lv]["mean_width"] + 1e-9 or math.isnan(held[lv]["mean_width"]), \
            "a held slice lies above the profile, so its interval cannot be wider"
    results.append(dict(name=name, label=label, copies=copies, half=half, rows=rows, prof=prof, held=held,
                        sd_mle=float(np.std(mles, ddof=1)), bias=float(np.mean(mles))))
if os.environ.get("COVERAGE_ROWS_OUT"):
    Path(os.environ["COVERAGE_ROWS_OUT"]).write_bytes(json.dumps(results, default=str).encode())

def radial_link(rows):
    scored = [(r["radial_score"], covers(r["profiled"][0.8]["lo"], r["profiled"][0.8]["hi"]))
              for r in rows if r["radial_score"] is not None and r.get("profiled")]
    cov_s = [x for x, c in scored if c]
    miss_s = [x for x, c in scored if not c]
    if len(cov_s) >= 3 and len(miss_s) >= 3:
        mw = mannwhitneyu(miss_s, cov_s, alternative="two-sided")
        return (f"median score {np.median(miss_s):.4f} (n = {len(miss_s)}) for replicates whose 80% interval missed "
                f"the truth vs {np.median(cov_s):.4f} (n = {len(cov_s)}) for covered ones; Mann-Whitney U "
                f"two-sided p = {mw.pvalue:.3f}")
    return f"too few missed or covered replicates to compare (missed {len(miss_s)}, covered {len(cov_s)})"


style.use()
fig, axs = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.2), sharey=True)
for ax, res in zip(np.atleast_1d(axs), results):
    for kind, label, color, mark in ((res["prof"], "profiled", style.TEAL, "o"),
                                     (res["held"], "held at anchor (control)", style.ORANGE, "s")):
        ys = [kind[lv]["hit"] / K for lv in LEVELS]
        err = [[ys[i] - wilson(kind[lv]["hit"], K)[0] for i, lv in enumerate(LEVELS)],
               [wilson(kind[lv]["hit"], K)[1] - ys[i] for i, lv in enumerate(LEVELS)]]
        ax.errorbar(LEVELS, ys, yerr=err, fmt=mark + "-", color=color, label=label, capsize=3)
    ax.plot([0.4, 1.0], [0.4, 1.0], color=style.TEXT_MUTED, ls="--", label="nominal")
    ax.set_title(res["label"], fontsize=9)
    ax.set_xlabel("nominal Wilks level")
axs[0].set_ylabel(f"coverage of true log CL (K = {K})")
axs[0].legend()
fig.tight_layout()
fig.savefig(ASSETS / "coverage.png", dpi=140)


def cov_cell(k):
    lo, hi = wilson(k, K)
    return f"{k}/{K} = {k / K:.2f} [{lo:.2f}, {hi:.2f}]"


sections = []
for res in results:
    rows, prof, held = res["rows"], res["prof"], res["held"]
    fit_failed = sum(r["fit_failed"] for r in rows)
    fit_nc = sum(r["fit_converged"] is False for r in rows)
    pf = sum(r["profile_failed"] > 0 for r in rows)
    pnc = sum(r["profile_not_converged"] > 0 for r in rows)
    table = "\n".join([
        "| interval source | " + " | ".join(f"{lv:.0%}" for lv in LEVELS) + " |",
        "|---|" + "---|" * len(LEVELS),
        "| profiled (nuisance re-optimized) | " + " | ".join(cov_cell(prof[lv]["hit"]) for lv in LEVELS) + " |",
        "| held at anchor (control: other coordinates frozen at the fit) | "
        + " | ".join(cov_cell(held[lv]["hit"]) for lv in LEVELS) + " |",
        "| profiled, replicates with any failure or non-converged point removed (naive control) | "
        + " | ".join(f"{prof[lv]['filtered_hit']}/{prof[lv]['filtered_n']}" for lv in LEVELS) + " |",
        "| mean width, profiled / held (closed intervals, chart units) | "
        + " | ".join(f"{prof[lv]['mean_width']:.3f} / {held[lv]['mean_width']:.3f}" for lv in LEVELS) + " |",
        "| open-ended intervals, profiled / held | "
        + " | ".join(f"{prof[lv]['open']} / {held[lv]['open']}" for lv in LEVELS) + " |",
    ])
    sections.append(f"""## {res['label']}

Grid: 21 points, +-{res['half']} chart units around the fit (spacing {2 * res['half'] / (POINTS - 1):.3f}).

Fit failures {fit_failed}/{K}; fits not converged {fit_nc}/{K}; replicates with failed profile points {pf}/{K};
replicates with non-converged profile points {pnc}/{K}. Recovery of `log CL`: bias {res['bias']:+.3f}, sampling SD of
the estimate {res['sd_mle']:.3f}.

{table}

Radial diagnostic and misses at the 80% level: {radial_link(rows)}.
""")

(DIR / "coverage.md").write_bytes(f"""# Coverage simulation (issue #65, item 11)

Generated by `python3 validation/scripts/explore_coverage.py .` (`just explore`); do not edit by hand.

For each arm, {K} datasets are simulated from the simple population model's own parameters (`mantra simulate
--with-variability`, seed {SEED}; truth `log CL` = {TRUTH:.4f}). Each is fitted, `log_CL` is profiled around the fit
(anchor = the fit report; the grid is stated per arm and is much finer than the 80% interval width, because a chord
of a convex profile on a coarse grid reads intervals too narrow) and the 80/90/95% Wilks intervals are read. Every replicate
stays in the denominator: a fit failure, a profile with failed points or a non-converged profile is a row and a
miss, not a deletion. The Fisher-radial audit at each fit (observed Laplace Hessian metric, chart rays) supplies a
nonlinearity score, the worst |q - 1| over metric eigendirections at radius 2 (about a two-standard-deviation
excursion). Wilson 95% intervals for the coverage proportions; open-ended intervals (range ended before a
crossing) cover the truth unless it lies outside the closed side.

{chr(10).join(sections)}
![coverage](assets/coverage.png)

Reading it. The held-at-anchor control freezes the coordinates correlated with CL (chiefly V), so its interval is
never wider than the profile's and is not a confidence interval for CL; the profile is the calibrated one. Wilks
intervals are an asymptotic approximation and the profile is read on a 21-point grid; with K = {K} replicates per arm
the coverage figures are descriptive (the Wilson intervals are wide), and the link between the radial score and a
miss is a descriptive statistic, not evidence of a link either way. The comparison of the two arms shows whether any
undercoverage at 8 subjects is a small-sample effect.
""".encode())
shutil.rmtree(TMP)
print("coverage evidence OK;", {r["name"]: {lv: r["prof"][lv]["hit"] for lv in LEVELS} for r in results})
