#!/usr/bin/env python3
"""Uncertainty, convergence and model-discrimination outcomes of the weak-direction probe gate (issue #47).

`python3 validation/scripts/weak_direction_probes_outcomes.py .` scores the three outcomes declared in
validation/weak_direction_probes/README.md ("Second declaration"), written *before this script was run*, on the
12 scenarios of the approximation gate. Per scenario:

* convergence: the anchor dataset (seed 7) is fitted from S declared perturbed starts; every start is a row,
  classified against the best terminal objective of the scenario (`failed`, `not_converged`, `best`, `near`,
  `worse_mode`); C = fraction of starts that are not `best`;
* uncertainty: K fresh datasets (`mantra simulate --replicates K --seed 1000`) are fitted; the Wald and the Wilks
  profile intervals of log IC50 at 80/90/95% are scored against the data-generating value, a fit failure
  being a miss; U = mean over the levels of (nominal - Wald coverage);
* model discrimination: the nested "no drug effect" competitor is fitted to the same K datasets; the true model
  is preferred when NLL(competitor) - NLL(true) > 2 (AIC, two parameters fewer); M = fraction not preferred.

Every fit is a row of reports/outcome_runs.jsonl (nothing filtered); reports/outcomes.json holds the per-scenario
outcomes. Verdicts, tables and plots come from weak_direction_probes_evidence.py. On-demand (`just
weak-direction-probes-outcomes`), not part of `just validation`.

Options: `--only TAG` (one scenario), `--k N`, `--out DIR` (default the repo's reports/; use a scratch directory
for smoke runs), `--workers N`.
"""
import copy
import json
import math
import random
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weak_direction_probes_common as common  # noqa: E402

args = sys.argv[1:]
ROOT = Path(args[0] if args and not args[0].startswith("--") else ".").resolve()


def opt(name, default, cast=str):
    return cast(args[args.index(name) + 1]) if name in args else default


K = opt("--k", 30, int)
ONLY = opt("--only", None)
WORKERS = opt("--workers", 4, int)
OUT = Path(opt("--out", str(common.paths(ROOT)["dir"] / "reports"))).resolve()

REPLICATE_SEED = 1000
START_SEED = 20261006
N_STARTS = 12
FIXED_FACTOR = (1 / 3, 3.0)
OMEGA_FACTOR = (1 / 5, 5.0)
BEST_TOL, NEAR_TOL = 0.01, 0.1
LEVELS = (0.8, 0.9, 0.95)
PROFILE_POINTS = 25
PROFILE_HALF_SE = 3.5
PROFILE_GRADIENT_TOLERANCE = 2e-2
DISCRIMINATION_NLL_GAP = 2.0

TIMES = {}


def timed(kind, fn, *a, **kw):
    t = time.perf_counter()
    try:
        return fn(*a, **kw)
    finally:
        TIMES.setdefault(kind, []).append(time.perf_counter() - t)


def jline(path, rows):
    with path.open("a", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def fit(model, events, out):
    """One `mantra fit`; a process failure is a row, never an exception."""
    mp = out.with_suffix(".model.json")
    mp.write_bytes(json.dumps(model).encode())
    proc = common.mantra(ROOT, "fit", mp, events, "--output", out, check=False, capture=True)
    if proc.returncode != 0:
        return {"failed": True, "error": (proc.stderr or "").strip()[-200:]}
    fr = json.loads(out.read_text())
    row = {"failed": False, "converged": fr["converged"], "objective": fr["objective"],
           "iterations": len(fr["iterations"]), "boundary": bool(fr["boundary_diagnostics"]),
           "uncertainty_status": (fr.get("uncertainty") or {}).get("status"),
           "params": {p["id"]: p["value"] for p in fr["model"]["parameters"]}}
    summ = next((x for x in (fr.get("uncertainty") or {}).get("parameter_summaries", [])
                 if x["descriptor"]["parameter"] == "IC50"), None)
    if summ:
        row["log_ic50"] = summ["coordinate"]["estimate"]
        row["log_ic50_variance"] = summ["coordinate"]["variance"]
    row["fitted_model"] = fr["model"]
    return row


def draw_starts():
    """The declared start factors: one draw, identical for every scenario."""
    rng = random.Random(START_SEED)
    starts = []
    for _ in range(N_STARTS):
        starts.append({"fixed": [math.exp(rng.uniform(math.log(FIXED_FACTOR[0]), math.log(FIXED_FACTOR[1])))
                                 for _ in range(7)],
                       "omega": math.exp(rng.uniform(math.log(OMEGA_FACTOR[0]), math.log(OMEGA_FACTOR[1])))})
    return starts


def perturbed(model, start):
    m = copy.deepcopy(model)
    for p, f in zip(m["scientific_model"]["parameters"], start["fixed"]):
        p["value"] *= f
    for re in m["scientific_model"]["random_effects"]:
        for i in range(len(re["covariance"])):
            re["covariance"][i][i] *= start["omega"]
    return m


def competitor(model):
    """The nested 'no drug effect' model: the inhibition term of the response derivative is zero."""
    m = copy.deepcopy(model)
    sm = m["scientific_model"]
    sm["id"] = sm["id"] + "-no-drug-effect"
    sm["parameters"] = [p for p in sm["parameters"] if p["id"] not in ("IMAX", "IC50")]
    sm["individual_parameters"] = [p for p in sm["individual_parameters"] if p["id"] not in ("IMAX_i", "IC50_i")]
    replaced = [0]

    def walk(node):
        if isinstance(node, dict):
            if node.get("op") == "divide" and "IMAX_i" in json.dumps(node):
                replaced[0] += 1
                return {"op": "constant", "value": 0.0}
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    sm["components"] = walk(sm["components"])
    assert replaced[0] == 1, f"expected exactly one inhibition term, replaced {replaced[0]}"
    left = [k for k in ("IMAX", "IC50") if k in json.dumps(m)]
    assert not left, f"competitor still references {left}"
    return m


def classify(row, best):
    if row["failed"]:
        return "failed"
    if not row["converged"]:
        return "not_converged"
    gap = row["objective"] - best
    return "best" if gap <= BEST_TOL else ("near" if gap <= NEAR_TOL else "worse_mode")


def convergence(tag, truth_model, events, tmp, starts):
    ref = fit(truth_model, events, tmp / "ref.fit.json")
    rows = [{"tag": tag, "kind": "start", "start": -1, "reference": True, **strip(ref)}]
    for i, st in enumerate(starts):
        r = timed("start_fit", fit, perturbed(truth_model, st), events, tmp / f"start{i}.fit.json")
        rows.append({"tag": tag, "kind": "start", "start": i, "reference": False, **strip(r)})
    objs = [r["objective"] for r in rows if not r["failed"] and r.get("objective") is not None]
    best = min(objs) if objs else None
    for r in rows:
        r["class"] = classify(r, best) if best is not None else "failed"
        r["gap"] = None if r["failed"] or best is None else r["objective"] - best
    graded = [r for r in rows if not r["reference"]]
    classes = {c: sum(r["class"] == c for r in graded)
               for c in ("best", "near", "worse_mode", "not_converged", "failed")}
    gaps = [r["gap"] for r in graded if r["class"] in ("best", "near", "worse_mode")]
    out = {"starts": len(graded), "classes": classes, "best_objective": best,
           "C": 1.0 - classes["best"] / len(graded), "max_converged_gap": max(gaps) if gaps else None,
           "boundary_starts": sum(bool(r.get("boundary")) for r in graded)}
    return out, rows


def strip(r):
    return {k: v for k, v in r.items() if k not in ("fitted_model", "params")} | (
        {"params": r["params"]} if "params" in r else {})


def covers(truth, lo, hi):
    return bool((lo is None or truth >= lo) and (hi is None or truth <= hi))


def profile_request(est, half):
    return {"schema_version": "mantra.surface-exploration-request/v1alpha1", "anchor": {"kind": "model"},
            "axes": [{"coordinate": "log_IC50", "range": {"kind": "chart_absolute", "min": est - half, "max": est + half}}],
            "nuisance_treatment": {"kind": "profiled", "profile": {"gradient_tolerance": PROFILE_GRADIENT_TOLERANCE}},
            "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
            "design": {"kind": "tensor_grid", "points_per_axis": PROFILE_POINTS},
            "summaries": [{"kind": "profile_confidence_set", "evaluand": "population_nll", "level": lv}
                          for lv in LEVELS]}


def replicate(tag, truth_model, truth_log, comp_model, events, rep, tmp):
    w = tmp / f"r{rep}"
    w.mkdir()
    ep = w / "events.json"
    ep.write_bytes(json.dumps(events).encode())
    row = {"tag": tag, "kind": "replicate", "replicate": rep}
    full = timed("replicate_fit", fit, truth_model, ep, w / "full.fit.json")
    row.update({"fit_failed": full["failed"], "converged": full.get("converged"),
                "objective": full.get("objective"), "uncertainty_status": full.get("uncertainty_status")})
    v = full.get("log_ic50_variance")
    if not full["failed"] and v is not None and v > 0 and math.isfinite(v):
        est, se = full["log_ic50"], math.sqrt(v)
        row["log_ic50"], row["log_ic50_se"] = est, se
        row["wald"] = {str(lv): {"lo": float(est - norm.ppf(0.5 + lv / 2) * se),
                                 "hi": float(est + norm.ppf(0.5 + lv / 2) * se)} for lv in LEVELS}
        fitted = copy.deepcopy(truth_model)
        fitted["scientific_model"] = full["fitted_model"]
        fm = w / "fitted.model.json"
        fm.write_bytes(json.dumps(fitted).encode())
        req = w / "profile.request.json"
        req.write_bytes(json.dumps(profile_request(est, PROFILE_HALF_SE * se)).encode())
        bundle = w / "profile.bundle"
        proc = timed("profile", common.mantra, ROOT, "explore", fm, ep, req, "--bundle", bundle,
                     "--output", w / "profile.json", check=False, capture=True)
        if proc.returncode != 0:
            row["profile_error"] = (proc.stderr or "").strip()[-200:]
        else:
            rj = json.loads((w / "profile.json").read_text())
            d = rj["denominators"]
            row["profile_failed"], row["profile_not_converged"] = d["failed"], d["profile_not_converged"]
            row["profile"] = {str(lv): {"lo": s["lower_crossing"], "hi": s["upper_crossing"],
                                        "lo_open": bool(s["range_ended_before_lower_crossing"]),
                                        "hi_open": bool(s["range_ended_before_upper_crossing"])}
                              for lv, s in zip(LEVELS, rj["summaries"])}
            pts = [json.loads(line) for line in (bundle / "points.ndjson").read_text().splitlines()
                   if "stream_header" not in line]
            vals = [p["value"] for p in pts if p["value"] is not None]
            row["profile_min_nll"] = min(vals) if vals else None
            # The centre grid point is the fit itself, so a valid profile reproduces the fit's objective there.
            # A profile whose warm-start chain settled in a worse basin does not; kept as a row, counted below.
            pts.sort(key=lambda p: p["axis_values"][0])
            centre = pts[len(pts) // 2]["value"]
            row["profile_center_nll"] = centre
            row["profile_center_gap"] = None if centre is None else centre - full["objective"]
            row["profile_invalid"] = centre is None or abs(centre - full["objective"]) > BEST_TOL
    comp = timed("competitor_fit", fit, comp_model, ep, w / "comp.fit.json")
    row.update({"comp_failed": comp["failed"], "comp_converged": comp.get("converged"),
                "comp_objective": comp.get("objective")})
    ok = (not full["failed"] and full["converged"] and not comp["failed"] and comp["converged"])
    row["nll_gap"] = comp["objective"] - full["objective"] if ok else None
    row["discriminated"] = bool(ok and row["nll_gap"] > DISCRIMINATION_NLL_GAP)
    return row


def uncertainty_and_discrimination(tag, truth_model, truth_log, tmp):
    tpl = common.template()
    tp = tmp / "template.json"
    tp.write_bytes(json.dumps(tpl).encode())
    mp = tmp / "truth.model.json"
    mp.write_bytes(json.dumps(truth_model).encode())
    sim = tmp / "sim.json"
    common.mantra(ROOT, "simulate", mp, tp, "--replicates", K, "--with-variability", "--seed", REPLICATE_SEED,
                  "--threads", 4, "--output", sim)
    by_rep = {}
    for r in json.loads(sim.read_text())["records"]:
        if r.get("simulated_observation") is not None:
            by_rep.setdefault(r["replicate"], {})[r["source_row"]] = r["simulated_observation"]
    datasets = []
    for rep in range(K):
        ev = copy.deepcopy(tpl)
        for r in ev["records"]:
            if r["kind"] == "observation":
                r["value"] = by_rep[rep][r["source_row"]]
        datasets.append(ev)
    comp_model = competitor(truth_model)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(lambda i: replicate(tag, truth_model, truth_log, comp_model, datasets[i], i, tmp), range(K)))

    cov = {"wald": {}, "profile": {}}
    for lv in LEVELS:
        for kind in ("wald", "profile"):
            hit = openn = strict = 0
            for r in rows:
                iv = (r.get(kind) or {}).get(str(lv))
                if iv is None:
                    continue
                c = covers(truth_log, iv["lo"], iv["hi"])
                hit += c
                strict += c and not r.get("profile_invalid", False)
                openn += bool(iv.get("lo_open") or iv.get("hi_open"))
            lo, hi = common.wilson(hit, K)
            cov[kind][str(lv)] = {"hit": hit, "n": K, "coverage": hit / K, "wilson": [lo, hi], "open_ended": openn}
            if kind == "profile":
                cov[kind][str(lv)]["hit_valid_profiles_only"] = strict
    shortfall = [lv - cov["wald"][str(lv)]["coverage"] for lv in LEVELS]
    unc = {"replicates": K, "fit_failed": sum(r["fit_failed"] for r in rows),
           "fit_not_converged": sum(r["converged"] is False for r in rows),
           "no_interval": sum(r.get("wald") is None for r in rows),
           "profile_with_failed_points": sum((r.get("profile_failed") or 0) > 0 for r in rows),
           "profile_not_converged": sum((r.get("profile_not_converged") or 0) > 0 for r in rows),
           "profile_invalid": sum(bool(r.get("profile_invalid")) for r in rows),
           "profile_missing": sum("profile" not in r for r in rows),
           "coverage": cov, "U": sum(shortfall) / len(shortfall),
           "mean_se_log_ic50": mean([r["log_ic50_se"] for r in rows if "log_ic50_se" in r])}
    won = sum(r["discriminated"] for r in rows)
    disc = {"replicates": K, "discriminated": won, "M": 1.0 - won / K,
            "comp_failed": sum(r["comp_failed"] for r in rows),
            "comp_not_converged": sum(r["comp_converged"] is False for r in rows),
            "undefined_gap": sum(r["nll_gap"] is None for r in rows),
            "median_nll_gap": median([r["nll_gap"] for r in rows if r["nll_gap"] is not None])}
    return unc, disc, rows


def mean(x):
    return sum(x) / len(x) if x else None


def median(x):
    x = sorted(x)
    n = len(x)
    return None if n == 0 else (x[n // 2] if n % 2 else 0.5 * (x[n // 2 - 1] + x[n // 2]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = OUT / "outcome_runs.jsonl"
    runs.write_bytes("".encode())
    starts = draw_starts()
    results = []
    todo = [(s, i) for s, i in common.scenarios() if ONLY is None or common.scenario_tag(s, i) == ONLY]
    assert todo, f"no scenario {ONLY}"
    t0 = time.perf_counter()
    for s, ic50 in todo:
        tag = common.scenario_tag(s, ic50)
        truth_model = common.scenario_model(ROOT, s, ic50)
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            _, events = common.anchor_events(ROOT, tmp, tag, truth_model)
            conv, conv_rows = convergence(tag, truth_model, events, tmp, starts)
            unc, disc, rep_rows = uncertainty_and_discrimination(tag, truth_model, math.log(ic50), tmp)
        jline(runs, conv_rows)
        jline(runs, rep_rows)
        results.append({"tag": tag, "residual_scale": s, "ic50": ic50, "truth_log_ic50": math.log(ic50),
                        "convergence": conv, "uncertainty": unc, "discrimination": disc})
        print(tag, "C", round(conv["C"], 3), "U", round(unc["U"], 3), "M", round(disc["M"], 3),
              "wald95", unc["coverage"]["wald"]["0.95"]["coverage"],
              "prof95", unc["coverage"]["profile"]["0.95"]["coverage"], flush=True)
    design = {"replicates": K, "replicate_seed": REPLICATE_SEED, "start_seed": START_SEED, "starts": N_STARTS,
              "fixed_factor": FIXED_FACTOR, "omega_factor": OMEGA_FACTOR, "levels": LEVELS,
              "profile_points": PROFILE_POINTS, "profile_half_width_in_se": PROFILE_HALF_SE,
              "profile_gradient_tolerance": PROFILE_GRADIENT_TOLERANCE,
              "best_tolerance_nll": BEST_TOL, "near_tolerance_nll": NEAR_TOL,
              "discrimination_nll_gap": DISCRIMINATION_NLL_GAP, "scenarios_run": [r["tag"] for r in results]}
    timing = {k: {"n": len(v), "mean_s": mean(v), "total_s": sum(v)} for k, v in TIMES.items()}
    timing["wall_s"] = time.perf_counter() - t0
    (OUT / "outcomes.json").write_bytes(json.dumps({"design": design, "timing": timing, "scenarios": results}, indent=1).encode())
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
