#!/usr/bin/env python3
"""Pediatric accurate-dose-selection workflow on the decision layer (issue #66, stage 2).

    python3 validation/scripts/pediatric_ads_workflow.py . [--tier smoke|full]

1. Reference selection: `mantra design` picks each of six fixed weight groups' tablet dose (5 mg
   grid to 200 mg) minimising RMSE(log AUC / 50.9) over a virtual population, under the true model.
2. Simulated trials: a small sparse-PK study is simulated *by this script's own generator* (no
   MANTRA code) from the true model, re-estimated with `mantra fit`, and the dose is re-selected from
   the same grid with `mantra design` on the re-estimated model and the same virtual population.
3. Accuracy: per group, re-selected / reference dose within 60-140 %; study power is the fraction of
   trials in which every group is accurate. A trial whose fit fails is kept in every denominator.
Also: tablet-granularity sensitivity (5, 10, 25 mg) and the fixed-vs-fitted-band comparison
(ordered-band dynamic programming, an extension beyond the published fixed-band method).
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pediatric_ads_common import *  # noqa: E402,F401,F403

TIERS = {
    # virtual population size, trials, children per trial
    "smoke": {"population": 600, "trials": 8, "trial_children": 16},
    "full": {"population": 30000, "trials": 500, "trial_children": 16},
}
POP_SEED = 20260928
ACCURATE = (0.6, 1.4)
ADEQUATE_POWER = 0.8


def mantra(binary, *args, cwd):
    subprocess.run([binary, *args], check=True, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def simulate_trial(rng, weights, doses):
    """Sparse-PK trial from the true model: lognormal IIV on CL and V, combined additive+proportional residual error."""
    obs = {}
    for i, wt in enumerate(weights):
        cl = TRUTH["CL"] * (wt / 70.0) ** ALLOMETRIC["CL"] * math.exp(rng.gauss(0, math.sqrt(OMEGA["CL"])))
        v = TRUTH["V"] * (wt / 70.0) * math.exp(rng.gauss(0, math.sqrt(OMEGA["V"])))
        ka, ke, dose = TRUTH["Ka"], cl / v, doses[band_of(wt)]
        rows = []
        for t in SAMPLING:
            pred = dose * ka / (v * (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))
            sd = math.hypot(SIGMA["add"], SIGMA["prop"] * pred)
            rows.append((t, max(pred + rng.gauss(0, sd), 1e-3)))
        obs[i] = rows
    return obs


def perturbed_model(rng):
    """Fit start: each structural and residual parameter 20-40 % off truth, so the fit must actually move."""
    start = {k: TRUTH[k] * rng.uniform(1.2, 1.4) ** rng.choice([-1, 1]) for k in TRUTH}
    for key, name in (("prop", "SIGMA_PROP"), ("add", "SIGMA_ADD")):
        start[name] = SIGMA[key] * rng.uniform(1.2, 1.4) ** rng.choice([-1, 1])
    return model_document(start, model_id="pediatric-ads-trial-start")


def one_trial(binary, root, work, index, ref_doses, reference_weights, grid, trial_children, population):
    rng = random.Random(10_000 + index)
    weights = sample_weights(trial_children, 500_000 + index)
    obs = simulate_trial(rng, weights, ref_doses)
    tdir = Path(work) / f"trial-{index:04d}"
    tdir.mkdir(parents=True, exist_ok=True)
    write_json(tdir / "start.model.json", perturbed_model(rng))
    write_json(tdir / "trial.events.json", events_document(weights, [ref_doses[b] for b in range(6)], obs))
    try:
        mantra(binary, "fit", str(tdir / "start.model.json"), str(tdir / "trial.events.json"), "--max-iterations", "150",
               "--no-uncertainty", "--output", str(tdir / "fit.json"), cwd=root)
        fit = read_json(tdir / "fit.json")
        fitted = read_json(tdir / "start.model.json")
        fitted["scientific_model"] = fit["model"]
        write_json(tdir / "fitted.model.json", fitted)
        mantra(binary, "design", str(tdir / "fitted.model.json"), str(reference_weights),
               str(tdir / "design.request.json"), "--output", str(tdir / "design.json"), cwd=root)
        report = read_json(tdir / "design.json")
        doses = [t["selected_value"] for t in report["group_tables"]]
        params = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
        return {"trial": index, "converged": bool(fit.get("converged")), "doses": doses, "parameters": params}
    except Exception as error:  # a failed trial stays in every denominator
        return {"trial": index, "converged": False, "doses": None, "error": str(error)[-300:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--tier", choices=list(TIERS), default="smoke")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="reuse trials already recorded in trials.jsonl")
    parser.add_argument("--trials", type=int, help="override the tier's trial count (scale checks)")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    cfg = dict(TIERS[args.tier])
    if args.trials:
        cfg["trials"] = args.trials
    binary = os.environ.get("MANTRA_BIN", str(root / "target/release/mantra"))
    fx, rp, _ = tier_paths(root, args.tier)
    fx.mkdir(parents=True, exist_ok=True)
    rp.mkdir(parents=True, exist_ok=True)
    population = {"kind": "population", "draws": 1, "seed": POP_SEED}
    weights = sample_weights(cfg["population"], POP_SEED)
    write_json(fx / "truth.model.json", model_document())
    write_json(fx / "virtual_population.events.json", events_document(weights))
    pop_events = fx / "virtual_population.events.json"

    def design(model, name, grid, pop, extra=None):
        request = design_request(grid, pop)
        if extra:
            request.update(extra)
        write_json(fx / f"{name}.request.json", request)
        mantra(binary, "design", str(model), str(pop_events), str(fx / f"{name}.request.json"),
               "--output", str(rp / f"{name}.json"), cwd=root)
        return read_json(rp / f"{name}.json")

    ref = design(fx / "truth.model.json", "reference", GRID_5, population)
    ref_typ = design(fx / "truth.model.json", "reference_typical", GRID_5, {"kind": "typical"})
    ref_doses = [t["selected_value"] for t in ref["group_tables"]]

    sensitivity = {}
    for step in (5, 10, 25):
        grid = [float(d) for d in range(step, 201, step)]
        r = design(fx / "truth.model.json", f"granularity_{step}mg", grid, population)
        sensitivity[step] = {"doses": [t["selected_value"] for t in r["group_tables"]],
                             "loss": [min(x for x in t["loss"] if x is not None) for t in r["group_tables"]]}

    fitted_bands = design(fx / "truth.model.json", "fitted_bands", GRID_5, population, {
        "strategy": {"kind": "ordered_band_dp", "decision": "dose", "min_group_size": max(cfg["population"] // 60, 2),
                     "cutpoint_candidates": [round(w, 3) for w in weights[cfg["population"] // 40::cfg["population"] // 40]]}})

    # Every trial re-selects with the same request against its own re-estimated model. Each finished trial is
    # appended to trials.jsonl so a long run can resume; failed trials are recorded like any other.
    ckpt = rp / "trials.jsonl"
    done = {}
    if args.resume and ckpt.exists():
        for line in ckpt.read_text().splitlines():
            t = json.loads(line)
            done[t["trial"]] = t
    else:
        ckpt.write_bytes("".encode())
    started = time.time()
    with tempfile.TemporaryDirectory() as work:
        request = design_request(GRID_5, population)
        todo = [i for i in range(cfg["trials"]) if i not in done]
        for i in todo:
            tdir = Path(work) / f"trial-{i:04d}"
            tdir.mkdir(parents=True, exist_ok=True)
            write_json(tdir / "design.request.json", request)
        with cf.ThreadPoolExecutor(args.workers) as pool, open(ckpt, "a", newline="\n") as log:
            futures = [pool.submit(one_trial, binary, root, work, i, ref_doses, pop_events, GRID_5,
                                   cfg["trial_children"], population) for i in todo]
            for k, f in enumerate(cf.as_completed(futures), 1):
                t = f.result()
                done[t["trial"]] = t
                log.write(json.dumps(t) + "\n")
                log.flush()
                if k % 10 == 0 or k == len(todo):
                    elapsed = time.time() - started
                    print(f"  {k}/{len(todo)} trials, {elapsed / 60:.1f} min, ETA {(elapsed / k) * (len(todo) - k) / 60:.1f} min", flush=True)
        trials = [done[i] for i in range(cfg["trials"])]
    wall_seconds = time.time() - started

    accurate = [[None] * 6 for _ in trials]
    for t, row in zip(trials, accurate):
        # A fit that did not converge stays in the denominator and cannot count as accurate.
        if t["doses"] is not None and t["converged"]:
            for b in range(6):
                ratio = t["doses"][b] / ref_doses[b]
                row[b] = ACCURATE[0] <= ratio <= ACCURATE[1]
    n = len(trials)
    per_band = [sum(1 for row in accurate if row[b]) / n for b in range(6)]
    all_ok = sum(1 for row in accurate if all(v is True for v in row)) / n
    summary = {
        "tier": args.tier, **cfg, "reference_doses": ref_doses,
        "reference_doses_typical_subjects": [t["selected_value"] for t in ref_typ["group_tables"]],
        "band_sizes": [t["subjects"] for t in ref["group_tables"]],
        "accuracy_rule": {"ratio_low": ACCURATE[0], "ratio_high": ACCURATE[1]},
        "per_band_accuracy": per_band, "study_power": all_ok, "adequate_power_threshold": ADEQUATE_POWER,
        "trials_converged": sum(1 for t in trials if t["converged"]), "trials_failed": sum(1 for t in trials if t["doses"] is None),
        "trials": trials, "trial_loop_wall_seconds": wall_seconds, "workers": args.workers, "granularity": sensitivity,
        "fitted_bands": fitted_bands["band_dp"], "fixed_band_loss": [min(x for x in t["loss"] if x is not None) for t in ref["group_tables"]],
    }
    write_json(rp / f"workflow_{args.tier}.json", summary)
    print(f"[{args.tier}] reference doses {ref_doses}; per-band accuracy {[round(v, 2) for v in per_band]}; "
          f"power {all_ok:.2f} ({n} trials, {summary['trials_failed']} failed)")


if __name__ == "__main__":
    main()
