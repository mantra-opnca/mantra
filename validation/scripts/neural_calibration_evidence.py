#!/usr/bin/env python3
"""Issue #103: calibration of fitted covariate networks, run as
`validation/neural_calibration/predeclared.json` declares it.

Simulates data sets again and again from the covariate truth of `validation/neural_prediction`,
fits each with the 31-weight network (penalty sd 0.3) and the mechanistic form through `mantra fit`,
and measures how often the reported intervals cover the truth: the default uncertainty step's 90%
Wald intervals for the parameters beside the network (conditional on the weights), subject-bootstrap
90% intervals for the learned typical clearance, and 90% prediction intervals for held-out subjects
from `mantra simulate` of each fitted model. Writes `validation/neural_calibration/reports/
neural_calibration.json`, from which `render_neural_calibration.py` draws the page.

Fits run four at a time on three threads each (a fit's result does not depend on its thread
count). Finished fits are appended to `target/neural_calibration.checkpoint.jsonl` and resumed at
the same clean revision. `--preview` runs 4 data sets, 4 bootstrap refits and short budgets into
`target/neural_calibration_preview.json`, never the committed report. On demand: `just on-demand
neural-calibration`, about two to three hours.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402
from network_eval import evaluate as network_eval  # noqa: E402
from neural_prediction_evidence import (  # noqa: E402
    COVARIATES, MANTRA, check_covariate_network, covariate_design, covariate_mechanistic,
    covariate_network, covariate_truth, held_out, mantra, run, simulate_into, stop_of,
    weight_prior, write)

STUDY = ROOT / "validation/neural_calibration"
DRIVER = "validation/scripts/neural_calibration_evidence.py"
RESUME_VARIABLE = "NEURAL_CALIBRATION_RESUME_FROM"
Z90 = 1.6448536269514722
TRUTH = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1,
         "THETA_WT": 0.75, "F0": 0.3, "C50": 55.0,
         "omega_variance[ETA_CL]": 0.09, "omega_covariance[ETA_V,ETA_CL]": 0.01,
         "omega_variance[ETA_V]": 0.09, "omega_covariance[ETA_KA,ETA_CL]": 0.0,
         "omega_covariance[ETA_KA,ETA_V]": 0.0, "omega_variance[ETA_KA]": 0.16}
MIDDLE = {name: (lo + hi) / 2 for name, _, lo, hi in COVARIATES}
GRID = ([{"WT": wt, "AGE": MIDDLE["AGE"], "CRCL": crcl, "ALB": MIDDLE["ALB"]}
         for wt in (50.0, 70.0, 100.0) for crcl in (20.0, 60.0, 130.0)]
        + [{"WT": 114.0, "AGE": 20.0, "CRCL": 17.0, "ALB": 29.0}])
SLICES = {
    "CRCL": [{"WT": 70.0, "AGE": MIDDLE["AGE"], "CRCL": float(c), "ALB": MIDDLE["ALB"]}
             for c in np.linspace(15.0, 150.0, 51)],
    "WT": [{"WT": float(w), "AGE": MIDDLE["AGE"], "CRCL": 90.0, "ALB": MIDDLE["ALB"]}
           for w in np.linspace(45.0, 115.0, 51)],
}
SLICE_DATA_SETS = (1, 2, 3, 4)


def matrix(points):
    return np.array([[p[name] for name, *_ in COVARIATES] for p in points])


def truth_clearance(points):
    x = matrix(points)
    wt, crcl = x[:, 0], x[:, 2]
    return 4.0 * (wt / 70.0) ** 0.75 * (0.3 + 0.7 * crcl ** 2 / (55.0 ** 2 + crcl ** 2))


def typical_clearance(arm, scientific_model, points):
    p = {q["id"]: q["value"] for q in scientific_model["parameters"]}
    x = matrix(points)
    if arm == "network":
        return p["CL"] * network_eval(scientific_model, "EFF", x)[:, 0]
    wt, crcl = x[:, 0], x[:, 2]
    return (p["CL"] * (wt / 70.0) ** p["THETA_WT"]
            * (p["F0"] + (1.0 - p["F0"]) * crcl ** 2 / (p["C50"] ** 2 + crcl ** 2)))


def to_natural(descriptor, coordinate):
    chart = descriptor["chart"]
    if chart == "log_positive":
        return math.exp(coordinate)
    if chart == "identity_euclidean":
        return coordinate
    if chart == "scaled_logit_bounded":
        lo, hi = descriptor["lower_bound"], descriptor["upper_bound"]
        if -coordinate > 700.0:
            # exp would overflow: the endpoint is the bound itself (an unchanged value wherever
            # the formula below is finite)
            return lo
        return lo + (hi - lo) / (1.0 + math.exp(-coordinate))
    raise SystemExit(f"no natural map for chart {chart} ({descriptor['parameter']})")


def intervals(uncertainty):
    """The declared 90% interval of every parameter the study assesses, `[lower, upper,
    estimate]`."""
    out = {}
    for summary in uncertainty["parameter_summaries"]:
        descriptor = summary["descriptor"]
        name = descriptor["parameter"]
        if name not in TRUTH:
            continue
        natural, coordinate = summary["natural"], summary["coordinate"]
        if descriptor["kind"].startswith("omega"):
            sd = natural["standard_deviation"]
            out[name] = [natural["estimate"] - Z90 * sd, natural["estimate"] + Z90 * sd,
                         natural["estimate"]]
        else:
            sd = coordinate["standard_deviation"]
            out[name] = [to_natural(descriptor, coordinate["estimate"] - Z90 * sd),
                         to_natural(descriptor, coordinate["estimate"] + Z90 * sd),
                         natural["estimate"]]
    return out


class Checkpoint:
    """Finished fits, one JSON line each, resumed only at the same clean revision, or at the
    revision `RESUME_VARIABLE` names when the tree is clean and nothing but this driver changed
    since it (`carried_from` then records it, with every key computed in this run)."""

    def __init__(self, path, stamp):
        self.path, self.stamp, self.done, self.lock = path, stamp, {}, threading.Lock()
        self.carried_from, self.computed = None, []
        if path.exists():
            lines = path.read_text().splitlines()
            header = json.loads(lines[0]) if lines else None
            if header != {"stamp": stamp}:
                header = self.carried(header, stamp)
            if header is not None and not stamp.get("working_tree_dirty", True):
                for line in lines[1:]:
                    entry = json.loads(line)
                    self.done[entry["key"]] = entry["value"]
                print(f"resuming {len(self.done)} finished fits from {path}", flush=True)
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((json.dumps({"stamp": stamp}) + "\n").encode())

    def carried(self, header, stamp):
        """The old header when `RESUME_VARIABLE` names its revision and the driver is the only
        file changed between it and this clean head; otherwise None (a fresh start)."""
        named = os.environ.get(RESUME_VARIABLE)
        if not named or not header or stamp.get("working_tree_dirty", True):
            return None
        old = header.get("stamp", {})
        if old.get("working_tree_dirty", True) or not old.get("head", "").startswith(named):
            raise SystemExit(f"{RESUME_VARIABLE}={named} does not name the checkpoint's clean "
                             f"revision {old.get('head')}")
        changed = subprocess.run(
            ["git", "-C", str(ROOT), "--no-optional-locks", "diff", "--name-only", old["head"],
             stamp["head"]], check=True, capture_output=True, text=True).stdout.split()
        if changed != [DRIVER]:
            raise SystemExit(f"cannot carry the checkpoint from {old['head']}: {changed} changed")
        self.carried_from = {"head": old["head"], "changed": changed}
        print(f"carrying the checkpoint from {old['head']} ({changed} changed)", flush=True)
        return header

    def get(self, key, compute):
        with self.lock:
            if key in self.done:
                return self.done[key]
        value = compute()
        with self.lock:
            self.done[key] = value
            self.computed.append(key)
            with self.path.open("a", newline="\n") as handle:
                handle.write(json.dumps({"key": key, "value": value}) + "\n")
        return value


def fit(model, events, prior, fits, slices):
    """One `mantra fit`, compact: its stop, the declared intervals, the typical clearance at the
    grid (and on the slices when asked) and the fitted scientific model."""
    argv = [MANTRA, "fit", model, events, "--optimizer", fits["optimizer"],
            "--max-iterations", fits["max_iterations"], "--threads", fits["threads"]]
    if prior is not None:
        argv += ["--population-prior", prior]
    out, seconds, error = run(argv, fits["timeout_seconds"], fits["memory_budget_bytes"])
    if error:
        return {"status": error if error in ("timeout", "memory_budget") else "failed",
                "error": error, "seconds": round(seconds, 1)}
    result = json.loads(out)
    arm = "network" if result["model"].get("networks") else "mechanistic"
    entry = {"status": "ok", "seconds": round(seconds, 1), "objective": result["objective"],
             "iterations": len(result["iterations"]),
             "stop": stop_of(result, fits["max_iterations"]),
             "grid": typical_clearance(arm, result["model"], GRID).tolist(),
             "model": result["model"]}
    if slices:
        entry["slices"] = {k: typical_clearance(arm, result["model"], v).tolist()
                           for k, v in SLICES.items()}
    if result.get("uncertainty_unavailable"):
        entry["uncertainty"] = {"status": "unavailable",
                                "reason": result["uncertainty_unavailable"]}
    elif result.get("uncertainty"):
        u = result["uncertainty"]
        entry["uncertainty"] = {
            "status": "ok", "intervals": intervals(u),
            "qualified": u["qualification"]["qualified"],
            "conditional_on_network_weights": bool(u.get("conditional_on_network_weights"))}
    else:
        entry["uncertainty"] = {"status": "none"}
    return entry


def pit(model, held, seed, replicates):
    """Each held-out observation's PIT under `model`'s simulation of the held-out design."""
    observed = {(r["subject"], r["source_row"]): r["value"]
                for r in json.loads(Path(held).read_text())["records"]
                if r["kind"] == "observation"}
    report = json.loads(mantra("simulate", model, held, "--replicates", replicates,
                               "--seed", seed))
    below = dict.fromkeys(observed, 0.0)
    for record in report["records"]:
        key = (record["subject"], record["source_row"])
        if key in below:
            y, s = observed[key], record["simulated_observation"]
            below[key] += 1.0 if s < y else 0.5 if s == y else 0.0
    values = np.array([below[k] / replicates for k in observed])
    return {"coverage": float(np.mean((values >= 0.05) & (values <= 0.95))),
            "histogram": np.histogram(values, bins=10, range=(0.0, 1.0))[0].tolist(),
            "observations": len(values)}


def resample(document, r, b, subjects):
    """The b-th subject bootstrap of data set r: subjects drawn with replacement, each draw its
    own relabelled subject, rows renumbered."""
    ids = sorted({rec["subject"] for rec in document["records"]})
    by_subject = {s: [rec for rec in document["records"] if rec["subject"] == s] for s in ids}
    draws = np.random.default_rng([103, r, b]).integers(0, len(ids), subjects)
    records, row = [], 0
    for k, index in enumerate(draws):
        for rec in by_subject[ids[index]]:
            records.append(dict(rec, subject=f"{ids[index]}_{k}", source_row=row))
            row += 1
    return dict(document, records=records)


def band(n, level=0.9):
    return [int(binom.ppf(0.025, n, level)), int(binom.ppf(0.975, n, level))]


def summarize(report, declared, minimum_refits=30):
    data_sets, boot = report["data_sets"], report["bootstrap"]
    n, nb = len(data_sets), len(boot)
    summary = {"band": {str(n): band(n), str(nb): band(nb)}}
    measures = declared["measures"]["parameter_intervals"]
    shared, mech_only = measures["shared"], list(measures["mechanistic_only"])
    parameters = {}
    for arm, names in (("network", shared), ("mechanistic", shared + mech_only)):
        parameters[arm] = {}
        for name in names:
            covered, missing, below, above = 0, 0, 0, 0
            for d in data_sets:
                entry = d[arm]
                u = entry.get("uncertainty", {}) if entry["status"] == "ok" else {}
                if u.get("status") != "ok" or name not in u["intervals"]:
                    missing += 1
                    continue
                lo, hi, _ = u["intervals"][name]
                if TRUTH[name] < lo:
                    above += 1
                elif TRUTH[name] > hi:
                    below += 1
                else:
                    covered += 1
            estimates = [d[arm]["uncertainty"]["intervals"][name][2] for d in data_sets
                         if d[arm]["status"] == "ok" and
                         d[arm].get("uncertainty", {}).get("status") == "ok" and
                         name in d[arm]["uncertainty"]["intervals"]]
            parameters[arm][name] = {
                "covered": covered, "of": n, "missing": missing,
                "interval_above_truth": above, "interval_below_truth": below,
                "mean_estimate": float(np.mean(estimates)) if estimates else None,
                "truth": TRUTH[name]}
    summary["parameters"] = parameters
    truth_grid = truth_clearance(GRID)
    curve = {}
    minimum = declared["measures"]["learned_curve"]["failed_refits"]
    for arm in ("network", "mechanistic"):
        counts, failed, short = [0] * len(GRID), [], 0
        for item in boot:
            ok = [e["grid"] for e in item[arm] if e["status"] == "ok"]
            failed.append(len(item[arm]) - len(ok))
            if len(ok) < minimum_refits:
                short += 1
                continue
            lo, hi = np.quantile(np.array(ok), [0.05, 0.95], axis=0)
            for g in range(len(GRID)):
                counts[g] += int(lo[g] <= truth_grid[g] <= hi[g])
        curve[arm] = {"covered": counts, "of": nb, "failed_refits": failed,
                      "data_sets_short_of_refits": short, "minimum_refits": minimum_refits,
                      "rule": minimum}
    summary["learned_curve"] = curve
    prediction = {}
    for arm in ("truth", "network", "mechanistic"):
        values = [d["pit"][arm]["coverage"] if d["pit"].get(arm) else 0.0 for d in data_sets]
        prediction[arm] = {"mean_coverage": float(np.mean(values)),
                           "missing": sum(1 for d in data_sets if not d["pit"].get(arm)),
                           "histogram": np.sum([d["pit"][arm]["histogram"] for d in data_sets
                                                if d["pit"].get(arm)], axis=0).tolist()}
    summary["prediction"] = prediction
    lo100, hi100 = band(n)
    lo40, hi40 = band(nb)
    gates = {
        "K0_harness": (0.885 <= prediction["truth"]["mean_coverage"] <= 0.915 and
                       all(lo100 <= v["covered"] <= hi100
                           for v in parameters["mechanistic"].values())),
        "C1_conditional_parameters": all(lo100 <= v["covered"] <= hi100
                                         for v in parameters["network"].values()),
        "C2_learned_curve": all(lo40 <= c <= hi40 for c in curve["network"]["covered"]),
        "C3_prediction": abs(prediction["network"]["mean_coverage"]
                             - prediction["truth"]["mean_coverage"]) <= 0.02,
    }
    summary["gates"] = gates
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true",
                        help="4 data sets, 4 refits, short budgets, written under target/")
    args = parser.parse_args()
    declared = json.loads((STUDY / "predeclared.json").read_text())
    fits = dict(declared["fits"])
    count = declared["data_sets"]["count"]
    curve = declared["measures"]["learned_curve"]
    boot_sets, boot_reps = 40, curve["replicates"]
    replicates, minimum_refits = 200, 30
    if args.preview:
        count, boot_sets, boot_reps, replicates, minimum_refits = 4, 4, 4, 50, 3
        fits["max_iterations"] = 200
    stamp = provenance(ROOT)
    tag = "_preview" if args.preview else ""
    checkpoint = Checkpoint(ROOT / f"target/neural_calibration{tag}.checkpoint.jsonl",
                            {k: stamp.get(k) for k in ("head", "working_tree_dirty")})
    tmp = Path(tempfile.mkdtemp(prefix="neural_calibration_"))
    try:
        truth = tmp / "truth.model.json"
        covariate_truth(truth, 0.09)
        builders = {"network": lambda m: covariate_network(m, 1, gain=0.01),
                    "mechanistic": covariate_mechanistic}
        built, priors = {}, {}
        for arm, build in builders.items():
            built[arm] = tmp / f"{arm}.model.json"
            build(built[arm])
        priors["network"] = tmp / "network.prior.json"
        weight_prior(built["network"], priors["network"], 0.3, "EFF_")
        priors["mechanistic"] = None
        train, held = {}, {}
        for r in range(1, count + 1):
            train[r], held[r] = tmp / f"train{r}.events.json", tmp / f"held{r}.events.json"
            simulate_into(truth, covariate_design(200), train[r], 5000 + r)
            simulate_into(truth, covariate_design(100, first=1000), held[r], 6000 + r)

        def data_set_fit(r, arm):
            def compute():
                entry = fit(built[arm], train[r], priors[arm], fits,
                            slices=r in SLICE_DATA_SETS)
                if entry["status"] == "ok":
                    fitted = tmp / f"{arm}{r}.fitted.model.json"
                    package = json.loads(built[arm].read_text())
                    package["scientific_model"] = entry["model"]
                    write(fitted, package)
                    entry["held_out_nll"], typical = held_out(fitted, held[r])
                    if arm == "network":
                        entry["network_check"] = check_covariate_network(
                            {"parameters": {p["id"]: p["value"]
                                            for p in entry["model"]["parameters"]},
                             "fitted": str(fitted), "typical": typical}, held[r])
                    entry["pit"] = pit(fitted, held[r], 8000 + r, replicates)
                return entry
            entry = checkpoint.get(f"fit/{arm}/{r}", compute)
            print("fit", arm, r, entry["status"], entry.get("stop"), entry.get("seconds"),
                  flush=True)
            return entry

        with ThreadPoolExecutor(fits["concurrent_fits"]) as pool:
            futures = {(r, arm): pool.submit(data_set_fit, r, arm)
                       for r in range(1, count + 1) for arm in builders}
            results = {k: f.result() for k, f in futures.items()}
        truth_pit = {r: checkpoint.get(f"pit/truth/{r}",
                                       lambda r=r: pit(truth, held[r], 8000 + r, replicates))
                     for r in range(1, count + 1)}

        def refit(r, b, arm):
            def compute():
                start = tmp / f"{arm}{r}.start.model.json"
                if not start.exists():
                    package = json.loads(built[arm].read_text())
                    package["scientific_model"] = results[(r, arm)]["model"]
                    write(start, package)
                events = tmp / f"boot{r}_{b}_{arm}.events.json"
                write(events, resample(json.loads(train[r].read_text()), r, b, 200))
                entry = fit(start, events, priors[arm], fits, slices=r in SLICE_DATA_SETS)
                events.unlink()
                entry.pop("model", None)
                entry.pop("uncertainty", None)
                return entry
            entry = checkpoint.get(f"boot/{arm}/{r}/{b}", compute)
            print("boot", arm, r, b, entry["status"], entry.get("stop"), entry.get("seconds"),
                  flush=True)
            return entry

        boot_keys = [(r, b, arm) for r in range(1, boot_sets + 1) for b in range(boot_reps)
                     for arm in builders if results[(r, arm)]["status"] == "ok"]
        with ThreadPoolExecutor(fits["concurrent_fits"]) as pool:
            futures = {k: pool.submit(refit, *k) for k in boot_keys}
            boots = {k: f.result() for k, f in futures.items()}

        report = {"schema": "mantra.neural-calibration-report/v1", "provenance": stamp,
                  "predeclared": declared, "preview": args.preview,
                  "replicates": {"data_sets": count, "bootstrap_data_sets": boot_sets,
                                 "bootstrap_refits": boot_reps,
                                 "prediction_replicates": replicates},
                  "grid": GRID, "grid_truth": truth_clearance(GRID).tolist(),
                  "slices": SLICES,
                  "slice_truth": {k: truth_clearance(v).tolist() for k, v in SLICES.items()},
                  "data_sets": [], "bootstrap": []}
        if checkpoint.carried_from:
            report["checkpoint_carried_from"] = {**checkpoint.carried_from,
                                                 "computed_at_head": sorted(checkpoint.computed)}
        for r in range(1, count + 1):
            item = {"r": r, "pit": {"truth": truth_pit[r]}}
            for arm in builders:
                entry = dict(results[(r, arm)])
                entry.pop("model", None)
                item["pit"][arm] = entry.pop("pit", None)
                item[arm] = entry
            report["data_sets"].append(item)
        for r in range(1, boot_sets + 1):
            report["bootstrap"].append({"r": r, **{
                arm: [boots[(r, b, arm)] for b in range(boot_reps) if (r, b, arm) in boots]
                for arm in builders}})
        report["summary"] = summarize(report, declared, minimum_refits)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = (ROOT / "target/neural_calibration_preview.json" if args.preview
           else STUDY / "reports/neural_calibration.json")
    write(out, report)
    print(out, json.dumps(report["summary"]["gates"]), flush=True)


if __name__ == "__main__":
    main()
