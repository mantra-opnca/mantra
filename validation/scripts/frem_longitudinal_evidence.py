#!/usr/bin/env python3
"""Longitudinal FREM (issue #212, Stage 2): recovery of the weight/paracetamol example with its
controls, uncertainty propagation, history-conditioned prediction and runtime.

`python3 validation/scripts/frem_longitudinal_evidence.py . --mode smoke|full` simulates
populations with `frem_weight_pk.py` (the paper's time-varying weight rates with their exact
switch, weight and concentration integrated together by scipy's DOP853; nothing of the engine
generates data) and fits each replicate five ways, as a user would:

- **joint**: the FREM package (`fixtures/weight_pk/weight_pk_frem.model.json`, the composition of
  the weight and PK children flattened by `mantra compose`, with a `frem` trajectory), on a
  document whose weights are `covariate_measurement` records: the trajectory, its random effects
  and the PK fitted together by `LaplaceContinuous`. Its weight input switches on at
  `TLAG_i = TLAGV exp(ETA_TLAG)` under the declared smoothing (issue #303), an approximation of
  the data's exact switch;
- **joint, exact switch**: the same package with the smoothing removed, the data's own model (a
  control: a mode whose switch instant sits at a weight's time has a one-sided curvature there);
- **baseline only**: the PK child alone, weight a time-invariant covariate (the last weight at or
  before the first dose);
- **interpolation**: the PK child with weight a `smooth` (linear) series through the measured
  weights, read as known values;
- **plug-in**: the weight child fitted to the weights alone, then `mantra compose-stage ipp`: the PK
  fitted with each subject's weight trajectory frozen at its empirical Bayes modes.

Every fit is the default `Rtr` with its default uncertainty. Per scenario and arm it reports, for
each estimand, the bias, relative bias, RMSE, the coverage of the 95% interval (on the
coordinate's chart for a fixed effect or residual, on the natural scale for a variance; a
variance's interval on its chart is reported beside it, outside the verdicts), and the mean reported standard error beside the empirical standard deviation of the estimates: an interval
that does not carry the trajectory's uncertainty is narrower than the spread. Failed and
unconverged fits stay in the denominators. Tolerances, declared before the run, apply to the joint
arm; the controls are reported without a verdict.

Scenarios: `rich` (a weight every day from birth) and `sparse` (birth and the first dose, the
paper's design). With two weights per subject the weight variances and the measurement error are
not identified apart (`exactness.json`'s identification section), so the sparse scenario holds the
input rate's variance at its value, as the paper fixed its weight model.

The full tier (`just frem-longitudinal-recovery`, on demand) runs 100 replicates of 60 subjects
per scenario; the smoke tier (`just validation`) runs 2 replicates of 12 subjects on `rich` and
writes only smoke-marked files.
"""
import argparse
import concurrent.futures
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import frem_weight_pk as wpk  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=2)
args = parser.parse_args()

ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
LAYER = ROOT / "validation/frem/longitudinal"
FIX = LAYER / "fixtures/weight_pk"
REP = LAYER / "reports"
ASSETS = LAYER / "assets"
WORK = ROOT / "target/frem-longitudinal" / MODE
MANTRA = ROOT / "target/release/mantra"
SUBJECTS = 12 if SMOKE else 60
REPLICATES = 2 if SMOKE else 100
SCENARIOS = ["rich"] if SMOKE else ["rich", "sparse"]
# The exact-switch control runs in the full tier only: it is the slowest arm, and the every-commit
# slice exercises the switch through the joint arm.
ARMS = [arm for arm in ["joint", "joint_exact", "baseline", "interpolation", "plug_in"]
        if not (SMOKE and arm == "joint_exact")]
JOINT_ARMS = ("joint", "joint_exact")
# The paper's weight constants (its Table III, from an earlier study), held in every fit.
HELD_WEIGHT = ["KINPNA", "KOUTMAX", "KOUTBASE", "KOUTPNA", "T50", "HILL", "TLAGV"]
ARM_LABELS = {"joint": "joint (FREM)", "joint_exact": "joint, exact switch",
              "baseline": "baseline only", "interpolation": "interpolation",
              "plug_in": "plug-in (ipp)"}

PK = ["CL0", "V0", "BWCL", "BWV", "SIGMA_PROP", "omega_variance[ETA_CL]", "omega_variance[ETA_V]"]
WEIGHT = ["W0", "KINBASE", "SIGMA_BW", "omega_variance[ETA_BW0]"]
# The exact-switch control is fitted on the first replicates of each scenario only: it costs about
# 2.4 times a joint fit, and a control needs fewer replicates than the verdicts do.
EXACT_REPLICATES = 20
TRUTH = {
    "CL0": wpk.TRUTH["pk.CL0"], "V0": wpk.TRUTH["pk.V0"], "BWCL": wpk.TRUTH["pk.BWCL"],
    "BWV": wpk.TRUTH["pk.BWV"], "SIGMA_PROP": wpk.TRUTH["pk.SIGMA_PROP"],
    "omega_variance[ETA_CL]": float(wpk.OMEGA[3, 3]), "omega_variance[ETA_V]": float(wpk.OMEGA[4, 4]),
    "W0": wpk.TRUTH["wt.W0"], "KINBASE": wpk.TRUTH["wt.KINBASE"],
    "SIGMA_BW": wpk.TRUTH["wt.SIGMA_BW"],
    "omega_variance[ETA_BW0]": float(wpk.OMEGA[0, 0]), "omega_variance[ETA_KIN]": float(wpk.OMEGA[1, 1]),
}
# Declared before the first run; they apply to the joint arm.
TOLERANCES = {
    "rich": {"relative_bias_fixed": 0.10, "relative_bias_variance": 0.25,
             "coverage": [0.88, 0.99]},
    "sparse": {"relative_bias_fixed": 0.15, "relative_bias_variance": 0.30,
               "coverage": [0.85, 0.99]},
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())


def run(command, timed=False):
    if timed:
        flag = "-l" if platform.system() == "Darwin" else "-v"
        command = ["/usr/bin/time", flag] + command
    start = time.perf_counter()
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    seconds = time.perf_counter() - start
    rss = None
    if timed:
        match = re.search(r"(\d+)\s+maximum resident set size", result.stderr) or \
            re.search(r"Maximum resident set size \(kbytes\): (\d+)", result.stderr)
        if match:
            rss = int(match.group(1)) * (1 if platform.system() == "Darwin" else 1024)
    return result, seconds, rss


def held(*ids, groups=()):
    return {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": i} for i in ids]
            + [{"kind": "random_effect_group", "block": "IIV", "effects": [g]} for g in groups]}


def fit(model, events, held_path, out):
    result, seconds, rss = run([MANTRA, "fit", model, events, "--held-request", held_path], timed=True)
    if result.returncode != 0:
        lines = [l for l in result.stderr.splitlines() if l.startswith("Error")] or \
            result.stderr.strip().splitlines()[-1:]
        return {"status": "failed", "error": lines[0][:300],
                "seconds": seconds, "peak_rss_bytes": rss}
    out.write_bytes(result.stdout.encode())
    return {"status": "ok", "fit": json.loads(result.stdout), "seconds": seconds,
            "peak_rss_bytes": rss}


def estimates(fit_json, prefix):
    """Estimand -> (estimate, interval) from a fit's uncertainty summaries, names without the
    child prefix; the interval on the coordinate's chart for a fixed effect or residual, on the
    natural scale for a variance; `None` without a standard error."""
    out = {}
    for summary in (fit_json.get("uncertainty") or {}).get("parameter_summaries", []):
        d = summary["descriptor"]
        name = d["parameter"]
        bare = name.replace(prefix, "") if prefix else name
        bare = bare.replace("[" + prefix, "[") if prefix else bare
        if bare not in TRUTH:
            continue
        natural = summary.get("natural") or {}
        coordinate = summary.get("coordinate") or {}
        interval = None
        chart_interval = None
        if d["kind"] == "omega_variance":
            sd = natural.get("standard_deviation")
            if sd is not None:
                interval = (natural["estimate"] - 1.96 * sd, natural["estimate"] + 1.96 * sd)
            # Reported beside the declared interval, never in a verdict: the same fit's interval on
            # its chart, where a variance of this diagonal Omega is `exp(2 c)` of its log-Cholesky
            # diagonal coordinate `c`.
            c_sd = coordinate.get("standard_deviation")
            if c_sd is not None:
                assert re.fullmatch(r"omega_log_cholesky_(\d+)_\1", d["coordinate_parameter"]), d
                c = coordinate["estimate"]
                assert abs(np.exp(2 * c) / natural["estimate"] - 1) < 1e-9, (name, c)
                chart_interval = (float(np.exp(2 * (c - 1.96 * c_sd))), float(np.exp(2 * (c + 1.96 * c_sd))))
        else:
            sd = coordinate.get("standard_deviation")
            if sd is not None:
                lo, hi = coordinate["estimate"] - 1.96 * sd, coordinate["estimate"] + 1.96 * sd
                interval = (np.exp(lo), np.exp(hi)) if d["chart"] == "log_positive" else (lo, hi)
        out[bare] = {"estimate": natural.get("estimate"), "standard_error": natural.get("standard_deviation"),
                     "interval": interval, "chart_interval": chart_interval}
    # A parameter with no summary (no uncertainty report): its fitted value alone.
    for p in fit_json["model"]["parameters"]:
        bare = p["id"].split(".")[-1]
        if bare in TRUTH and bare not in out:
            out[bare] = {"estimate": p["value"], "standard_error": None, "interval": None,
                         "chart_interval": None}
    return out


def replicate(scenario, index):
    work = WORK / scenario / f"r{index:03d}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    seed = (20261024 + 7919 * index + (0 if scenario == "rich" else 104729)) % (2 ** 32)
    population = wpk.simulate(seed, SUBJECTS, scenario)
    documents = {"joint": wpk.joint_events(population), "baseline": wpk.baseline_events(population),
                 "interpolation": wpk.interpolation_events(population),
                 "composition": wpk.composition_events(population),
                 "weight": wpk.weight_events(population)}
    for name, document in documents.items():
        write_json(work / f"{name}.events.json", document)
    # The switch instant's and the input rate's variances are held, as the paper fixed them: under
    # the paper's rates the input is zero for two days and small after, and the weights carry little
    # information about its variance (and in the sparse design, two weights per subject none).
    groups = ["ETA_TLAG", "ETA_KIN"]
    write_json(work / "held_joint.json",
               held("pk.BWREF", *[f"wt.{p}" for p in HELD_WEIGHT], groups=[f"wt.{g}" for g in groups]))
    write_json(work / "held_pk.json", held("BWREF"))
    write_json(work / "held_weight.json", held(*HELD_WEIGHT, groups=groups))
    outcome = {"replicate": index, "seed": seed, "arms": {}}
    arms = outcome["arms"]
    arms["joint"] = fit(FIX / "weight_pk_frem.model.json", work / "joint.events.json",
                        work / "held_joint.json", work / "fit_joint.json")
    if "joint_exact" in ARMS and index < EXACT_REPLICATES:
        arms["joint_exact"] = fit(FIX / "weight_pk_frem_exact_switch.model.json",
                                  work / "joint.events.json", work / "held_joint.json",
                                  work / "fit_joint_exact.json")
    arms["baseline"] = fit(FIX / "pk.model.json", work / "baseline.events.json",
                           work / "held_pk.json", work / "fit_baseline.json")
    arms["interpolation"] = fit(FIX / "pk_interpolated.model.json", work / "interpolation.events.json",
                                work / "held_pk.json", work / "fit_interpolation.json")
    upstream = fit(FIX / "weight.model.json", work / "weight.events.json", work / "held_weight.json",
                   work / "fit_weight.json")
    if upstream["status"] != "ok":
        arms["plug_in"] = {"status": "failed", "error": "upstream weight fit: " + upstream["error"],
                           "seconds": upstream["seconds"], "peak_rss_bytes": upstream["peak_rss_bytes"]}
    else:
        write_json(work / "ipp.request.json", {"schema_version": "mantra.composition-stage/v1alpha1",
                                               "mode": "ipp", "upstream": "wt"})
        stage, _, _ = run([MANTRA, "compose-stage", work / "ipp.request.json",
                           "--composition", FIX / "weight_pk.composition.json",
                           "--child", f"wt={FIX / 'weight.model.json'}",
                           "--child", f"pk={FIX / 'pk.model.json'}",
                           "--events", work / "composition.events.json",
                           "--upstream-fit", work / "fit_weight.json", "--out-dir", work / "ipp"])
        if stage.returncode != 0:
            arms["plug_in"] = {"status": "failed", "error": stage.stderr.strip()[-300:]}
        else:
            request = json.loads((work / "ipp/held.json").read_text())
            request["held"].append({"kind": "parameter", "id": "pk.BWREF"})
            write_json(work / "ipp/held_all.json", request)
            arms["plug_in"] = fit(work / "ipp/model.json", work / "ipp/events.json",
                                  work / "ipp/held_all.json", work / "fit_plug_in.json")
            arms["plug_in"]["seconds"] += upstream["seconds"]
            arms["plug_in"]["upstream_weight"] = estimates(upstream["fit"], "")
    for name, arm in arms.items():
        if arm["status"] == "ok":
            fit_json = arm.pop("fit")
            arm["converged"] = fit_json["converged"]
            arm["iterations"] = len(fit_json["iterations"])
            arm["estimates"] = estimates(fit_json, "pk." if name in JOINT_ARMS + ("plug_in",) else "")
            if name in JOINT_ARMS:
                arm["estimates"].update({k: v for k, v in estimates(fit_json, "wt.").items()
                                         if k in WEIGHT})
    return outcome


def summarize(scenario, outcomes):
    rows = []
    for arm in ARMS:
        estimands = PK + (WEIGHT if arm in JOINT_ARMS else [])
        # Every replicate the arm was fitted on (the exact-switch control: the first ones).
        fits = [o["arms"][arm] for o in outcomes if arm in o["arms"]]
        failed = sum(f["status"] != "ok" for f in fits)
        unconverged = sum(f["status"] == "ok" and not f["converged"] for f in fits)
        for estimand in estimands:
            if scenario == "sparse" and estimand == "omega_variance[ETA_KIN]":
                continue
            truth = TRUTH[estimand]
            values, covered, intervals, errors, chart_covered = [], 0, 0, [], 0
            for f in fits:
                if f["status"] != "ok" or estimand not in f["estimates"]:
                    continue
                e = f["estimates"][estimand]
                values.append(e["estimate"])
                if e["interval"] is not None:
                    intervals += 1
                    covered += e["interval"][0] <= truth <= e["interval"][1]
                if e.get("chart_interval") is not None:
                    chart_covered += e["chart_interval"][0] <= truth <= e["chart_interval"][1]
                if e["standard_error"] is not None:
                    errors.append(e["standard_error"])
            values = np.array(values, dtype=float)
            n = len(fits)
            row = {"arm": arm, "estimand": estimand, "truth": truth, "replicates": n,
                   "failed": failed, "unconverged": unconverged, "estimated": int(values.size)}
            if values.size:
                row.update({
                    "mean": float(values.mean()), "bias": float(values.mean() - truth),
                    "relative_bias": float((values.mean() - truth) / truth),
                    "rmse": float(np.sqrt(np.mean((values - truth) ** 2))),
                    "empirical_sd": float(values.std(ddof=1)) if values.size > 1 else None,
                    "mean_standard_error": float(np.mean(errors)) if errors else None,
                    # Coverage over every replicate: a failed fit or one without an interval is a
                    # miss, never left out.
                    "coverage": covered / n, "intervals": intervals,
                })
                if estimand.startswith("omega_variance"):
                    row["chart_coverage"] = chart_covered / n
            if arm == "joint":
                tol = TOLERANCES[scenario]
                variance = estimand.startswith("omega_variance")
                bound = tol["relative_bias_variance" if variance else "relative_bias_fixed"]
                low, high = tol["coverage"]
                bias_ok = values.size > 0 and abs(row["relative_bias"]) <= bound
                coverage_ok = values.size > 0 and low <= row["coverage"] <= high
                row["verdict"] = {"relative_bias_within": bound, "relative_bias_ok": bool(bias_ok),
                                  "coverage_within": [low, high], "coverage_ok": bool(coverage_ok)}
            rows.append(row)
    runtime = {}
    for arm in ARMS:
        fits = [o["arms"][arm] for o in outcomes
                if arm in o["arms"] and o["arms"][arm].get("seconds") is not None]
        runtime[arm] = {
            "median_seconds": float(np.median([f["seconds"] for f in fits])) if fits else None,
            "median_peak_rss_mib": float(np.median([f["peak_rss_bytes"] for f in fits
                                                    if f.get("peak_rss_bytes")]) / 2 ** 20)
            if any(f.get("peak_rss_bytes") for f in fits) else None,
        }
    failures = [{"replicate": o["replicate"], "arm": arm, "error": o["arms"][arm].get("error")}
                for o in outcomes for arm in ARMS
                if arm in o["arms"] and o["arms"][arm]["status"] != "ok"]
    return {"scenario": scenario, "rows": rows, "runtime": runtime, "failures": failures}


def prediction_example(scenario):
    """History-conditioned prediction on replicate 0's first subject: the joint fit's prospective
    prediction from the records up to the first dose, and its retrospective one, of weight and
    concentration on a grid, beside the truth."""
    work = WORK / scenario / "r000"
    population = wpk.simulate((20261024 + (0 if scenario == "rich" else 104729)) % (2 ** 32),
                              SUBJECTS, scenario)
    subject = population[0]
    # On the event axis: every 4 h from birth, every 15 minutes through the dosing (the infusion
    # peaks), the first dose at 0.
    end = subject["pk_times"][-1]
    grid = sorted(set(np.round(np.arange(subject["birth"], end + 1e-9, 4.0), 2).tolist()
                      + np.round(np.arange(0.0, end + 1e-9, 0.25), 2).tolist()
                      + subject["pk_times"]))
    true_weight, _ = wpk.subject_solution(
        wpk.TRUTH, subject["bw0"], subject["kinbase"], subject["tlag"], subject["eta"][3],
        subject["eta"][4], subject["first_dose_age"],
        [round(t - subject["birth"], 10) for t in grid])
    out = {"subject": subject["id"], "birth": subject["birth"], "first_dose": 0.0, "grid": grid,
           "weights": list(zip(subject["wt_times"], subject["wt"])),
           "concentrations": list(zip(subject["pk_times"], subject["conc"])),
           "true_weight": true_weight.tolist()}
    if not (work / "fit_joint.json").exists():
        return out
    for mode, cutoff in [("prospective", 0.0), ("retrospective", None)]:
        request = {"schema_version": "mantra.frem-prediction-request/v1alpha1", "mode": mode,
                   "times": grid, "subjects": [subject["id"]], "replicates": 200,
                   "seed": 20261024, "quantile_probabilities": [0.05, 0.5, 0.95]}
        if cutoff is not None:
            request["cutoff"] = cutoff
        write_json(work / f"predict_{mode}.request.json", request)
        result, seconds, _ = run([MANTRA, "frem", "predict", FIX / "weight_pk_frem.model.json",
                                  work / "joint.events.json", "--fit-result", work / "fit_joint.json",
                                  "--request", work / f"predict_{mode}.request.json"])
        if result.returncode != 0:
            out[mode] = {"error": result.stderr.strip()[-300:]}
            continue
        report = json.loads(result.stdout)
        points = [p for p in report["subjects"][0]["predictions"] if p["kind"] == "requested"]
        out[mode] = {
            "seconds": seconds,
            "parameter_uncertainty": report["parameter_uncertainty"],
            "points": [{"time": p["time"], "endpoint": p["endpoint"], "at_mode": p["at_mode"],
                        "quantiles": p["quantiles"]} for p in points],
        }
    return out


def figures(report):
    style.use()
    ASSETS.mkdir(parents=True, exist_ok=True)
    estimands = ["CL0", "V0", "BWCL", "BWV"]
    colors = {"joint": style.TEAL, "joint_exact": style.PINK, "baseline": style.ORANGE,
              "interpolation": style.BLUE, "plug_in": style.PURPLE}
    scenarios = report["scenarios"]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.2 * len(scenarios), 3.6), squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        width = 0.16
        for k, arm in enumerate(ARMS):
            rows = {r["estimand"]: r for r in scenario["rows"] if r["arm"] == arm}
            values = [100 * rows[e].get("relative_bias", np.nan) for e in estimands]
            ax.bar(np.arange(len(estimands)) + (k - (len(ARMS) - 1) / 2) * width, values, width,
                   color=colors[arm], label=ARM_LABELS[arm])
        ax.axhline(0, color=style.TEXT_LIGHT, lw=0.8)
        ax.set_xticks(range(len(estimands)), estimands)
        ax.set_ylabel("relative bias (%)")
        ax.set_title(f"{scenario['scenario']}: PK estimates by arm")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "recovery-bias", "svg", MODE))
    plt.close(fig)

    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.2 * len(scenarios), 3.6), squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        width = 0.16
        for k, arm in enumerate(ARMS):
            rows = {r["estimand"]: r for r in scenario["rows"] if r["arm"] == arm}
            ratio = [(rows[e].get("mean_standard_error") or np.nan) / (rows[e].get("empirical_sd") or np.nan)
                     for e in estimands]
            ax.bar(np.arange(len(estimands)) + (k - (len(ARMS) - 1) / 2) * width, ratio, width, color=colors[arm],
                   label=ARM_LABELS[arm])
        ax.axhline(1, color=style.TEXT_LIGHT, lw=0.8)
        ax.set_xticks(range(len(estimands)), estimands)
        ax.set_ylabel("mean reported SE / empirical SD")
        ax.set_title(f"{scenario['scenario']}: is the uncertainty carried?")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "recovery-uncertainty", "svg", MODE))
    plt.close(fig)

    example = report.get("prediction")
    if example and "retrospective" in example and "points" in example["retrospective"]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, endpoint, label in [(axes[0], "wt.BW_OBS", "weight (kg)"),
                                    (axes[1], "pk.CONC", "paracetamol (mg/L)")]:
            for mode, color in [("prospective", style.ORANGE), ("retrospective", style.TEAL)]:
                points = [p for p in example[mode]["points"] if p["endpoint"] == endpoint]
                t = [p["time"] for p in points]
                ax.fill_between(t, [p["quantiles"][0] for p in points], [p["quantiles"][2] for p in points],
                                color=color, alpha=0.2, lw=0)
                ax.plot(t, [p["at_mode"] for p in points], color=color, label=f"{mode}, 90% band")
            observed = example["weights"] if endpoint == "wt.BW_OBS" else example["concentrations"]
            ax.plot(*zip(*observed), "o", color=style.TEXT_LIGHT, ms=3, label="observed")
            if endpoint == "wt.BW_OBS":
                ax.plot(example["grid"], example["true_weight"], "--", color=style.TEXT_LIGHT, lw=0.8,
                        label="true trajectory")
            ax.axvline(example["first_dose"], color=style.TEXT_MUTED, lw=0.8, ls=":")
            if endpoint == "pk.CONC":
                ax.set_xlim(example["first_dose"] - 2.0, example["grid"][-1] + 1.0)
            ax.set_xlabel("hours from the first dose")
            ax.set_ylabel(label)
        axes[0].legend(fontsize=7)
        axes[0].set_title(f"{example['subject']}: prospective from the first dose vs retrospective")
        fig.tight_layout()
        fig.savefig(evidence_tier.asset_path(ASSETS, "prediction", "svg", MODE))
        plt.close(fig)


def main():
    tasks = [(s, r) for s in SCENARIOS for r in range(REPLICATES)]
    results = {s: [] for s in SCENARIOS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for (s, r), outcome in zip(tasks, pool.map(lambda t: replicate(*t), tasks)):
            results[s].append(outcome)
    report = {
        "schema_version": "mantra.frem-longitudinal-recovery/v1alpha1",
        "mode": MODE,
        "subjects": SUBJECTS,
        "replicates": REPLICATES,
        "truth": TRUTH,
        "held": ["pk.BWREF"] + [f"wt.{p}" for p in HELD_WEIGHT]
        + ["omega[wt.ETA_TLAG]", "omega[wt.ETA_KIN]"],
        "exact_switch_replicates": min(EXACT_REPLICATES, REPLICATES),
        "smoothing_width_h": wpk.SMOOTHING_WIDTH_H,
        "tolerances": TOLERANCES,
        "design": {"dose_mg": wpk.DOSE_MG, "infusion_h": wpk.INFUSION_H, "interval_h": wpk.INTERVAL_H,
                   "doses": wpk.DOSES, "pk_after_first": wpk.PK_AFTER_FIRST,
                   "pk_after_last": wpk.PK_AFTER_LAST},
        "scenarios": [summarize(s, results[s]) for s in SCENARIOS],
        "prediction": prediction_example(SCENARIOS[-1] if not SMOKE else "rich"),
    }
    figures(report)
    if not SMOKE:
        evidence_provenance.stamp(report, ROOT)
    write_json(evidence_tier.report_path(REP, "recovery", MODE), report)


main()
