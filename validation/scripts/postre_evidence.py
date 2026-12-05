#!/usr/bin/env python3
"""Likelihood-surface covariate identification (issue #318): Layer B simulation evidence.

`python3 validation/scripts/postre_evidence.py . --mode smoke|full` simulates populations with numpy
(`score_study_common.simulate_population`: a closed-form one-compartment IV bolus; nothing of the
engine generates data), fits the null model with `mantra fit`, and runs on the same candidate
dictionary (CL by WT, AGE, BSA and SEX; V by WT, each linear on its chart or by treatment contrasts):

- PostRe under both reference arms (`mantra postre bank|select|refit`, arm G `gaussian_map` and arm H
  `horseshoe`), the selection's structure, with the refits of the structures it names;
- a stepwise covariate model by direct fitting (forward at chi-square 3.84, backward at 6.63, every
  model fitted by `mantra fit` from the dictionary's own `add_covariate_term` operations);
- PostRe arm G with the chi-square-scaled tolerance (`postre_Gs`, the rework Gate 1 asked for);
- the posterior-summary method of Ooka et al. (`ooka_comparator.py`, as published: MCMC summaries,
  the variance-matching penalty, stepwise LRT);
- empirical-Bayes regression (each subject's conditional mode regressed on the same columns by
  forward OLS at p < 0.05, numpy only);
- the covariate score screen (`mantra screen-covariates`, issue #85, Laplace expected information,
  alpha 0.05).

- the conventional COSSAC, SAMBA and covSAMBA on exact fits (`mantra search-covariates`, issue #365),
  under `LaplaceContinuous` refits and, in the smoke tier, under SAEM fits scored by importance
  sampling (`_saem`, a short declared schedule).

`--reuse REPORT --run METHOD ...` adds conventional methods to a recorded run: each replicate is
simulated and its base model fitted again, checked against the recorded row (its empirical-Bayes
regression's selection, and the base model's objective within 1e-6 where the row's refits hold the
base structure), only the named methods are run, and every other number is carried over from
REPORT, measured at its revision.

Per scenario and method it reports the pair-level true-positive and false-positive rates, the share
of replicates whose selected set is exactly the truth, failures by stage (kept in the denominators),
and wall cost; for PostRe, the surface's fidelity (the recycled objective against the exact
frozen-nuisance one at each refitted structure's start) and the refit decomposition. The full tier
(on demand) runs every scenario with more replicates; the smoke tier (`just validation`) runs two
scenarios once and writes only smoke-marked files.
"""
import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
import ooka_comparator  # noqa: E402
from score_study_common import RICH, SPARSE, null_model, run, simulate_population, write_json  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
parser.add_argument("--reuse", help="a report of this study whose rows are carried over")
parser.add_argument("--run", nargs="*", default=[], help="with --reuse: the conventional methods to run")
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/postre"
REP = DIR / "reports"
WORK = ROOT / "target/postre_evidence" / MODE
for d in (REP, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"

SCENARIOS = {
    "null": {"n": 60, "times": RICH, "effect": None, "truth": []},
    "null_sparse": {"n": 40, "times": SPARSE, "effect": None, "truth": []},
    "wt_power_025": {"n": 60, "times": RICH, "effect": ("wt_power", 0.25), "truth": ["CL_i~WT"]},
    "wt_power_075": {"n": 60, "times": RICH, "effect": ("wt_power", 0.75), "truth": ["CL_i~WT"]},
    "wt_power_075_sparse": {"n": 40, "times": SPARSE, "effect": ("wt_power", 0.75), "truth": ["CL_i~WT"]},
    "wt_step": {"n": 60, "times": RICH, "effect": ("wt_step", 0.4), "truth": ["CL_i~WT"]},
    "sex": {"n": 60, "times": RICH, "effect": ("sex", 0.3), "truth": ["CL_i~SEX"]},
}
SMOKE_SCENARIOS = ["null", "wt_power_075"]
REPLICATES = 1 if SMOKE else 20
SEED = {name: 318_000 + 1_000 * k for k, name in enumerate(SCENARIOS)}
GROUPS = [
    ("CL_i", "WT", {"kind": "linear", "reference": 70.0}, {"kind": "log"}),
    ("CL_i", "AGE", {"kind": "linear", "reference": 50.0}, {"kind": "log"}),
    ("CL_i", "BSA", {"kind": "linear", "reference": 1.8}, {"kind": "log"}),
    ("CL_i", "SEX", {"kind": "treatment_contrasts", "reference_level": "F"}, None),
    ("V_i", "WT", {"kind": "linear", "reference": 70.0}, {"kind": "log"}),
]
PAIRS = [f"{p}~{c}" for p, c, _, _ in GROUPS]
# The conventional sample-based searches on exact fits (issue #365): (name, method, estimator); the
# SAEM schedule is a short declared one.
SAEM = {"seed": 20260054, "chains": 2, "sweeps_per_iteration": 1, "prior_independence_proposals": 2,
        "random_walk_proposals": 2, "coordinate_walk_passes": 2, "acceptance_target": 0.4,
        "adaptation_iterations": 20, "burn_in_iterations": 40,
        "accumulation_iterations": 60, "step_exponent": 0.7,
        "retained_iterations": 60, "conditional_maximization_steps": 3,
        "stationarity_test": True, "stationarity_tolerance": 0.01}
BACKENDS = {"laplace": {"estimator": "laplace"}, "saem_importance": {"estimator": "saem_importance", "saem": SAEM}}
# The SAEM arms run in the smoke tier alone (owner, 2026-12-05): at the stage's default schedule one
# SAEM fit of an 83-subject model takes about three minutes, a search fits tens of structures, and
# the estimator is kept supported by short runs.
CONVENTIONAL = [(method + suffix, method, backend)
                for suffix, backend in [("", "laplace")] + ([("_saem", "saem_importance")] if SMOKE else [])
                for method in ("cossac", "samba", "covsamba")]


def group_specs():
    specs = []
    for parameter, covariate, form, chart in GROUPS:
        spec = {"individual_parameter": parameter, "covariate": covariate,
                "entry": "multiplicative", "forms": [form]}
        if chart is not None:
            spec["chart"] = chart
        specs.append(spec)
    return specs


OOKA_DESIGN = {
    "CL_i~WT": (0, lambda v: math.log(v["WT"] / 70.0)),
    "CL_i~AGE": (0, lambda v: math.log(v["AGE"] / 50.0)),
    "CL_i~BSA": (0, lambda v: math.log(v["BSA"] / 1.8)),
    "CL_i~SEX": (0, lambda v: float(v["SEX"] == "M")),
    "V_i~WT": (1, lambda v: math.log(v["WT"] / 70.0)),
}


def postre_request(arm):
    points = 32 if SMOKE else 64
    reference = {"kind": "gaussian_map", "scale": 0.5, "starts": 2} if arm in ("G", "Gs") else {
        "kind": "horseshoe", "global_scale": 0.05, "slab_scale": 1.0, "chains": 2 if SMOKE else 4,
        "warmup": 500 if SMOKE else 1000, "samples_per_chain": 250 if SMOKE else 1000}
    tolerance_rule = {"kind": "chi_square_scaled", "quantile": 0.95} if arm == "Gs" else {"kind": "absolute"}
    return {
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": ["CL", "V"], "seed": 318, "cold_start_control_points": 2,
                 "design": {"kind": "sobol_covariance", "points_per_scramble": points, "scrambles": 3,
                            "diagnostic_scrambles": 1, "inflation": 4.0}},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": group_specs()},
        "reference": {"arm": reference, "seed": 5, "draws": 200 if SMOKE else 400},
        "augmentation_loop": {"max_rounds": 3, "points_per_round": 64, "margin": 0.5},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8, "tolerance_rule": tolerance_rule,
                      "folds": 5, "fold_seed": 9,
                      "cv_tolerance": 2.0, "fold_prior_scale": 0.5},
    }


def mantra(argv, cwd):
    result, seconds = run(MANTRA, argv, cwd)
    if result.returncode != 0:
        raise RuntimeError(f"mantra {' '.join(argv[:2])}: {result.stderr.strip()[-400:]}")
    return seconds


def read(path):
    return json.loads(Path(path).read_text())


def selected_pairs(selection):
    report = selection["selection"]
    if report.get("selected") is None:
        return None
    structure = report["structures"][report["selected"]]["structure"]
    return sorted(g["id"] for g, level in zip(selection["dictionary"]["groups"], structure) if level > 0)


def ebe_regression(fit, events):
    """Forward OLS of each axis's conditional mode on its candidate columns, p < 0.05 (numpy)."""
    subjects = sorted({r["subject"] for r in events["records"]})
    values = {s: {} for s in subjects}
    for r in events["records"]:
        if r["kind"] == "covariate_value":
            values[r["subject"]][r["covariate"]] = r["value"]
    etas = {s["subject"]: s["eta"] for s in fit["population_evaluation"]["subjects"]}
    column = {
        "WT": lambda v: math.log(v["WT"] / 70.0), "AGE": lambda v: math.log(v["AGE"] / 50.0),
        "BSA": lambda v: math.log(v["BSA"] / 1.8), "SEX": lambda v: float(v["SEX"] == "M"),
    }
    chosen = []
    for axis, effect in (("CL_i", 0), ("V_i", 1)):
        y = np.array([etas[s][effect] for s in subjects])
        candidates = [c for p, c, _, _ in GROUPS if p == axis]
        kept = []
        while True:
            best = None
            for c in candidates:
                if c in kept:
                    continue
                cols = [np.ones(len(y))] + [np.array([column[k](values[s]) for s in subjects]) for k in kept + [c]]
                x = np.column_stack(cols)
                beta, *_ = np.linalg.lstsq(x, y, rcond=None)
                resid = y - x @ beta
                dof = len(y) - x.shape[1]
                sigma2 = resid @ resid / dof
                cov = sigma2 * np.linalg.inv(x.T @ x)
                t = beta[-1] / math.sqrt(cov[-1, -1])
                p = 2.0 * stats.t.sf(abs(t), dof)
                if p < 0.05 and (best is None or p < best[1]):
                    best = (c, p)
            if best is None:
                break
            kept.append(best[0])
        chosen.extend(f"{axis}~{c}" for c in kept)
    return sorted(chosen)


def scm(work, model_path, events_path, dictionary):
    """Forward (3.84) then backward (6.63) selection by likelihood ratio, every model fitted."""
    operations = {g["id"]: g["forms"][0]["operation"] for g in dictionary["groups"]}
    cache = {}
    fits = 0

    def objective(pairs):
        nonlocal fits
        key = tuple(sorted(pairs))
        if key in cache:
            return cache[key]
        name = "_".join(p.replace("~", "-") for p in key) or "base"
        model = work / f"scm_{name}.model.json"
        if key:
            ops = work / f"scm_{name}.ops.json"
            ops.write_bytes((json.dumps([operations[p] for p in key])).encode())
            mantra(["model", "apply", str(model_path), "--op", f"@{ops}", "--output", str(model)], ROOT)
        else:
            model.write_bytes((Path(model_path).read_text()).encode())
        out = work / f"scm_{name}.fit.json"
        mantra(["fit", str(model), str(events_path), "--output", str(out)], ROOT)
        fits += 1
        cache[key] = read(out)["objective"]
        return cache[key]

    current = []
    while True:
        base = objective(current)
        best = None
        for pair in operations:
            if pair in current:
                continue
            gain = 2.0 * (base - objective(current + [pair]))
            if gain > 3.84 and (best is None or gain > best[1]):
                best = (pair, gain)
        if best is None:
            break
        current.append(best[0])
    while current:
        full = objective(current)
        worst = None
        for pair in current:
            loss = 2.0 * (objective([p for p in current if p != pair]) - full)
            if loss < 6.63 and (worst is None or loss < worst[1]):
                worst = (pair, loss)
        if worst is None:
            break
        current.remove(worst[0])
    return sorted(current), fits


def score_screen(work, model_path, events_path, fit_path):
    request = {
        "schema_version": "mantra.covariate-screening-request/v1alpha1",
        "gate": {"statistic": "information", "alpha": 0.05, "multiplicity": "none"},
        "candidates": group_specs(),
    }
    path = work / "screen.request.json"
    path.write_bytes((json.dumps(request)).encode())
    out = work / "screen.json"
    mantra(["screen-covariates", str(model_path), str(events_path), "--fit-result", str(fit_path),
            "--request", str(path), "--output", str(out)], ROOT)
    report = read(out)
    passed = set()
    for candidate in report.get("candidates", []):
        if (candidate.get("gate") or {}).get("decision") == "passed":
            passed.add(candidate["id"].split(":")[0])
    return sorted(passed)


def conventional(work, model_path, events_path, fit_path, out, only=None):
    """COSSAC, SAMBA and covSAMBA on exact fits, by both estimators."""
    for name, method, backend in CONVENTIONAL:
        if only is not None and name not in only:
            continue
        request_path, target = work / f"{name}.request.json", work / f"{name}.json"
        write_json(request_path, {"schema_version": "mantra.covariate-search-request/v1alpha1",
                                  "candidates": {"groups": group_specs()}, "backend": BACKENDS[backend],
                                  "search": {"method": method, "seed": 365}})
        try:
            out["seconds"][name] = mantra(["search-covariates", str(model_path), str(events_path), "--fit-result",
                                           str(fit_path), "--request", str(request_path), "--output", str(target)],
                                          ROOT)
        except RuntimeError as error:
            out["failures"][name] = str(error).replace(f"{ROOT}/", "")
            continue
        report = read(target)
        if report.get("failure"):
            out["failures"][name] = report["failure"]
            continue
        out["methods"][name] = sorted(report["selected_groups"])
        out.setdefault("conventional", {})[name] = {
            "objective": report["objective"], "fits": report["fits"], "failed_fits": report["failed_fits"],
            "failed_proposals": sum(s["failed_proposals"] for s in report.get("samplers", []))}


def replicate(scenario, k, carried=None, run=()):
    spec = SCENARIOS[scenario]
    work = WORK / scenario / f"r{k:02d}"
    work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED[scenario] + k)
    events = simulate_population(spec, rng)
    events_path, model_path, fit_path = work / "events.json", work / "null.model.json", work / "fit.json"
    write_json(events_path, events)
    write_json(model_path, null_model())
    out = {"scenario": scenario, "replicate": k, "methods": {}, "failures": {}, "seconds": {}}
    try:
        out["seconds"]["base_fit"] = mantra(["fit", str(model_path), str(events_path), "--output", str(fit_path)], ROOT)
    except RuntimeError as error:
        out["failures"]["base_fit"] = str(error).replace(f"{ROOT}/", "")
        return out
    fit = read(fit_path)
    if carried is not None:
        # The recorded row is of this population and this base fit, as far as it says.
        if carried["methods"].get("ebe_regression") != ebe_regression(fit, events):
            sys.exit(f"{scenario} replicate {k}: the empirical-Bayes regression is not the reused report's")
        base = next((f["frozen"] for f in carried.get("fidelity", []) if f["label"] == "base"), None)
        if base is not None and abs(base - fit["objective"]) > 1e-6:
            sys.exit(f"{scenario} replicate {k}: the base objective {fit['objective']!r} is not the reused "
                     f"report's {base!r}")
        conventional(work, model_path, events_path, fit_path, out, only=run)
        merged = json.loads(json.dumps(carried))
        for key in ("methods", "failures", "seconds"):
            merged[key].update({name: value for name, value in out[key].items() if name != "base_fit"})
        merged.setdefault("conventional", {}).update(out.get("conventional", {}))
        merged["ran_here"] = sorted(run)
        merged["base_objective_checked"] = base is not None
        return merged
    dictionary = None
    for arm in ("G", "Gs", "H"):
        request_path = work / f"postre_{arm}.request.json"
        write_json(request_path, postre_request(arm))
        bank_path = work / "bank.json"
        try:
            if arm == "G":
                out["seconds"]["bank"] = mantra(["postre", "bank", str(model_path), str(events_path),
                                                 "--fit-result", str(fit_path), "--request", str(request_path),
                                                 "--output", str(bank_path)], ROOT)
            selection_path = work / f"selection_{arm}.json"
            arm_bank = work / f"bank_{arm}.json"
            out["seconds"][f"select_{arm}"] = mantra(["postre", "select", str(model_path), str(events_path),
                                                      "--fit-result", str(fit_path), "--bank", str(bank_path),
                                                      "--request", str(request_path), "--bank-output", str(arm_bank),
                                                      "--output", str(selection_path)], ROOT)
            selection = read(selection_path)
            out[f"augmentation_{arm}"] = [
                {"round": r["round"], "support_exits": r["support_exits"], "points_added": r["points_added"]}
                for r in selection.get("augmentation", [])]
            out[f"reference_{arm}_exits"] = selection["reference"].get("support_exits", 0)
            out[f"reference_{arm}_divergences"] = selection["reference"].get("divergences")
            dictionary = selection["dictionary"]
            out["methods"][f"postre_{arm}"] = selected_pairs(selection)
            out[f"reference_{arm}_qualified"] = selection["reference"]["qualified"]
            if arm == "G":
                refit_path = work / "refit_G.json"
                out["seconds"]["refit_G"] = mantra(["postre", "refit", str(model_path), str(events_path),
                                                    "--fit-result", str(fit_path), "--bank", str(arm_bank),
                                                    "--request", str(request_path), "--selection", str(selection_path),
                                                    "--output", str(refit_path)], ROOT)
                refits = read(refit_path)
                out["fidelity"] = [
                    {"label": s["label"], "recycled": s.get("recycled_objective"),
                     "frozen": s.get("frozen_objective_at_start"),
                     "frozen_fit": s["frozen_fit"].get("objective"), "refit": s["refit"].get("objective")}
                    for s in refits["structures"]]
                out["selection_reversed"] = refits["selection_reversed"]
                # The CL~WT coefficient wherever a refitted structure carries it.
                wt = next((g["forms"][0]["coefficients"][0] for g in selection["dictionary"]["groups"]
                           if g["id"] == "CL_i~WT"), None)
                out["wt_effect"] = []
                for s in refits["structures"]:
                    if wt in s["coefficient_ids"]:
                        k = s["coefficient_ids"].index(wt)
                        pick = lambda values: values[k] if len(values) > k else None  # noqa: E731
                        out["wt_effect"].append({
                            "label": s["label"], "roles": s["roles"],
                            "recycled": pick(s["recycled_coefficients"]),
                            "frozen_fit": pick(s["frozen_fit"]["coefficients"]),
                            "refit": pick(s["refit"]["coefficients"]),
                        })
                out["bank_checks"] = read(bank_path)["checks"]
                out["bank_points"] = {"initial": len(read(bank_path)["points"]), "arm_G": len(read(arm_bank)["points"])}
        except RuntimeError as error:
            out["failures"][f"postre_{arm}"] = str(error).replace(f"{ROOT}/", "")
    out["methods"]["ebe_regression"] = ebe_regression(fit, events)
    started = time.perf_counter()
    try:
        pairs, fits, trace = ooka_comparator.ooka(events, fit, SEED[scenario] + 500 + k, OOKA_DESIGN)
        out["methods"]["ooka"] = pairs
        out["ooka_fits"] = fits
        out["ooka_mean_posterior_trace"] = trace
    except Exception as error:  # noqa: BLE001 - a failed comparator stays in its denominator
        out["failures"]["ooka"] = str(error).replace(f"{ROOT}/", "")
    out["seconds"]["ooka"] = time.perf_counter() - started
    if dictionary is not None:
        try:
            started = time.perf_counter()
            pairs, fits = scm(work, model_path, events_path, dictionary)
            out["methods"]["scm"] = pairs
            out["scm_fits"] = fits
            out["seconds"]["scm"] = time.perf_counter() - started
        except RuntimeError as error:
            out["failures"]["scm"] = str(error).replace(f"{ROOT}/", "")
    try:
        out["methods"]["score_screen"] = score_screen(work, model_path, events_path, fit_path)
    except RuntimeError as error:
        out["failures"]["score_screen"] = str(error).replace(f"{ROOT}/", "")
    conventional(work, model_path, events_path, fit_path, out)
    return out


def summarize(rows):
    methods = ["postre_G", "postre_Gs", "postre_H", "scm", "ebe_regression", "ooka", "score_screen"]
    methods += [name for name, _, _ in CONVENTIONAL if any(name in r["methods"] or name in r["failures"] for r in rows)]
    table = []
    for scenario in sorted({r["scenario"] for r in rows}):
        truth = set(SCENARIOS[scenario]["truth"])
        for method in methods:
            selected = [r["methods"].get(method) for r in rows if r["scenario"] == scenario]
            planned = len(selected)
            ran = [s for s in selected if s is not None]
            tp = sum(len(truth & set(s)) for s in ran)
            fp = sum(len(set(s) - truth) for s in ran)
            negatives = len(PAIRS) - len(truth)
            table.append({
                "scenario": scenario, "method": method, "planned": planned,
                "failed_or_none": planned - len(ran),
                "tpr_pair": (tp / (len(truth) * planned)) if truth else None,
                "fpr_pair": fp / (negatives * planned),
                "correct_model": sum(1 for s in ran if set(s) == truth) / planned,
            })
    return table


def main():
    if not MANTRA.exists():
        sys.exit(f"{MANTRA} is missing: build it with `cargo build --release -p mantra-cli`")
    scenarios = SMOKE_SCENARIOS if SMOKE else list(SCENARIOS)
    plan = [(s, k) for s in scenarios for k in range(REPLICATES)]
    carried, reused_from = {}, None
    if args.reuse:
        source = read(ROOT / args.reuse)
        carried = {(r["scenario"], r["replicate"]): r for r in source["rows"]}
        unknown = sorted(set(args.run) - {name for name, _, _ in CONVENTIONAL})
        if source["mode"] != MODE or sorted(carried) != sorted(plan) or unknown or not args.run:
            sys.exit(f"{args.reuse} is not a {MODE} run of this plan, or --run names no conventional method "
                     f"({', '.join(unknown)})")
        reused_from = {"report": args.reuse, "provenance": {k: source.get(k) for k in ("head", "working_tree_dirty")},
                       "ran_here": sorted(args.run)}
    elif args.run:
        sys.exit("--run needs --reuse")
    # Replicates are independent (each its own seed and work directory); results keep plan order.
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda item: replicate(*item, carried.get(item), tuple(args.run)), plan))
    fidelity = [abs(f["recycled"] - f["frozen"]) for r in rows for f in r.get("fidelity", [])
                if f["recycled"] is not None and f["frozen"] is not None]
    report = evidence_provenance.stamp({
        "schema_version": "mantra.postre-study/v1alpha1",
        "issue": 318,
        "mode": MODE,
        "replicates": REPLICATES,
        "pairs": PAIRS,
        "truth": {name: SCENARIOS[name]["truth"] for name in scenarios},
        "summary": summarize(rows),
        "fidelity_abs_nats": {"count": len(fidelity), "max": max(fidelity) if fidelity else None,
                              "median": float(np.median(fidelity)) if fidelity else None},
        "rows": rows,
        **({"reused_from": reused_from} if reused_from else {}),
    }, ROOT)
    path = evidence_tier.report_path(REP, "study", MODE)
    write_json(path, report)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
