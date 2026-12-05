#!/usr/bin/env python3
"""PostRe's many-covariate stage (issue #318, docs/postre.md section 10): effect sizes, not only
which covariates are selected.

Populations are simulated by numpy alone (the null model of the score study, one-compartment
IV bolus): many continuous covariates in correlated blocks, each acting on clearance and volume
with an effect that is zero, small or large, drawn once per scenario. For each replicate the base
model is fitted and a draw bank built (`mantra postre bank`, `importance_draws`), and on that bank:

- the full model read as an effect-size estimator (`postre full-model`, the FFEM reading);
- FREM (`postre frem`), a subject's missing covariates marginalized;
- the selection methods (draw stepwise, SCM+, COSSAC-like, SAMBA-like, the draw LASSO, draw
  AALASSO under PsN's rule and under the draw LASSO's, projection predictive selection with a
  cross-validated Gaussian reference at both of its sizes), each read as "select, then estimate":
  a pair it leaves out is an effect of zero.

Beside them, with no bank (issue #365): the conventional COSSAC, SAMBA and covSAMBA
(`mantra search-covariates`), every structure fitted and every subject's conditional distribution
sampled at the fit, under `LaplaceContinuous` refits and, in the smoke tier, under SAEM fits scored
by the importance-sampling evaluation (`_saem`, a short declared schedule).

Beside them, with model refits: the exact full fixed-effects model (`mantra fit` of every term,
its recorded uncertainty) and the native FREM model (`mantra frem construct`, `fit`, `report`).

Per method the report gives each effect's error against the truth (RMSE, and bias along the
truth's sign so that a negative bias is shrinkage toward zero, by the truth's size class), the coverage of its 95% interval where the method gives one, the pairs selected
(true and false positive rates) and the seconds taken. A method that fails stays in its
denominator as a failure.

`--mode smoke` (every commit): one small scenario, one replicate. `--mode full` (on demand).

`--reuse REPORT --run METHOD ...` adds methods to a recorded run without running the others again:
each replicate is simulated and its base model fitted again, both are checked against the
recorded row (the events' digest and the base fit's objective, to the bit), only the named methods
are run, and every other number is carried over from REPORT, measured at its revision. The report
names the source and what was run here.
"""

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402
from score_study_common import DOSE, RICH, SPARSE, TRUTH, null_model, run, write_json  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
parser.add_argument("--reuse", help="a report of this study whose rows are carried over")
parser.add_argument("--run", nargs="*", default=[], help="with --reuse: the methods to run")
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/postre/many"
REP = DIR / "reports"
WORK = ROOT / "target/postre_many" / MODE
for d in (REP, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"

PARAMETERS = [("CL_i", "CL"), ("V_i", "V")]
# Scenario: subjects, sampling times, covariates per block, blocks, the share of subjects missing
# each covariate of the last block (completely at random).
SCENARIOS = {
    "rich": {"n": 150, "times": RICH, "block": 4, "blocks": 3, "missing": 0.0},
    "sparse": {"n": 150, "times": SPARSE, "block": 4, "blocks": 3, "missing": 0.0},
    "missing": {"n": 150, "times": RICH, "block": 4, "blocks": 3, "missing": 0.2},
    "smoke": {"n": 60, "times": RICH, "block": 2, "blocks": 2, "missing": 0.0},
}
RUN = ["smoke"] if SMOKE else ["rich", "sparse", "missing"]
REPLICATES = 1 if SMOKE else 20
DRAWS = 500 if SMOKE else 2000
BLOCK_CORRELATION = 0.5
SEED = {name: 318_500 + 1_000 * k for k, name in enumerate(SCENARIOS)}
CLASSES = ["zero", "small", "large"]
# Selection methods on the bank: (name, `mantra postre` leaf, what the name changes in the request).
SELECTORS = [
    ("draw_stepwise", "stepwise", None),
    ("draw_scm_plus", "stepwise", lambda r: r["stepwise"].update(scm_plus={})),
    ("draw_cossac_like", "search", lambda r: r.update(search={"method": "cossac_like", "seed": 318})),
    ("draw_samba_like", "search", lambda r: r.update(search={"method": "samba_like", "seed": 318, "replicates": 10})),
    ("draw_lasso", "lasso", None),
    ("draw_aalasso", "lasso", lambda r: r.update(lasso={"folds": 5, "fold_seed": 9, "rule": "min", "weights": "adaptive_adjusted"})),
    ("draw_aalasso_one_se", "lasso", lambda r: r.update(lasso={
        "folds": 5, "fold_seed": 9, "rule": "one_se", "weights": "adaptive_adjusted", "coefficient_cutoff": 0.0})),
]
# Projection predictive selection, cross-validated Gaussian reference: one run, read at the smallest
# size within one standard error of the reference and of the path's best size.
PROJPRED = {"reference": {"kind": "cv_gaussian", "scales": [0.03, 0.1, 0.3, 1.0]}, "seed": 5, "folds": 5,
            "fold_seed": 9}
ESTIMATORS = ["bank_ffem", "bank_frem", "exact_ffem", "native_frem"]
# The direct stepwise search: the same driver, every structure a model refit (`--exact`).
EXACT_SELECTORS = [("exact_stepwise", "stepwise", None)]
# The conventional sample-based searches on exact fits (issue #365, `mantra search-covariates`):
# (name, method, estimator). The SAEM schedule is a short declared one.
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
# Each bank method beside its counterpart by model refits, for the cost ratio.
COUNTERPARTS = [("bank_ffem", "exact_ffem"), ("bank_frem", "native_frem"), ("draw_stepwise", "exact_stepwise"),
                ("draw_cossac_like", "cossac"), ("draw_samba_like", "samba")]


def covariates(spec):
    return [f"X{k + 1:02d}" for k in range(spec["block"] * spec["blocks"])]


def truth(scenario):
    """Each pair's effect per covariate unit (one standard deviation), fixed per scenario: for each
    parameter about 15% of the covariates have a large effect and 25% a small one (at least one of
    each), the rest none, assigned in a seeded order with a seeded size and sign."""
    spec = SCENARIOS[scenario]
    rng = np.random.default_rng(SEED[scenario] - 1)
    names = covariates(spec)
    out = {}
    for parameter, _ in PARAMETERS:
        large = max(1, round(0.15 * len(names)))
        small = max(1, round(0.25 * len(names)))
        kinds = ["large"] * large + ["small"] * small + ["zero"] * (len(names) - large - small)
        for covariate, k in zip(names, rng.permutation(len(names))):
            kind = kinds[k]
            size = {"zero": 0.0, "small": rng.uniform(0.05, 0.1), "large": rng.uniform(0.2, 0.3)}[kind]
            out[f"{parameter}~{covariate}"] = {"class": kind, "effect": float(size * rng.choice([-1.0, 1.0]))}
    return out


def simulate(scenario, k, effects):
    spec = SCENARIOS[scenario]
    rng = np.random.default_rng(SEED[scenario] + k)
    names = covariates(spec)
    n, b = spec["n"], spec["block"]
    block = np.full((b, b), BLOCK_CORRELATION) + (1.0 - BLOCK_CORRELATION) * np.eye(b)
    x = np.hstack([rng.multivariate_normal(np.zeros(b), block, n) for _ in range(spec["blocks"])])
    x = np.clip(x, -4.5, 4.5)
    log_cl = np.log(TRUTH["CL"]) + rng.normal(0.0, np.sqrt(TRUTH["omega_cl"]), n)
    log_v = np.log(TRUTH["V"]) + rng.normal(0.0, np.sqrt(TRUTH["omega_v"]), n)
    for j, name in enumerate(names):
        log_cl += effects[f"CL_i~{name}"]["effect"] * x[:, j]
        log_v += effects[f"V_i~{name}"]["effect"] * x[:, j]
    cl, v = np.exp(log_cl), np.exp(log_v)
    lacking = rng.random((n, len(names))) < spec["missing"]
    lacking[:, : len(names) - b] = False
    records, row = [], 0
    for i in range(n):
        sid = f"s{i + 1:03d}"
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": DOSE})
        row += 1
        for j, name in enumerate(names):
            record = {"subject": sid, "time": 0.0, "source_row": row, "kind": "covariate_value", "covariate": name}
            if lacking[i, j]:
                record["missing"] = "not_measured"
            else:
                record["value"] = round(float(x[i, j]), 4)
            records.append(record)
            row += 1
        for t in spec["times"]:
            mean = DOSE / v[i] * np.exp(-cl[i] / v[i] * t)
            sd = np.sqrt(TRUTH["sigma_add"] ** 2 + (TRUTH["sigma_prop"] * mean) ** 2)
            records.append({"subject": sid, "time": t, "source_row": row, "kind": "observation",
                            "value": float(mean + rng.normal(0.0, sd))})
            row += 1
    missing = spec["missing"] > 0
    declared = [{"id": name, "value": {"type": "numeric", "unit": "1", "lower": -5.0, "upper": 5.0},
                 "missingness": ({"policy": "explicit_states", "states": ["not_measured"]}
                                 if missing and j >= len(names) - b else {"policy": "forbidden"})}
                for j, name in enumerate(names)]
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "covariates": declared, "records": records}


def groups(spec):
    return [{"individual_parameter": parameter, "covariate": covariate, "entry": "multiplicative",
             "chart": {"kind": "identity"}, "forms": [{"kind": "linear", "reference": 0.0}]}
            for parameter, _ in PARAMETERS for covariate in covariates(spec)]


def request(spec):
    candidates = {"groups": groups(spec)}
    if spec["missing"] > 0:
        candidates["missing"] = {"rule": "reference"}
    return {
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": [p for _, p in PARAMETERS], "seed": 318,
                 "design": {"kind": "importance_draws", "draws": DRAWS}},
        "candidates": candidates,
        "stepwise": {"forward_alpha": 0.05, "backward_alpha": 0.01},
        "lasso": {"folds": 5, "fold_seed": 9, "rule": "one_se"},
        "full_model": {},
        "frem": {"covariates": [{"covariate": c, "transform": {"kind": "identity", "reference": 0.0}}
                                for c in covariates(spec)]},
    }


def mantra(argv):
    result, seconds = run(MANTRA, argv, ROOT)
    if result.returncode != 0:
        raise RuntimeError(f"mantra {' '.join(argv[:2])}: {result.stderr.strip()[-400:]}")
    return seconds


def read(path):
    return json.loads(Path(path).read_text())


def interval(estimate, se):
    return {"estimate": estimate, "se": se, "lower": estimate - 1.959963984540054 * se,
            "upper": estimate + 1.959963984540054 * se}


def frem_effects(subsets, names, effect_order):
    """The coefficients given every covariate, as pair -> estimate and interval."""
    everything = next(s for s in subsets if s["kind"] == ("all" if len(names) > 1 else "marginal"))
    out = {}
    for effect, (parameter, _) in zip(everything["effects"], effect_order):
        for covariate, c in zip(everything["subset"], effect["coefficients"]):
            out[f"{parameter}~{covariate}"] = interval(c["estimate"], c.get("standard_error") or float("nan"))
    return out


def replicate(scenario, k, carried=None, run=()):
    """One replicate. `carried`: the recorded row of the same replicate, of which only the methods
    in `run` are run again here."""
    spec = SCENARIOS[scenario]
    effects = truth(scenario)
    names = covariates(spec)
    work = WORK / scenario / f"r{k:02d}"
    work.mkdir(parents=True, exist_ok=True)
    events, model, fit, bank = (work / "events.json", work / "null.model.json", work / "fit.json",
                                work / "bank.json")
    write_json(events, simulate(scenario, k, effects))
    write_json(model, null_model())
    out = {"scenario": scenario, "replicate": k, "estimates": {}, "selected": {}, "failures": {}, "seconds": {},
           "fits": {}}

    def finish():
        if carried is None:
            return out
        merged = copy.deepcopy(carried)
        if "conventional" in out:
            merged.setdefault("conventional", {}).update(out["conventional"])
        for key in ("estimates", "selected", "failures", "seconds", "fits"):
            merged[key].update({name: value for name, value in out[key].items() if name not in ("base_fit", "bank")})
        for name in run:
            if not any(name in failed for failed in out["failures"]):
                merged["failures"].pop(name, None)
        merged["ran_here"] = sorted(run)
        return merged

    def attempt(name, action):
        if carried is not None and name not in ("base_fit", "bank") and name not in run:
            return None
        try:
            return action()
        except (RuntimeError, KeyError, StopIteration) as error:
            out["failures"][name] = str(error).replace(f"{ROOT}/", "")[-400:]
            return None

    if attempt("base_fit", lambda: out["seconds"].update(
            base_fit=mantra(["fit", str(model), str(events), "--output", str(fit)]))) is None and "base_fit" in out["failures"]:
        return finish()
    # What a later run that adds arms checks before merging into this report: the same simulated
    # population and the same base fit.
    out["base_fit"] = {key: read(fit)[key] for key in ("objective", "converged")}
    out["events_sha256"] = hashlib.sha256(Path(events).read_bytes()).hexdigest()
    if carried is not None:
        for key in ("base_fit", "events_sha256"):
            if carried.get(key) != out[key]:
                sys.exit(f"{scenario} replicate {k}: {key} is {out[key]!r}, not the reused report's "
                         f"{carried.get(key)!r}")
    base_request = request(spec)
    path = work / "request.json"
    write_json(path, base_request)
    common = [str(model), str(events), "--fit-result", str(fit)]
    if attempt("bank", lambda: out["seconds"].update(
            bank=mantra(["postre", "bank", *common, "--request", str(path), "--output", str(bank)]))) is None and "bank" in out["failures"]:
        return finish()
    on_bank = [*common, "--bank", str(bank)]

    def full_model():
        target = work / "full_model.json"
        out["seconds"]["bank_ffem"] = mantra(["postre", "full-model", *on_bank, "--request", str(path),
                                              "--output", str(target)])
        report = read(target)
        out["estimates"]["bank_ffem"] = {
            g["group"]: {"estimate": c["estimate"], "se": c["standard_error"], "lower": c["lower"],
                         "upper": c["upper"]}
            for g in report["groups"] for c in g["coefficients"]}
        return report

    def bank_frem():
        target = work / "frem_bank.json"
        out["seconds"]["bank_frem"] = mantra(["postre", "frem", *on_bank, "--request", str(path),
                                              "--output", str(target)])
        out["estimates"]["bank_frem"] = frem_effects(read(target)["subsets"], names, PARAMETERS)

    full = attempt("bank_ffem", full_model)
    attempt("bank_frem", bank_frem)
    dictionary = None
    for name, leaf, change in SELECTORS + EXACT_SELECTORS:
        def select(name=name, leaf=leaf, change=change):
            arm = path
            if change is not None:
                document = copy.deepcopy(base_request)
                change(document)
                arm = work / f"{name}.request.json"
                write_json(arm, document)
            target = work / f"{name}.json"
            exact = ["--exact"] if name.startswith("exact_") else []
            out["seconds"][name] = mantra(["postre", leaf, *on_bank, "--request", str(arm), *exact,
                                           "--output", str(target)])
            report = read(target)
            if "fits" in report:
                out["fits"][name] = report["fits"]
            if report.get("failure"):
                raise RuntimeError(report["failure"])
            out["selected"][name] = sorted(report["selected_groups"])
            # Select, then estimate: the selected model's coefficients on the bank where the
            # report carries its fit (the LASSO's are shrunk, and are left out).
            fitted = report.get("fit")
            if fitted and leaf != "lasso":
                estimate = dict.fromkeys(effects, 0.0)
                for label, value in zip(report["coefficient_labels"], fitted["coefficients"]):
                    estimate[label.split(":")[0]] = value
                out["estimates"][name] = {pair: {"estimate": value} for pair, value in estimate.items()}
            return report
        report = attempt(name, select)
        if report is not None and "dictionary" in report:
            dictionary = report["dictionary"]

    for name, method, backend in CONVENTIONAL:
        def search(name=name, method=method, backend=backend):
            arm, target = work / f"{name}.request.json", work / f"{name}.json"
            write_json(arm, {"schema_version": "mantra.covariate-search-request/v1alpha1",
                             "candidates": base_request["candidates"], "backend": BACKENDS[backend],
                             "search": {"method": method, "seed": 365}})
            out["seconds"][name] = mantra(["search-covariates", *common, "--request", str(arm),
                                           "--output", str(target)])
            report = read(target)
            out["fits"][name] = report["fits"]
            out.setdefault("conventional", {})[name] = {
                "objective": report["objective"], "stop": report["stop"], "failed_fits": report["failed_fits"],
                "sample_sets": len(report.get("samplers", [])),
                "replicates": (report.get("samplers") or [{}])[0].get("replicates"),
                "failed_proposals": sum(s["failed_proposals"] for s in report.get("samplers", [])),
                "fit_notes": (report.get("fit") or {}).get("notes", []),
                "value_standard_error": (report.get("fit") or {}).get("value_standard_error")}
            if report.get("failure"):
                raise RuntimeError(report["failure"])
            out["selected"][name] = sorted(report["selected_groups"])
            estimate = dict.fromkeys(effects, 0.0)
            for label, value in zip(report["coefficient_labels"], report["fit"]["coefficients"]):
                estimate[label.split(":")[0]] = value
            out["estimates"][name] = {pair: {"estimate": value} for pair, value in estimate.items()}
            return report
        report = attempt(name, search)
        if report is not None and dictionary is None:
            dictionary = report["dictionary"]

    def projpred():
        arm, target = work / "projpred.request.json", work / "projpred.json"
        document = copy.deepcopy(base_request)
        document["projpred"] = PROJPRED
        write_json(arm, document)
        seconds = mantra(["postre", "projpred", *on_bank, "--request", str(arm), "--output", str(target)])
        report = read(target)
        for name, size in [("draw_projpred_cv", report.get("size_by_reference")),
                           ("draw_projpred_cv_best", report.get("size_by_best"))]:
            out["seconds"][name] = seconds
            if size is None:
                out["failures"][name] = "; ".join(str(f) for f in report.get("failures", [])) or "no size"
                continue
            structure = report["path"][size]["structure"]
            out["selected"][name] = sorted(g["id"] for g, level in zip(report["dictionary"]["groups"], structure)
                                           if level > 0)
    attempt("draw_projpred_cv", projpred)

    def exact_ffem():
        operations = [g["forms"][0]["operation"] for g in dictionary["groups"]]
        ops, full_model_path, target = work / "ffem.ops.json", work / "ffem.model.json", work / "ffem.fit.json"
        ops.write_bytes(json.dumps(operations).encode())
        mantra(["model", "apply", str(model), "--op", f"@{ops}", "--output", str(full_model_path)])
        out["seconds"]["exact_ffem"] = mantra(["fit", str(full_model_path), str(events), "--output", str(target),
                                               "--max-iterations", "300"])
        report = read(target)
        summaries = {s["descriptor"]["parameter"]: s["natural"]
                     for s in (report.get("uncertainty") or {}).get("parameter_summaries", [])}
        estimates = {}
        for g in dictionary["groups"]:
            identifier = g["forms"][0]["coefficients"][0]
            natural = summaries[identifier]
            estimates[g["id"]] = interval(natural["estimate"], natural["standard_deviation"])
        out["estimates"]["exact_ffem"] = estimates
        out["exact_ffem_converged"] = report.get("converged")

    def native_frem():
        construction = work / "frem.request.json"
        write_json(construction, {"schema_version": "mantra.frem-construction-request/v1alpha1",
                                  "covariates": base_request["frem"]["covariates"]})
        package, target, report = work / "frem.model.json", work / "frem.fit.json", work / "frem.report.json"
        seconds = mantra(["frem", "construct", str(model), str(events), "--request", str(construction),
                          "--package", str(package), "--overwrite"])
        seconds += mantra(["fit", str(package), str(events), "--output", str(target), "--max-iterations", "300"])
        seconds += mantra(["frem", "report", str(package), str(events), "--fit-result", str(target),
                           "--output", str(report)])
        out["seconds"]["native_frem"] = seconds
        out["estimates"]["native_frem"] = frem_effects(read(report)["subsets"], names, PARAMETERS)

    if dictionary is not None and spec["missing"] == 0:
        attempt("exact_ffem", exact_ffem)
    attempt("native_frem", native_frem)
    if full is not None:
        out["bank_ffem_redraw_rounds"] = len(full.get("redraws", []))
    return finish()


def summarize(rows, scenario, effects):
    planned = [r for r in rows if r["scenario"] == scenario]
    table = []
    methods = (ESTIMATORS + [name for name, _, _ in SELECTORS] + ["draw_projpred_cv", "draw_projpred_cv_best"]
               + [name for name, _, _ in EXACT_SELECTORS] + [name for name, _, _ in CONVENTIONAL])
    for method in methods:
        ran = [r for r in planned if method in r["estimates"] or method in r["selected"]]
        entry = {"scenario": scenario, "method": method, "planned": len(planned),
                 "failed": len(planned) - len(ran),
                 "median_seconds": (float(np.median([r["seconds"][method] for r in ran if method in r["seconds"]]))
                                    if any(method in r["seconds"] for r in ran) else None),
                 "median_structure_fits": (float(np.median([r["fits"][method] for r in ran if method in r["fits"]]))
                                           if any(method in r["fits"] for r in ran) else None),
                 "by_class": {}}
        for kind in CLASSES:
            pairs = [p for p, t in effects.items() if t["class"] == kind]
            errors, along, covered, intervals = [], [], 0, 0
            for r in ran:
                estimates = r["estimates"].get(method, {})
                for pair in pairs:
                    e = estimates.get(pair)
                    if e is None:
                        continue
                    errors.append(e["estimate"] - effects[pair]["effect"])
                    # Along the truth's sign: negative is an effect shrunk toward zero.
                    along.append((e["estimate"] - effects[pair]["effect"]) * np.sign(effects[pair]["effect"])
                                 if effects[pair]["effect"] else e["estimate"])
                    if e.get("lower") is not None and np.isfinite(e["lower"]):
                        intervals += 1
                        covered += e["lower"] <= effects[pair]["effect"] <= e["upper"]
            entry["by_class"][kind] = {
                "pairs": len(pairs), "estimates": len(errors),
                "bias": float(np.mean(along)) if along else None,
                "rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                "coverage": covered / intervals if intervals else None, "intervals": intervals}
        selections = [r["selected"][method] for r in ran if method in r["selected"]]
        if selections:
            positives = {p for p, t in effects.items() if t["class"] != "zero"}
            negatives = set(effects) - positives
            entry["selection"] = {
                "tpr": sum(len(positives & set(s)) for s in selections) / (len(positives) * len(planned)) if positives else None,
                "fpr": sum(len(negatives & set(s)) for s in selections) / (len(negatives) * len(planned)) if negatives else None,
                "exact": sum(1 for s in selections if set(s) == positives) / len(planned)}
        table.append(entry)
    return table


def cost(rows):
    """Per scenario: the median seconds of the base fit and the bank, and each bank method beside
    its counterpart by model refits (the bank's build counted with the bank method)."""
    table = []
    for scenario in RUN:
        planned = [r for r in rows if r["scenario"] == scenario]
        median = lambda key: (float(np.median([r["seconds"][key] for r in planned if key in r["seconds"]]))  # noqa: E731
                              if any(key in r["seconds"] for r in planned) else None)
        entry = {"scenario": scenario, "base_fit_seconds": median("base_fit"), "bank_seconds": median("bank"),
                 "pairs": []}
        for on_bank, refitted in COUNTERPARTS:
            a, b = median(on_bank), median(refitted)
            with_bank = None if a is None or entry["bank_seconds"] is None else a + entry["bank_seconds"]
            entry["pairs"].append({
                "bank_method": on_bank, "refit_method": refitted, "bank_method_seconds": a,
                "bank_plus_method_seconds": with_bank, "refit_method_seconds": b,
                "refit_over_bank_seconds_ratio": None if not with_bank or b is None else b / with_bank})
        table.append(entry)
    return table


def main():
    if not MANTRA.exists():
        sys.exit(f"{MANTRA} is missing: build it with `cargo build --release -p mantra-cli`")
    plan = [(s, k) for s in RUN for k in range(REPLICATES)]
    carried, reused_from = {}, None
    if args.reuse:
        source = read(ROOT / args.reuse)
        carried = {(r["scenario"], r["replicate"]): r for r in source["rows"]}
        if source["mode"] != MODE or sorted(carried) != sorted(plan) or source["draws"] != DRAWS:
            sys.exit(f"{args.reuse} is not a {MODE} run of this plan")
        reused_from = {"report": args.reuse, "provenance": {k: source.get(k) for k in ("head", "working_tree_dirty")},
                       "ran_here": sorted(args.run), "earlier": source.get("reused_from")}
    elif args.run:
        sys.exit("--run needs --reuse")
    # Replicates are independent (each its own seed and work directory); results keep plan order.
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda item: replicate(*item, carried.get(item), tuple(args.run)), plan))
    effects = {name: truth(name) for name in RUN}
    report = evidence_provenance.stamp({
        "schema_version": "mantra.postre-many-covariates/v1alpha1",
        "issue": 318,
        "mode": MODE,
        "replicates": REPLICATES,
        "draws": DRAWS,
        "scenarios": {name: {k: v for k, v in SCENARIOS[name].items() if k != "times"} | {
            "observations": len(SCENARIOS[name]["times"])} for name in RUN},
        "truth": effects,
        "summary": [entry for name in RUN for entry in summarize(rows, name, effects[name])],
        "cost": cost(rows),
        "rows": rows,
        **({"reused_from": reused_from} if reused_from else {}),
    }, ROOT)
    path = evidence_tier.report_path(REP, "many", MODE)
    write_json(path, report)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
