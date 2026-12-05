"""PMX-CovEval scenarios through PostRe and its comparators (issue #318, Stages 8-9).

Each scenario runs from its pinned dataset and committed transforms (`pmx_coveval_port.py`):

1. the derived dataset, bound (`mantra bind-data`), and the base model fitted (`mantra fit`, the
   default optimizer, up to 300 iterations);
2. PostRe (`mantra postre bank|select|refit`) on the scenario's dictionary: every baseline covariate
   on each of the three parameters that carry an effect (the elimination parameter, V and KA). A
   continuous covariate is `linear` on its identity chart about its median (upstream's `exp` form,
   `exp(theta (x - median))`), a categorical one treatment contrasts against upstream's reference
   level. The bank is the mode box (`sobol_mode_box`, margin 0.5: the range of the base fit's
   conditional modes on each axis), since the coordinate covariance spans only the population
   location's uncertainty. The arms: arm Gs (Gaussian MAP at 0.1 per column standard deviation, the
   chi-square-scaled tolerance) and, with `--arms Gs H`, arm H (the horseshoe), both with priors per
   column standard deviation (`coefficient_scale: per_column_sd`). The pilot set the scale and the
   design; `validation/postre/protocol.json` records them as an amendment. On the bank arm Gs's
   selection ended on, recycled stepwise selection (`mantra postre stepwise`, the direct SCM's
   thresholds) and the recycled group LASSO (`mantra postre lasso`, its penalty cross-validated on
   the same folds), neither refitting a model;
3. the comparators on the same dictionary: empirical-Bayes regression of the base fit's modes, the
   covariate score screen (issue #85) and, when asked (`--scm`), stepwise covariate modelling by
   direct fitting (forward at 3.84, backward at 6.63);
4. each distinct selected set's model fitted once (`final_model`), with the base and the true model
   beside them, for the benchmark's other statistics: BIC, iRSE50, and rMPE and rRMSE of the
   population predictions and of steady-state AUC. The benchmark does not say what a prediction is
   compared with; here the population predictions are compared with the observed concentrations
   and the population AUC with each subject's true AUC (upstream's `appendix/ind_params`);
5. the pair metrics against the truth: TPR, TNR, FPR and PPV over the dictionary's pairs, and whether
   the selected set is exactly the truth (`correct_model`; the paper's Supplementary File S4); and,
   beside them, upstream's withdrawn reference results for COSSAC and covSAMBA on the same scenario,
   read from the version at `580a70e6` on the columns its two versions agree on (docs/postre.md
   section 11).

Every stage is timed; a failed stage is named and stays in its method's denominator. Writes
`target/pmx_coveval/<scenario>/row.json` and, with `--report NAME`,
`validation/pmx_coveval/reports/NAME.json` (stamped).

    python3 validation/scripts/pmx_coveval_run.py . --scenarios NAME [NAME ...] [--scm] [--arms Gs H]
        [--conventional] [--report NAME] [--reuse-scm REPORT] [--reuse REPORT --run ARM [ARM ...]]

`--conventional` (issue #365) runs COSSAC, SAMBA and covSAMBA on exact fits (`mantra
search-covariates`) under `LaplaceContinuous` refits; the SAEM arms (`cossac_saem`, ...) run only
where `--run` names them.

`--reuse-scm REPORT` takes each scenario's direct SCM from an earlier stamped report instead of
fitting it again (SCM depends on nothing the PostRe arms change), and refuses a scenario whose base
fit's objective is not the reused row's to the bit; the report names the source and its revision.

`--reuse REPORT --run ARM ...` adds methods to a recorded run without running the others again:
every method, time, failure and fitted set of REPORT's row is carried over under the same base-fit
check, only the named draw arms are run (on a bank built again from the same request), and only
selected sets REPORT did not fit are fitted for the other statistics. The report names the source,
its revision and, per scenario, which methods were carried (`reused_methods`). A carried time was
measured by the source's run, at its revision.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import fetch_pmx_coveval  # noqa: E402
import pmx_coveval_port as port  # noqa: E402


def mantra(root, argv):
    started = time.perf_counter()
    result = subprocess.run([str(Path(root).resolve() / "target/release/mantra"), *argv],
                            capture_output=True, text=True)
    seconds = time.perf_counter() - started
    if result.returncode != 0:
        raise RuntimeError(f"mantra {' '.join(argv[:2])}: {result.stderr.strip()[-600:]}")
    return seconds


def read(path):
    return json.loads(Path(path).read_text())


def write(path, document):
    Path(path).write_bytes((json.dumps(document)).encode())


# Arm Gs's prior scale per column standard deviation (the pilot: 0.5 never converged on the pooled
# population, 0.25 kept 10 false pairs; docs/postre.md section 11).
GS_SCALE = 0.1
# The columns upstream's two withdrawn versions agree on, row for row.
WITHDRAWN_COLUMNS = ["TPR_pair", "TNR_pair", "PPV_pair", "correct_model", "iRSE50", "time"]


def withdrawn_results(root, checkout):
    """Upstream's withdrawn COSSAC and covSAMBA results by scenario, on the columns that agree."""
    pin = json.loads((Path(root) / "validation" / "pmx_coveval" / "pin.json").read_text())
    files = fetch_pmx_coveval.historical(root, checkout, pin)
    versions = [list(csv.DictReader(open(files[c]["benchmark.csv"], newline=""))) for c in sorted(files)]
    keyed = [{(r["scenario"], r["method"]): r for r in rows} for rows in versions]
    out = {}
    for key, row in keyed[0].items():
        if any(k.get(key) is None or any(k[key][c] != row[c] for c in WITHDRAWN_COLUMNS) for k in keyed[1:]):
            continue

        def value(c):
            v = row[c]
            if v in ("", "NA"):
                return None
            if v in ("TRUE", "FALSE"):
                return v == "TRUE"
            return float(v)
        out.setdefault(key[0], {})[key[1]] = {c: value(c) for c in WITHDRAWN_COLUMNS}
    return out


def parameters_of(strm):
    return ["VMAX" if strm == "3" else "CL", "V", "KA"]


def groups(strm, headers):
    """The dictionary: each baseline covariate on each parameter carrying an effect."""
    out = []
    for parameter in parameters_of(strm):
        for covariate in headers:
            spec = {"individual_parameter": f"{parameter}_i", "covariate": covariate,
                    "entry": "multiplicative"}
            if covariate in port.CONTINUOUS:
                spec["chart"] = {"kind": "identity"}
                spec["forms"] = [{"kind": "linear"}]
            elif covariate in port.CATEGORICAL:
                spec["forms"] = [{"kind": "treatment_contrasts",
                                  "reference_level": port.CATEGORICAL[covariate][1]}]
            else:
                continue
            out.append(spec)
    return out


def postre_request(strm, headers, arm):
    reference = ({"kind": "gaussian_map", "scale": GS_SCALE, "starts": 2} if arm == "Gs" else
                 {"kind": "horseshoe", "global_scale": 0.05, "slab_scale": 1.0, "chains": 4,
                  "warmup": 1000, "samples_per_chain": 1000})
    return {
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": parameters_of(strm), "seed": 318, "cold_start_control_points": 2,
                 "design": {"kind": "sobol_mode_box", "points_per_scramble": 64, "scrambles": 3,
                            "diagnostic_scrambles": 1, "margin": 0.5}},
        "surface": {"support": {"local_error_max": 1.0, "nearest_distance_multiple": 4.0}},
        "candidates": {"groups": groups(strm, headers)},
        "reference": {"arm": reference, "seed": 5, "draws": 400, "coefficient_scale": "per_column_sd"},
        "augmentation_loop": {"max_rounds": 3, "points_per_round": 64, "margin": 0.5},
        "selection": {"loss_tolerance": 2.0, "probability": 0.8,
                      "tolerance_rule": {"kind": "chi_square_scaled", "quantile": 0.95},
                      "folds": 5, "fold_seed": 9, "cv_tolerance": 2.0, "fold_prior_scale": 0.5},
        # The classical methods on the same bank, no model refit (owner, 2026-11-29): stepwise at the
        # direct SCM's thresholds, and the group LASSO with its penalty cross-validated on the same folds.
        "stepwise": {"forward_alpha": 0.05, "backward_alpha": 0.01},
        "lasso": {"folds": 5, "fold_seed": 9, "rule": "one_se"},
    }


DRAWS = 2000


def draw_request(strm, headers):
    """The draw bank (docs/postre.md section 5b): importance draws of each subject's individual
    parameters, reweighted by stepwise and the LASSO at any locations, Omega and covariate map."""
    return {
        "schema_version": "mantra.postre-request/v1alpha1",
        "bank": {"axes": parameters_of(strm), "seed": 318,
                 "design": {"kind": "importance_draws", "draws": DRAWS}},
        "candidates": {"groups": groups(strm, headers)},
        "stepwise": {"forward_alpha": 0.05, "backward_alpha": 0.01},
        "lasso": {"folds": 5, "fold_seed": 9, "rule": "one_se"},
    }


# The methods on the draw bank: (name, `mantra postre` leaf, what the name changes in the request).
# Draw stepwise and the draw LASSO read the request as it is; the others are methods of their own.
DRAW_ARMS = [
    ("stepwise", "stepwise", None),
    ("lasso", "lasso", None),
    ("aalasso", "lasso", lambda r: r.update(lasso={"folds": 5, "fold_seed": 9, "rule": "min", "weights": "adaptive_adjusted"})),
    # The same weights under the draw LASSO's own rule (one-SE, no coefficient cutoff).
    ("aalasso_one_se", "lasso", lambda r: r.update(lasso={"folds": 5, "fold_seed": 9, "rule": "one_se",
                                                         "weights": "adaptive_adjusted", "coefficient_cutoff": 0.0})),
    ("scm_plus", "stepwise", lambda r: r["stepwise"].update(scm_plus={})),
    ("cossac_like", "search", lambda r: r.update(search={"method": "cossac_like", "seed": 318})),
    ("samba_like", "search", lambda r: r.update(search={"method": "samba_like", "seed": 318, "replicates": 10})),
    # Projection predictive selection, by reference. Each run is read under both baselines: the
    # smallest size within the margin of the reference's held-out score (`draw_<arm>`), and of the
    # best size's (`draw_<arm>_best`). An ARD reference is not run: on phase-1 covm_2 (83 subjects,
    # 54 groups) its scales had not settled after 100 rounds and an hour.
    ("projpred_gs", "projpred", lambda r: r.update(projpred=projpred_request(
        {"kind": "gaussian", "scale": GS_SCALE}))),
    ("projpred_cv", "projpred", lambda r: r.update(projpred=projpred_request(
        {"kind": "cv_gaussian", "scales": [0.03, 0.1, 0.3, 1.0]}))),
]


# The conventional sample-based searches on exact fits (issue #365, `mantra search-covariates`):
# (name, method, estimator). No bank: every structure the search visits is fitted, by a
# `LaplaceContinuous` refit or, under `_saem`, by the SAEM stage scored by importance sampling at
# both stages' default rules. `--conventional` runs the Laplace arms alone (owner, 2026-12-05): one
# default-schedule SAEM fit of a phase-1 scenario's base model (83 subjects) took 176 s on twelve
# cores, where COSSAC fitted 19 structures in 41 s under Laplace refits. A `_saem` arm runs only
# where `--run` names it.
CONVENTIONAL = [(method + suffix, method, backend)
                for suffix, backend in [("", "laplace"), ("_saem", "saem_importance")]
                for method in ("cossac", "samba", "covsamba")]


def conventional_methods(root, work, model, events, fit, strm, headers, row, only=None):
    """COSSAC, SAMBA and covSAMBA on exact fits; returns a report's dictionary, or None."""
    dictionary = None
    for name, method, backend in CONVENTIONAL:
        if name not in only if only is not None else backend != "laplace":
            continue
        request, out = work / f"{name}.request.json", work / f"{name}.json"
        write(request, {"schema_version": "mantra.covariate-search-request/v1alpha1",
                        "candidates": {"groups": groups(strm, headers)},
                        "backend": {"estimator": backend}, "search": {"method": method, "seed": 365}})
        try:
            row["seconds"][name] = mantra(root, ["search-covariates", str(model), str(events), "--fit-result",
                                                 str(fit), "--request", str(request), "--output", str(out)])
        except RuntimeError as error:
            row["failures"][name] = str(error)
            continue
        result = read(out)
        dictionary = dictionary or result["dictionary"]
        row["methods"][name] = None if result.get("failure") else sorted(result["selected_groups"])
        if result.get("failure"):
            row["failures"][name] = result["failure"]
        selected = result.get("fit") or {}
        row[f"{name}_fits"] = {"fits": result["fits"], "failed": result["failed_fits"]}
        row[f"{name}_search"] = {
            "objective": result["objective"], "stop": result["stop"],
            "sample_sets": len(result.get("samplers", [])),
            "replicates": (result.get("samplers") or [{}])[0].get("replicates"),
            "failed_proposals": sum(s["failed_proposals"] for s in result.get("samplers", [])),
            "fit_notes": selected.get("notes", []),
            "value_standard_error": selected.get("value_standard_error"),
            "steps": [{"iteration": step["iteration"], "phase": step["phase"], "chosen": step.get("chosen"),
                       "fitted": len(step["candidates"])} for step in result["steps"]]}
    return dictionary


def projpred_request(reference):
    return {"reference": reference, "seed": 5, "folds": 5, "fold_seed": 9}


def draw_methods(root, work, model, events, fit, strm, headers, row, only=None):
    """Recycled stepwise and the recycled LASSO on a draw bank; returns the dictionary stepwise
    reports (the SCM's operations), or None. `only`: the arms to run, where a carried row holds
    the others (the bank is built again; its seconds are then this run's, under another name)."""
    request = work / "draws.request.json"
    write(request, draw_request(strm, headers))
    bank = work / "bank_draws.json"
    try:
        row["seconds"]["draw_bank" if only is None else "draw_bank_this_run"] = mantra(
            root, ["postre", "bank", str(model), str(events), "--fit-result", str(fit), "--request", str(request),
                   "--output", str(bank)])
    except RuntimeError as error:
        row["failures"]["draw_bank"] = str(error)
        return None
    if only is None:
        row["draw_bank"] = read(bank)["checks"]
    dictionary = None
    for method, leaf, change in DRAW_ARMS:
        if only is not None and method not in only:
            continue
        out = work / f"{method}_draws.json"
        arm_request = request
        if change is not None:
            arm_request = work / f"draws_{method}.request.json"
            document = draw_request(strm, headers)
            change(document)
            write(arm_request, document)
        try:
            row["seconds"][f"draw_{method}"] = mantra(root, [
                "postre", leaf, str(model), str(events), "--fit-result", str(fit),
                "--bank", str(bank), "--request", str(arm_request), "--output", str(out)])
        except RuntimeError as error:
            row["failures"][f"draw_{method}"] = str(error)
            continue
        result = read(out)
        if leaf == "projpred":
            def at(size):
                if size is None:
                    return None
                structure = result["path"][size]["structure"]
                return sorted(g["id"] for g, level in zip(result["dictionary"]["groups"], structure) if level > 0)
            row["methods"][f"draw_{method}"] = at(result.get("size_by_reference"))
            row["methods"][f"draw_{method}_best"] = at(result.get("size_by_best"))
            row["seconds"][f"draw_{method}_best"] = row["seconds"][f"draw_{method}"]
            row[f"draw_{method}"] = {
                "best_size": result.get("best_size"), "size_by_best": result.get("size_by_best"),
                "size_by_reference": result.get("size_by_reference"),
                "failures": result.get("failures", []), "selected_size": result.get("selected_size"),
                "reference_qualified": result["reference"]["qualified"],
                "reference_gate": result.get("reference_gate"),
                "group_scales": result["reference"].get("group_scales", []),
                "scale_grid": result["reference"].get("scale_grid", []),
                "path": [{k: step.get(k) for k in ("size", "added", "mean_divergence", "held_out_difference",
                                                    "held_out_difference_se", "difference_from_best",
                                                    "difference_from_best_se", "folds_agreeing")}
                         for step in result.get("path", [])]}
        else:
            row["methods"][f"draw_{method}"] = (None if result.get("failure")
                                                else sorted(result["selected_groups"]))
        if "fits" in result:
            row[f"draw_{method}_fits"] = {"fits": result["fits"], "failed": result["failed_fits"]}
        if method == "aalasso":
            record = result.get("aalasso") or {}
            row["draw_aalasso"] = {"lambda_chosen": result.get("lambda_chosen"), "failure": result.get("failure"),
                                   "below_cutoff": result.get("below_cutoff", []),
                                   "full_fit_stop": (record.get("full_fit") or {}).get("stop")}
        if method == "stepwise":
            dictionary = result["dictionary"]
            row["draw_stepwise_fits"] = {"fits": result["fits"], "failed": result["failed_fits"]}
            # Each step's chosen structure with its fit: the coefficients and every location and Omega.
            row["draw_stepwise_steps"] = [
                {"phase": step["phase"], "chosen": step.get("chosen"),
                 "fit": next((c.get("fit") for c in step["candidates"]
                              if c.get("change") == step.get("chosen")), None)}
                for step in result["steps"]]
        elif method == "lasso":
            row["draw_lasso"] = {"lambda_chosen": result.get("lambda_chosen"),
                                 "lambda_min": result.get("lambda_min"), "failure": result.get("failure")}
        # Redraw rounds (subjects whose Pareto k ended above the threshold at a fit) and what is
        # left above it on the final bank.
        row[f"draw_{method}_redraws"] = {
            "rounds": [{"round": r["round"], "subjects": len(r["subjects"])} for r in result.get("redraws", [])],
            "tails_left": sorted({t["subject"] for t in result.get("tails", [])}),
        }
    return dictionary


def selected_pairs(selection):
    report = selection["selection"]
    if report.get("selected") is None:
        return None
    structure = report["structures"][report["selected"]]["structure"]
    return sorted(g["id"] for g, level in zip(selection["dictionary"]["groups"], structure) if level > 0)


def subject_covariates(events):
    values = {}
    for r in events["records"]:
        if r["kind"] == "covariate_value":
            values.setdefault(r["subject"], {})[r["covariate"]] = r["value"]
    return values


def column(covariate, values, subjects):
    """A candidate's design column, as the dictionary builds it."""
    if covariate in port.CATEGORICAL:
        reference = port.CATEGORICAL[covariate][1]
        return np.array([0.0 if str(values[s][covariate]) == reference else 1.0 for s in subjects])
    x = np.array([float(values[s][covariate]) for s in subjects])
    return x - np.median(x)


def ebe_regression(fit, events, strm, headers):
    """Forward OLS of each parameter's conditional mode on its candidate columns, p < 0.05."""
    subjects = sorted({r["subject"] for r in events["records"]})
    values = subject_covariates(events)
    effects = fit["model"]["random_effects"][0]["effects"]
    etas = {s["subject"]: s["eta"] for s in fit["population_evaluation"]["subjects"]}
    covariates = [c for c in headers if c in port.CONTINUOUS or c in port.CATEGORICAL]
    chosen = []
    for parameter in parameters_of(strm):
        y = np.array([etas[s][effects.index(f"ETA_{parameter}")] for s in subjects])
        kept = []
        while True:
            best = None
            for c in covariates:
                if c in kept:
                    continue
                x = np.column_stack([np.ones(len(y))] + [column(k, values, subjects) for k in kept + [c]])
                beta, *_ = np.linalg.lstsq(x, y, rcond=None)
                resid = y - x @ beta
                dof = len(y) - x.shape[1]
                cov = (resid @ resid / dof) * np.linalg.inv(x.T @ x)
                p = 2.0 * stats.t.sf(abs(beta[-1] / math.sqrt(cov[-1, -1])), dof)
                if p < 0.05 and (best is None or p < best[1]):
                    best = (c, p)
            if best is None:
                break
            kept.append(best[0])
        chosen.extend(f"{parameter}_i~{c}" for c in kept)
    return sorted(chosen)


def score_screen(root, work, model, events, fit, strm, headers):
    # The screen's default information: a virtual subject the conditional-Hessian audit flags is kept
    # and counted, the statistic qualified while the flagged draws supply at most 1% of the information
    # in any direction (issue #366; on the pooled population one of 12,740 sat at 0.268, which failed
    # every candidate under the old rule).
    request = {"schema_version": "mantra.covariate-screening-request/v1alpha1",
               "gate": {"statistic": "information", "alpha": 0.05, "multiplicity": "none"},
               "candidates": groups(strm, headers)}
    write(work / "screen.request.json", request)
    seconds = mantra(root, ["screen-covariates", str(model), str(events), "--fit-result", str(fit),
                            "--request", str(work / "screen.request.json"), "--output", str(work / "screen.json")])
    report = read(work / "screen.json")
    # A screen that decided no candidate selected nothing only in the sense that it said nothing:
    # it is a failure, named by its first reason, never an empty selection.
    if report["counts"]["not_decided"] == report["counts"]["declared"]:
        reasons = [c.get("unqualified_because") or [c.get("outcome")] for c in report["candidates"]]
        raise RuntimeError(f"the screen decided no candidate ({report['counts']['unqualified']} unqualified): "
                           f"{(reasons[0] or ['?'])[0] if reasons else 'no candidates'}")
    passed = {c["id"].split(":")[0] for c in report.get("candidates", [])
              if (c.get("gate") or {}).get("decision") == "passed"}
    return sorted(passed), seconds


def scm(root, work, model, events, dictionary):
    """Forward (3.84) then backward (6.63), every model fitted by `mantra fit`."""
    operations = {g["id"]: g["forms"][0]["operation"] for g in dictionary["groups"]}
    cache, fits = {}, 0

    def objective(pairs):
        nonlocal fits
        key = tuple(sorted(pairs))
        if key not in cache:
            name = f"scm_{len(cache):04d}"
            path = work / f"{name}.model.json"
            if key:
                write(work / f"{name}.ops.json", [operations[p] for p in key])
                mantra(root, ["model", "apply", str(model), "--op", f"@{work / f'{name}.ops.json'}",
                              "--output", str(path)])
            else:
                path.write_bytes((Path(model).read_text()).encode())
            mantra(root, ["fit", str(path), str(events), "--max-iterations", "300", "--output",
                          str(work / f"{name}.fit.json")])
            fits += 1
            cache[key] = read(work / f"{name}.fit.json")["objective"]
        return cache[key]

    current = []
    while True:
        base = objective(current)
        best = None
        for pair in operations:
            if pair not in current:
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


def true_clearances(checkout, name, parameter):
    """Each subject's true individual elimination parameter (upstream's `appendix/ind_params`), or
    None where it changes over time for some subject."""
    path = Path(checkout) / "appendix" / "ind_params" / f"{name}_ind_params.csv"
    values = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            values.setdefault(r["ID"], set()).add(float(r[f"{parameter}_ind"]))
    if any(len(v) != 1 for v in values.values()):
        return None
    return {subject: next(iter(v)) for subject, v in values.items()}


def final_model(root, work, model, events, dictionary, pairs, cache, truth):
    """The benchmark's other statistics (its Supplementary File S4) for one selected set: the set's
    model fitted once by `mantra fit`, then

    - `BIC = 2 nll + k ln(N)`, `k` the estimated parameters and `N` the subjects;
    - `iRSE50`: every estimate's relative standard error is below 50%;
    - rMPE and rRMSE (percent) of the population predictions against the observed concentrations;
    - the same of the steady-state AUC over a dosing interval, `dose / CL`: the model's population
      clearance for each subject's covariates against the subject's true clearance. The dose
      cancels, so the relative error is `CL_true / CL_pop - 1`. Linear elimination only.

    Sets are fitted once per scenario (`cache`), whichever methods selected them."""
    key = tuple(sorted(pairs))
    if key in cache:
        return cache[key]
    operations = {g["id"]: g["forms"][0]["operation"] for g in dictionary["groups"]}
    name = f"final_{len(cache):03d}"
    path, fit_path = work / f"{name}.model.json", work / f"{name}.fit.json"
    out = {"pairs": list(key)}
    cache[key] = out
    try:
        if key:
            write(work / f"{name}.ops.json", [operations[p] for p in key])
            mantra(root, ["model", "apply", str(model), "--op", f"@{work / f'{name}.ops.json'}",
                          "--output", str(path)])
        else:
            path.write_bytes(Path(model).read_bytes())
        out["seconds"] = mantra(root, ["fit", str(path), str(events), "--max-iterations", "300",
                                       "--output", str(fit_path)])
        fit = read(fit_path)
        package = read(path)
        package["scientific_model"] = fit["model"]
        write(work / f"{name}.fitted.json", package)
        mantra(root, ["diagnostics", str(work / f"{name}.fitted.json"), str(events),
                      "--output", str(work / f"{name}.diagnostics.json")])
        diagnostics = read(work / f"{name}.diagnostics.json")
    except RuntimeError as error:
        out["failure"] = str(error)
        return out
    subjects = len(fit["population_evaluation"]["subjects"])
    out["objective"] = fit["objective"]
    out["converged"] = fit["converged"]
    uncertainty = fit.get("uncertainty") or {}
    summaries = [s for s in uncertainty.get("parameter_summaries", [])
                 if s["descriptor"]["derivation"]["kind"] == "independent"]
    if summaries:
        out["parameters"] = len(summaries)
        out["bic"] = 2.0 * fit["objective"] + len(summaries) * math.log(subjects)
        rse = []
        for s in summaries:
            estimate, sd = s["natural"]["estimate"], s["natural"]["standard_deviation"]
            rse.append(100.0 * sd / abs(estimate) if estimate else math.inf)
        out["largest_rse_percent"] = max(rse)
        out["irse50"] = bool(uncertainty.get("qualification", {}).get("qualified")) and max(rse) < 50.0
    else:
        out["uncertainty_unavailable"] = fit.get("uncertainty_unavailable") or "no uncertainty report"
    relative = np.array([(r["pred"] - r["observation"]) / r["observation"]
                         for r in diagnostics["residuals"]
                         if r["record_state"] == "observed" and r["observation"] > 0.0])
    out["concentration_rmpe"] = 100.0 * float(np.mean(np.abs(relative)))
    out["concentration_rrmse"] = 100.0 * float(np.sqrt(np.mean(relative ** 2)))
    if truth is not None:
        parameter, clearances = truth
        effects = fit["model"]["random_effects"][0]["effects"]
        errors = []
        for s in diagnostics["subjects"]:
            individual = next(p["value"] for p in s["individual_parameters"] if p["name"] == f"{parameter}_i")
            population = individual / math.exp(s["eta"][effects.index(f"ETA_{parameter}")])
            errors.append(clearances[s["subject"]] / population - 1.0)
        errors = np.array(errors)
        out["auc_ss_rmpe"] = 100.0 * float(np.mean(np.abs(errors)))
        out["auc_ss_rrmse"] = 100.0 * float(np.sqrt(np.mean(errors ** 2)))
    return out


def pair_metrics(selected, truth, universe):
    if selected is None:
        return None
    chosen, true = set(selected), set(truth)
    negatives = set(universe) - true
    tp, fp = len(chosen & true), len(chosen - true)
    return {"tpr_pair": tp / len(true) if true else None,
            "tnr_pair": len(negatives - chosen) / len(negatives) if negatives else None,
            "fpr_pair": fp / len(negatives) if negatives else None,
            "ppv_pair": tp / len(chosen) if chosen else None,
            "correct_model": chosen == true}


def scenario(root, checkout, name, with_scm, arms=("Gs",), withdrawn=None, with_draws=False, reused=None,
             carried=None, run=None, with_conventional=False):
    """`reused`: an earlier row whose SCM is taken. `carried`: an earlier row whose every method is
    taken, with only the draw arms named in `run` run here."""
    built = port.transforms_for(checkout, name)
    strm = built["ledger"]["strm"]
    work = Path(root).resolve() / "target" / "pmx_coveval" / name
    work.mkdir(parents=True, exist_ok=True)
    data, binding, model, events, fit = (work / "data.csv", work / "binding.json", work / "model.json",
                                         work / "events.json", work / "fit.json")
    port.derived_dataset(checkout, name, data)
    write(binding, built["binding"])
    write(model, built["model"])
    with open(data, newline="") as f:
        headers = next(csv.reader(f))
    row = {"scenario": name, "strm": strm, "truth": built["ledger"]["truth"], "postre_scope": built["ledger"]["postre"],
           "methods": {}, "failures": {}, "seconds": {}}
    try:
        row["seconds"]["bind"] = mantra(root, ["bind-data", str(data), "--binding", str(binding), "--output", str(events)])
        row["seconds"]["base_fit"] = mantra(root, ["fit", str(model), str(events), "--max-iterations", "300",
                                                   "--output", str(fit)])
    except RuntimeError as error:
        row["failures"]["base_fit"] = str(error)
        return row
    base = read(fit)
    row["base_fit"] = {"objective": base["objective"], "converged": base["converged"],
                       "iterations": len(base["iterations"])}
    events_doc = read(events)
    dictionary = None
    if carried is not None:
        if carried.get("base_fit", {}).get("objective") != row["base_fit"]["objective"]:
            raise SystemExit(f"{name}: the base fit's objective {row['base_fit']['objective']!r} is not the "
                             f"reused report's {carried.get('base_fit', {}).get('objective')!r}")
        fresh = {key: dict(row[key]) for key in ("methods", "failures", "seconds")}
        for key, value in carried.items():
            if key not in ("metrics", "base_fit", "scenario", "strm", "truth", "postre_scope"):
                row[key] = json.loads(json.dumps(value))
        row["reused_methods"] = sorted(set(carried["methods"]) | set(carried["failures"]))
        row["seconds"].pop("total", None)
        row["seconds"]["bind_this_run"], row["seconds"]["base_fit_this_run"] = (
            fresh["seconds"]["bind"], fresh["seconds"]["base_fit"])
    draw_names = {arm for arm, _, _ in DRAW_ARMS}
    if built["ledger"]["postre"] == "in_scope" and (with_draws or draw_names & set(run or [])):
        dictionary = draw_methods(root, work, model, events, fit, strm, headers, row,
                                  only=run if carried is not None else None)
    conventional_names = {arm for arm, _, _ in CONVENTIONAL}
    if built["ledger"]["postre"] == "in_scope" and (with_conventional or conventional_names & set(run or [])):
        found = conventional_methods(root, work, model, events, fit, strm, headers, row,
                                     only=run if carried is not None else None)
        dictionary = dictionary or found
    if built["ledger"]["postre"] == "in_scope" and arms:
        bank = work / "bank.json"
        for arm in arms:
            request = work / f"postre_{arm}.request.json"
            write(request, postre_request(strm, headers, arm))
            try:
                if arm == "Gs":
                    row["seconds"]["bank"] = mantra(root, ["postre", "bank", str(model), str(events), "--fit-result",
                                                           str(fit), "--request", str(request), "--output", str(bank)])
                selection = work / f"selection_{arm}.json"
                row["seconds"][f"select_{arm}"] = mantra(root, [
                    "postre", "select", str(model), str(events), "--fit-result", str(fit), "--bank", str(bank),
                    "--request", str(request), "--bank-output", str(work / f"bank_{arm}.json"),
                    "--output", str(selection)])
                report = read(selection)
                dictionary = report["dictionary"]
                row["methods"][f"postre_{arm}"] = selected_pairs(report)
                row[f"reference_{arm}"] = {k: report["reference"].get(k) for k in
                                           ("qualified", "unqualified_because", "divergences", "support_exits",
                                            "draws_out_of_support", "trajectory_exits")}
                row[f"augmentation_{arm}"] = [{k: r[k] for k in ("round", "support_exits", "points_added")}
                                              for r in report.get("augmentation", [])]
                if arm == "Gs":
                    row["seconds"]["refit_Gs"] = mantra(root, [
                        "postre", "refit", str(model), str(events), "--fit-result", str(fit),
                        "--bank", str(work / f"bank_{arm}.json"), "--request", str(request),
                        "--selection", str(selection), "--output", str(work / "refit_Gs.json")])
                    refits = read(work / "refit_Gs.json")
                    row["refit_Gs"] = [{"label": s["label"], "recycled": s.get("recycled_objective"),
                                        "frozen": s.get("frozen_objective_at_start"),
                                        "refit": s["refit"].get("objective")} for s in refits["structures"]]
            except RuntimeError as error:
                row["failures"][f"postre_{arm}"] = str(error)
            if arm != "Gs" or not bank.exists():
                continue
            # Recycled stepwise and LASSO on the bank the selection ended on, or on the bank as
            # built where the selection failed: neither depends on the selection.
            methods_bank = work / f"bank_{arm}.json"
            if not methods_bank.exists():
                methods_bank = bank
            row["recycled_methods_bank"] = methods_bank.name
            for method in ("stepwise", "lasso"):
                out = work / f"{method}_Gs.json"
                try:
                    row["seconds"][f"recycled_{method}"] = mantra(root, [
                        "postre", method, str(model), str(events), "--fit-result", str(fit),
                        "--bank", str(methods_bank), "--request", str(request),
                        "--output", str(out)])
                except RuntimeError as error:
                    row["failures"][f"recycled_{method}"] = str(error)
                    continue
                result = read(out)
                row["methods"][f"recycled_{method}"] = (
                    None if result.get("failure") else sorted(result["selected_groups"]))
                if method == "stepwise":
                    dictionary = dictionary or result["dictionary"]
                    row["recycled_stepwise_fits"] = {"fits": result["fits"],
                                                     "failed": result["failed_fits"]}
                else:
                    row["recycled_lasso"] = {"lambda_chosen": result.get("lambda_chosen"),
                                             "lambda_min": result.get("lambda_min"),
                                             "failure": result.get("failure")}
    if built["ledger"]["postre"] != "in_scope":
        row["failures"]["postre"] = built["ledger"]["postre_reason"]
    universe = sorted(f"{s['individual_parameter']}~{s['covariate']}" for s in groups(strm, headers))
    row["universe"] = universe
    if carried is None:
        started = time.perf_counter()
        row["methods"]["ebe_regression"] = ebe_regression(base, events_doc, strm, headers)
        row["seconds"]["ebe_regression"] = time.perf_counter() - started
        try:
            row["methods"]["score_screen"], row["seconds"]["score_screen"] = score_screen(
                root, work, model, events, fit, strm, headers)
        except RuntimeError as error:
            row["failures"]["score_screen"] = str(error)
    if reused is not None:
        if reused.get("base_fit", {}).get("objective") != row["base_fit"]["objective"]:
            raise SystemExit(f"{name}: the base fit's objective {row['base_fit']['objective']!r} is not the "
                             f"reused report's {reused.get('base_fit', {}).get('objective')!r}")
        if "scm" in reused["methods"]:
            row["methods"]["scm"] = reused["methods"]["scm"]
            row["scm_fits"] = reused.get("scm_fits")
        if "scm" in reused["failures"]:
            row["failures"]["scm"] = reused["failures"]["scm"]
        if "scm" in reused["seconds"]:
            row["seconds"]["scm"] = reused["seconds"]["scm"]
        row["scm_reused"] = True
    elif with_scm and dictionary is None:
        row["failures"]["scm"] = "neither the PostRe selection nor recycled stepwise gave the dictionary's operations"
    if with_scm and dictionary is not None:
        started = time.perf_counter()
        try:
            row["methods"]["scm"], row["scm_fits"] = scm(root, work, model, events, dictionary)
        except RuntimeError as error:
            row["failures"]["scm"] = str(error)
        row["seconds"]["scm"] = time.perf_counter() - started
    truth = [p for p in built["ledger"]["truth"]]
    row["metrics"] = {method: pair_metrics(pairs, truth, universe) for method, pairs in row["methods"].items()}
    # The benchmark's other statistics: each distinct selected set fitted once, with the base model
    # and the true model beside them.
    if dictionary is not None:
        parameter = parameters_of(strm)[0]
        clearances = true_clearances(checkout, name, parameter) if parameter == "CL" else None
        target = (parameter, clearances) if clearances is not None else None
        # A carried row's fitted sets are not fitted again.
        cache = {tuple(m["pairs"]): m for m in (carried or {}).get("final_models", {}).values() if "pairs" in m}
        sets = {"base": [], "truth": truth}
        sets.update({method: pairs for method, pairs in row["methods"].items() if pairs is not None})
        try:
            row["final_models"] = {label: final_model(root, work, model, events, dictionary, pairs, cache, target)
                                   for label, pairs in sets.items()}
        except KeyError as error:
            # A true pair outside the dictionary (a series covariate) has no operation here.
            row["failures"]["final_models"] = f"no dictionary operation for {error}"
        if target is None:
            row["auc_ss_unavailable"] = ("the elimination parameter is not a clearance constant in time: "
                                         "steady-state AUC is dose / CL only under linear elimination")
    if carried is not None:
        ran = ({f"draw_{arm}{suffix}" for arm in run or [] for suffix in ("", "_best")}
               | (conventional_names & set(run or [])))
        row["reused_methods"] = [m for m in row["reused_methods"] if m not in ran]
    row["withdrawn_upstream"] = (withdrawn or {}).get(name, {})
    write(work / "row.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--scm", action="store_true")
    parser.add_argument("--arms", nargs="*", default=["Gs"], choices=["Gs", "H"],
                        help="the marginal bank's reference arms; none (`--arms`) skips the marginal bank")
    parser.add_argument("--draws", action="store_true",
                        help="recycled stepwise and LASSO on a draw bank (docs/postre.md section 5b)")
    parser.add_argument("--report")
    parser.add_argument("--reuse-scm", help="a stamped report whose direct SCM rows are reused")
    parser.add_argument("--reuse", help="a stamped report whose every method is carried over")
    parser.add_argument("--conventional", action="store_true",
                        help="COSSAC, SAMBA and covSAMBA on exact fits, Laplace refits (issue #365)")
    parser.add_argument("--run", nargs="*", default=[],
                        choices=[arm for arm, _, _ in DRAW_ARMS] + [arm for arm, _, _ in CONVENTIONAL],
                        help="with --reuse: the draw arms and conventional methods to run")
    args = parser.parse_args()
    carry = None
    if args.reuse:
        if args.scm or args.reuse_scm or args.draws or args.arms or args.conventional:
            parser.error("--reuse carries every method: give only --run (and `--arms` with no value)")
        source = json.loads((Path(args.root) / args.reuse).read_text())
        carry = {"report": args.reuse, "provenance": {k: source.get(k) for k in ("head", "working_tree_dirty")},
                 "earlier": source.get("reused_from") or source.get("scm_reused_from"),
                 "rows": {r["scenario"]: r for r in source["rows"]}, "source": source}
        missing = [n for n in args.scenarios if n not in carry["rows"]]
        if missing:
            parser.error(f"--reuse: {args.reuse} has no row for {', '.join(missing)}")
    elif args.run:
        parser.error("--run needs --reuse")
    reuse = None
    if args.reuse_scm:
        if args.scm:
            parser.error("--reuse-scm and --scm are exclusive")
        source = json.loads((Path(args.root) / args.reuse_scm).read_text())
        reuse = {"report": args.reuse_scm, "provenance": {k: source.get(k) for k in ("head", "working_tree_dirty")},
                 "rows": {r["scenario"]: r for r in source["rows"]}}
        missing = [n for n in args.scenarios if n not in reuse["rows"]]
        if missing:
            parser.error(f"--reuse-scm: {args.reuse_scm} has no row for {', '.join(missing)}")
    checkout = fetch_pmx_coveval.ensure(args.root)
    withdrawn = withdrawn_results(args.root, checkout)
    rows = []
    for name in args.scenarios:
        started = time.perf_counter()
        row = scenario(args.root, checkout, name, args.scm, tuple(args.arms), withdrawn, args.draws,
                       reuse["rows"][name] if reuse else None,
                       carried=carry["rows"][name] if carry else None, run=args.run,
                       with_conventional=args.conventional)
        row["seconds"]["total"] = time.perf_counter() - started
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("scenario", "methods", "failures", "seconds")}), flush=True)
    if args.report:
        report = evidence_provenance.stamp({"schema_version": "mantra.pmx-coveval-run/v1", "issue": 318,
                                            "commit": fetch_pmx_coveval.COMMIT,
                                            "arms": carry["source"]["arms"] if carry else args.arms,
                                            "draws": (carry["source"]["draws"] if carry else
                                                      DRAWS if args.draws else None),
                                            "gs_scale": GS_SCALE,
                                            "scm": carry["source"]["scm"] if carry else args.scm,
                                            "scm_reused_from": (
                                                carry["source"].get("scm_reused_from") if carry else
                                                {"report": reuse["report"], "provenance": reuse["provenance"]}
                                                if reuse else None),
                                            "reused_from": ({"report": carry["report"],
                                                             "provenance": carry["provenance"],
                                                             "ran_here": args.run} if carry else None),
                                            "withdrawn_columns": WITHDRAWN_COLUMNS, "rows": rows}, args.root)
        out = Path(args.root) / "validation" / "pmx_coveval" / "reports" / f"{args.report}.json"
        out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
        print("wrote", out)


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", str(os.cpu_count() or 1))
    main()
