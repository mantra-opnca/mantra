"""Pieces the sparse-library effect study shares (issue #227, `docs/effect-discovery.md`): the
requests, the typed samples of an analytic function, and a NumPy oracle of the proposal engine
that shares no code with it (its own term functions, least squares by `numpy.linalg.lstsq`,
thresholding with the ridge as augmented rows, and coordinate-descent LASSO). Imported by
`sindy_effect_evidence.py` and the comparators; it parses no arguments and writes nothing.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAYER = ROOT / "validation" / "sindy_effect_functions"
# The study runs the release binary; `MANTRA_BIN` names another build while a script is developed.
MANTRA = Path(os.environ.get("MANTRA_BIN", ROOT / "target" / "release" / "mantra"))

SAMPLES_SCHEMA = "mantra.effect-samples/v1alpha1"
SAMPLE_REQUEST_SCHEMA = "mantra.effect-sample-request/v1alpha1"
PROPOSAL_REQUEST_SCHEMA = "mantra.effect-proposal-request/v1alpha1"
REFIT_REQUEST_SCHEMA = "mantra.effect-refit-request/v1alpha1"

# The ridge is 1% of the scaled columns' unit diagonal. The smoke tier first ran at 1e-6, where
# the thresholding path on these collinear libraries held nearly every term or none.
STLSQ = {"kind": "stlsq", "thresholds": [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8], "ridge": 1e-2,
         "max_iterations": 100}
LASSO = {"kind": "lasso", "lambdas": 30, "min_ratio": 1e-3, "max_iterations": 500}


def write_json(path, value, indent=1):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # NumPy scalars (a comparison's `bool_`, a count's `int64`) are written as their values.
    text = json.dumps(value, indent=indent, default=lambda scalar: scalar.item())
    Path(path).write_bytes((text + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text())


def run(argv, cwd=None):
    """Runs the `mantra` binary; the completed process and the seconds it took."""
    started = time.perf_counter()
    result = subprocess.run([str(MANTRA), *map(str, argv)], capture_output=True, text=True, cwd=cwd)
    return result, time.perf_counter() - started


def must(argv, cwd=None):
    result, seconds = run(argv, cwd)
    if result.returncode != 0:
        raise SystemExit(f"mantra {' '.join(map(str, argv))} failed:\n{result.stderr[-2000:]}")
    return seconds


# ----------------------------------------------------------------------------------------------
# Requests


def library_input(name, reference, scale, terms):
    return {"input": name, "reference": reference, "scale": scale, "terms": terms}


def term(kind, **fields):
    return {"kind": kind, **fields}


def standard_terms(kappas):
    """Every form the study's libraries offer for a positive input."""
    return ([term("log"), term("linear", chart="identity"), term("power", p=2.0), term("sqrt"),
             term("exp", rate=0.5)] + [term("saturating", kappa=k) for k in kappas])


# The study's two complexity rules. `teacher_discrepancy` reads each row's teacher standard
# error and is the primary rule wherever the samples carry one; `one_se` treats the teacher as
# exact and is the sensitivity arm.
DISCREPANCY_FACTOR = 1.5
RULES = ("teacher_discrepancy", "one_se")


def proposal_request(inputs, *, interactions=(), heredity=None, collinearity=0.98,
                     solvers=(STLSQ, LASSO), folds=5, resamples=100, seed=227, split=None,
                     rows="observed", weights="none", retain=0.2, max_proposals=3, prefix="XI",
                     rule="one_se"):
    request = {
        "schema_version": PROPOSAL_REQUEST_SCHEMA,
        "library": {"inputs": list(inputs),
                    "interactions": [{"left": a, "right": b} for a, b in interactions],
                    "collinearity": collinearity},
        "rows": rows, "column_scale": "per_column_sd", "weights": weights,
        "solvers": list(solvers),
        "complexity": {
            "one_se": {"kind": "one_se", "folds": folds, "seed": seed},
            "teacher_discrepancy": {"kind": "teacher_discrepancy", "factor": DISCREPANCY_FACTOR},
            # Issue #378: the same factor at the design points, which no support is fitted on.
            "teacher_discrepancy_at_design": {
                "kind": "teacher_discrepancy_at_design", "factor": DISCREPANCY_FACTOR,
                "design_factor": DISCREPANCY_FACTOR},
        }[rule],
        "resampling": {"resamples": resamples, "seed": seed + 1, "retain_min_frequency": retain,
                       "max_proposals": max_proposals},
        "coefficient_prefix": prefix,
    }
    if heredity is not None:
        request["library"]["heredity"] = heredity
    if split is not None:
        request["split"] = split
    return request


def numeric_input(name, unit, lower=0.0, upper=None, provenance=None):
    domain = {"kind": "numeric", "lower": lower}
    if upper is not None:
        domain["upper"] = upper
    return {"id": name, "unit": unit, "domain": domain,
            "provenance": provenance or {"kind": "baseline_covariate", "covariate": name}}


def analytic_samples(inputs, columns, outputs, *, design=None, states=None, chart=None,
                     constant="absorbed", units=None, teacher_sd=None):
    """A samples document of an analytic teacher: one subject row per unit, then design points.

    `columns` holds one array per input, `outputs` the chart values; `design` is
    `(columns, outputs)` of points that are evaluated and never fitted; `states` maps a row index
    to `(where, state, reason)` with `where` an input index or `"output"`."""
    states = states or {}
    rows = []
    for i in range(len(outputs)):
        row_inputs = [{"kind": "value", "value": float(c[i])} for c in columns]
        output = {"kind": "value", "value": float(outputs[i])}
        if i in states:
            where, state, reason = states[i]
            marked = {"kind": "state", "state": state, "reason": reason}
            if where == "output":
                output = marked
            else:
                row_inputs[where] = marked
        rows.append({"unit": units[i] if units else f"s{i + 1:04d}",
                     "context": {"kind": "subject_baseline"}, "inputs": row_inputs,
                     "output": output})
        if teacher_sd is not None:
            rows[-1]["teacher_sd"] = teacher_sd
    if design is not None:
        design_columns, design_outputs = design
        for j in range(len(design_outputs)):
            rows.append({"unit": f"design:{j}", "context": {"kind": "design_point", "index": j},
                         "inputs": [{"kind": "value", "value": float(c[j])} for c in design_columns],
                         "output": {"kind": "value", "value": float(design_outputs[j])}})
    return {
        "schema_version": SAMPLES_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": chart or {"kind": "log"}, "unit": "1", "constant": constant},
        "inputs": inputs,
        "resampling_unit": "subject",
        "teacher": {"kind": "analytic", "model_hash": "none", "fit_digest": "none",
                    "events_digest": "none", "latent": "typical"},
        "rows": rows,
    }


# ----------------------------------------------------------------------------------------------
# The oracle


def term_function(spec, z, reference, scale):
    """One library term's values, by this script's own formulas."""
    x, u = z / reference, (z - reference) / scale
    kind = spec["kind"]
    if kind == "linear":
        return u if spec["chart"] == "identity" else np.log(x)
    if kind == "log":
        return np.log(x)
    if kind == "power":
        return x ** spec["p"] - 1.0
    if kind == "sqrt":
        return np.sqrt(x) - 1.0
    if kind == "exp":
        return np.exp(spec["rate"] * u) - 1.0
    if kind == "saturating":
        return x / (spec["kappa"] + x) - 1.0 / (spec["kappa"] + 1.0)
    if kind == "log_saturating":
        return np.log(x / (spec["kappa"] + x)) + np.log(spec["kappa"] + 1.0)
    raise ValueError(kind)


def term_label(name, spec):
    kind = spec["kind"]
    word = {"linear": "linear" if spec.get("chart") == "identity" else "linear_log",
            "log": "log", "sqrt": "sqrt"}.get(kind)
    if kind == "power":
        word = f"power({number(spec['p'])})"
    if kind == "exp":
        word = f"exp({number(spec['rate'])})"
    if kind == "saturating":
        word = f"saturating({number(spec['kappa'])})"
    if kind == "log_saturating":
        word = f"log_saturating({number(spec['kappa'])})"
    return f"{name}:{word}"


def number(value):
    """A float as Rust's `{}` prints it."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def oracle_design(samples, request):
    """Labels, columns and outputs of the fitted rows: subject rows with every value present and
    inside every term's domain (the study's libraries are of numeric inputs)."""
    names = [i["id"] for i in samples["inputs"]]
    fitted = [r for r in samples["rows"] if r["context"]["kind"] != "design_point"
              and r["output"]["kind"] == "value" and all(v["kind"] == "value" for v in r["inputs"])]
    values = {n: np.array([r["inputs"][k]["value"] for r in fitted]) for k, n in enumerate(names)}
    keep = np.ones(len(fitted), dtype=bool)
    for entry in request["library"]["inputs"]:
        needs_positive = any(t["kind"] in ("log", "power") or
                             (t["kind"] == "linear" and t["chart"] == "log") for t in entry["terms"])
        if needs_positive:
            keep &= values[entry["input"]] > 0.0
    labels, columns = [], []
    for entry in request["library"]["inputs"]:
        z = values[entry["input"]][keep]
        for spec in entry["terms"]:
            labels.append(term_label(entry["input"], spec))
            columns.append(term_function(spec, z, entry["reference"], entry.get("scale") or 1.0))
    for pair in request["library"]["interactions"]:
        labels.append(f"{pair['left']}*{pair['right']}")
        columns.append(columns[labels.index(pair["left"])] * columns[labels.index(pair["right"])])
    y = np.array([r["output"]["value"] for r in fitted])[keep]
    return labels, np.array(columns).T, y


def oracle_least_squares(columns, y):
    design = np.column_stack([np.ones(len(y)), columns]) if columns.shape[1] else np.ones((len(y), 1))
    solution = np.linalg.lstsq(design, y, rcond=None)[0]
    return solution[0], solution[1:]


def standardized(columns):
    centred = columns - columns.mean(axis=0)
    return centred / centred.std(axis=0)


def oracle_stlsq(columns, y, threshold, ridge, parents, max_iterations=100):
    """The support thresholding settles on, and how close the nearest coefficient it met came to
    the threshold (relative): a decision inside rounding of the threshold is not a difference
    between two implementations. `parents` maps an interaction's column to its two."""
    z, r = standardized(columns), y - y.mean()
    n = len(y)
    support = list(range(columns.shape[1]))
    margin = np.inf
    for _ in range(max_iterations):
        if not support:
            return support, margin
        design = np.vstack([z[:, support] / np.sqrt(n), np.sqrt(ridge) * np.eye(len(support))])
        rhs = np.concatenate([r / np.sqrt(n), np.zeros(len(support))])
        b = np.linalg.lstsq(design, rhs, rcond=None)[0]
        if threshold > 0:
            margin = min(margin, float(np.min(np.abs(np.abs(b) - threshold))) / threshold)
        kept = [k for k, bk in zip(support, b) if abs(bk) >= threshold]
        while True:
            allowed = [k for k in kept if k not in parents or all(p in kept for p in parents[k])]
            if allowed == kept:
                break
            kept = allowed
        if kept == support:
            return support, margin
        support = kept
    return None, margin


def oracle_lasso(columns, y, penalty, start=None, sweeps=3000):
    """The LASSO solution in the standardized columns by cyclic coordinate descent on the Gram
    matrix, each coordinate's gradient there, and whether the descent settled within its sweeps
    (on a nearly collinear library at a small penalty it may not; such a setting is not
    compared). `start` warm-starts a path."""
    z, r = standardized(columns), y - y.mean()
    n, p = z.shape
    gram, moment = z.T @ z / n, z.T @ r / n
    b = np.zeros(p) if start is None else start.copy()
    gradient = moment - gram @ b
    for _ in range(sweeps):
        moved = 0.0
        for k in range(p):
            rho = gradient[k] + b[k]
            new = np.sign(rho) * max(abs(rho) - penalty, 0.0)
            if new != b[k]:
                gradient -= gram[:, k] * (new - b[k])
                moved = max(moved, abs(new - b[k]))
                b[k] = new
        if moved <= 1e-13:
            return b, moment - gram @ b, True
    return b, moment - gram @ b, False


def check_against_oracle(samples, request, proposal):
    """How far the engine's document lies from the oracle's.

    - The proposals' unpenalized fits: the largest relative difference of the fitted values (what
      a support determines), and of the coefficients over the supports whose standardized columns
      have a condition number of at most 1e4 (a near-collinear support does not determine its
      coefficients to rounding in either implementation; those are counted).
    - The paths: the settings whose support differs. A thresholding decision within 1e-6 of its
      threshold, and a LASSO coordinate within 1e-3 of its penalty's boundary, are undecided
      between two implementations and are counted apart."""
    labels, columns, y = oracle_design(samples, request)
    parents = {labels.index(f"{p['left']}*{p['right']}"): (labels.index(p["left"]), labels.index(p["right"]))
               for p in request["library"]["interactions"]}
    if request["library"].get("heredity") != "strong":
        parents = {}
    duplicates = {t["label"] for t in proposal["library"] if t["duplicate_of"]}
    active = [k for k, label in enumerate(labels) if label not in duplicates]
    worst, fitted_worst, ill_conditioned = 0.0, 0.0, 0
    spread = float(np.std(y)) or 1.0
    for item in proposal["proposals"]:
        index = [labels.index(t) for t in item["terms"]]
        constant, coefficients = oracle_least_squares(columns[:, index], y)
        ours = item["constant"] + columns[:, index] @ np.array(
            [c["value"] for c in item["coefficients"]]) if index else np.full(len(y), item["constant"])
        theirs = constant + columns[:, index] @ coefficients if index else np.full(len(y), constant)
        fitted_worst = max(fitted_worst, float(np.max(np.abs(ours - theirs))) / spread)
        if index and np.linalg.cond(standardized(columns[:, index])) > 1e4:
            ill_conditioned += 1
            continue
        pairs = [(item["constant"], constant)] + [
            (c["value"], b) for c, b in zip(item["coefficients"], coefficients)]
        worst = max([worst] + [abs(a - b) / (1.0 + abs(b)) for a, b in pairs])
    mismatches, undecided, compared, unsettled = [], 0, 0, 0
    for solver, spec in zip(proposal["solvers"], request["solvers"]):
        warm = None
        for entry in solver["path"]:
            if entry["setting"] is None or entry["terms"] is None:
                continue
            found = sorted(labels.index(t) for t in entry["terms"])
            if spec["kind"] == "stlsq":
                local = {active.index(k): tuple(active.index(p) for p in v)
                         for k, v in parents.items() if k in active}
                compared += 1
                expected, margin = oracle_stlsq(columns[:, active], y, entry["setting"],
                                                spec["ridge"], local)
                same = expected is not None and sorted(active[k] for k in expected) == found
                borderline = margin < 1e-6
            else:
                b, gradient, settled = oracle_lasso(columns[:, active], y, entry["setting"], warm)
                warm = b
                if not settled:
                    unsettled += 1
                    continue
                compared += 1
                clear_in = {active[k] for k in range(len(active)) if abs(b[k]) > 1e-6}
                clear_out = {active[k] for k in range(len(active)) if b[k] == 0.0
                             and abs(gradient[k]) < entry["setting"] * (1.0 - 1e-3)}
                # Heredity may drop an interaction the penalty kept, and with it nothing else.
                same = (clear_in - set(parents)) <= set(found) and not (set(found) & clear_out)
                borderline = False
            if not same and borderline:
                undecided += 1
            elif not same:
                mismatches.append({"solver": solver["solver"], "setting": entry["setting"]})
    return {"coefficient_rel": worst, "fitted_rel": fitted_worst,
            "ill_conditioned_supports": ill_conditioned, "path_settings_compared": compared,
            "path_undecided": undecided, "path_oracle_unsettled": unsettled,
            "path_mismatches": mismatches}


# ----------------------------------------------------------------------------------------------
# What a replicate reports


def class_support(proposal, terms):
    """The equivalence classes of `terms`; none where they are not all in the library (a truth
    the library does not hold has no class support to recover)."""
    classes = {t["label"]: t["class"] for t in proposal["library"]}
    if terms is None or any(t not in classes for t in terms):
        return None
    return sorted({classes[t] for t in terms})


FIT_STAGES = ("teacher_full", "teacher_fold", "refit_full", "refit_fold")


def fit_counts():
    """Counts of the fits behind a result, in all and apart by stage (issue #378): the teacher on
    every subject, its cross-fitting folds, the refits on every subject and their folds."""
    none = {"planned": 0, "failed": 0, "unconverged": 0}
    return {**none, "by_stage": {stage: dict(none) for stage in FIT_STAGES}}


def count_fit(counts, stage, failed, unconverged, planned=1):
    for target in (counts, counts["by_stage"][stage]):
        target["planned"] += planned
        target["failed"] += int(failed)
        target["unconverged"] += int(unconverged)


def count_refit(counts, entry):
    """One refit entry: its fit on every subject and its folds' training fits."""
    held = entry["held_out"]
    count_fit(counts, "refit_full", entry["status"] == "failed", entry["status"] == "unconverged")
    count_fit(counts, "refit_fold", sum(f["failure"] is not None for f in held["folds"]),
              sum(f["training_converged"] is False for f in held["folds"]), len(held["folds"]))


def function_error(candidate, reference, floor=0.1):
    """The protocol's relative function error: RMS of the difference over the reference's
    standard deviation, or over `floor` chart units where the reference is constant."""
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    rmse = float(np.sqrt(np.mean((candidate - reference) ** 2)))
    spread = float(np.std(reference))
    return rmse / (spread if spread > 1e-12 else floor)


def proposal_values(samples, request, item, columns_of):
    """A proposal's chart values at arrays of inputs (`columns_of`: input name to values)."""
    value = np.full(len(next(iter(columns_of.values()))), item["constant"])
    specs = {}
    for entry in request["library"]["inputs"]:
        for spec in entry["terms"]:
            specs[term_label(entry["input"], spec)] = (entry, spec)

    def one(label):
        entry, spec = specs[label]
        return term_function(spec, columns_of[entry["input"]], entry["reference"],
                             entry.get("scale") or 1.0)

    for coefficient in item["coefficients"]:
        factors = coefficient["term"].split("*")
        value = value + coefficient["value"] * np.prod([one(f) for f in factors], axis=0)
    return value
