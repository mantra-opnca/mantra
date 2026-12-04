"""Issue #227, experiments 2 and 3: the propose-then-refit workflow on simulated populations.

The data come from this script's own closed-form one-compartment intravenous bolus; the engine
sees events and models. One replicate runs the whole workflow through the binary: a flexible
teacher fitted on every subject and on each cross-fitting fold's training events, typed samples,
the proposal, and the refit of the proposals beside the teacher, the null, prespecified
conventional forms and the true form, with held-out scores. Imported by
`sindy_effect_evidence.py`.
"""
import json
import time

import numpy as np

from score_study_common import null_model
from sindy_effect_common import (
    MANTRA, REFIT_REQUEST_SCHEMA, RULES, SAMPLE_REQUEST_SCHEMA, SAMPLES_SCHEMA, class_support,
    function_error, library_input, numeric_input, proposal_request, proposal_values, read_json,
    run, standard_terms, term, write_json)

WT_REF, WT_SCALE, CRCL_REF, CRCL_SCALE = 70.0, 20.0, 80.0, 30.0
CL, V, OMEGA_V, SIGMA_ADD, DOSE = 4.0, 20.0, 0.04, 0.05, 100.0
RICH = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
SPARSE = [1.0, 6.0]
WT = "covariate(WT) / 70"
CRCL = "covariate(CRCL) / 80"


def ln_wt(v):
    return np.log(v["WT"] / WT_REF)


def ln_crcl(v):
    return np.log(v["CRCL"] / CRCL_REF)


def sat(v, kappa=0.5):
    x = v["CRCL"] / CRCL_REF
    return x / (kappa + x) - 1.0 / (kappa + 1.0)


def hill(v):
    """The realistic example's renal factor on the log chart, zero at the reference."""
    def factor(crcl):
        return 0.3 + 0.7 * crcl ** 2 / (55.0 ** 2 + crcl ** 2)
    return np.log(factor(v["CRCL"]) / factor(CRCL_REF))


# A truth on the log-clearance chart: its function, its library terms (none where the library
# does not hold it), and its own form as a comparator (expression, starts, evaluation).
TRUTHS = {
    "power_and_saturating": dict(
        f=lambda v: 0.75 * ln_wt(v) + 1.2 * sat(v),
        terms=["WT:log", "CRCL:saturating(0.5)"],
        form=(f"exp(T1 * log({WT}) + T2 * ({CRCL} / (0.5 + {CRCL}) - 0.6666666666666666))",
              {"T1": 0.5, "T2": 0.5}, lambda p, v: p["T1"] * ln_wt(v) + p["T2"] * sat(v))),
    "linear_and_exponential": dict(
        f=lambda v: 0.3 * (v["CRCL"] - CRCL_REF) / CRCL_SCALE
        + 0.4 * (np.exp(0.5 * (v["WT"] - WT_REF) / WT_SCALE) - 1.0),
        terms=["WT:exp(0.5)", "CRCL:linear"],
        form=("exp(T1 * ((covariate(CRCL) - 80) / 30) + T2 * (exp(0.5 * ((covariate(WT) - 70) / 20)) - 1))",
              {"T1": 0.1, "T2": 0.1},
              lambda p, v: p["T1"] * (v["CRCL"] - CRCL_REF) / CRCL_SCALE
              + p["T2"] * (np.exp(0.5 * (v["WT"] - WT_REF) / WT_SCALE) - 1.0))),
    "null": dict(f=lambda v: np.zeros(len(v["WT"])), terms=[], form=None),
    # Experiment 3: allometric weight and a saturating renal factor that no library term is.
    "allometric_hill": dict(
        f=lambda v: 0.75 * ln_wt(v) + hill(v), terms=None,
        form=(f"exp(T1 * log({WT})) * ((0.3 + 0.7 * covariate(CRCL) ^ 2 / (T2 ^ 2 + covariate(CRCL) ^ 2)) / 0.7751196172248804)",
              {"T1": 0.5, "T2": 70.0},
              lambda p, v: p["T1"] * ln_wt(v) + np.log(
                  (0.3 + 0.7 * v["CRCL"] ** 2 / (p["T2"] ** 2 + v["CRCL"] ** 2)) / 0.7751196172248804))),
}

# Prespecified conventional forms: expression, starts, evaluation on the chart.
FORMS = {
    "allometric": (f"exp(B_WT * log({WT}))", {"B_WT": 0.5}, lambda p, v: p["B_WT"] * ln_wt(v)),
    "power_both": (f"exp(B_WT * log({WT}) + B_CR * log({CRCL}))", {"B_WT": 0.5, "B_CR": 0.3},
                   lambda p, v: p["B_WT"] * ln_wt(v) + p["B_CR"] * ln_crcl(v)),
    "linear_both": ("exp(B_WT * ((covariate(WT) - 70) / 20) + B_CR * ((covariate(CRCL) - 80) / 30))",
                    {"B_WT": 0.1, "B_CR": 0.1},
                    lambda p, v: p["B_WT"] * (v["WT"] - WT_REF) / WT_SCALE
                    + p["B_CR"] * (v["CRCL"] - CRCL_REF) / CRCL_SCALE),
}

LIBRARIES = {
    "standard": [library_input("WT", WT_REF, WT_SCALE, standard_terms([1.0])),
                 library_input("CRCL", CRCL_REF, CRCL_SCALE, standard_terms([0.5, 2.0]))],
    # No term of renal function saturates or is logarithmic: the truth's renal term is absent.
    "misspecified": [library_input("WT", WT_REF, WT_SCALE, standard_terms([1.0])),
                     library_input("CRCL", CRCL_REF, CRCL_SCALE,
                                   [term("linear", chart="identity"), term("power", p=2.0),
                                    term("exp", rate=0.5)])],
}

BASE_CELL = dict(n=100, times="rich", omega_cl=0.09, sigma_prop=0.1, correlation=0.0,
                 crcl_range=(20.0, 180.0), truth="power_and_saturating", teacher="spline",
                 library="standard")


def simulate(cell, rng):
    """One population: covariates, clearances and observations, and the events document."""
    n = cell["n"]
    z = rng.normal(size=(n, 2))
    z[:, 1] = cell["correlation"] * z[:, 0] + np.sqrt(1.0 - cell["correlation"] ** 2) * z[:, 1]
    wt = np.clip(70.0 * np.exp(0.25 * z[:, 0]), 35.0, 160.0)
    crcl = np.clip(75.0 * np.exp(0.45 * z[:, 1]), *cell["crcl_range"])
    covariates = {"WT": np.round(wt, 3), "CRCL": np.round(crcl, 3)}
    log_effect = TRUTHS[cell["truth"]]["f"](covariates)
    cl = CL * np.exp(log_effect + rng.normal(0.0, np.sqrt(cell["omega_cl"]), n))
    v = V * np.exp(rng.normal(0.0, np.sqrt(OMEGA_V), n))
    times = RICH if cell["times"] == "rich" else SPARSE
    records, row = [], 0
    for i in range(n):
        subject = f"s{i + 1:04d}"
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "iv", "amount": DOSE})
        row += 1
        for name in ("WT", "CRCL"):
            records.append({"subject": subject, "time": 0.0, "source_row": row,
                            "kind": "covariate_value", "covariate": name,
                            "value": float(covariates[name][i])})
            row += 1
        for t in times:
            mean = DOSE / v[i] * np.exp(-cl[i] / v[i] * t)
            sd = np.sqrt(SIGMA_ADD ** 2 + (cell["sigma_prop"] * mean) ** 2)
            records.append({"subject": subject, "time": t, "source_row": row, "kind": "observation",
                            "value": float(mean + rng.normal(0.0, sd))})
            row += 1
    declared = lambda name, unit, lo, hi: {  # noqa: E731
        "id": name, "value": {"type": "numeric", "unit": unit, "lower": lo, "upper": hi},
        "missingness": {"policy": "forbidden"}}
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
              "covariates": [declared("WT", "kg", 30.0, 200.0), declared("CRCL", "mL/min", 1.0, 300.0)],
              "records": records}
    return events, covariates


def slot(expression):
    """`CL_i` reading the effect as its own individual parameter."""
    return [{"kind": "add_individual", "id": "EFF_i", "unit": "1", "expression": expression},
            {"kind": "set_expression", "individual": "CL_i", "expression": {"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"}, {"op": "individual", "id": "EFF_i"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}}]


def spline_teacher(path, covariates, inputs=("WT", "CRCL")):
    """A restricted cubic spline of each input on its log chart: knots at the 10th, 50th and 90th
    percentiles, so two coefficients per input."""
    write_json(path, null_model())
    operations = slot({"op": "constant", "value": 1.0})
    for name in inputs:
        knots = [float(k) for k in np.quantile(np.log(covariates[name]), [0.1, 0.5, 0.9])]
        operations.insert(1 + inputs.index(name), {
            "kind": "add_covariate_term", "individual_parameter": "EFF_i", "covariate": name,
            "entry": "multiplicative",
            "term": {"kind": "restricted_cubic_spline", "chart": {"kind": "log"}, "knots": knots,
                     "reference": {"WT": WT_REF, "CRCL": CRCL_REF}[name]},
            "coefficients": [{"id": f"S_{name}_{k}", "value": 0.0, "unit": "1", "domain": "real"}
                             for k in (1, 2)]})
    write_json(str(path) + ".ops", operations)
    return ["model", "apply", path, "--op", f"@{path}.ops"], []


def network_teacher(path, covariates, seed):
    """A declared network (issue #56) of both inputs: five `tanh` units, a positive output."""
    write_json(path, null_model())
    add = ["model", "add-network", path, "EFF", "--network-output", "EFFECT:1:positive",
           "--hidden", "5:tanh", "--seed", seed, "--init-output-gain", 0.1,
           "--input", "WT:kg:70:25", "--input", "CRCL:mL/min:80:40"]
    write_json(str(path) + ".ops", slot({
        "op": "network", "network": "EFF", "output": "EFFECT",
        "inputs": [{"op": "covariate", "id": "WT"}, {"op": "covariate", "id": "CRCL"}]}))
    return add, ["model", "apply", path, "--op", f"@{path}.ops"]


def fit(model, events, output, optimizer, iterations, threads):
    argv = ["fit", model, events, "--output", output, "--max-iterations", iterations,
            "--threads", threads]
    if optimizer != "rtr":
        argv += ["--optimizer", optimizer]
    result, seconds = run(argv)
    if result.returncode != 0:
        return None, seconds, result.stderr.strip()[-300:]
    return read_json(output), seconds, None


def grid_points(covariates):
    """Design points: each input over its observed 5th to 95th percentile with the other at its
    reference, then the same out to half and twice the observed extremes."""
    points, outside = [], []
    for name, other in (("WT", CRCL_REF), ("CRCL", WT_REF)):
        lo, hi = np.quantile(covariates[name], [0.05, 0.95])
        for value in np.linspace(lo, hi, 9):
            points.append((name, float(value), other, False))
        for value in (0.5 * covariates[name].min(), 2.0 * covariates[name].max()):
            points.append((name, float(value), other, True))
    rows = [[v, o] if n == "WT" else [o, v] for n, v, o, _ in points]
    return rows, np.array([p[3] for p in points])


def replicate(cell, index, settings, work, seed):
    """The whole workflow on one simulated population; every stage's outcome and seconds."""
    rng = np.random.default_rng([seed, index])
    events, covariates = simulate(cell, rng)
    truth = TRUTHS[cell["truth"]]
    out = {"replicate": index, "status": "completed", "failure": None, "seconds": {},
           "fits": {"planned": 0, "failed": 0, "unconverged": 0}}
    write_json(work / "events.json", events)
    teacher_model = work / "teacher.model.json"
    if cell["teacher"] == "network":
        steps = network_teacher(teacher_model, covariates, seed + index)
        optimizer, iterations = "lbfgs", settings["network_iterations"]
    else:
        inputs = ("WT",) if cell["teacher"] == "spline_weight_only" else ("WT", "CRCL")
        steps = spline_teacher(teacher_model, covariates, inputs)
        optimizer, iterations = "rtr", 300
    for step in steps:
        if step:
            result, _ = run(step)
            if result.returncode != 0:
                out.update(status="failed", failure=f"teacher model: {result.stderr.strip()[-300:]}")
                return out

    def count(fitted, error):
        out["fits"]["planned"] += 1
        out["fits"]["failed"] += fitted is None
        out["fits"]["unconverged"] += fitted is not None and not fitted["converged"]
        return error

    # The teacher on every subject, and on each fold's training events.
    started = time.perf_counter()
    teacher, _, error = fit(teacher_model, work / "events.json", work / "teacher.fit.json",
                            optimizer, iterations, settings["threads"])
    if count(teacher, error):
        out.update(status="failed", failure=f"teacher fit: {error}")
        return out
    folds = settings["folds"]
    result, _ = run(["propose-effect", "folds", work / "events.json", "--folds", folds,
                     "--seed", seed + index, "--output-dir", work / "folds",
                     "--output", work / "folds.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"folds: {result.stderr.strip()[-300:]}")
        return out
    fold_flags = []
    for k in range(folds):
        fitted, _, error = fit(teacher_model, work / "folds" / f"fold_{k}.train.events.json",
                               work / "folds" / f"fit_{k}.json", optimizer, iterations,
                               settings["threads"])
        count(fitted, error)
        if fitted is not None:
            fold_flags += ["--fold-fit", f"{k}={work / 'folds' / f'fit_{k}.json'}"]
    out["seconds"]["teacher_fits"] = round(time.perf_counter() - started, 3)
    out["teacher"] = {"converged": teacher["converged"], "objective": teacher["objective"]}

    # Typed samples: cross-fitted at the subjects, the full teacher at the design points.
    points, outside = grid_points(covariates)
    sample_request = {
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "1", "constant": "absorbed"},
        "inputs": [numeric_input("WT", "kg"), numeric_input("CRCL", "mL/min")],
        "contexts": [{"kind": "subject_baseline"}, {"kind": "design_points", "points": points}],
        "latent": "typical", "teacher_kind": cell["teacher"],
        "cross_fitting": {"folds": folds, "seed": seed + index,
                          "unconverged": "accept" if cell["teacher"] == "network" else "refuse"}}
    write_json(work / "sample.request.json", sample_request)
    started = time.perf_counter()
    result, _ = run(["propose-effect", "sample", teacher_model, work / "events.json",
                     work / "sample.request.json", "--fit", work / "teacher.fit.json", *fold_flags,
                     "--threads", settings["threads"], "--output", work / "samples.json"])
    out["seconds"]["sample"] = round(time.perf_counter() - started, 3)
    if result.returncode != 0:
        out.update(status="failed", failure=f"sample: {result.stderr.strip()[-300:]}")
        return out
    samples = read_json(work / "samples.json")
    subject_rows = [r for r in samples["rows"] if r["context"]["kind"] == "subject_baseline"]
    order = {r["unit"]: k for k, r in enumerate(subject_rows)}
    at = {name: np.array([covariates[name][int(u[1:]) - 1] for u in order]) for name in covariates}
    truth_at = truth["f"](at)
    teacher_values = np.array([r["output"].get("value", np.nan) for r in subject_rows])
    usable = np.isfinite(teacher_values)
    out["teacher"]["cross_fitted_rows"] = int(usable.sum())
    out["teacher"]["error_vs_truth"] = (
        function_error(teacher_values[usable], truth_at[usable]) if usable.any() else None)

    # The proposal: under the teacher's own uncertainty (the primary rule, whose proposals are
    # refitted), and with the teacher taken as exact (the sensitivity arm, proposed only).
    truth_classes, by_rule = None, {}
    started = time.perf_counter()
    for rule in RULES:
        request = proposal_request(LIBRARIES[cell["library"]], resamples=settings["resamples"],
                                   seed=seed + index, split=cell.get("split"), rule=rule)
        write_json(work / f"proposal.{rule}.request.json", request)
        result, _ = run(["propose-effect", "propose", work / "samples.json",
                         work / f"proposal.{rule}.request.json", "--threads", settings["threads"],
                         "--output", work / f"proposal.{rule}.json"])
        if result.returncode != 0:
            out.update(status="failed", failure=f"propose ({rule}): {result.stderr.strip()[-300:]}")
            return out
        document = read_json(work / f"proposal.{rule}.json")
        truth_classes = None if truth["terms"] is None else class_support(document, truth["terms"])
        solvers = []
        for solver in document["solvers"]:
            item = next(p for p in document["proposals"]
                        if any(s["solver"] == solver["solver"] and s["selected"] for s in p["sources"]))
            values = proposal_values(samples, request, item, at)
            stability = solver["stability"]
            selected = class_support(document, solver["selected"])
            solvers.append({
                "solver": solver["solver"], "selected": solver["selected"],
                "rule_met": solver["rule_met"], "proposal": item["index"],
                "class_support_recovered": None if truth_classes is None else selected == truth_classes,
                "nonconstant": bool(solver["selected"]),
                "error_vs_teacher": function_error(values[usable], teacher_values[usable]),
                "error_vs_truth": function_error(values, truth_at),
                "resamples_planned": stability["planned"],
                "resamples_failed": len(stability["failed"]),
                "selected_class_support_frequency": stability["selected_class_support_frequency"],
                "class_support_jaccard_median": stability["class_support_jaccard_median"]})
        by_rule[rule] = {"label": document["label"], "rows": document["rows"], "solvers": solvers}
    out["seconds"]["propose"] = round(time.perf_counter() - started, 3)
    out["proposal"] = by_rule[RULES[0]]
    out["sensitivity_one_se"] = by_rule["one_se"]
    proposal = read_json(work / f"proposal.{RULES[0]}.json")
    request = read_json(work / f"proposal.{RULES[0]}.request.json")
    (work / "proposal.json").write_bytes((work / f"proposal.{RULES[0]}.json").read_bytes())

    # Stage B: the proposals beside the teacher, the null, the conventional forms and the truth.
    forms = dict(FORMS)
    if truth["form"] is not None:
        forms["true_form"] = truth["form"]
    comparators = [{"kind": "teacher"}, {"kind": "null"}] + [
        {"kind": "form", "name": name, "expression": expression,
         # The renal half-saturation is squared in its form and stays positive.
         "parameters": [{"id": k, "value": v, "domain": "positive" if k == "T2" else "real"}
                        for k, v in starts.items()]}
        for name, (expression, starts, _) in forms.items()]
    refit_request = {
        "schema_version": REFIT_REQUEST_SCHEMA,
        "proposals": [p["index"] for p in proposal["proposals"]], "shape": cell.get("shape", "held"),
        "max_iterations": 300, "comparators": comparators,
        "held_out": {"folds": folds, "seed": seed + index}, "uncertainty": True}
    write_json(work / "refit.request.json", refit_request)
    started = time.perf_counter()
    result, _ = run(["propose-effect", "refit", teacher_model, work / "events.json",
                     work / "proposal.json", work / "refit.request.json",
                     "--fit", work / "teacher.fit.json", *fold_flags,
                     "--threads", settings["threads"], "--output", work / "refits.json"])
    out["seconds"]["refit"] = round(time.perf_counter() - started, 3)
    if result.returncode != 0:
        out.update(status="failed", failure=f"refit: {result.stderr.strip()[-300:]}")
        return out
    refits = read_json(work / "refits.json")
    out["refit_label"] = refits["label"]
    out["entries"] = []
    quantiles = {name: np.quantile(covariates[name], [0.1, 0.5, 0.9]) for name in covariates}
    for entry in refits["entries"]:
        parameters = {p["id"]: p["value"] for p in entry["parameters"]}
        held = entry["held_out"]
        row = {"name": entry["name"], "kind": entry["kind"], "terms": entry["terms"],
               "status": entry["status"], "failure": entry["failure"],
               "objective": entry["objective"], "held_out_score": held["score"],
               "held_out_unavailable": held["unavailable"],
               "uncertainty_qualified": entry["uncertainty_qualified"],
               "error_vs_truth": None, "coverage": None}
        if entry["kind"] != "teacher":
            out["fits"]["planned"] += 1 + len(held["folds"])
            out["fits"]["failed"] += (entry["status"] == "failed") + sum(
                f["failure"] is not None for f in held["folds"])
            out["fits"]["unconverged"] += (entry["status"] == "unconverged") + sum(
                f["training_converged"] is False for f in held["folds"])
        if entry["status"] != "failed":
            if entry["kind"] == "proposal":
                item = {"constant": 0.0, "coefficients": [
                    {"term": p["term"], "value": parameters[p["id"]]}
                    for p in entry["lowered"] if p["role"] == "coefficient"]}
                evaluate = lambda v, item=item: proposal_values(samples, request, item, v)  # noqa: E731
            elif entry["kind"] == "form":
                evaluate = lambda v, e=entry: forms[e["name"]][2](parameters, v)  # noqa: E731
            elif entry["kind"] == "null":
                evaluate = lambda v: np.zeros(len(v["WT"]))  # noqa: E731
            else:
                evaluate = None
            if evaluate is not None:
                row["error_vs_truth"] = function_error(evaluate(at), truth_at)
            covariance = entry["added_covariance"]
            if (entry["kind"] == "proposal" and covariance is not None
                    and cell.get("shape", "held") == "held"):
                row["coverage"] = interval_coverage(entry, covariance, samples, request, truth,
                                                    quantiles)
        out["entries"].append(row)
    if index == 0:
        out["curves"] = curves(samples, request, refits, out, truth, points, outside)
    return out


def curves(samples, request, refits, out, truth, points, outside):
    """For a figure: along each input with the other at its reference, the truth, the teacher
    fitted on every subject, and the refitted primary proposal (the LASSO selection)."""
    design = [r for r in samples["rows"] if r["context"]["kind"] == "design_point"]
    primary = next(s["proposal"] for s in out["proposal"]["solvers"] if s["solver"] == "lasso")
    entry = next(e for e in refits["entries"] if e["proposal"] == primary)
    parameters = {p["id"]: p["value"] for p in entry["parameters"]}
    item = {"constant": 0.0, "coefficients": [
        {"term": p["term"], "value": parameters.get(p["id"], float("nan"))}
        for p in entry["lowered"] if p["role"] == "coefficient"]}
    result = {}
    for column, name in enumerate(("WT", "CRCL")):
        keep = [k for k, point in enumerate(points)
                if not outside[k] and point[1 - column] == (CRCL_REF, WT_REF)[column]
                and k // 11 == column]
        at = {"WT": np.array([points[k][0] for k in keep]),
              "CRCL": np.array([points[k][1] for k in keep])}
        result[name] = {
            "grid": at[name].tolist(), "truth": truth["f"](at).tolist(),
            "teacher": [design[k]["output"].get("value") for k in keep],
            "proposal": (proposal_values(samples, request, item, at).tolist()
                         if entry["status"] != "failed" else None),
            "terms": entry["terms"]}
    return result


def interval_coverage(entry, covariance, samples, request, truth, quantiles):
    """Whether the refit's nominal 95% delta-method interval of the function on the chart covers
    the truth, at the 10th, 50th and 90th percentile of each input with the other at its
    reference. The function is linear in the coefficients, so the interval is exact for the
    reported covariance; an unqualified report counts as not covering."""
    ids = covariance["parameters"]
    sigma = np.array(covariance["covariance"])
    estimates = {p["id"]: p["value"] for p in entry["parameters"]}
    covered = []
    for name, reference_of_other in (("WT", ("CRCL", CRCL_REF)), ("CRCL", ("WT", WT_REF))):
        for value in quantiles[name]:
            v = {name: np.array([value]), reference_of_other[0]: np.array([reference_of_other[1]])}
            gradient = np.array([
                proposal_values(samples, request, {"constant": 0.0, "coefficients": [
                    {"term": p["term"], "value": 1.0}]}, v)[0]
                if p["role"] == "coefficient" else 0.0
                for p in entry["lowered"] if p["id"] in ids])
            centre = sum(g * estimates[i] for g, i in zip(gradient, ids))
            half = 1.959963984540054 * float(np.sqrt(max(gradient @ sigma @ gradient, 0.0)))
            target = float(truth["f"](v)[0])
            covered.append(bool(entry["uncertainty_qualified"]) and abs(centre - target) <= half)
    return covered


def ebe_control(cell, index, settings, work, seed):
    """The named control the decision record warns against: the null model's empirical Bayes
    clearance effects regressed on the library as though they were the function."""
    rng = np.random.default_rng([seed, index])
    events, covariates = simulate(cell, rng)
    write_json(work / "events.json", events)
    write_json(work / "null.model.json", null_model())
    fitted, _, error = fit(work / "null.model.json", work / "events.json", work / "null.fit.json",
                           "rtr", 300, settings["threads"])
    if fitted is None:
        return {"replicate": index, "status": "failed", "failure": error}
    truth = TRUTHS[cell["truth"]]
    modes = {s["subject"]: s["eta"][0] for s in fitted["population_evaluation"]["subjects"]}
    subjects = sorted(modes)
    at = {name: np.array([covariates[name][int(u[1:]) - 1] for u in subjects]) for name in covariates}
    samples = {
        "schema_version": SAMPLES_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "1", "constant": "absorbed"},
        "inputs": [numeric_input("WT", "kg"), numeric_input("CRCL", "mL/min")],
        "resampling_unit": "subject",
        "teacher": {"kind": "ebe_regression_control", "model_hash": "none", "fit_digest": "none",
                    "events_digest": "none", "latent": "conditional_modes"},
        "rows": [{"unit": u, "context": {"kind": "subject_baseline"},
                  "inputs": [{"kind": "value", "value": float(at["WT"][k])},
                             {"kind": "value", "value": float(at["CRCL"][k])}],
                  "output": {"kind": "value", "value": modes[u]}} for k, u in enumerate(subjects)]}
    request = proposal_request(LIBRARIES[cell["library"]], resamples=settings["resamples"],
                               seed=seed + index)
    write_json(work / "ebe.samples.json", samples)
    write_json(work / "ebe.request.json", request)
    result, _ = run(["propose-effect", "propose", work / "ebe.samples.json",
                     work / "ebe.request.json", "--threads", settings["threads"],
                     "--output", work / "ebe.proposal.json"])
    if result.returncode != 0:
        return {"replicate": index, "status": "failed", "failure": result.stderr.strip()[-300:]}
    proposal = read_json(work / "ebe.proposal.json")
    truth_classes = None if truth["terms"] is None else class_support(proposal, truth["terms"])
    item = proposal["proposals"][0]
    return {"replicate": index, "status": "completed", "failure": None,
            "selected": item["terms"],
            "class_support_recovered": None if truth_classes is None
            else class_support(proposal, item["terms"]) == truth_classes,
            "error_vs_truth": function_error(proposal_values(samples, request, item, at),
                                             truth["f"](at))}


def enumeration_cost(cell, settings, work, seed, proposal_size):
    """The cost the workflow avoids: direct refits of every support of the library up to the
    size of the largest retained proposal. A keyed sample of the supports is refitted in one
    `refit` call at the study's thread count; the cost is its mean seconds times the count."""
    from itertools import combinations
    rng = np.random.default_rng([seed, 7])
    events, covariates = simulate(cell, rng)
    write_json(work / "events.json", events)
    teacher_model = work / "teacher.model.json"
    for step in spline_teacher(teacher_model, covariates):
        if step:
            run(step)
    fitted, _, error = fit(teacher_model, work / "events.json", work / "teacher.fit.json", "rtr",
                           300, settings["threads"])
    if fitted is None:
        return {"status": "failed", "failure": error}
    texts = []
    for entry in LIBRARIES[cell["library"]]:
        z = f"covariate({entry['input']})"
        x, u = f"{z} / {entry['reference']}", f"(({z} - {entry['reference']}) / {entry['scale']})"
        for spec in entry["terms"]:
            texts.append({
                "linear": u, "log": f"log({x})", "power": f"(({x}) ^ {spec.get('p')} - 1)",
                "sqrt": f"(sqrt({x}) - 1)", "exp": f"(exp({spec.get('rate')} * {u}) - 1)",
                "saturating": f"({x} / ({spec.get('kappa')} + {x}) - {1.0 / (spec.get('kappa', 1.0) + 1.0)})",
            }[spec["kind"]])
    size = max(1, proposal_size)
    supports = [s for k in range(1, size + 1) for s in combinations(range(len(texts)), k)]
    take = min(len(supports), settings["enumeration_sample"])
    picked = [supports[i] for i in sorted(rng.choice(len(supports), take, replace=False))]
    comparators = [{"kind": "form", "name": f"support_{n}",
                    "expression": "exp(" + " + ".join(f"E{n}_{j} * {texts[t]}" for j, t in enumerate(s)) + ")",
                    "parameters": [{"id": f"E{n}_{j}", "value": 0.1, "domain": "real"}
                                   for j in range(len(s))]} for n, s in enumerate(picked)]
    # A proposal document is needed for its target; its proposals are not refitted here.
    points, _ = grid_points(covariates)
    write_json(work / "sample.request.json", {
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous",
                   "chart": {"kind": "log"}, "unit": "1", "constant": "absorbed"},
        "inputs": [numeric_input("WT", "kg"), numeric_input("CRCL", "mL/min")],
        "contexts": [{"kind": "subject_baseline"}], "latent": "typical", "teacher_kind": "spline"})
    run(["propose-effect", "sample", teacher_model, work / "events.json",
         work / "sample.request.json", "--fit", work / "teacher.fit.json",
         "--output", work / "samples.json"])
    write_json(work / "proposal.request.json",
               proposal_request(LIBRARIES[cell["library"]], resamples=0, seed=seed))
    run(["propose-effect", "propose", work / "samples.json", work / "proposal.request.json",
         "--output", work / "proposal.json"])
    write_json(work / "refit.request.json", {
        "schema_version": REFIT_REQUEST_SCHEMA, "proposals": [], "shape": "held",
        "max_iterations": 300, "comparators": comparators, "uncertainty": False})
    result, seconds = run(["propose-effect", "refit", teacher_model, work / "events.json",
                           work / "proposal.json", work / "refit.request.json",
                           "--fit", work / "teacher.fit.json", "--threads", settings["threads"],
                           "--output", work / "refits.json"])
    if result.returncode != 0:
        return {"status": "failed", "failure": result.stderr.strip()[-300:]}
    entries = read_json(work / "refits.json")["entries"]
    return {"status": "completed", "failure": None, "library_terms": len(texts),
            "largest_support": size, "supports": len(supports), "sampled": take,
            "sampled_failed": sum(e["status"] == "failed" for e in entries),
            "sampled_seconds": round(seconds, 3),
            "seconds_per_refit": seconds / take,
            "enumeration_seconds": seconds / take * len(supports),
            "extrapolated": take < len(supports), "threads": settings["threads"]}


def cells(settings):
    """The base cell and its one-factor variations."""
    vary = lambda **changes: {**BASE_CELL, **changes}  # noqa: E731
    table = {
        "base": vary(),
        "null": vary(truth="null"),
        "few_subjects": vary(n=40),
        "many_subjects": vary(n=250),
        "sparse_sampling": vary(times="sparse"),
        "high_iiv": vary(omega_cl=0.36),
        "high_residual": vary(sigma_prop=0.3),
        "correlated_inputs": vary(correlation=0.7),
        "narrow_coverage": vary(crcl_range=(60.0, 100.0)),
        "linear_and_exponential": vary(truth="linear_and_exponential"),
        "teacher_misspecified": vary(teacher="spline_weight_only"),
        "library_misspecified": vary(library="misspecified"),
        "network_teacher": vary(teacher="network"),
        "confirmation_split": vary(n=200, split={"discovery_fraction": 0.5, "seed": 5}),
        # Experiment 3: allometric weight and a renal factor that no library term is.
        "realistic": vary(truth="allometric_hill"),
        "realistic_network": vary(truth="allometric_hill", teacher="network"),
    }
    return {name: table[name] for name in settings["cells"]}


def well_specified(cell):
    """The library holds the truth and the teacher is not declared misspecified."""
    return (cell["truth"] != "null" and TRUTHS[cell["truth"]]["terms"] is not None
            and cell["library"] == "standard" and cell["teacher"] in ("spline", "network"))


__all__ = ["BASE_CELL", "TRUTHS", "FORMS", "cells", "replicate", "ebe_control",
           "enumeration_cost", "well_specified", "json", "MANTRA"]
