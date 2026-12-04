"""Issue #227, experiment 5: a time-varying driver. Renal function is a series covariate that
changes at each dose; clearance follows it. The teacher's effect is sampled at each series event,
through the engine's own read of the series, and the proposal is lowered into the same slot.

The data come from this script's own piecewise closed form (a one-compartment intravenous bolus
whose clearance is constant between changes of the series), which the engine's predictions of the
true model are held to. Imported by `sindy_effect_evidence.py`.
"""
import numpy as np

from score_study_common import null_model
from sindy_effect_common import (
    REFIT_REQUEST_SCHEMA, SAMPLE_REQUEST_SCHEMA, class_support, function_error, library_input,
    numeric_input, proposal_request, proposal_values, read_json, run, standard_terms, write_json)

CL, V, OMEGA_CL, OMEGA_V, SIGMA_ADD, SIGMA_PROP = 4.0, 20.0, 0.09, 0.04, 0.05, 0.1
REFERENCE, TAU, DOSES, DOSE, OFFSETS = 80.0, 24.0, 3, 100.0, [1.0, 4.0, 8.0, 12.0, 23.0]
LIBRARY = [library_input("RENAL", REFERENCE, 30.0, standard_terms([0.5, 2.0]))]
TRUE_FORM = "exp(T1 * log(covariate(RENAL) / 80))"


def truth(renal):
    return 0.5 * np.log(renal / REFERENCE)


def concentrations(cl, v, renal):
    amount, out = 0.0, []
    for k in range(DOSES):
        rate = cl * np.exp(truth(renal[k])) / v
        amount += DOSE
        out.extend(amount / v * np.exp(-rate * t) for t in OFFSETS)
        amount *= np.exp(-rate * TAU)
    return np.array(out)


def simulate(n, rng):
    records, row, typical = [], 0, {}
    for i in range(n):
        subject = f"s{i + 1:04d}"
        renal = np.clip(75.0 * np.exp(rng.normal(0.0, 0.4)) * np.exp(
            np.cumsum(np.r_[0.0, rng.normal(-0.1, 0.3, DOSES - 1)])), 10.0, 140.0).round(1)
        cl = CL * np.exp(rng.normal(0.0, np.sqrt(OMEGA_CL)))
        v = V * np.exp(rng.normal(0.0, np.sqrt(OMEGA_V)))
        observed = concentrations(cl, v, renal)
        typical[subject] = concentrations(CL, V, renal)
        for k in range(DOSES):
            records.append({"subject": subject, "time": TAU * k, "order": 0, "source_row": row,
                            "kind": "series_event", "series": "RENAL", "value": float(renal[k])})
            records.append({"subject": subject, "time": TAU * k, "order": 1, "source_row": row + 1,
                            "kind": "dose", "administration": "iv", "amount": DOSE})
            row += 2
            for j, t in enumerate(OFFSETS):
                mean = observed[k * len(OFFSETS) + j]
                sd = np.sqrt(SIGMA_ADD ** 2 + (SIGMA_PROP * mean) ** 2)
                records.append({"subject": subject, "time": TAU * k + t, "source_row": row,
                                "kind": "observation", "value": float(mean + rng.normal(0.0, sd))})
                row += 1
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
              "series": [{"id": "RENAL", "value": {"type": "numeric", "unit": "mL/min", "lower": 5.0,
                                                   "upper": 150.0},
                          "missingness": {"policy": "forbidden"}}],
              "records": records}
    return events, typical


def series_model(path, effect, parameters):
    """The null model with renal function a step-forward series covariate, read by the effect
    and, alone, by the individual parameter the samples read it through."""
    package = null_model()
    package["scientific_model"]["covariates"] = [{"id": "RENAL", "imputation": "step_forward"}]
    write_json(path, package)
    renal = {"op": "covariate", "id": "RENAL"}
    write_json(str(path) + ".ops", [
        *[{"kind": "add_parameter", "id": name, "value": value, "unit": "1", "domain": "real",
           "role": "structural"} for name, value in parameters],
        {"kind": "add_individual", "id": "RENAL_i", "unit": "1", "expression": renal},
        {"kind": "add_individual", "id": "EFF_i", "unit": "1", "expression": effect},
        {"kind": "set_expression", "individual": "CL_i", "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "CL"}, {"op": "individual", "id": "EFF_i"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}}])
    return run(["model", "apply", path, "--op", f"@{path}.ops"])[0]


def log_ratio():
    return {"op": "log", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "RENAL"},
                                 "denominator": {"op": "constant", "value": REFERENCE}}}


def polynomial_teacher():
    """`exp(Q1 L + Q2 L^2 + Q3 L^3)`, `L = ln(RENAL / 80)`."""
    # Products, not `pow`: a log ratio is negative below the reference.
    power = lambda k: log_ratio() if k == 1 else {  # noqa: E731
        "op": "multiply", "args": [log_ratio() for _ in range(k)]}
    return {"op": "exp", "arg": {"op": "add", "args": [
        {"op": "multiply", "args": [{"op": "fixed", "id": f"Q{k}"}, power(k)]} for k in (1, 2, 3)]}}


def replicate(index, settings, work, seed):
    rng = np.random.default_rng([seed, index])
    events, typical = simulate(settings["series_subjects"], rng)
    write_json(work / "events.json", events)
    out = {"replicate": index, "status": "completed", "failure": None}

    # The engine's typical predictions of the true model against the piecewise closed form.
    true_effect = {"op": "exp", "arg": {"op": "multiply", "args": [
        {"op": "constant", "value": 0.5}, log_ratio()]}}
    result = series_model(work / "truth.model.json", true_effect, [])
    if result.returncode != 0:
        out.update(status="failed", failure=f"truth model: {result.stderr.strip()[-300:]}")
        return out
    package = read_json(work / "truth.model.json")
    for p in package["scientific_model"]["parameters"]:
        p["value"] = {"CL": CL, "V": V}.get(p["id"], p["value"])
    write_json(work / "truth.model.json", package)
    write_json(work / "trace.request.json", {
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "events", "selector": {"record_classes": ["observation"]},
                     "record_side": "after"},
        "row_quantities": [{"id": "PRED", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]})
    result, _ = run(["outputs", work / "truth.model.json", work / "events.json",
                     work / "trace.request.json", "--output", work / "trace.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"outputs: {result.stderr.strip()[-300:]}")
        return out
    by_subject = {}
    for r in read_json(work / "trace.json")["rows"]:
        by_subject.setdefault(r["subject"], []).append(r["values"][0]["value"])
    out["oracle_largest_relative"] = max(
        float(np.max(np.abs(np.array(by_subject[s]) - typical[s]) / typical[s])) for s in typical)

    model = work / "teacher.model.json"
    result = series_model(model, polynomial_teacher(), [("Q1", 0.1), ("Q2", 0.0), ("Q3", 0.0)])
    if result.returncode != 0:
        out.update(status="failed", failure=f"teacher model: {result.stderr.strip()[-300:]}")
        return out

    def fit(events_path, output):
        result, _ = run(["fit", model, events_path, "--output", output, "--max-iterations", 300,
                         "--threads", settings["threads"]])
        return result.returncode == 0, result.stderr.strip()[-300:]

    fitted, error = fit(work / "events.json", work / "teacher.fit.json")
    if not fitted:
        out.update(status="failed", failure=f"teacher fit: {error}")
        return out
    folds = settings["folds"]
    run(["propose-effect", "folds", work / "events.json", "--folds", folds, "--seed", seed + index,
         "--output-dir", work / "folds", "--output", work / "folds.json"])
    flags = []
    for k in range(folds):
        if fit(work / "folds" / f"fold_{k}.train.events.json", work / "folds" / f"fit_{k}.json")[0]:
            flags += ["--fold-fit", f"{k}={work / 'folds' / f'fit_{k}.json'}"]
    write_json(work / "sample.request.json", {
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "EFF_i", "scope": "continuous", "chart": {"kind": "log"},
                   "unit": "1", "constant": "absorbed"},
        "inputs": [numeric_input("RENAL", "mL/min", provenance={
            "kind": "series_covariate", "covariate": "RENAL", "read_through": "RENAL_i"})],
        "contexts": [{"kind": "events", "record_classes": ["series_event"], "side": "after"}],
        "latent": "typical", "teacher_kind": "polynomial",
        "cross_fitting": {"folds": folds, "seed": seed + index, "unconverged": "refuse"}})
    result, _ = run(["propose-effect", "sample", model, work / "events.json",
                     work / "sample.request.json", "--fit", work / "teacher.fit.json", *flags,
                     "--threads", settings["threads"], "--output", work / "samples.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"sample: {result.stderr.strip()[-300:]}")
        return out
    samples = read_json(work / "samples.json")
    usable = [r for r in samples["rows"] if r["output"]["kind"] == "value"]
    at = {"RENAL": np.array([r["inputs"][0]["value"] for r in usable])}
    # The engine read the series at each event: the sampled inputs are the declared values.
    declared = sorted(r["value"] for r in events["records"] if r["kind"] == "series_event")
    out["rows"] = {"total": len(samples["rows"]), "usable": len(usable),
                   "inputs_are_the_declared_series_values": sorted(
                       r["inputs"][0]["value"] for r in samples["rows"]) == declared}
    truth_at = truth(at["RENAL"])
    request = proposal_request(LIBRARY, resamples=settings["resamples"], seed=seed + index,
                               rule="teacher_discrepancy")
    write_json(work / "proposal.request.json", request)
    result, _ = run(["propose-effect", "propose", work / "samples.json",
                     work / "proposal.request.json", "--threads", settings["threads"],
                     "--output", work / "proposal.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"propose: {result.stderr.strip()[-300:]}")
        return out
    proposal = read_json(work / "proposal.json")
    truth_classes = class_support(proposal, ["RENAL:log"])
    out["solvers"] = []
    for solver in proposal["solvers"]:
        item = next(p for p in proposal["proposals"]
                    if any(s["solver"] == solver["solver"] and s["selected"] for s in p["sources"]))
        out["solvers"].append({
            "solver": solver["solver"], "selected": solver["selected"],
            "class_support_recovered": class_support(proposal, solver["selected"]) == truth_classes,
            "error_vs_truth": function_error(proposal_values(samples, request, item, at), truth_at),
            "selected_class_support_frequency": solver["stability"]["selected_class_support_frequency"]})
    write_json(work / "refit.request.json", {
        "schema_version": REFIT_REQUEST_SCHEMA,
        "proposals": [p["index"] for p in proposal["proposals"]], "shape": "held",
        "max_iterations": 300,
        "comparators": [{"kind": "teacher"}, {"kind": "null"},
                        {"kind": "form", "name": "true_form", "expression": TRUE_FORM,
                         "parameters": [{"id": "T1", "value": 0.2, "domain": "real"}]}],
        "held_out": {"folds": folds, "seed": seed + index}, "uncertainty": False})
    result, _ = run(["propose-effect", "refit", model, work / "events.json", work / "proposal.json",
                     work / "refit.request.json", "--fit", work / "teacher.fit.json", *flags,
                     "--threads", settings["threads"], "--output", work / "refits.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"refit: {result.stderr.strip()[-300:]}")
        return out
    out["entries"] = [
        {"name": e["name"], "kind": e["kind"], "terms": e["terms"], "expression": e["expression_text"],
         "status": e["status"], "failure": e["failure"], "objective": e["objective"],
         "held_out_score": e["held_out"]["score"]}
        for e in read_json(work / "refits.json")["entries"]]
    return out
