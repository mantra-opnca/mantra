"""Issue #227, experiment 4: a route-scoped bioavailability that depends on the concentration
before the dose, proposed and refitted through the same engine as a covariate effect.

The data come from this script's own recursion (a one-compartment intravenous bolus whose dose
`k` enters as `F(C_pre,k) D_k`), which is also the oracle the engine's predictions of the true
model are held to. The teacher is a hand-written expansion in ordinary expressions on an
event-scoped individual parameter (#99): a declared network cannot read the state there. `F` is 1 at an empty
compartment in the truth, the teacher and every library term, so the function is identified
beside the volume. Imported by `sindy_effect_evidence.py`.
"""
import time

import numpy as np

from score_study_common import null_model
from sindy_effect_common import (
    REFIT_REQUEST_SCHEMA, SAMPLE_REQUEST_SCHEMA, class_support, function_error, library_input,
    numeric_input, proposal_request, proposal_values, read_json, run, term, write_json)
from sindy_effect_population import fit

CL, V, OMEGA_CL, OMEGA_V, SIGMA_ADD, SIGMA_PROP = 4.0, 20.0, 0.09, 0.04, 0.05, 0.1
# Doses six hours apart leave about a third of the last peak, so the concentration before a dose
# spans several multiples of its scale.
C_SCALE, TAU, DOSES, OFFSETS = 2.0, 6.0, 6, [0.5, 2.0, 4.0, 5.5]

# ln F as a function of the pre-dose concentration, zero at an empty compartment.
TRUTHS = {
    "falling": dict(f=lambda c: 0.8 * (np.exp(-0.5 * c / C_SCALE) - 1.0), terms=["CPRE:exp(-0.5)"]),
    "constant": dict(f=lambda c: np.zeros(np.shape(c)), terms=[]),
}
LIBRARY = [library_input("CPRE", 0.0, C_SCALE, [
    term("linear", chart="identity"), term("exp", rate=-0.25), term("exp", rate=-0.5),
    term("exp", rate=-1.0), term("exp", rate=-2.0)])]
X = "(CPRE_i / CSCALE)"
TRUE_FORM = (f"exp(T1 * (exp(negate(0.5 * {X})) - 1))", [{"id": "T1", "value": 0.3, "domain": "real"}],
             lambda p, c: p["T1"] * (np.exp(-0.5 * c / C_SCALE) - 1.0))
EMAX_FORM = ("1 / (1 + CPRE_i / T50)",
             [{"id": "T50", "value": 5.0, "domain": "positive", "unit": "mg/L"}],
             lambda p, c: -np.log1p(c / p["T50"]))


def recursion(truth, cl, v, amounts):
    """The pre-dose concentrations, the bioavailabilities and the concentrations at the
    observation times of one subject, by the closed form between doses."""
    amount, pre, f, observed = 0.0, [], [], []
    for dose in amounts:
        c = amount / v
        fraction = float(np.exp(truth(c)))
        pre.append(c)
        f.append(fraction)
        amount += fraction * dose
        observed.extend(amount / v * np.exp(-cl / v * t) for t in OFFSETS)
        amount *= np.exp(-cl / v * TAU)
    return np.array(pre), np.array(f), np.array(observed)


def simulate(truth, n, rng):
    records, row, typical = [], 0, {}
    for i in range(n):
        subject = f"s{i + 1:04d}"
        amounts = rng.uniform(50.0, 300.0, DOSES).round(1)
        cl = CL * np.exp(rng.normal(0.0, np.sqrt(OMEGA_CL)))
        v = V * np.exp(rng.normal(0.0, np.sqrt(OMEGA_V)))
        _, _, concentrations = recursion(truth, cl, v, amounts)
        typical[subject] = recursion(truth, CL, V, amounts)
        for k, dose in enumerate(amounts):
            records.append({"subject": subject, "time": TAU * k, "order": 0, "source_row": row,
                            "kind": "dose", "administration": "iv", "amount": float(dose)})
            row += 1
            for j, t in enumerate(OFFSETS):
                mean = concentrations[k * len(OFFSETS) + j]
                sd = np.sqrt(SIGMA_ADD ** 2 + (SIGMA_PROP * mean) ** 2)
                records.append({"subject": subject, "time": TAU * k + t, "source_row": row,
                                "kind": "observation", "value": float(mean + rng.normal(0.0, sd))})
                row += 1
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    return events, typical


def parameter(name, value, domain="real", unit="1"):
    return {"kind": "add_parameter", "id": name, "value": value, "unit": unit, "domain": domain,
            "role": "structural"}


def fixed(name):
    return {"op": "fixed", "id": name}


def dosing_model(path, f_expression, parameters):
    """The null model with a pre-dose concentration, a bioavailability that reads it, and the
    concentration scale every expression of it is normalized by (a held parameter: the grammar
    has no literal with a unit)."""
    write_json(path, null_model())
    write_json(str(path) + ".ops", [
        parameter("CSCALE", C_SCALE, "positive", "mg/L"), *parameters,
        {"kind": "add_individual", "id": "CPRE_i", "unit": "mg/L", "expression": {
            "op": "divide", "numerator": {"op": "state", "id": "central"},
            "denominator": {"op": "individual", "id": "V_i"}}},
        {"kind": "add_individual", "id": "F_i", "unit": "1", "expression": f_expression},
        {"kind": "set_dose_value", "slot": "bioavailability",
         "source": {"source": "individual", "id": "F_i"}}])
    return run(["model", "apply", path, "--op", f"@{path}.ops"])[0]


def scaled():
    return {"op": "divide", "numerator": {"op": "individual", "id": "CPRE_i"},
            "denominator": fixed("CSCALE")}


def teacher_expression():
    """`exp(P1 s + P2 s^2 + P3 s^3)`, `s = x / (1 + x)` of the scaled pre-dose concentration `x`:
    flexible, monotone or not, linear in its parameters, and 1 at an empty compartment. A `tanh`
    expansion was tried first; its units were redundant on this function and its fold fits did
    not meet their convergence test."""
    s = {"op": "divide", "numerator": scaled(), "denominator": {
        "op": "add", "args": [{"op": "constant", "value": 1.0}, scaled()]}}
    power = lambda k: s if k == 1 else {"op": "pow", "base": s,  # noqa: E731
                                        "exponent": {"op": "constant", "value": float(k)}}
    return {"op": "exp", "arg": {"op": "add", "args": [
        {"op": "multiply", "args": [fixed(f"P{k}"), power(k)]} for k in (1, 2, 3)]}}


TEACHER_PARAMETERS = [parameter("P1", -0.1), parameter("P2", 0.0), parameter("P3", 0.0)]
HELD = {"schema_version": "mantra.held-parameter-request/v1alpha1",
        "held": [{"kind": "parameter", "id": "CSCALE"}]}


def oracle_agreement(truth_name, events, typical, work):
    """The engine's typical predictions of the true model against the recursion."""
    if truth_name == "constant":
        # Every dose enters whole: the null model as it is.
        write_json(work / "truth.model.json", null_model())
    else:
        expression = {"op": "exp", "arg": {"op": "multiply", "args": [
            {"op": "constant", "value": 0.8}, {"op": "subtract", "left": {"op": "exp", "arg": {
                "op": "multiply", "args": [{"op": "constant", "value": -0.5}, scaled()]}},
                "right": {"op": "constant", "value": 1.0}}]}}
        result = dosing_model(work / "truth.model.json", expression, [])
        if result.returncode != 0:
            return {"status": "failed", "failure": result.stderr.strip()[-300:]}
    truth = read_json(work / "truth.model.json")
    for p in truth["scientific_model"]["parameters"]:
        p["value"] = {"CL": CL, "V": V}.get(p["id"], p["value"])
    write_json(work / "truth.model.json", truth)
    write_json(work / "trace.request.json", {
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "typical_for_subject"},
        "schedule": {"kind": "events", "selector": {"record_classes": ["observation"]},
                     "record_side": "after"},
        "row_quantities": [{"id": "PRED", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]})
    result, _ = run(["outputs", work / "truth.model.json", work / "events.json",
                     work / "trace.request.json", "--output", work / "trace.json"])
    if result.returncode != 0:
        return {"status": "failed", "failure": result.stderr.strip()[-300:]}
    rows = read_json(work / "trace.json")["rows"]
    by_subject = {}
    for r in rows:
        by_subject.setdefault(r["subject"], []).append(r["values"][0]["value"])
    worst = max(float(np.max(np.abs(np.array(by_subject[s]) - typical[s][2]) / typical[s][2]))
                for s in typical)
    return {"status": "completed", "failure": None, "rows": len(rows), "largest_relative": worst}


def replicate(truth_name, index, settings, work, seed):
    rng = np.random.default_rng([seed, index])
    truth = TRUTHS[truth_name]
    events, typical = simulate(truth["f"], settings["dosing_subjects"], rng)
    write_json(work / "events.json", events)
    write_json(work / "held.json", HELD)
    out = {"truth": truth_name, "replicate": index, "status": "completed", "failure": None,
           "seconds": {}, "oracle": oracle_agreement(truth_name, events, typical, work)}
    model = work / "teacher.model.json"
    result = dosing_model(model, teacher_expression(), TEACHER_PARAMETERS)
    if result.returncode != 0:
        out.update(status="failed", failure=f"teacher model: {result.stderr.strip()[-300:]}")
        return out

    def held_fit(events_path, output):
        result, seconds = run(["fit", model, events_path, "--output", output, "--max-iterations",
                               300, "--held-request", work / "held.json", "--threads",
                               settings["threads"]])
        return (read_json(output) if result.returncode == 0 else None,
                result.stderr.strip()[-300:])

    started = time.perf_counter()
    teacher, error = held_fit(work / "events.json", work / "teacher.fit.json")
    if teacher is None:
        out.update(status="failed", failure=f"teacher fit: {error}")
        return out
    folds = settings["folds"]
    run(["propose-effect", "folds", work / "events.json", "--folds", folds, "--seed", seed + index,
         "--output-dir", work / "folds", "--output", work / "folds.json"])
    flags, fold_failures = [], 0
    for k in range(folds):
        fitted, _ = held_fit(work / "folds" / f"fold_{k}.train.events.json",
                             work / "folds" / f"fit_{k}.json")
        if fitted is None:
            fold_failures += 1
        else:
            flags += ["--fold-fit", f"{k}={work / 'folds' / f'fit_{k}.json'}"]
    out["seconds"]["teacher_fits"] = round(time.perf_counter() - started, 3)
    out["teacher"] = {"converged": teacher["converged"], "fold_fits_failed": fold_failures}

    request = {
        "schema_version": SAMPLE_REQUEST_SCHEMA,
        "target": {"individual_parameter": "F_i", "scope": "event_scoped", "chart": {"kind": "log"},
                   "unit": "1", "constant": "absorbed"},
        "inputs": [numeric_input("CPRE", "mg/L", provenance={
            "kind": "pre_event_state", "individual_parameter": "CPRE_i"})],
        "contexts": [{"kind": "events", "record_classes": ["dose"], "side": "before"}],
        "latent": "typical", "teacher_kind": "rational_polynomial_expansion",
        "cross_fitting": {"folds": folds, "seed": seed + index, "unconverged": "refuse"}}
    write_json(work / "sample.request.json", request)
    # The same target read after its own dose is the circular definition.
    circular = {**request, "contexts": [{"kind": "events", "record_classes": ["dose"], "side": "after"}]}
    write_json(work / "circular.request.json", circular)
    refused, _ = run(["propose-effect", "sample", model, work / "events.json",
                      work / "circular.request.json", "--fit", work / "teacher.fit.json", *flags,
                      "--output", work / "circular.json"])
    out["circular_proposal_refused"] = (refused.returncode != 0
                                        and "circular_evaluation_context" in refused.stderr)
    result, _ = run(["propose-effect", "sample", model, work / "events.json",
                     work / "sample.request.json", "--fit", work / "teacher.fit.json", *flags,
                     "--threads", settings["threads"], "--output", work / "samples.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"sample: {result.stderr.strip()[-300:]}")
        return out
    samples = read_json(work / "samples.json")
    usable = [r for r in samples["rows"] if r["output"]["kind"] == "value"]
    at = {"CPRE": np.array([r["inputs"][0]["value"] for r in usable])}
    teacher_values = np.array([r["output"]["value"] for r in usable])
    truth_at = truth["f"](at["CPRE"])
    out["rows"] = {"total": len(samples["rows"]), "usable": len(usable),
                   "largest_pre_dose_concentration": float(at["CPRE"].max())}
    out["teacher"]["error_vs_truth"] = function_error(teacher_values, truth_at)

    proposal_spec = proposal_request(LIBRARY, resamples=settings["resamples"], seed=seed + index,
                               rule="teacher_discrepancy")
    write_json(work / "proposal.request.json", proposal_spec)
    result, _ = run(["propose-effect", "propose", work / "samples.json",
                     work / "proposal.request.json", "--threads", settings["threads"],
                     "--output", work / "proposal.json"])
    if result.returncode != 0:
        out.update(status="failed", failure=f"propose: {result.stderr.strip()[-300:]}")
        return out
    proposal = read_json(work / "proposal.json")
    truth_classes = class_support(proposal, truth["terms"])
    out["solvers"] = []
    for solver in proposal["solvers"]:
        item = next(p for p in proposal["proposals"]
                    if any(s["solver"] == solver["solver"] and s["selected"] for s in p["sources"]))
        out["solvers"].append({
            "solver": solver["solver"], "selected": solver["selected"],
            "proposal": item["index"], "rule_met": solver["rule_met"],
            "class_support_recovered": class_support(proposal, solver["selected"]) == truth_classes,
            "nonconstant": bool(solver["selected"]),
            "error_vs_teacher": function_error(
                proposal_values(samples, proposal_spec, item, at), teacher_values),
            "error_vs_truth": function_error(
                proposal_values(samples, proposal_spec, item, at), truth_at),
            "selected_class_support_frequency": solver["stability"]["selected_class_support_frequency"],
            "class_support_jaccard_median": solver["stability"]["class_support_jaccard_median"]})

    forms = {"true_form": TRUE_FORM, "emax": EMAX_FORM}
    write_json(work / "refit.request.json", {
        "schema_version": REFIT_REQUEST_SCHEMA,
        "proposals": [p["index"] for p in proposal["proposals"]], "shape": "held",
        "max_iterations": 300,
        "comparators": [{"kind": "teacher"}, {"kind": "null"}] + [
            {"kind": "form", "name": name, "expression": expression, "parameters": parameters}
            for name, (expression, parameters, _) in forms.items()],
        "held_out": {"folds": folds, "seed": seed + index}, "uncertainty": True})
    started = time.perf_counter()
    result, _ = run(["propose-effect", "refit", model, work / "events.json", work / "proposal.json",
                     work / "refit.request.json", "--fit", work / "teacher.fit.json", *flags,
                     "--threads", settings["threads"], "--output", work / "refits.json"])
    out["seconds"]["refit"] = round(time.perf_counter() - started, 3)
    if result.returncode != 0:
        out.update(status="failed", failure=f"refit: {result.stderr.strip()[-300:]}")
        return out
    out["entries"] = []
    for entry in read_json(work / "refits.json")["entries"]:
        parameters = {p["id"]: p["value"] for p in entry["parameters"]}
        row = {"name": entry["name"], "kind": entry["kind"], "terms": entry["terms"],
               "expression": entry["expression_text"], "status": entry["status"],
               "failure": entry["failure"], "objective": entry["objective"],
               "held_out_score": entry["held_out"]["score"],
               "held_out_unavailable": entry["held_out"]["unavailable"],
               "held": [p["id"] for p in entry["lowered"] if p["held"]], "error_vs_truth": None}
        if entry["status"] != "failed":
            if entry["kind"] == "proposal":
                item = {"constant": 0.0, "coefficients": [
                    {"term": p["term"], "value": parameters[p["id"]]}
                    for p in entry["lowered"] if p["role"] == "coefficient"]}
                row["error_vs_truth"] = function_error(
                    proposal_values(samples, proposal_spec, item, at), truth_at)
            elif entry["kind"] == "form":
                row["error_vs_truth"] = function_error(forms[entry["name"]][2](parameters, at["CPRE"]),
                                                       truth_at)
            elif entry["kind"] == "null":
                row["error_vs_truth"] = function_error(np.zeros(len(truth_at)), truth_at)
        out["entries"].append(row)
    if index == 0:
        # For a figure: the sampled teacher, the truth and the first refitted proposal.
        order = np.argsort(at["CPRE"])
        primary = next(s["proposal"] for s in out["solvers"] if s["solver"] == "lasso")
        first = next((e for e in read_json(work / "refits.json")["entries"]
                      if e["proposal"] == primary and e["status"] != "failed"), None)
        curve = None
        if first is not None:
            estimates = {p["id"]: p["value"] for p in first["parameters"]}
            item = {"constant": 0.0, "coefficients": [
                {"term": p["term"], "value": estimates[p["id"]]}
                for p in first["lowered"] if p["role"] == "coefficient"]}
            curve = proposal_values(samples, proposal_spec, item, at)[order].tolist()
        out["curve"] = {"cpre": at["CPRE"][order].tolist(), "truth": truth_at[order].tolist(),
                        "teacher": teacher_values[order].tolist(), "proposal": curve,
                        "terms": first["terms"] if first else None}
    return out
