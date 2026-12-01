#!/usr/bin/env python3
"""Checks and renders the objective decomposition study (issue #225).

Reads what `just validation` wrote under
`validation/multi_endpoint_likelihood_contributions/reports/` (CLI evaluations and a fit, the
`objective-decomposition` reports, and the Rust example's `engine.json`) and checks every
decomposition against terms computed here with no MANTRA code:

- the parent/metabolite cohort (additive, proportional and censored terms, a missing and an
  excluded row, an endpoint with no records): each record's fully normalized term from
  `scipy.linalg.expm` predictions at the reported joint mode, the prior's density, and the Laplace
  correction from a finite-difference curvature of the objective assembled here;
- the hidden-Markov endpoint: the forward algorithm over the reported mode's Poisson rates;
- the occasion and group evaluations: each level's prior from the reported modes, the group prior
  once per group;
- the population sums (a left fold over the subjects, bit for bit), the failure counts, the mixture
  identity, the thread invariance, and the fit's path.

It then mutates the decompositions the plausible wrong ways (every record on the first endpoint,
excluded records scored, the prior dropped, the group prior once per member, a shared term
apportioned by record count, endpoints reordered, failed subjects dropped) and requires the checks
to reject each one.

Writes `reports/agreement.json`, the README's generated blocks and the figure. `--check` writes
nothing and fails if the README or the agreement file is not what the reports give, or if any check
fails.

Usage: objective_decomposition_evidence.py [ROOT] [--check]
"""

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.stats import norm, poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_platform  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/multi_endpoint_likelihood_contributions")
REPORTS = LAYER / "reports"
FIXTURES = LAYER / "fixtures"
AGREEMENT = REPORTS / "agreement.json"
FIGURE = LAYER / "assets" / "fit_path_deltas.svg"
EVENTS_46 = Path("validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json")

# Tolerances the README states.
RECORD_TERM_RELATIVE = 1e-9
CORRECTION_ABSOLUTE = 1e-5  # the finite-difference curvature's own error
PRIOR_ABSOLUTE = 1e-10
FORWARD_RELATIVE = 1e-9
IDENTITY_RELATIVE = 1e-12


def load(root, name):
    return json.loads((root / REPORTS / name).read_text())


# ---------------------------------------------------------------- parent/metabolite oracle


def model_of(root, path):
    return json.loads((root / path).read_text())["scientific_model"]


def amounts_at(model, eta, times, dose=100.0):
    params = {p["id"]: p["value"] for p in model["parameters"]}
    cl_renal = params["CL_RENAL"] * math.exp(eta)
    rate = {
        "k_a": params["KA"],
        "k_el_p": cl_renal / params["V_PARENT"],
        "k_dist_p": params["Q_TISSUE"] / params["V_PARENT"],
        "k_redist_p": params["Q_TISSUE"] / params["V_TISSUE"],
        "k_hep": params["CL_HEPATIC"] / params["V_PARENT"],
        "k_biliary": params["K_BILIARY"],
        "k_gallbladder": params["K_GALLBLADDER"],
        "k_ehc": params["K_EHC"],
        "k_met": params["K_MET"],
        "k_el_m": params["CL_MET"] / params["V_MET"],
    }
    component = model["components"][0]
    names = component["compartments"]
    index = {n: i for i, n in enumerate(names)}
    k = np.zeros((len(names), len(names)))
    for t in component["transfers"]:
        s, d = index[t["from"]], index[t["to"]]
        k[d, s] += rate[t["rate"]]
        k[s, s] -= rate[t["rate"]]
    for e in component["eliminations"]:
        i = index[e["compartment"]]
        k[i, i] -= rate[e["rate"]]
    x0 = np.zeros(len(names))
    x0[index[component["dose_compartment"]]] = dose
    return {t: dict(zip(names, expm(k * t) @ x0)) for t in times}, index


def record_term(likelihood, params, record, prediction):
    """A record's fully normalized term, or None where it is not scored."""
    kind = record["kind"]
    if kind in ("missing_observation", "excluded_observation"):
        return None
    if likelihood["kind"] == "additive_normal":
        sd = params[likelihood["sigma_add"]]
    elif likelihood["kind"] == "proportional_normal":
        sd = params[likelihood["sigma_prop"]] * abs(prediction)
    else:
        raise SystemExit(f"no oracle for {likelihood['kind']}")
    if kind == "observation":
        return -norm.logpdf(record["value"], loc=prediction, scale=sd)
    if kind == "censored_observation":
        return -norm.logcdf((record["lloq"] - prediction) / sd)
    raise SystemExit(f"no oracle for record kind {kind}")


def endpoint_terms(model, events, subject, eta):
    """Each endpoint's data term and record counts for one subject at `eta`."""
    params = {p["id"]: p["value"] for p in model["parameters"]}
    rows = [r for r in events["records"] if r["subject"] == subject and r["kind"] != "dose"]
    table_, _ = amounts_at(model, eta, sorted({r["time"] for r in rows}))
    out = {}
    for endpoint in model["endpoints"]:
        compartment = endpoint["prediction"]["compartment"]["id"]
        data, counts = 0.0, {"observed": 0, "censored": 0, "aggregate": 0, "missing": 0, "excluded": 0}
        mine = [r for r in rows if r.get("endpoint") == endpoint["id"]]
        for r in mine:
            counts[{"observation": "observed", "censored_observation": "censored",
                    "missing_observation": "missing", "excluded_observation": "excluded"}[r["kind"]]] += 1
            term = record_term(endpoint["likelihood"], params, r, table_[r["time"]][compartment])
            if term is not None:
                data += term
        out[endpoint["id"]] = (data, counts)
    return out


def prior_nll(eta, omega):
    return 0.5 * eta * eta / omega + 0.5 * math.log(2.0 * math.pi * omega)


def check_parent_metabolite(root, evaluation, model, events):
    omega = model["random_effects"][0]["covariance"][0][0]
    worst = {"record_term": 0.0, "prior": 0.0, "correction": 0.0}
    failures = []
    for subject in evaluation["subjects"]:
        d = subject["objective_decomposition"]
        eta = subject["eta"][0]
        oracle = endpoint_terms(model, events, subject["subject"], eta)
        ids = [e["endpoint"] for e in d["endpoints"]]
        if ids != [e["id"] for e in model["endpoints"]]:
            failures.append(f"{subject['subject']}: endpoints {ids} not in declaration order")
            continue
        for e in d["endpoints"]:
            want, counts = oracle[e["endpoint"]]
            got = e["data_nll"]
            err = abs(got - want) / (1.0 + abs(want))
            worst["record_term"] = max(worst["record_term"], err)
            if err > RECORD_TERM_RELATIVE:
                failures.append(f"{subject['subject']} {e['endpoint']}: data NLL {got} against {want}")
            for state, n in counts.items():
                if e["records"][state] != n:
                    failures.append(f"{subject['subject']} {e['endpoint']}: {state} {e['records'][state]} against {n}")
            scored = counts["observed"] + counts["censored"] + counts["aggregate"]
            if e["records"]["scored"] != scored:
                failures.append(f"{subject['subject']} {e['endpoint']}: scored {e['records']['scored']} against {scored}")
            if e["data_ofv"] != 2.0 * e["data_nll"]:
                failures.append(f"{subject['subject']} {e['endpoint']}: OFV is not 2 NLL")
        priors = [t for t in d["shared"] if t["term"] == "random_effect_prior"]
        if len(priors) != 1 or priors[0]["level"] != "subject":
            failures.append(f"{subject['subject']}: expected one subject-level prior, got {priors}")
        else:
            err = abs(priors[0]["nll"] - prior_nll(eta, omega))
            worst["prior"] = max(worst["prior"], err)
            if err > PRIOR_ABSOLUTE:
                failures.append(f"{subject['subject']}: prior {priors[0]['nll']} against {prior_nll(eta, omega)}")

        def q(x):
            return sum(v for v, _ in endpoint_terms(model, events, subject["subject"], x).values()) + prior_nll(x, omega)

        h = 1e-4
        curvature = (q(eta + h) - 2.0 * q(eta) + q(eta - h)) / (h * h)
        want = 0.5 * math.log(curvature) - 0.5 * math.log(2.0 * math.pi)
        corrections = [t for t in d["shared"] if t["term"] == "laplace_correction"]
        got = sum(t["nll"] for t in corrections)
        worst["correction"] = max(worst["correction"], abs(got - want))
        if len(corrections) != 1 or abs(got - want) > CORRECTION_ABSOLUTE:
            failures.append(f"{subject['subject']}: correction {got} against {want}")
        if not reconciles(d, subject["laplace_nll"]):
            failures.append(f"{subject['subject']}: the terms do not reconcile to laplace_nll")
    return worst, failures


def reconciles(d, total):
    r = d.get("reconciliation")
    if r is None or d["objective_nll"] != total:
        return False
    parts = sum(e["data_nll"] for e in d["endpoints"]) + sum(t["nll"] for t in d["shared"])
    return abs(total - parts) <= r["tolerance"] and r["within_tolerance"]


def check_population(evaluation, failed=None):
    """The population decomposition is a left fold of its subjects' in canonical order."""
    failures = []
    p = evaluation["objective_decomposition"]
    if p["total_nll"] != evaluation.get("objective"):
        failures.append("population total is not the objective")
    subjects = sorted(evaluation["subjects"], key=lambda s: s["subject"])
    for i, e in enumerate(p["endpoints"]):
        fold = 0.0
        for s in subjects:
            fold += s["objective_decomposition"]["endpoints"][i]["data_nll"]
        if fold != e["data_nll"]:
            failures.append(f"population {e['endpoint']}: {e['data_nll']} is not the left fold {fold}")
        for state in ("observed", "censored", "aggregate", "missing", "excluded", "scored"):
            n = sum(s["objective_decomposition"]["endpoints"][i]["records"][state] for s in subjects)
            if e["records"][state] != n:
                failures.append(f"population {e['endpoint']}: {state} {e['records'][state]} against {n}")
        if failed is not None:
            if e.get("failed_subject_records") != failed.get(e["endpoint"]):
                failures.append(f"population {e['endpoint']}: failed-subject records {e.get('failed_subject_records')} against {failed.get(e['endpoint'])}")
    for t in p["shared"]:
        fold = 0.0
        for s in subjects:
            fold += sum(x["nll"] for x in s["objective_decomposition"]["shared"]
                        if (x["term"], x["level"], x.get("carrier")) == (t["term"], t["level"], t.get("carrier")))
        if fold != t["nll"]:
            failures.append(f"population {t['term']} ({t['level']}): {t['nll']} is not the left fold {fold}")
    if p["units_in_terms"] != len(subjects):
        failures.append("units in terms is not the evaluated subjects")
    r = p.get("reconciliation")
    if r is None or not r["within_tolerance"]:
        failures.append("population does not reconcile")
    return failures


# ---------------------------------------------------------------- hidden Markov oracle


def softmax(logits):
    m = max(logits)
    w = [math.exp(x - m) for x in logits]
    s = sum(w)
    return [x / s for x in w]


def check_hidden_markov(root, evaluation):
    model = model_of(root, "validation/hidden_markov_likelihoods/fixtures/seizure_chain.model.json")
    events = json.loads((root / "validation/hidden_markov_likelihoods/fixtures/seizure_chain.events.json").read_text())
    p = {x["id"]: x["value"] for x in model["parameters"]}
    initial = softmax([0.0, p["PI"]])
    transition = np.array([softmax([0.0, p["T_CB"]]), softmax([p["T_BC"], 0.0])])
    worst, failures = 0.0, []
    for subject in evaluation["subjects"]:
        d = subject["objective_decomposition"]
        e = d["endpoints"][0]
        if e["attribution"] != "forward_marginal":
            failures.append(f"{subject['subject']}: attribution {e['attribution']}")
        r0 = p["R0"] * math.exp(subject["eta"][0])
        rows = sorted((r for r in events["records"] if r["subject"] == subject["subject"]
                       and r["kind"] == "observation"), key=lambda r: r["time"])
        alpha = None
        log_scale = 0.0
        for r in rows:
            rate = p["RINF"] + (r0 - p["RINF"]) * math.exp(-p["K"] * r["time"])
            emission = np.array([poisson.pmf(r["value"], rate), poisson.pmf(r["value"], rate + p["BURST"])])
            alpha = (np.array(initial) if alpha is None else alpha @ transition) * emission
            s = alpha.sum()
            log_scale += math.log(s)
            alpha = alpha / s
        want = -log_scale
        err = abs(e["data_nll"] - want) / (1.0 + abs(want))
        worst = max(worst, err)
        if err > FORWARD_RELATIVE:
            failures.append(f"{subject['subject']}: forward marginal {e['data_nll']} against {want}")
        if e["records"]["scored"] != len(rows):
            failures.append(f"{subject['subject']}: scored {e['records']['scored']} against {len(rows)}")
        if not reconciles(d, subject["laplace_nll"]):
            failures.append(f"{subject['subject']}: does not reconcile")
    return worst, failures


# ---------------------------------------------------------------- hierarchical levels


def gaussian_nll(x, variance):
    return 0.5 * x * x / variance + 0.5 * math.log(2.0 * math.pi * variance)


def check_occasion(root, evaluation):
    model = model_of(root, "validation/iov_lumped_eta/fixtures/initial_occasion.model.json")
    omega = model["random_effects"][0]["covariance"][0][0]
    pi = model["random_effects"][1]["covariance"][0][0]
    failures, checked = [], 0
    for outcome in evaluation["subjects"]:
        d = outcome["objective_decomposition"]
        if not reconciles(d, outcome["laplace_nll"]):
            failures.append(f"{outcome['subject']}: does not reconcile")
        levels = {t["level"]: t for t in d["shared"] if t["term"] == "random_effect_prior"}
        if levels.get("subject", {}).get("blocks") != 1:
            failures.append(f"{outcome['subject']}: subject prior is not one block")
        composed = outcome["composed"]
        joint = composed is None or (composed["carrier"] == "joint" and not composed["shrunk_coordinates"]
                                     and not composed["marginalized_groups"])
        if not joint:
            continue
        checked += 1
        k = outcome["group_count"]
        if levels["occasion"]["blocks"] != k:
            failures.append(f"{outcome['subject']}: {levels['occasion']['blocks']} occasion blocks for {k} groups")
        want_subject = gaussian_nll(outcome["mode"][0], omega)
        want_occasion = sum(gaussian_nll(x, pi) for x in outcome["mode"][1:1 + k])
        if abs(levels["subject"]["nll"] - want_subject) > PRIOR_ABSOLUTE or abs(levels["occasion"]["nll"] - want_occasion) > PRIOR_ABSOLUTE:
            failures.append(f"{outcome['subject']}: priors {levels['subject']['nll']}, {levels['occasion']['nll']} against {want_subject}, {want_occasion}")
    p = evaluation["objective_decomposition"]
    if p["total_nll"] != evaluation["objective"] or not p["reconciliation"]["within_tolerance"]:
        failures.append("occasion population does not reconcile")
    return checked, failures


def check_group(root, evaluation):
    model = model_of(root, "fixtures/one_compartment_iv_bolus_group_only.model.json")
    omega = model["random_effects"][0]["covariance"][0][0]
    sigma = model["random_effects"][1]["covariance"][0][0]
    failures = []
    groups = evaluation["groups"]
    for g in groups:
        d = g["objective_decomposition"]
        if not reconciles(d, g["laplace_nll"]):
            failures.append(f"{g['group_label']}: does not reconcile")
        group_terms = [t for t in d["shared"] if t["level"] == "group"]
        want = gaussian_nll(g["group"][0], sigma)
        if len(group_terms) != 1 or group_terms[0]["blocks"] != 1 or abs(group_terms[0]["nll"] - want) > PRIOR_ABSOLUTE:
            failures.append(f"{g['group_label']}: group prior {group_terms} against one block of {want}")
        subject_terms = [t for t in d["shared"] if t["term"] == "random_effect_prior" and t["level"] == "subject"]
        want_members = sum(gaussian_nll(m["latent"][0], omega) for m in g["subjects"])
        if len(subject_terms) != 1 or subject_terms[0]["blocks"] != len(g["subjects"]) or abs(subject_terms[0]["nll"] - want_members) > PRIOR_ABSOLUTE:
            failures.append(f"{g['group_label']}: member priors {subject_terms} against {want_members}")
        for member in d["members"]:
            if any(t["level"] == "group" for t in member["shared"]):
                failures.append(f"{g['group_label']} {member['subject']}: a member carries the group prior")
        if [t["level"] for t in d["shared"] if t["term"] == "laplace_correction"] != ["unit"]:
            failures.append(f"{g['group_label']}: expected one unit-level correction")
    p = evaluation["objective_decomposition"]
    blocks = {t["level"]: t["blocks"] for t in p["shared"] if t["term"] == "random_effect_prior"}
    if blocks.get("group") != len(groups):
        failures.append(f"population group prior has {blocks.get('group')} blocks for {len(groups)} groups")
    return len(groups), failures


# ---------------------------------------------------------------- failures, joint mode, fit path


def check_failure(evaluation):
    failures = []
    if [f["subject"] for f in evaluation["failures"]] != ["subject-13"]:
        failures.append(f"expected subject-13 to fail, got {evaluation['failures']}")
    elif evaluation["failures"][0]["error_kind"] != "zero_residual_variance":
        failures.append(f"subject-13 failed as {evaluation['failures'][0]['error_kind']}")
    zero = {"observed": 0, "censored": 0, "aggregate": 0, "missing": 0, "excluded": 0, "scored": 0}
    failed = {
        "DV_Parent": dict(zero, observed=1),
        "DV_Metabolite": dict(zero, observed=1),
        "DV_Parent_B": dict(zero),
    }
    failures += check_population(evaluation, failed)
    p = evaluation["objective_decomposition"]
    if (p["total_subjects"], p["failed_subjects"], p["units_in_terms"]) != (13, 1, 12):
        failures.append(f"counts {p['total_subjects']}, {p['failed_subjects']}, {p['units_in_terms']}")
    return failures


def check_joint_mode(root, joint, alone, model, events):
    """The parent's reported term is its term at the joint mode, not at the parent-only mode."""
    rows, failures = [], []
    alone_by = {s["subject"]: s for s in alone["subjects"]}
    for s in joint["subjects"]:
        a = alone_by[s["subject"]]
        joint_eta, alone_eta = s["eta"][0], a["eta"][0]
        at_joint = endpoint_terms(model, events, s["subject"], joint_eta)["DV_Parent"][0]
        at_alone = endpoint_terms(model, events, s["subject"], alone_eta)["DV_Parent"][0]
        reported = s["objective_decomposition"]["endpoints"][0]["data_nll"]
        rows.append({"subject": s["subject"], "joint_eta": joint_eta, "parent_only_eta": alone_eta,
                     "reported": reported, "at_joint": at_joint, "at_parent_only_mode": at_alone,
                     "parent_only_fit_term": a["objective_decomposition"]["endpoints"][0]["data_nll"]})
        if abs(reported - at_joint) > RECORD_TERM_RELATIVE * (1.0 + abs(at_joint)):
            failures.append(f"{s['subject']}: the reported parent term is not at the joint mode")
    separated = sum(1 for r in rows if abs(r["joint_eta"] - r["parent_only_eta"]) > 1e-3)
    if separated == 0:
        failures.append("the fixture does not separate the joint and parent-only modes")
    return rows, failures


def check_fit(fit, report):
    failures = []
    d = fit["objective_decomposition"]
    if d["status"] != "available" or d["trace_kind"] != "optimizer_iterations":
        failures.append(f"fit decomposition {d['status']}, {d['trace_kind']}")
    stepped = [e["iteration"] for e in fit["iterations"] if e["step"] > 0 and e.get("rejection_reason") is None]
    labelled = [p["iteration"] for p in d["accepted"] if p["cause"] == "step"]
    if labelled != stepped:
        failures.append(f"accepted points {labelled} against stepping trace entries {stepped}")
    if d["final_point"]["population"]["total_nll"] != fit["objective"]:
        failures.append("the final point is not the fit's objective")
    chained = 0.0
    for t in d["transitions"]:
        if not t["comparable"] or not t["within_tolerance"]:
            failures.append(f"transition {t['from']} -> {t['to']} does not reconcile")
        chained += t["delta_total_nll"]
        parts = sum(e["delta_nll"] for e in t["endpoints"]) + sum(s["delta_nll"] for s in t["shared"])
        if abs(parts - t["delta_total_nll"]) > t["tolerance"]:
            failures.append(f"transition {t['from']} -> {t['to']}: parts {parts} against {t['delta_total_nll']}")
    overall = d["initial_to_final"]
    if abs(overall["delta_total_nll"] - chained) > 1e-8 * (1.0 + abs(chained)):
        failures.append("the transitions do not chain to the overall change")
    improved_worse = [e["endpoint"] for e in overall["endpoints"] if e["delta_nll"] > 0]
    if not (overall["delta_total_nll"] < 0 and improved_worse):
        failures.append("the fit is not a case where the total improves while an endpoint worsens")
    if report["path"]["transitions"] != d["transitions"]:
        failures.append("the report's path is not the fit's")
    return improved_worse, failures


def check_comparison(comparison, fit, truth):
    failures = []
    c = comparison["comparison"]
    if not c["model_differs"] or not c["same_units"]:
        failures.append(f"comparison marks model_differs={c['model_differs']} same_units={c['same_units']}")
    if c["total_nll"] != fit["objective"] or c["against_total_nll"] != truth["objective"]:
        failures.append("comparison totals are not the inputs' objectives")
    if c["delta_total_nll"] != c["total_nll"] - c["against_total_nll"]:
        failures.append("comparison delta is not input minus against")
    for e in c["endpoints"]:
        if e["endpoint"] != e["against_endpoint"] or e["delta_nll"] != e["data_nll"] - e["against_data_nll"]:
            failures.append(f"comparison endpoint {e}")
    return failures


# ---------------------------------------------------------------- mutation sensitivity


def mutations(evaluation, failure_evaluation, group_evaluation):
    """Each plausible wrong decomposition, and whether the checks reject it."""

    def first_endpoint(ev):
        for s in ev["subjects"]:
            es = s["objective_decomposition"]["endpoints"]
            es[0]["data_nll"] += sum(e["data_nll"] for e in es[1:])
            es[0]["records"]["scored"] += sum(e["records"]["scored"] for e in es[1:])
            for e in es[1:]:
                e["data_nll"], e["records"]["scored"] = 0.0, 0
        return ev

    def excluded_scored(ev):
        for s in ev["subjects"]:
            e = s["objective_decomposition"]["endpoints"][0]
            if e["records"]["excluded"]:
                e["data_nll"] += 1.0
                e["records"]["scored"] += e["records"]["excluded"]
        return ev

    def prior_dropped(ev):
        for s in ev["subjects"]:
            s["objective_decomposition"]["shared"] = [
                t for t in s["objective_decomposition"]["shared"] if t["term"] != "random_effect_prior"]
        return ev

    def apportioned(ev):
        for s in ev["subjects"]:
            d = s["objective_decomposition"]
            prior = next(t for t in d["shared"] if t["term"] == "random_effect_prior")
            scored = sum(e["records"]["scored"] for e in d["endpoints"])
            for e in d["endpoints"]:
                e["data_nll"] += prior["nll"] * e["records"]["scored"] / scored
            prior["nll"] = 0.0
        return ev

    def reordered(ev):
        for s in ev["subjects"]:
            s["objective_decomposition"]["endpoints"].reverse()
        return ev

    def failed_dropped(ev):
        for e in ev["objective_decomposition"]["endpoints"]:
            e.pop("failed_subject_records", None)
        return ev

    def group_per_member(gv):
        for g in gv["groups"]:
            for t in g["objective_decomposition"]["shared"]:
                if t["level"] == "group":
                    t["blocks"] = len(g["subjects"])
                    t["nll"] *= len(g["subjects"])
        return gv

    root = mutations.root
    model = model_of(root, FIXTURES / "three_endpoint.model.json")
    events = json.loads((root / EVENTS_46).read_text())
    cases = [
        ("every record on the first endpoint", first_endpoint, evaluation, "evaluation"),
        ("excluded records scored", excluded_scored, evaluation, "evaluation"),
        ("the prior dropped", prior_dropped, evaluation, "evaluation"),
        ("the prior apportioned by record count", apportioned, evaluation, "evaluation"),
        ("endpoints reordered", reordered, evaluation, "evaluation"),
        ("failed subjects dropped from the counts", failed_dropped, failure_evaluation, "failure"),
        ("the group prior once per member", group_per_member, group_evaluation, "group"),
    ]
    out = []
    for name, mutate, source, kind in cases:
        mutated = mutate(copy.deepcopy(source))
        if kind == "evaluation":
            _, found = check_parent_metabolite(root, mutated, model, events)
            found += check_population(mutated)
        elif kind == "failure":
            found = check_failure(mutated)
        else:
            _, found = check_group(root, mutated)
        out.append({"mutation": name, "rejected": bool(found), "first_reason": found[0] if found else None})
    return out


# ---------------------------------------------------------------- report, README, figure


def compare(root):
    evaluation = load(root, "evaluation.json")
    model = model_of(root, FIXTURES / "three_endpoint.model.json")
    events = json.loads((root / EVENTS_46).read_text())
    agreement = {"schema": "mantra.validation.objective-decomposition-agreement/v1", "failures": []}
    worst, failures = check_parent_metabolite(root, evaluation, model, events)
    failures += check_population(evaluation)
    agreement["parent_metabolite"] = {"subjects": len(evaluation["subjects"]), "worst": worst}
    agreement["failures"] += failures

    joint_rows, failures = check_joint_mode(
        root, load(root, "evaluation.json"), load(root, "parent_only_evaluation.json"),
        model_of(root, FIXTURES / "parent_only.model.json"),
        json.loads((root / FIXTURES / "parent_only.events.json").read_text()))
    # The parent's term in the three-endpoint evaluation is at its joint mode; evaluate the
    # parent-only oracle at the joint model's mode with the joint model's parameters.
    agreement["joint_mode"] = joint_rows
    agreement["failures"] += failures

    worst_hmm, failures = check_hidden_markov(root, load(root, "hidden_markov_evaluation.json"))
    agreement["hidden_markov"] = {"worst_relative": worst_hmm}
    agreement["failures"] += failures + check_population(load(root, "hidden_markov_evaluation.json"))

    aggregate = load(root, "aggregate_evaluation.json")
    failures = check_population(aggregate)
    for s in aggregate["subjects"]:
        d = s["objective_decomposition"]
        e = d["endpoints"][0]
        if not reconciles(d, s["laplace_nll"]) or e["records"]["aggregate"] == 0 or e["records"]["scored"] != e["records"]["aggregate"]:
            failures.append(f"aggregate {s['subject']}: {e['records']}")
        prior = sum(t["nll"] for t in d["shared"] if t["term"] == "random_effect_prior")
        if abs(e["data_nll"] + prior - s["conditional_nll"]) > 1e-9 * (1.0 + abs(s["conditional_nll"])):
            failures.append(f"aggregate {s['subject']}: data and prior are not the conditional objective")
    agreement["aggregate"] = {"subjects": len(aggregate["subjects"]),
                              "records": sum(s["objective_decomposition"]["endpoints"][0]["records"]["aggregate"] for s in aggregate["subjects"])}
    agreement["failures"] += failures

    checked, failures = check_occasion(root, load(root, "occasion_evaluation.json"))
    agreement["occasion"] = {"subjects_checked_by_hand": checked}
    agreement["failures"] += failures
    groups, failures = check_group(root, load(root, "group_evaluation.json"))
    agreement["group"] = {"groups": groups}
    agreement["failures"] += failures

    agreement["failures"] += check_failure(load(root, "evaluation_with_failure.json"))

    engine = load(root, "engine.json")
    threads = engine["thread_invariance"]
    if not (threads["strict"]["identical"] and threads["relaxed"]["identical"]
            and threads["strict"]["reduction"] == "ordered_left_fold"
            and threads["relaxed"]["reduction"] == "pairwise_tree"):
        agreement["failures"].append(f"thread invariance: {threads}")
    mixture = engine["mixture"]
    scale = 1.0 + max(abs(s["laplace_nll"]) for s in mixture["subjects"])
    if max(mixture["worst_class_identity_residual"], mixture["worst_marginalization_identity_residual"]) > IDENTITY_RELATIVE * scale:
        agreement["failures"].append("the mixture identity does not hold")
    agreement["mixture"] = {"subjects": len(mixture["subjects"]),
                            "worst_class_identity_residual": mixture["worst_class_identity_residual"],
                            "worst_marginalization_identity_residual": mixture["worst_marginalization_identity_residual"]}

    fit, fit_report = load(root, "fit.json"), load(root, "fit_report.json")
    worse, failures = check_fit(fit, fit_report)
    agreement["fit"] = {"accepted_points": len(fit["objective_decomposition"]["accepted"]),
                        "endpoints_worse_while_total_improved": worse}
    agreement["failures"] += failures
    agreement["failures"] += check_comparison(load(root, "comparison_report.json"), fit, load(root, "truth_evaluation.json"))

    ferx_path = root / REPORTS / "ferx_comparison.json"
    if ferx_path.exists() and not json.loads(ferx_path.read_text())["within_tolerance"]:
        agreement["failures"].append("the FeRx comparison is outside its tolerance")
    overhead_path = root / REPORTS / "overhead.json"
    if overhead_path.exists():
        for case, row in json.loads(overhead_path.read_text())["cases"].items():
            if not row["same_objective_bits"]:
                agreement["failures"].append(f"overhead {case}: the objective moved between the revisions")
    mutations.root = root
    agreement["mutations"] = mutations(
        evaluation, load(root, "evaluation_with_failure.json"), load(root, "group_evaluation.json"))
    for m in agreement["mutations"]:
        if not m["rejected"]:
            agreement["failures"].append(f"the checks accept the mutation: {m['mutation']}")
    return agreement


def fmt(x, digits=6):
    return f"{x:.{digits}f}"


def population_block(root, agreement):
    p = load(root, "evaluation.json")["objective_decomposition"]
    rows = [[e["endpoint"], e["likelihood"],
             "/".join(str(e["records"][k]) for k in ("observed", "censored", "aggregate", "missing", "excluded")),
             str(e["records"]["scored"]), fmt(e["data_nll"]), fmt(e["data_ofv"])] for e in p["endpoints"]]
    rows += [[f"{t['term']} ({t['level']})", "shared", f"{t['blocks']} blocks", "", fmt(t["nll"]), fmt(t["ofv"])] for t in p["shared"]]
    rows.append(["total", "", "", "", fmt(p["total_nll"]), fmt(p["total_ofv"])])
    r = p["reconciliation"]
    return (table(["Term", "Likelihood or kind", "Obs/Cens/Aggr/Miss/Excl", "Scored", "NLL", "OFV"],
                  [":--", ":--", "--:", "--:", "--:", "--:"], rows)
            + f"\n\nThe terms sum to the objective with a residual of `{r['residual']:.3e}` against the "
              f"declared rounding bound `{r['tolerance']:.3e}`.")


def checks_block(root, agreement):
    pm, hmm = agreement["parent_metabolite"], agreement["hidden_markov"]
    rows = [
        ["Parent (additive, censored row), metabolite (proportional), record-free endpoint", f"{pm['subjects']} subjects",
         f"record terms {pm['worst']['record_term']:.1e} relative, prior {pm['worst']['prior']:.1e}, correction {pm['worst']['correction']:.1e}",
         "scipy `expm` predictions, `norm.logpdf`/`logcdf`, finite-difference curvature"],
        ["Hidden-Markov endpoint (one forward-marginal term)", f"{len(load(root, 'hidden_markov_evaluation.json')['subjects'])} subjects",
         f"{hmm['worst_relative']:.1e} relative", "numpy forward algorithm, `poisson.pmf`"],
        ["Aggregate records (MBMA truncated summary)", f"{agreement['aggregate']['records']} records",
         "counts, reconciliation, data + prior = conditional objective", "identity (no independent density)"],
        ["Occasion-level plan", f"{agreement['occasion']['subjects_checked_by_hand']} subjects by hand",
         "subject prior once, Pi once per occasion group", "Gaussian densities at the reported modes"],
        ["Group-level plan", f"{agreement['group']['groups']} groups",
         "group prior once per group, member priors, one unit correction", "Gaussian densities at the reported modes"],
        ["Two-class mixture", f"{agreement['mixture']['subjects']} subjects",
         f"identity residuals {agreement['mixture']['worst_class_identity_residual']:.1e}, {agreement['mixture']['worst_marginalization_identity_residual']:.1e}",
         "`L_i = L_ik - ln w_k + ln P(k|y_i)` for every class"],
        ["A subject failing by name (zero proportional variance)", "1 of 13", "counted, its records reported, in no term", "the event document"],
        ["Strict and relaxed thread counts", "1, 2, 5 threads", "identical serializations", "byte comparison"],
    ]
    return table(["Case", "Size", "Agreement", "Oracle"], [":--", "--:", ":--", ":--"], rows)


def joint_block(root, agreement):
    rows = [[r["subject"], fmt(r["joint_eta"], 4), fmt(r["parent_only_eta"], 4), fmt(r["reported"]),
             fmt(r["at_parent_only_mode"]), fmt(r["parent_only_fit_term"])] for r in agreement["joint_mode"][:6]]
    return table(["Subject", "Joint mode", "Parent-only mode", "Reported parent term (joint mode)",
                  "Parent term at the parent-only mode", "Parent-only evaluation's own term"],
                 [":--", "--:", "--:", "--:", "--:", "--:"], rows)


def fit_block(root, agreement):
    d = load(root, "fit.json")["objective_decomposition"]
    names = [e["endpoint"] for e in d["final_point"]["population"]["endpoints"]]
    keys = [(s["term"], s["level"]) for s in d["transitions"][0]["shared"]]

    def label(p):
        return p if isinstance(p, str) else f"step {p['accepted']['step']}"

    rows = []
    for t in d["transitions"] + [d["initial_to_final"]]:
        row = [label(t["from"]), label(t["to"]), fmt(t["delta_total_nll"], 4)]
        row += [fmt(e["delta_nll"], 4) for e in t["endpoints"]]
        row += [fmt(next(s["delta_nll"] for s in t["shared"] if (s["term"], s["level"]) == k), 4) for k in keys]
        row.append(f"{t['residual']:.1e}")
        rows.append(row)
    header = ["From", "To", "ΔNLL"] + [f"Δ {n}" for n in names] + [f"Δ {k[0]}" for k in keys] + ["Residual"]
    return table(header, [":--", ":--"] + ["--:"] * (len(header) - 2), rows)


def mutation_block(root, agreement):
    rows = [[m["mutation"], "rejected" if m["rejected"] else "**accepted**", m["first_reason"] or ""] for m in agreement["mutations"]]
    return table(["Wrong decomposition", "Outcome", "First reason"], [":--", ":--", ":--"], rows)


def on_demand_block(root, agreement):
    lines = []
    overhead_path = root / REPORTS / "overhead.json"
    if overhead_path.exists():
        overhead = json.loads(overhead_path.read_text())
        rows = []
        for case, row in overhead["cases"].items():
            rows.append([case, str(row["current"]["repeats"]),
                         f"{row['baseline']['median_seconds']:.3f}", f"{row['current']['median_seconds']:.3f}",
                         f"{row['time_ratio']:.3f}", f"{row['peak_ratio']:.3f}",
                         "yes" if row["same_objective_bits"] else "**no**"])
        lines.append(f"Overhead against `{overhead['baseline']}`, run at `{(overhead.get('head') or '')[:8]}` "
                     f"({overhead['machine']['platform']}, {overhead['machine']['cpu_count']} cores), medians:")
        lines.append("")
        lines.append(table(["Command", "Repeats", "Before (s)", "With the decomposition (s)", "Time ratio",
                            "Peak memory ratio", "Same objective bits"],
                           [":--", "--:", "--:", "--:", "--:", "--:", ":--"], rows))
    else:
        lines.append("The overhead study has not been run (`just on-demand objective-decomposition-overhead`).")
    lines.append("")
    ferx_path = root / REPORTS / "ferx_comparison.json"
    if ferx_path.exists():
        ferx = json.loads(ferx_path.read_text())
        endpoints = sorted({r["endpoint"] for r in ferx["rows"]})
        rows = []
        for endpoint in endpoints:
            mine = [r for r in ferx["rows"] if r["endpoint"] == endpoint]
            rows.append([endpoint, str(len(mine)), str(sum(r["records"] for r in mine)),
                         f"{max(r['relative_difference'] for r in mine):.1e}"])
        lines.append(f"FeRx (`{ferx['ferx_commit'][:8]}`) on `{ferx['case']}` at {len(ferx['points'])} declared "
                     f"points, run at `{(ferx.get('head') or '')[:8]}`: each endpoint's term at MANTRA's joint "
                     f"mode, FeRx's `individual_nll` on that endpoint's records alone, its dropped `n/2 ln 2 pi` "
                     f"restored. Tolerance `{ferx['tolerance']:.0e}` relative.")
        lines.append("")
        lines.append(table(["Endpoint", "Subject-points", "Records scored", "Worst relative difference"],
                           [":--", "--:", "--:", "--:"], rows))
    else:
        lines.append("The FeRx comparison has not been run (`just on-demand ferx-objective-decomposition`).")
    return "\n".join(lines)


BLOCKS = {
    "objective-decomposition-population": population_block,
    "objective-decomposition-checks": checks_block,
    "objective-decomposition-joint-mode": joint_block,
    "objective-decomposition-fit": fit_block,
    "objective-decomposition-mutations": mutation_block,
    "objective-decomposition-on-demand": on_demand_block,
}


def plot(root):
    import matplotlib.pyplot as plt
    import dashboard_style

    dashboard_style.use()
    d = load(root, "fit.json")["objective_decomposition"]
    transitions = d["transitions"][:-1]  # the closing re-evaluation moves nothing
    labels = [f"{'0' if t['from'] == 'initial' else t['from']['accepted']['step']}→{t['to']['accepted']['step'] if isinstance(t['to'], dict) else 'f'}" for t in transitions]
    series = [(e["endpoint"], [t["endpoints"][i]["delta_nll"] for t in transitions])
              for i, e in enumerate(transitions[0]["endpoints"])]
    series += [(f"{s['term']} ({s['level']})", [next(x["delta_nll"] for x in t["shared"] if (x["term"], x["level"]) == (s["term"], s["level"])) for t in transitions])
               for s in transitions[0]["shared"]]
    totals = [t["delta_total_nll"] for t in transitions]
    figure, axis = plt.subplots(figsize=(9, 5.2))
    width = 0.8 / len(series)
    for k, (name, values) in enumerate(series):
        axis.bar([i + (k - (len(series) - 1) / 2) * width for i in range(len(values))], values, width,
                 color=dashboard_style.SERIES[k % len(dashboard_style.SERIES)], label=name)
    axis.plot(range(len(totals)), totals, "o", color=dashboard_style.TEXT_LIGHT, label="total")
    axis.axhline(0.0, color=dashboard_style.TEXT_MUTED, linewidth=0.8)
    axis.set_yscale("symlog", linthresh=10.0)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_xlabel("accepted step (from → to)")
    axis.set_ylabel("ΔNLL (after − before), symlog")
    axis.set_title("Each accepted step's change, by endpoint and shared term")
    axis.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    figure.tight_layout()
    (root / FIGURE).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(root / FIGURE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    agreement = compare(root)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    rendered = text
    for name, block in BLOCKS.items():
        rendered = replace_block(rendered, name, block(root, agreement), readme)
    if agreement["failures"]:
        raise SystemExit("objective decomposition checks failed:\n" + "\n".join(agreement["failures"]))
    if args.check:
        committed = json.loads((root / AGREEMENT).read_text())
        if not evidence_platform.agrees(root, committed, json.loads(json.dumps(agreement))):
            raise SystemExit(f"{AGREEMENT} is not what the reports give; run objective_decomposition_evidence.py")
        if not evidence_platform.agrees(root, text, rendered):
            raise SystemExit(f"{readme} is not what its reports render to; run objective_decomposition_evidence.py")
        return
    (root / AGREEMENT).write_bytes((json.dumps(agreement, indent=2) + "\n").encode())
    readme.write_bytes(rendered.encode())
    plot(root)


if __name__ == "__main__":
    main()
