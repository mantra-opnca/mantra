"""Issue #337: the shared-field study. Protocol: `validation/gp_flow_geometry/protocol.json`.

    uv run python3 validation/scripts/gp_flow_geometry_evidence.py --mode smoke
    uv run python3 validation/scripts/gp_flow_geometry_evidence.py --mode full --pilot
    uv run python3 validation/scripts/gp_flow_geometry_evidence.py --mode full

The data and every score come from `gp_flow_geometry_reference.py`'s own solver; the crate example
`gp_flow_geometry` runs the fits. A piece (one data set with its arms) is kept under
`target/gp_flow_geometry/<tier>/`, keyed by the program, the protocol and this file, so a stopped
run goes on where it was. A fit that fails is kept with its reason and counts as a miss.
"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import evidence_provenance
import gp_flow_geometry_reference as ref
import numpy as np
from evidence_tier import add_mode_argument, report_path

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "validation/gp_flow_geometry"
PROGRAM = ROOT / "target/release/examples/gp_flow_geometry"
P = json.loads((STUDY / "protocol.json").read_text())
MODEL = P["model"]
PROGRAM_DIGEST = hashlib.sha256(PROGRAM.read_bytes()).hexdigest() if PROGRAM.exists() else ""
BASE = {"full": 1, "smoke": 2, "pilot": 3}  # the tiers' data sets are disjoint

# ------------------------------------------------------------------------------------------------
# The package


def num(v):
    return {"op": "constant", "value": float(v)}


def read(op, name):
    return {"op": op, "id": name}


def plus(*a):
    return {"op": "add", "args": list(a)}


def times(*a):
    return {"op": "multiply", "args": list(a)}


def minus(a, b):
    return {"op": "subtract", "left": a, "right": b}


def over(a, b):
    return {"op": "divide", "numerator": a, "denominator": b}


def call(op, a):
    return {"op": op, "arg": a}


def weight(i):
    return read("fixed", f"W{i}")


def correction(spec, s):
    """`r(s)` of a basis as the package's own expression."""
    if spec["basis"] == "finite_feature_gp":
        at = ref.GaussianProcess(spec).at_anchor
        terms = []
        for i, z in enumerate(spec["inducing"]):
            d = over(minus(s, num(z)), num(spec["length_scale"]))
            if spec["kernel"] == "matern52":
                d = call("abs", d)
                shape = times(plus(num(1), times(num(math.sqrt(5)), d), times(num(5 / 3), d, d)),
                              call("exp", times(num(-math.sqrt(5)), d)))
            else:
                shape = call("exp", times(num(-0.5), d, d))
            terms.append(times(weight(i), minus(times(num(spec["amplitude"] ** 2), shape), num(at[i]))))
        return plus(*terms)
    u = over(s, num(spec["top"]))
    if spec["basis"] == "spline":
        terms = [times(weight(0), u), times(weight(1), u, u), times(weight(2), u, u, u)]
        for k, c in enumerate(spec["knots"]):
            hinge = {"op": "max", "left": minus(u, num(c)), "right": num(0)}
            terms.append(times(weight(3 + k), hinge, hinge, hinge))
        return plus(*terms)
    return plus(*(times(weight(3 * j), minus(call("tanh", plus(weight(3 * j + 1), times(weight(3 * j + 2), u))),
                                             call("tanh", weight(3 * j + 1))))
                  for j in range(len(spec["sd"]) // 3)))


UNITS = {"KA": "1/h", "KREF": "1/h", "V": "L", "KM": "mg/L", "SIGMA_ADD": "mg/L"}


def parameter(name, value, domain="positive", role="structural"):
    return {"id": name, "value": float(value), "unit": {"symbol": UNITS.get(name, "1")}, "domain": domain, "role": role}


def package(kind, spec=None, at_truth=False):
    """`kind`: `field` (with `spec`), `linear` or `mechanism`."""
    f = {k: 1.0 for k in MODEL["start_factors"]} if at_truth else MODEL["start_factors"]
    variance = [w ** 2 for w in MODEL["omega"]] if at_truth else [MODEL["start_variance"]] * 2
    parameters = [parameter(k, MODEL[k] * f[k]) for k in ("KA", "KREF", "V")]
    parameters.append(parameter("SIGMA_ADD", MODEL["sigma"] * f["sigma"], "nonnegative", "residual"))
    rate, amount = read("individual", "K_i"), read("state", "A")
    concentration = over(amount, read("individual", "V_i"))
    if kind == "field":
        size = ref.basis(spec).size
        parameters += [parameter(f"W{i}", 0, "real") for i in range(size)]
        rate = times(rate, call("exp", correction(spec, over(concentration, num(MODEL["cref"])))))
    elif kind == "mechanism":
        parameters.append(parameter("KM", 12.0))
        rate = over(rate, plus(num(1), over(concentration, read("fixed", "KM"))))
    absorbed = times(read("individual", "KA_i"), read("state", "D"))
    scaled = lambda p, e: times(read("fixed", p), call("exp", read("random_effect", e)))
    return {
        "schema_version": "mantra.model-package/v1alpha5", "data_bindings": [], "extensions": {},
        "capability_requirements": [], "scientific_model": {
            "id": f"oral-{kind}", "parameters": parameters,
            "random_effects": [{"id": "IIV", "effects": ["ETA_K", "ETA_V"],
                                "covariance": [[variance[0], 0.0], [0.0, variance[1]]]}],
            "individual_parameters": [{"id": "K_i", "unit": {"symbol": "1/h"}, "expression": scaled("KREF", "ETA_K")},
                                      {"id": "V_i", "unit": {"symbol": "L"}, "expression": scaled("V", "ETA_V")},
                                      {"id": "KA_i", "unit": {"symbol": "1/h"}, "expression": read("fixed", "KA")}],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["D", "A"],
                "derivatives": [times(num(-1), absorbed), minus(absorbed, times(rate, amount))],
                "dosing": {"mode": "routes", "extravascular": {"kind": "direct", "compartment": "D"},
                           "iv": {"compartment": "A"}}}],
            "interface": {"inputs": [], "outputs": [{"id": "Y", "unit": {"symbol": "mg/L"},
                                                     "expression": concentration}]},
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"output": {"id": "Y"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]}}


def events(subjects):
    records = []
    for i, s in enumerate(subjects):
        rows = [{"time": t, "order": 0, "kind": "dose", "administration": "extravascular", "amount": a}
                for t, a in s["doses"]]
        rows += [{"time": t, "order": 1, "kind": "observation", "value": float(y)} for t, y in zip(s["times"], s["y"])]
        for row in rows:
            records.append(row | {"subject": f"s{i:03}", "source_row": len(records)})
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


# ------------------------------------------------------------------------------------------------
# Data


def truth_curve(name, rng):
    """The omitted correction, one curve for every draw."""
    if name == "zero":
        return lambda s: 0.0 * np.asarray(s)
    if name == "saturable":
        return ref.saturable(6.0)
    if name == "outside":
        return ref.induced(0.9, 1.5, 0.08)
    field = ref.GaussianProcess(P["bases"]["gp"])
    w = rng.standard_normal(field.size) if name == "prior_draw" else np.array(P["smooth_weights"])
    a = field.natural(w)

    return lambda s: field.curve(np.repeat(a, len(s), axis=0), s)


def concentrations(eta, curve, doses, at):
    """The truth's at effects `eta` `(n, 2)`."""
    eta = np.atleast_2d(eta)
    return ref.solve(np.full(len(eta), MODEL["KA"]), MODEL["KREF"] * np.exp(eta[:, 0]),
                     MODEL["V"] * np.exp(eta[:, 1]), curve, doses, at)


def data_set(tier, scenario, r, design=None):
    s = P["scenarios"][scenario]
    design = P["designs"][design or s["design"]]
    rng = np.random.default_rng([P["issue"], BASE[tier], list(P["scenarios"]).index(scenario), r])
    curve = truth_curve(s["truth"], rng)
    subjects = []
    for i in range(design["subjects"]):
        doses = [[0, design["doses"][i % len(design["doses"])]]]
        c, _ = concentrations(rng.standard_normal(2) * MODEL["omega"], curve, doses, design["times"])
        subjects.append({"doses": doses, "times": design["times"],
                         "y": c[0] + MODEL["sigma"] * rng.standard_normal(len(design["times"]))})
    new = {}
    at = P["designs"]["rich"]["times"]
    for name, doses in P["regimens"].items():
        c, _ = concentrations(rng.standard_normal((P["new_subjects"], 2)) * MODEL["omega"], curve, doses, at)
        new[name] = c + MODEL["sigma"] * rng.standard_normal(c.shape)
    return curve, subjects, new


# ------------------------------------------------------------------------------------------------
# Fits


def request(spec, **changes):
    size = ref.basis(spec).size
    if spec["basis"] == "finite_feature_gp":
        prior = {"kind": "finite_feature_gp"} | {k: v for k, v in spec.items() if k != "basis"}
    else:
        prior = {"kind": "independent", "sd": spec["sd"]}
    return P["request"] | {"coefficients": [f"W{i}" for i in range(size)], "prior": prior, "structured": True,
                           "update": "natural", "estimate_population": True, "draws": 2 * (size + 2),
                           "field_start": spec.get("start")} | changes


def task(arm, subjects, evidence=False):
    base = {"name": arm, "events": events(subjects), "threads": 1}
    if arm in ("linear", "mechanism"):
        return base | {"package": package(arm), "request": None}
    held = arm.endswith("_held")
    kind = arm.removesuffix("_held")
    spec = P["bases"]["gp" if kind == "mean_field" else kind]
    changes = {"structured": kind != "mean_field", "estimate_population": not held}
    changes |= P["arm_requests"].get(arm, {})
    if evidence:
        changes |= {"evidence_draws": P["studies"]["evidence"]["draws"],
                    "evidence_effect_draws": P["studies"]["evidence"]["effect_draws"]}
    solver = P["solver"] | ({"ode_gradient": "forward"} if kind == "spline" else {})
    out = base | solver | {"package": package("field", spec, at_truth=held), "request": request(spec, **changes)}
    if kind == "gp":
        out["geometry"] = P["geometry"]
    return out


def run_program(tasks, where, limit):
    """The program's result of each task, one run each under the limit, so a slow fit fails alone.
    A result is kept by a digest of the program and the task: a change of the scoring refits nothing."""
    out = []
    for task in tasks:
        text = PROGRAM_DIGEST + json.dumps(task, sort_keys=True)
        kept = ROOT / "target/gp_flow_geometry/fits" / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.json"
        if not kept.exists():
            (found,) = run_fits([task], where, limit)
            if found["seconds"] is None:
                out.append(found)
                continue
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(json.dumps(found).encode())
        out.append(json.loads(kept.read_text()))
    return out


def run_fits(tasks, where, limit):
    where.mkdir(parents=True, exist_ok=True)
    asked, made = where / "tasks.json", where / "results.json"
    asked.write_bytes(json.dumps(tasks).encode())
    made.unlink(missing_ok=True)
    try:
        done = subprocess.run([str(PROGRAM), str(asked), str(made)], capture_output=True, text=True, timeout=limit, check=False)
        reason = done.stderr[-300:]
    except subprocess.TimeoutExpired:
        reason = f"over {limit} s"
    if made.exists():
        return json.loads(made.read_text())
    return [{"name": t["name"], "failure": reason, "seconds": None} for t in tasks]


# ------------------------------------------------------------------------------------------------
# Scores


def estimates(model):
    values = {p["id"]: p["value"] for p in model["parameters"]}
    covariance = model["random_effects"][0]["covariance"]
    return {"KA": values["KA"], "KREF": values["KREF"], "V": values["V"], "sigma": values["SIGMA_ADD"],
            "KM": values.get("KM"), "omega": [math.sqrt(covariance[0][0]), math.sqrt(covariance[1][1])],
            "omega_factor": np.linalg.cholesky(np.array(covariance)).tolist()}


def quantities(curves, psi, n):
    """`{name: (n, k)}` of draws: the correction, the log rate, and the typical subject's exposures."""
    points = np.array(P["field_points"])
    r = curves(np.broadcast_to(points, (n, len(points))))
    out = {"field": r, "log_rate": r + math.log(psi["KREF"])}
    if psi.get("KM"):
        out["log_rate"] = math.log(psi["KREF"]) - np.log1p(np.broadcast_to(points, (n, len(points))) * ref.CREF
                                                          / psi["KM"])
    areas, troughs = [], []
    for doses in P["regimens"].values():
        c, a = ref.solve(np.full(n, psi["KA"]), np.full(n, psi["KREF"]), np.full(n, psi["V"]), curves, doses,
                         [P["trough"], P["horizon"]])
        areas.append(a[:, 1])
        troughs.append(c[:, 0])
    return out | {"auc": np.stack(areas, 1), "trough": np.stack(troughs, 1)}


def intervals(found, truth, weight=None):
    n = len(next(iter(found.values())))
    weight = np.full(n, 1 / n) if weight is None else weight
    out = {}
    for name, v in found.items():
        low, mid, high = ref.weighted_quantile(v, weight, [0.05, 0.5, 0.95])
        mean = weight @ v
        out[name] = {"low": low.tolist(), "median": mid.tolist(), "high": high.tolist(),
                     "sd": np.sqrt(weight @ (v - mean) ** 2).tolist(), "truth": truth[name][0].tolist(),
                     "covered": ((low <= truth[name][0]) & (truth[name][0] <= high)).tolist()}
    return out


def curves_of(arm, field, w, psi):
    if arm == "linear":
        return lambda s: 0.0 * np.asarray(s)
    if arm == "mechanism":
        return ref.saturable(psi["KM"])
    a = field.natural(w)
    return lambda s: field.curve(a, s)


def predictive(curves, psi, n, new, rng):
    """`{regimen: mean over records of ln p(y | fit)}`, the field and the effects averaged over."""
    at, out = P["designs"]["rich"]["times"], {}
    eta = rng.standard_normal((n, 2)) @ np.array(psi["omega_factor"]).T
    for name, doses in P["regimens"].items():
        c, _ = ref.solve(np.full(n, psi["KA"]), psi["KREF"] * np.exp(eta[:, 0]), psi["V"] * np.exp(eta[:, 1]),
                         curves, doses, at)
        log = -0.5 * ((new[name][:, None, :] - c[None]) / psi["sigma"]) ** 2
        out[name] = float(np.mean(ref.log_mean_exp(log, axis=1))
                          - math.log(psi["sigma"] * math.sqrt(2 * math.pi)))
    return out


def score(arm, result, curve, subjects, new, seed):
    out = {"seconds": result["seconds"]}
    if result.get("failure"):
        return out | {"status": "failed", "reason": result["failure"]}
    rng = np.random.default_rng(seed)
    n = P["predictive_draws"]
    truth = quantities(curve, {k: MODEL[k] for k in ("KA", "KREF", "V")}, 1)
    if fit := result.get("laplace"):
        psi = estimates(fit["model"])
        curves = curves_of(arm, None, None, psi)
        out |= {"objective": "LaplaceContinuous", "converged": fit["converged"], "evaluations": None}
        out["points"] = {k: v[0].tolist() for k, v in quantities(curves, psi, 1).items()}
    else:
        fit = result["fit"]
        psi = estimates(fit["model"])
        spec = P["bases"][{"mean_field": "gp"}.get(k := arm.removesuffix("_held"), k)]
        field = ref.basis(spec)
        mean, lower = ref.factor(fit["posterior"]["global"], field.size)
        w = mean + rng.standard_normal((n, field.size)) @ lower.T
        curves = curves_of(arm, field, w, psi)
        plug = curves_of(arm, field, np.repeat(mean[None], n, axis=0), psi)
        out |= {k: fit[k] for k in ("objective", "estimator", "bound", "field_divergence", "effects_divergence",
                                    "converged", "evaluations", "failed_trials", "evidence", "fresh")}
        out["intervals"] = intervals(quantities(curves, psi, n), truth)
        out["plug_in"] = predictive(plug, psi, n, new, np.random.default_rng(seed + 1))
        # The program's records against this module's solver, at the same point.
        worst = 0.0
        a = field.natural(mean)
        for own, subject, theirs in zip(fit["posterior"]["subjects"], subjects, result["predictions"]):
            eta = np.array(psi["omega_factor"]) @ own["local"][:2]
            c, _ = ref.solve(np.array([psi["KA"]]), np.array([psi["KREF"] * math.exp(eta[0])]),
                             np.array([psi["V"] * math.exp(eta[1])]),
                             lambda s: field.curve(a, s), subject["doses"], subject["times"])
            worst = max(worst, float(np.max(np.abs(c[0] - theirs))))
        out["prediction_difference_in_residual_sd"] = worst / psi["sigma"]
        if result.get("geometry"):
            out["geometry"] = result["geometry"]
    return out | {"status": "ok", "psi": psi, "heldout": predictive(curves, psi, n, new, np.random.default_rng(seed + 1))}


# ------------------------------------------------------------------------------------------------
# Pieces


def arms_of(tier, scenario, r):
    """The arms of data set `r`: a costly one is run in the first few alone, as the protocol says."""
    s = P["scenarios"][scenario]
    few = {} if tier == "smoke" else s.get("first", {})
    share = P["pilot"]["replicates"] / P["full"]["core_replicates"] if tier == "pilot" else 1
    return [a for a in s["arms"] if a not in few or r < math.ceil(few[a] * share)]


def replicate(tier, scenario, r, limit, where):
    curve, subjects, new = data_set(tier, scenario, r)
    names = arms_of(tier, scenario, r)
    count = P["smoke"]["studies"] if tier == "smoke" else P["studies"]["evidence"]["replicates"]
    evidence = scenario == "saturable" and r < count
    tasks = [task(arm, subjects, evidence) for arm in names]
    results = run_program(tasks, where, limit)
    arms = {}
    for arm, found in zip(names, results):
        arms[arm] = score(arm, found, curve, subjects, new, 1000 * r + 7)
    out = {"scenario": scenario, "replicate": r, "arms": arms}
    study = P["studies"]["reference"]
    many = P["smoke"]["studies"] if tier == "smoke" else study["replicates"]
    held = results[names.index("gp_held")] if "gp_held" in names else {}
    if scenario in study["scenarios"] and r < many and held.get("fit"):
        psi = {k: MODEL[k] for k in ("KA", "KREF", "V", "omega", "sigma")}
        field = ref.basis(P["bases"]["gp"])
        rng = np.random.default_rng([P["issue"], 99, r])
        found = ref.reference_posterior(field, subjects, psi, held["fit"]["posterior"], rng,
                                        study["draws"], study["inner"])
        a = field.natural(found["w"])
        got = quantities(lambda s: field.curve(a, s), psi, len(a))
        truth = quantities(curve, psi, 1)
        out["reference"] = {"ess": found["ess"], "intervals": intervals(got, truth, found["weight"])}
    return out


def updates(tier, r, limit, where):
    """Natural steps and L-BFGS on one bound: evaluations to come within the gap of the better end."""
    study = P["studies"]["updates"]
    _, subjects, _ = data_set(tier, study["scenario"], r)
    spec = P["bases"]["gp"]
    tasks = [P["solver"] | {"name": update, "events": events(subjects), "threads": 1, "package": package("field", spec, True),
              "request": request(spec, update=update, estimate_population=False, posterior_iterations=study["iterations"],
                                 posterior_tolerance=1e-4)} for update in ("natural", "ordinary")]
    results = run_program(tasks, where, limit)
    if any(x.get("failure") for x in results):
        return {"replicate": r, "status": "failed", "reason": [x.get("failure") for x in results]}
    best = min(x["fit"]["bound"] for x in results)
    out = {"replicate": r, "status": "ok"}
    for x in results:
        steps = x["fit"]["steps"]
        near = next((s["evaluations"] for s in steps if s["bound"] <= best + study["gap"]), None)
        out[x["name"]] = {"evaluations_to_gap": near, "evaluations": x["fit"]["evaluations"],
                          "seconds": x["seconds"], "bound": x["fit"]["bound"], "stop": x["fit"]["stop"]}
    return out


def scaling(tier, m, design, limit, where):
    _, subjects, _ = data_set(tier, "saturable", 0, design)
    spec = P["bases"]["gp"] | {"inducing": [3 * i / (m - 1) for i in range(m)]}
    (found,) = run_program([P["solver"] | {"name": f"{m}-{design}", "events": events(subjects), "threads": 1,
                             "package": package("field", spec, True),
                             "request": request(spec, estimate_population=False)}], where, limit)
    out = {"features": m, "design": design, "subjects": len(subjects),
           "records": sum(len(s["times"]) for s in subjects), "draws": 2 * (m + 2)}
    if found.get("failure"):
        return out | {"status": "failed", "reason": found["failure"]}
    fit = found["fit"]
    return out | {"status": "ok", "seconds": found["seconds"], "evaluations": fit["evaluations"],
                  "bound": fit["bound"], "stop": fit["stop"]}


def piece(kind, tier, args, limit, folder):
    key = "-".join([kind, *map(str, args)])
    path = folder / f"{key}.json"
    if path.exists():
        return key, json.loads(path.read_text())
    found = {"replicate": replicate, "updates": updates, "scaling": scaling}[kind](
        tier, *args, limit, folder / "work" / key)
    path.write_bytes(json.dumps(found).encode())
    return key, found


def plan(tier):
    smoke, full = tier == "smoke", tier == "full"
    few = P["smoke"]["studies"]
    out = [("scaling", tuple(c)) for c in sorted(P["studies"]["scaling"], reverse=True,
                                                 key=lambda c: c[0] * P["designs"][c[1]]["subjects"])]
    if smoke:
        out = out[-1:]
    if tier == "pilot":
        out = []
    for scenario, s in P["scenarios"].items():
        n = P["smoke"]["replicates"] if smoke else (
            P["full"]["core_replicates"] if s["core"] else P["full"]["replicates"]) if full else (
            P["pilot"]["replicates"] if s["core"] else 0)
        out += [("replicate", (scenario, r)) for r in range(n)]
    out += [("updates", (r,)) for r in range(few if smoke else P["studies"]["updates"]["replicates"] if full else 0)]
    return out


# ------------------------------------------------------------------------------------------------
# Summary


def wilson(hits, n, z=1.959964):
    if n == 0:
        return None
    p, d = hits / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [(p + z * z / (2 * n)) / d - half, (p + z * z / (2 * n)) / d + half]


def paired(gains):
    """The mean of paired gains with its bootstrap interval, data sets the unit."""
    g = np.asarray(gains, float)
    if len(g) < 2:
        return {"n": len(g), "mean": float(g.mean()) if len(g) else None, "interval": None}
    pick = np.random.default_rng(P["issue"]).integers(0, len(g), (4000, len(g)))
    return {"n": len(g), "mean": float(g.mean()),
            "interval": np.quantile(g[pick].mean(1), [0.025, 0.975]).tolist()}


def status(row, arm):
    return row["arms"].get(arm, {}).get("status")


TRAINED = ("single_100", "single_300", "repeated_200")


def summarize(pieces):
    rows = [p for k, p in pieces.items() if k.startswith("replicate")]
    out = {"scenarios": {}}
    for scenario, s in P["scenarios"].items():
        own = [r for r in rows if r["scenario"] == scenario]
        if not own:
            continue
        table = {}
        for arm in s["arms"]:
            all_ = [r["arms"][arm] for r in own if arm in r["arms"]]
            ok = [a for a in all_ if a["status"] == "ok"]
            entry = {"attempted": len(all_), "failed": len(all_) - len(ok),
                     "converged": sum(a["converged"] for a in ok),
                     "reasons": sorted({a["reason"][:160] for a in all_ if a["status"] != "ok"})}
            if ok:
                entry["median_seconds"] = float(np.median([a["seconds"] for a in ok]))
                entry["heldout"] = {g: float(np.mean([a["heldout"][g] for a in ok])) for g in P["regimens"]}
                entry["bias_percent"] = {
                    k: 100 * (float(np.mean([a["psi"][k] for a in ok])) / MODEL[k] - 1)
                    for k in ("KA", "KREF", "V", "sigma")} | {
                    f"omega_{n}": 100 * (float(np.mean([a["psi"]["omega"][i] for a in ok])) / MODEL["omega"][i] - 1)
                    for i, n in enumerate(("k", "v"))}
            if ok and "intervals" in ok[0]:
                entry["plug_in"] = {g: float(np.mean([a["plug_in"][g] for a in ok])) for g in P["regimens"]}
                entry["largest_prediction_difference"] = max(a["prediction_difference_in_residual_sd"] for a in ok)
                entry["coverage"] = {}
                for q in ok[0]["intervals"]:
                    hit = np.array([a["intervals"][q]["covered"] for a in ok])
                    k = hit.shape[1]
                    entry["coverage"][q] = {
                        "of_all": float(hit.sum() / (k * len(all_))), "of_successes": float(hit.mean()),
                        "by_component": [{"hits": int(h), "share": int(h) / len(all_), "wilson": wilson(int(h), len(all_))}
                                         for h in hit.sum(0)]}
            if ok and "geometry" in ok[0]:
                spectra = [a["geometry"]["first_order_marginal"] for a in ok if a["geometry"]["first_order_marginal"]]
                floor = P["margins"]["informed"]
                entry["informed_directions"] = {
                    "adjusted": [sum(v > floor for v in g["adjusted"]) for g in spectra],
                    "unadjusted": [sum(v > floor for v in g["unadjusted"]) for g in spectra],
                    "undefined": len(ok) - len(spectra)}
                if spectra:
                    entry["median_spectrum"] = {
                        k: np.median([sorted(g[k], reverse=True) for g in spectra], axis=0).tolist()
                        for k in ("adjusted", "unadjusted")}
            table[arm] = entry
        both = lambda a, b, groups: paired([
            np.mean([r["arms"][a]["heldout"][g] - r["arms"][b]["heldout"][g] for g in groups])
            for r in own if status(r, a) == status(r, b) == "ok"])
        pairs = [("gp", b) for b in s["arms"] if b != "gp"] if "gp" in s["arms"] else []
        pairs += [(a, "linear") for a in ("spline", "network", "mechanism") if a in s["arms"]]
        out["scenarios"][scenario] = {"arms": table, "gains": {
            f"{a} over {b}": {"trained": both(a, b, TRAINED), "extrapolated": both(a, b, ("single_600",))}
            for a, b in pairs}, "plug_in_gain": {a: paired([
                np.mean([r["arms"][a]["heldout"][g] - r["arms"][a]["plug_in"][g] for g in TRAINED])
                for r in own if status(r, a) == "ok"]) for a in ("gp", "spline", "network") if a in s["arms"]}}
    reference = [r for r in rows if "reference" in r]
    if reference:
        usable = [r for r in reference if r["reference"]["ess"] >= P["studies"]["reference"]["minimum_ess"]]
        entry = {"attempted": len(reference), "usable": len(usable),
                 "ess": sorted(round(r["reference"]["ess"], 1) for r in reference), "quantities": {}}
        for q in ("field", "auc", "trough") if usable else ():
            exact = np.array([r["reference"]["intervals"][q]["sd"] for r in usable])
            entry["quantities"][q] = {"reference_coverage": float(np.mean(
                [r["reference"]["intervals"][q]["covered"] for r in usable]))} | {
                arm: {"coverage": float(np.mean([r["arms"][arm]["intervals"][q]["covered"] for r in usable])),
                      "median_sd_ratio": float(np.median(
                          np.array([r["arms"][arm]["intervals"][q]["sd"] for r in usable]) / exact))}
                for arm in ("gp_held", "mean_field_held")
                if all(status(r, arm) == "ok" for r in usable)}
        out["reference"] = entry
    evidence = [r for r in rows if any((a.get("evidence") or {}).get("negative_log_evidence") is not None
                                       for a in r["arms"].values())]
    if evidence:
        out["evidence"] = [{"replicate": r["replicate"]} | {
            arm: {"bound": a["bound"], **{k: a["evidence"][k] for k in (
                "negative_log_evidence", "standard_error", "effective_sample_size", "failed_solves")}}
            for arm, a in r["arms"].items() if a.get("evidence")} for r in sorted(evidence, key=lambda r: r["replicate"])]
    steps = [p for k, p in pieces.items() if k.startswith("updates")]
    if steps:
        ok = [s for s in steps if s["status"] == "ok"]
        reach = {u: [s[u]["evaluations_to_gap"] for s in ok] for u in ("natural", "ordinary")}
        # A search that never came within the gap counts all it used: the saving is then at least this.
        used = {u: [s[u]["evaluations"] if v is None else v for s, v in zip(ok, reach[u])] for u in reach}
        median = {u: float(np.median(used[u])) if ok else None for u in reach}
        out["updates"] = {"attempted": len(steps), "failed": len(steps) - len(ok), "evaluations_to_gap": reach,
                          "never": {u: sum(v is None for v in reach[u]) for u in reach},
                          "median": median,
                          "saving": (1 - median["natural"] / median["ordinary"]) if ok and median["ordinary"] else None}
    out["scaling"] = [p for k, p in pieces.items() if k.startswith("scaling")]
    return out


def decide(summary):
    s, margins, checks = summary["scenarios"], P["margins"], {}
    worst = max(a["largest_prediction_difference"] for x in s.values() for a in x["arms"].values()
                if "largest_prediction_difference" in a)
    checks["numerics"] = {"value": worst, "margin": margins["numerics"]["prediction_in_residual_sd"],
                          "met": worst < margins["numerics"]["prediction_in_residual_sd"]}
    if "prior_draw" in s:
        shares = {q: s["prior_draw"]["arms"]["gp_held"]["coverage"][q]["of_all"] for q in ("field", "auc", "trough")}
        checks["coverage"] = {"value": shares, "margin": 0.9 - margins["coverage_degradation"],
                              "met": min(shares.values()) >= 0.9 - margins["coverage_degradation"]}
    if "zero" in s:
        gain = s["zero"]["gains"]["gp over linear"]["trained"]
        checks["zero_loss"] = {"value": gain, "margin": -margins["zero_loss_per_record"],
                               "met": gain["mean"] is not None and gain["mean"] >= -margins["zero_loss_per_record"]}
    if "sparse" in s and "saturable" in s:
        flagged = {}
        for name in ("sparse", "saturable"):
            found = s[name]["arms"]["gp"]["informed_directions"]["adjusted"]
            flagged[name] = float(np.mean([v < 2 for v in found])) if found else None
        checks["identifiability"] = {"value": flagged, "margin": 0.5,
                                     "met": None not in flagged.values() and flagged["sparse"] > 0.5 >= flagged["saturable"]}
    if "saturable" in s:
        gain = s["saturable"]["gains"]["gp over linear"]["trained"]
        checks["predictive_gain"] = {"value": gain, "margin": 0,
                                     "met": bool(gain["interval"]) and gain["interval"][0] > 0}
    if "updates" in summary:
        saving = summary["updates"]["saving"]
        checks["natural_saving"] = {"value": saving, "margin": margins["natural_saving"],
                                    "met": saving is not None and saving >= margins["natural_saving"]}
    needed = [checks.get(k, {}).get("met", False) for k in ("numerics", "coverage", "zero_loss", "identifiability")]
    either = checks.get("predictive_gain", {}).get("met") or checks.get("natural_saving", {}).get("met")
    specific = {n: s[n]["gains"]["gp over spline"]["trained"] for n in ("saturable", "outside") if n in s}
    return {"checks": checks, "decision": "go" if all(needed) and either else "no_go",
            "process_specific": {"value": specific,
                                 "met": any(bool(g["interval"]) and g["interval"][0] > 0 for g in specific.values())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_mode_argument(parser)
    parser.add_argument("--pilot", action="store_true", help="the pilot's own data sets, into reports/pilot.json")
    parser.add_argument("--workers", type=int, default=4, help="fits at once, each on one thread")
    args = parser.parse_args()
    tier = "pilot" if args.pilot else args.mode
    if args.pilot and args.mode == "smoke":
        parser.error("the pilot is not the smoke tier's")
    if tier == "full" and P["status"] != "frozen":
        parser.error("the protocol is not frozen")
    begun = time.time()
    stamped = {}
    stamped = evidence_provenance.provenance(ROOT)  # of the tree the run started on
    key = hashlib.sha256(b"".join(p.read_bytes() for p in (
        PROGRAM, STUDY / "protocol.json", Path(__file__), Path(ref.__file__)))).hexdigest()[:16]
    folder = ROOT / "target/gp_flow_geometry" / tier / key
    folder.mkdir(parents=True, exist_ok=True)
    pieces, jobs = {}, plan(tier)
    stop_at = begun + P["full"]["study_limit_hours"] * 3600
    with ProcessPoolExecutor(args.workers) as pool:
        asked = {pool.submit(piece, kind, tier, a, P["full"]["limit_seconds"], folder): (kind, a) for kind, a in jobs}
        for done, future in enumerate(as_completed(asked), 1):
            name, found = future.result()
            pieces[name] = found
            failed = [a for a, v in found.get("arms", {}).items() if v["status"] != "ok"]
            print(f"{time.time() - begun:7.0f} s  {done}/{len(jobs)}  {name}  {'failed: ' + ', '.join(failed) if failed else ''}",
                  flush=True)
            if time.time() > stop_at:
                pool.shutdown(cancel_futures=True)
                raise SystemExit("over the study's time limit; the finished pieces are kept")
    pieces = {k: pieces[k] for k in sorted(pieces)}
    summary = summarize(pieces)
    example = next(p for k, p in pieces.items() if k.startswith("replicate-saturable-0"))
    report = {"schema": "mantra.gp-flow-geometry/v1", "issue": P["issue"], "tier": tier,
              "protocol_sha256": hashlib.sha256((STUDY / "protocol.json").read_bytes()).hexdigest(),
              "summary": summary, "decision": decide(summary), "example": example, **stamped}
    if tier == "pilot":  # it has no sparse design and no update study, so the rule cannot be read
        report["decision"]["decision"] = "not_judged"
    if tier != "smoke":
        report["wall_hours"] = round((time.time() - begun) / 3600, 2)
        report["replicates"] = [compact(p) for k, p in pieces.items() if k.startswith("replicate")]
    path = STUDY / "reports/pilot.json" if tier == "pilot" else report_path(STUDY / "reports", "study", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1, allow_nan=False) + "\n").encode())
    print(path, json.dumps(report["decision"], indent=1))


def compact(p):
    """A data set's row of the report: each arm's status, score and parameters."""
    keep = ("status", "reason", "converged", "bound", "psi", "heldout", "plug_in", "evaluations", "seconds")
    return {"scenario": p["scenario"], "replicate": p["replicate"],
            "arms": {a: {k: v[k] for k in keep if k in v} for a, v in p["arms"].items()}}


if __name__ == "__main__":
    main()
