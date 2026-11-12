#!/usr/bin/env python3
"""Recovery through decisions read from the trajectory (issue #326).

Two models whose generated events depend on the state, fitted by `mantra fit` (the default `rtr`
under `LaplaceContinuous`) from a perturbed start on populations simulated here from closed forms
with NumPy (no MANTRA code):

- `threshold`: `dA/dt = -k A` (`k = K exp(ETA_K)`), 100 mg at 0, and a 60 mg rescue the first
  time `A` falls to the subject's level `LEV exp(ETA_L)` (`lifecycle: once`), at
  `ln(100 / L) / k`, located inside the solve.
- `guard`: the monitored regimen of `tests/model_events_guards.rs` with one random effect: 10 mg
  every 12 h at `10 (1 - 0.25 count)` with bioavailability `1 - hold`, visits at 24, 60 and 96 h
  that lift a hold from the previous visit and step the dose down, then hold the next doses where
  the predicted amount is above 4.25 mg. Each subject's regimen is decided on its own trajectory.

A decision is piecewise constant in the parameters, and where one changes the objective jumps: a
rescue that moves across an observation time moves that observation's prediction by 60 mg, and a
hold that flips changes every later dose. The designs keep the decisions away from both: no
observation falls between 2.5 h and 12 h, where the subjects' crossings are, and the guard's
decisions are the same for every `k` from 0.031 to 0.08 (at least 47% from the limit over
`0.05 exp(+-0.2)`). The `--mode full` grazing study shows what a fit meets where they are not.

Each fit's result says how far its decisions at the estimates and modes are from the refusal bands
(`model_events.min_transversality`, `min_guard_margin`). The study fails if a fit did not converge,
an estimate lies more than its stated number of standard errors from the truth, or a decision sits
in a refusal band.

`--mode smoke` (every commit, `just validation`) fits one replicate of each and writes the smoke
files; `--mode full` (on demand, `just on-demand model-events-decision-recovery`) fits eight.
`--check` writes nothing: it fails if the page is not what the report renders to.

Usage: model_events_decision_recovery.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import collections
import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import (  # noqa: E402
    add_mode_argument,
    check_readme_blocks,
    report_path,
    splice_readme_blocks,
)
from render_parallel_readmes import table  # noqa: E402

LAYER = Path("validation/model_events")
RESCUE = LAYER / "fixtures" / "rescue.model.json"
FIXTURES = {"threshold": LAYER / "fixtures" / "threshold_recovery_start.model.json",
            "guard": LAYER / "fixtures" / "guard_recovery_start.model.json"}
STEM = "decision_recovery"
TITLE = "Model-triggered events: recovery through decisions read from the trajectory"
FULL_RECIPE = "model-events-decision-recovery"

SEED = 326
SUBJECTS = 40
REPLICATES = {"smoke": 1, "full": 8}
Z_BOUND = 3.0
REFUSAL_BAND = 1e-6

THRESHOLD_TIMES = [0.5, 1.0, 1.5, 2.0, 2.5, 12.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
THRESHOLD_TRUTH = {"K": 0.3, "LEV": 20.0, "SIGMA_PROP": 0.1, "omega_ETA_K": 0.04,
                   "omega_ETA_L": 0.01}
THRESHOLD_START = {"K": 0.26, "LEV": 17.0, "SIGMA_PROP": 0.15, "omega_ETA_K": 0.08,
                   "omega_ETA_L": 0.03}

GUARD_DOSES = [12.0 * i for i in range(12)]
GUARD_VISITS = [24.0, 60.0, 96.0]
GUARD_TIMES = [6.0 + 12.0 * i for i in range(12)]
GUARD_TRUTH = {"K": 0.05, "SIGMA_PROP": 0.1, "omega_ETA_K": 0.01}
GUARD_START = {"K": 0.04, "SIGMA_PROP": 0.15, "omega_ETA_K": 0.03}
DOSE, STEP, LIMIT = 10.0, 0.25, 4.25


def threshold_amount(t, k, level):
    """`A(t)` with a 60 mg rescue the first time it falls to `level`."""
    crossing = math.log(100.0 / level) / k
    rescue = 60.0 * math.exp(-k * (t - crossing)) if t >= crossing else 0.0
    return 100.0 * math.exp(-k * t) + rescue


def guard_amounts(k, times):
    """The regimen decided on the subject's own predicted amounts, at `times`."""
    given, hold, count = [], 0.0, 0.0
    instants = sorted([(t, 0) for t in GUARD_VISITS] + [(t, 1) for t in GUARD_DOSES])

    def amount(t):
        return sum(a * math.exp(-k * (t - s)) for s, a in given if s <= t)

    for t, kind in instants:
        if kind == 0:
            a = amount(t)
            if hold == 1.0:
                hold, count = 0.0, count + 1.0
            if hold == 0.0 and a > LIMIT:
                hold = 1.0
        else:
            given.append((t, DOSE * (1.0 - STEP * count) * (1.0 - hold)))
    return [amount(t) for t in times]


def simulate(scenario, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    records = []

    def push(record):
        record["source_row"] = len(records)
        records.append(record)

    for subject in range(1, SUBJECTS + 1):
        sid = str(subject)
        if scenario == "threshold":
            truth = THRESHOLD_TRUTH
            k = truth["K"] * math.exp(rng.normal(0.0, math.sqrt(truth["omega_ETA_K"])))
            level = truth["LEV"] * math.exp(rng.normal(0.0, math.sqrt(truth["omega_ETA_L"])))
            push({"subject": sid, "time": 0.0, "order": 0, "kind": "dose",
                  "administration": "iv", "amount": 100.0})
            predictions = [threshold_amount(t, k, level) for t in THRESHOLD_TIMES]
            times = THRESHOLD_TIMES
        else:
            truth = GUARD_TRUTH
            k = truth["K"] * math.exp(rng.normal(0.0, math.sqrt(truth["omega_ETA_K"])))
            for t in GUARD_VISITS:
                push({"subject": sid, "time": t, "order": 0, "kind": "series_event",
                      "series": "VISIT"})
            for t in GUARD_DOSES:
                push({"subject": sid, "time": t, "order": 1, "kind": "dose",
                      "administration": "iv"})
            predictions = guard_amounts(k, GUARD_TIMES)
            times = GUARD_TIMES
        for t, f in zip(times, predictions):
            value = f * (1.0 + truth["SIGMA_PROP"] * rng.normal())
            push({"subject": sid, "time": t, "order": 2, "kind": "observation",
                  "value": round(value, 10)})
    document = {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                "records": records}
    if scenario == "guard":
        document["series"] = [{"id": "VISIT", "value": {"type": "marker"},
                               "missingness": {"policy": "forbidden"}}]
    return document


def constant(v):
    return {"op": "constant", "value": v}


def register(r):
    return {"op": "register", "id": r}


def lognormal(i, pop, effect, unit):
    return {"id": i, "unit": {"symbol": unit},
            "expression": {"op": "multiply", "args": [{"op": "fixed", "id": pop},
                                                       {"op": "exp", "arg": {"op": "random_effect",
                                                                            "id": effect}}]}}


def starting_model(root, scenario):
    model = json.loads((root / RESCUE).read_text())
    science = model["scientific_model"]
    science["id"] = f"model-events-{scenario}-recovery-start"
    k_i = science["individual_parameters"][0]
    if scenario == "threshold":
        start = THRESHOLD_START
        science["parameters"] = [
            {"id": "K", "value": start["K"], "unit": {"symbol": "1/h"}, "domain": "positive",
             "role": "structural"},
            {"id": "LEV", "value": start["LEV"], "unit": {"symbol": "mg"}, "domain": "positive",
             "role": "structural"},
            {"id": "SIGMA_PROP", "value": start["SIGMA_PROP"], "unit": {"symbol": "1"},
             "domain": "nonnegative", "role": "residual"}]
        science["random_effects"] = [{"id": "IIV", "effects": ["ETA_K", "ETA_L"],
                                      "covariance": [[start["omega_ETA_K"], 0.0],
                                                     [0.0, start["omega_ETA_L"]]]}]
        science["individual_parameters"] = [k_i, lognormal("LEV_i", "LEV", "ETA_L", "mg")]
        science["model_events"] = [{
            "id": "rescue",
            "lifecycle": "once",
            "trigger": {"kind": "threshold", "expression": {"op": "state", "id": "A"},
                        "threshold": {"source": "individual", "id": "LEV_i"},
                        "direction": "falling"},
            "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": "iv",
                                   "amount": {"source": "literal", "value": 60.0}}}]}]
    else:
        start = GUARD_START
        science["parameters"] = [
            {"id": "K", "value": start["K"], "unit": {"symbol": "1/h"}, "domain": "positive",
             "role": "structural"},
            {"id": "SIGMA_PROP", "value": start["SIGMA_PROP"], "unit": {"symbol": "1"},
             "domain": "nonnegative", "role": "residual"}]
        science["random_effects"] = [{"id": "IIV", "effects": ["ETA_K"],
                                      "covariance": [[start["omega_ETA_K"]]]}]
        science["model_event_registers"] = [{"id": "hold", "initial": 0.0},
                                             {"id": "count", "initial": 0.0}]
        science["individual_parameters"] = [
            k_i,
            {"id": "DOSE_i", "unit": {"symbol": "mg"},
             "expression": {"op": "multiply", "args": [
                 constant(DOSE), {"op": "subtract", "left": constant(1.0),
                                  "right": {"op": "multiply",
                                            "args": [constant(STEP), register("count")]}}]}},
            {"id": "GIVEN_i", "unit": {"symbol": "1"},
             "expression": {"op": "subtract", "left": constant(1.0), "right": register("hold")}}]
        science["dose_values"] = {"amount": {"source": "individual", "id": "DOSE_i"},
                                  "bioavailability": {"source": "individual", "id": "GIVEN_i"}}
        visit = {"kind": "record", "anchor": {"kind": "marker", "series": "VISIT"},
                 "select": "each"}

        def set_event(r, value):
            return {"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "set", "register": r, "value": value}}

        science["model_events"] = [
            {"id": "resume", "priority": 0, "trigger": visit,
             "guard": {"any": [{"all": [{"cmp": "eq", "lhs": register("hold"),
                                         "rhs": constant(1.0)}]}]},
             "events": [set_event("hold", constant(0.0)),
                        set_event("count", {"op": "add",
                                            "args": [register("count"), constant(1.0)]})]},
            {"id": "hold", "priority": 1, "trigger": visit,
             "guard": {"any": [{"all": [
                 {"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
                  "rhs": constant(LIMIT)},
                 {"cmp": "eq", "lhs": register("hold"), "rhs": constant(0.0)}]}]},
             "events": [set_event("hold", constant(1.0))]}]
    return model


GRAZING_FIXTURE = LAYER / "fixtures" / "grazing.model.json"
GRAZING_TIMES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
GRAZING_DOSE, GRAZING_KA, GRAZING_RESCUE = 100.0, 1.2, 10.0
GRAZING_TRUTH = {"KE": 0.3, "LEV": 60.0, "SIGMA_PROP": 0.1, "omega_ETA_K": 0.04}
GRAZING_START = {"KE": 0.27, "LEV": 57.0, "SIGMA_PROP": 0.15, "omega_ETA_K": 0.08}


def bateman(t, ke):
    ka = GRAZING_KA
    return GRAZING_DOSE * ka / (ka - ke) * (math.exp(-ke * t) - math.exp(-ka * t))


def grazing_amount(t, ke, level):
    """Central amount with a 10 mg IV rescue where it first rises through `level` (if it does)."""
    ka = GRAZING_KA
    tmax = math.log(ka / ke) / (ka - ke)
    amount = bateman(t, ke)
    if bateman(tmax, ke) <= level:
        return amount
    lo, hi = 0.0, tmax
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if bateman(mid, ke) < level else (lo, mid)
    crossing = 0.5 * (lo + hi)
    return amount + (GRAZING_RESCUE * math.exp(-ke * (t - crossing)) if t >= crossing else 0.0)


def grazing_model(root, values):
    model = json.loads((root / LAYER / "fixtures" / "threshold_rising.model.json").read_text())
    science = model["scientific_model"]
    science["id"] = "model-events-grazing"
    science["parameters"] = [
        {"id": "KA", "value": GRAZING_KA, "unit": {"symbol": "1/h"}, "domain": "positive",
         "role": "structural"},
        {"id": "KE", "value": values["KE"], "unit": {"symbol": "1/h"}, "domain": "positive",
         "role": "structural"},
        {"id": "LEV", "value": values["LEV"], "unit": {"symbol": "mg"}, "domain": "positive",
         "role": "structural"},
        {"id": "SIGMA_PROP", "value": values["SIGMA_PROP"], "unit": {"symbol": "1"},
         "domain": "nonnegative", "role": "residual"}]
    science["random_effects"] = [{"id": "IIV", "effects": ["ETA_K"],
                                  "covariance": [[values["omega_ETA_K"]]]}]
    science["individual_parameters"].append(
        {"id": "LEV_i", "unit": {"symbol": "mg"}, "expression": {"op": "fixed", "id": "LEV"}})
    science["model_events"][0]["trigger"]["threshold"] = {"source": "individual", "id": "LEV_i"}
    science["model_events"][0]["events"][0]["action"]["amount"]["value"] = GRAZING_RESCUE
    return model


def grazing_events(subjects, ke_of, noise):
    records = []
    for subject in range(1, subjects + 1):
        sid = str(subject)
        ke = ke_of(subject)
        records.append({"subject": sid, "time": 0.0, "order": 0, "kind": "dose",
                        "administration": "extravascular", "amount": GRAZING_DOSE})
        for t in GRAZING_TIMES:
            value = grazing_amount(t, ke, GRAZING_TRUTH["LEV"]) * (1.0 + noise(subject, t))
            records.append({"subject": sid, "time": t, "order": 1, "kind": "observation",
                            "value": round(value, 10)})
    for row, record in enumerate(records):
        record["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def evaluate_at_level(root, scratch, events, level):
    """The population objective with the threshold at `level`: (objective or None, applied
    events, smallest transversality, refusal text)."""
    values = dict(GRAZING_TRUTH, LEV=level)
    model = scratch / "grazing_profile.model.json"
    model.write_bytes(json.dumps(grazing_model(root, values)).encode())
    output = scratch / "grazing_profile.eval.json"
    output.unlink(missing_ok=True)
    run = subprocess.run([str(root / "target" / "release" / "mantra"), "evaluate-population",
                          str(model), str(events), "--output", str(output)],
                         cwd=root, capture_output=True, text=True)
    if run.returncode != 0:
        lines = [l for l in run.stderr.splitlines() if l.startswith("Error")]
        error = lines[-1] if lines else run.stderr.strip()[-300:]
        return None, None, None, error.split(" (hint:")[0].removeprefix("Error: ")
    result = json.loads(output.read_text())
    summary = result.get("model_events", {})
    return (result["objective"], summary.get("counts", {}).get("applied"),
            summary.get("min_transversality"), None)


def grazing(root, scratch):
    """On demand: the objective through the level where the one subject's peak just reaches the
    threshold, and a fit whose subjects' peaks straddle the threshold."""
    events = scratch / "grazing_one.events.json"
    events.write_bytes(json.dumps(
        grazing_events(1, lambda _s: GRAZING_TRUTH["KE"], lambda _s, _t: 0.0)).encode())
    peak = bateman(math.log(GRAZING_KA / GRAZING_TRUTH["KE"]) / (GRAZING_KA - GRAZING_TRUTH["KE"]),
                   GRAZING_TRUTH["KE"])
    profile = []
    for j in range(41):
        level = GRAZING_TRUTH["LEV"] + (peak + 4.0 - GRAZING_TRUTH["LEV"]) * j / 40
        objective, applied, transversality, refusal = evaluate_at_level(root, scratch, events, level)
        profile.append({"level": level, "objective": objective, "applied": applied,
                        "min_transversality": transversality, "refusal": refusal})
    # The switch: the last level with a crossing and the first without, bisected to rounding.
    crossing = [p for p in profile if p["applied"]]
    beyond = [p for p in profile if p["applied"] == 0]
    lo, hi = crossing[-1]["level"], beyond[0]["level"]
    refusals = []
    sides = {}
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            break
        objective, applied, transversality, refusal = evaluate_at_level(root, scratch, events, mid)
        if refusal is not None:
            refusals.append({"level": mid, "refusal": refusal})
            # A refused level is inside the band; keep bisecting towards the side with a crossing.
            hi = mid
            continue
        if applied:
            lo = mid
            sides["crossing"] = {"level": mid, "objective": objective,
                                 "min_transversality": transversality}
        else:
            hi = mid
            sides["none"] = {"level": mid, "objective": objective}
    # Fits whose subjects' peaks straddle the threshold: LEV near the typical peak.
    import numpy as np

    rng = np.random.default_rng(SEED)
    etas = rng.normal(0.0, math.sqrt(GRAZING_TRUTH["omega_ETA_K"]), SUBJECTS)
    draws = rng.normal(size=(SUBJECTS, len(GRAZING_TIMES)))
    population = scratch / "grazing_population.events.json"
    population.write_bytes(json.dumps(grazing_events(
        SUBJECTS, lambda s: GRAZING_TRUTH["KE"] * math.exp(etas[s - 1]),
        lambda s, t: GRAZING_TRUTH["SIGMA_PROP"] * draws[s - 1][GRAZING_TIMES.index(t)])).encode())
    peaks = [bateman(math.log(GRAZING_KA / k) / (GRAZING_KA - k), k)
             for k in GRAZING_TRUTH["KE"] * np.exp(etas)]
    (root / GRAZING_FIXTURE).write_bytes(
        (json.dumps(grazing_model(root, GRAZING_START), indent=2) + "\n").encode())
    fits = {}
    for label, values in (("start", GRAZING_START), ("truth", GRAZING_TRUTH)):
        model = scratch / f"grazing_{label}.model.json"
        model.write_bytes(json.dumps(grazing_model(root, values)).encode())
        fits[label] = grazing_fit(root, model, population, scratch / f"grazing_{label}.fit.json")
    return {
        "peak_at_truth": peak,
        "profile": profile,
        "switch": {"sides": sides, "refusals": refusals,
                   "jump": (sides["crossing"]["objective"] - sides["none"]["objective"]
                            if "crossing" in sides and "none" in sides else None)},
        "subjects_with_crossing_at_truth": int(sum(p > GRAZING_TRUTH["LEV"] for p in peaks)),
        "fits": fits,
    }


def grazing_fit(root, model, population, output):
    """One fit of the straddling population: its outcome, or the error it stopped with."""
    run = subprocess.run([str(root / "target" / "release" / "mantra"), "fit", str(model),
                          str(population), "--optimizer", "rtr", "--max-iterations", "100",
                          "--output", str(output)], cwd=root, capture_output=True, text=True)
    if run.returncode != 0:
        lines = [l for l in run.stderr.splitlines() if l.startswith("Error")]
        error = lines[-1] if lines else run.stderr.strip()[-300:]
        return {"error": error.split(" (hint:")[0].removeprefix("Error: ")}
    result = json.loads(output.read_text())
    trials = result["iterations"]
    refused = [t for t in trials if t.get("rejection_reason")]
    details = [t["rejection_detail"].split(" (hint:")[0] for t in refused
               if t.get("rejection_detail")]
    event_refusals = [d for d in details if "model event" in d or "threshold" in d]
    found = estimates(result)
    return {
        "converged": bool(result["converged"]),
        "iterations": len(trials),
        "refused_trials": len(refused),
        "refused_by_a_decision": len(event_refusals),
        "decision_refusals": event_refusals[:5],
        "evaluation_errors": details[:5],
        "min_transversality": result.get("model_events", {}).get("min_transversality"),
        "rejection_reasons": dict(sorted(
            collections.Counter(
                t["rejection_reason"] for t in trials if t.get("rejection_reason")).items())),
        "final_gradient_norm": trials[-1]["gradient_norm"],
        "final_radius": trials[-1]["trust_region_radius"],
        "estimates": {name: {"truth": GRAZING_TRUTH[name], "estimate": found[name][0],
                             "sd": found[name][1],
                             "z": (found[name][0] - GRAZING_TRUTH[name]) / found[name][1]}
                      for name in ("KE", "LEV", "SIGMA_PROP")},
    }


def fit(root, model_path, events_path, output):
    subprocess.run([str(root / "target" / "release" / "mantra"), "fit", str(model_path),
                    str(events_path), "--optimizer", "rtr", "--max-iterations", "100",
                    "--output", str(output)],
                   check=True, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(output.read_text())


def estimates(result):
    out = {}
    for entry in result["uncertainty"]["parameter_summaries"]:
        natural = entry["natural"]
        out[entry["descriptor"]["parameter"]] = (natural["estimate"], natural["standard_deviation"])
    return out


def run(root, mode):
    for scenario, path in FIXTURES.items():
        (root / path).write_bytes(
            (json.dumps(starting_model(root, scenario), indent=2) + "\n").encode())
    scenarios = {}
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for scenario, path in FIXTURES.items():
            truth = THRESHOLD_TRUTH if scenario == "threshold" else GUARD_TRUTH
            rows = []
            for index in range(REPLICATES[mode]):
                seed = SEED + index
                events = scratch / f"{scenario}_{index}.json"
                events.write_bytes(json.dumps(simulate(scenario, seed)).encode())
                result = fit(root, root / path, events, scratch / f"fit_{scenario}_{index}.json")
                found = estimates(result)
                summary = result.get("model_events", {})
                row = {"seed": seed, "converged": bool(result["converged"]),
                       "qualified": bool(result["uncertainty"]["qualification"]["qualified"]),
                       "objective": result["objective"],
                       "min_transversality": summary.get("min_transversality"),
                       "min_guard_margin": summary.get("min_guard_margin"),
                       "applied": summary.get("counts", {}).get("applied")}
                for name in [n for n in truth if not n.startswith("omega_")]:
                    estimate, sd = found[name]
                    row[name] = {"estimate": estimate, "sd": sd,
                                 "z": (estimate - truth[name]) / sd,
                                 "relative_error": (estimate - truth[name]) / truth[name]}
                rows.append(row)
            scenarios[scenario] = {"truth": truth, "replicates": rows}
        grazed = grazing(root, scratch) if mode == "full" else None
    report = {"schema": "mantra.validation.model-events-decision-recovery/v1", "mode": mode,
              "subjects": SUBJECTS, "z_bound": Z_BOUND, "refusal_band": REFUSAL_BAND,
              "scenarios": scenarios}
    if grazed is not None:
        report["grazing"] = grazed
    verify(report)
    return report


def verify(report):
    problems = []
    for scenario, block in report["scenarios"].items():
        for row in block["replicates"]:
            if not row["converged"]:
                problems.append(f"{scenario} seed {row['seed']}: the fit did not converge")
            for name in block["truth"]:
                if name.startswith("omega_"):
                    continue
                if abs(row[name]["z"]) > report["z_bound"]:
                    problems.append(f"{scenario} seed {row['seed']}: {name} is "
                                    f"{row[name]['z']:.2f} standard errors from the truth")
            for key in ("min_transversality", "min_guard_margin"):
                if row[key] is not None and row[key] <= report["refusal_band"]:
                    problems.append(f"{scenario} seed {row['seed']}: {key} {row[key]:.2e} is in "
                                    "the refusal band")
        if scenario == "threshold" and any(r["min_transversality"] is None
                                           for r in block["replicates"]):
            problems.append("threshold: a fit's result does not state its transversality")
        if scenario == "guard" and any(r["min_guard_margin"] is None
                                       for r in block["replicates"]):
            problems.append("guard: a fit's result does not state its guard margin")
    if problems:
        raise SystemExit("; ".join(problems))


def blocks(report):
    rows = []
    for scenario, block in report["scenarios"].items():
        for row in block["replicates"]:
            for name in block["truth"]:
                if name.startswith("omega_"):
                    continue
                cell = row[name]
                rows.append([scenario, str(row["seed"]), name, f"{block['truth'][name]:g}",
                             f"{cell['estimate']:.4g}", f"{cell['sd']:.2g}", f"{cell['z']:+.2f}",
                             "yes" if row["converged"] else "no",
                             "-" if row["min_transversality"] is None
                             else f"{row['min_transversality']:.3g}",
                             "-" if row["min_guard_margin"] is None
                             else f"{row['min_guard_margin']:.3g}"])
    text = table(
        ["scenario", "seed", "parameter", "truth", "estimate", "SE", "z", "converged",
         "smallest transversality", "smallest decisive margin"],
        ["---", "---:", "---", "---:", "---:", "---:", "---:", "---", "---:", "---:"],
        rows,
    )
    text += (
        f"\n\n{report['subjects']} subjects per replicate, {len(next(iter(report['scenarios'].values()))['replicates'])} "
        f"replicate(s) per scenario. Each estimate lies within {report['z_bound']:g} standard "
        f"errors of the truth and every decision at the estimates and modes stays out of its "
        f"refusal band ({report['refusal_band']:g})."
    )
    out = {"model-events-decision-recovery": text}
    if "grazing" in report:
        out["model-events-grazing"] = grazing_block(report["grazing"])
    return out


def grazing_block(grazed):
    rows = [[f"{p['level']:.3f}",
             "refused" if p["objective"] is None else f"{p['objective']:.4f}",
             "-" if p["applied"] is None else str(p["applied"]),
             "-" if p["min_transversality"] is None else f"{p['min_transversality']:.3g}"]
            for p in grazed["profile"]]
    text = table(["level (mg)", "objective", "rescues applied", "transversality"],
                 ["---:", "---:", "---:", "---:"], rows)
    switch = grazed["switch"]
    sides = switch["sides"]
    if "crossing" in sides and "none" in sides:
        text += (
            f"\n\nBisected, the crossing disappears between {sides['crossing']['level']:.12g} and "
            f"{sides['none']['level']:.12g} mg, where the objective jumps by "
            f"{switch['jump']:+.4f} (from {sides['crossing']['objective']:.6f} with the rescue to "
            f"{sides['none']['objective']:.6f} without it); the last crossing's transversality there "
            f"is {sides['crossing']['min_transversality']:.3g}."
        )
    if switch["refusals"]:
        text += (f" {len(switch['refusals'])} bisection level(s) were refused by name, the first: "
                 f"\"{switch['refusals'][0]['refusal']}\"")
    else:
        text += " No bisection level fell in a refusal band."
    text += (f"\n\nThe fits' {SUBJECTS} subjects straddle the threshold "
             f"({grazed['subjects_with_crossing_at_truth']} peaks above it at the truth).")
    for label, fitted in grazed["fits"].items():
        text += f"\n\nFrom the {label}: "
        if "error" in fitted:
            text += f"the fit stopped: \"{fitted['error']}\""
            continue
        text += (
            f"converged: {'yes' if fitted['converged'] else 'no'}, after {fitted['iterations']} "
            f"iterations, {fitted['refused_trials']} of them refused trials, "
            f"{fitted['refused_by_a_decision']} by a decision in a refusal band "
            f"({', '.join(f'{k} {v}' for k, v in fitted['rejection_reasons'].items()) or 'none'}); "
            f"final gradient norm {fitted['final_gradient_norm']:.3g}, trust-region radius "
            f"{fitted['final_radius']:.3g}; smallest "
            f"transversality at the estimates "
            f"{'-' if fitted['min_transversality'] is None else format(fitted['min_transversality'], '.3g')}."
        )
        rows = [[name, f"{e['truth']:g}", f"{e['estimate']:.4g}", f"{e['sd']:.2g}",
                 f"{e['z']:+.2f}"] for name, e in fitted["estimates"].items()]
        text += "\n\n" + table(["parameter", "truth", "estimate", "SE", "z"],
                                ["---", "---:", "---:", "---:", "---:"], rows)
        if fitted["evaluation_errors"]:
            text += f"\n\nThe first trial that failed to evaluate: \"{fitted['evaluation_errors'][0]}\""
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    path = report_path(root / LAYER / "reports", STEM, args.mode)
    if args.check:
        report = json.loads(path.read_text())
        verify(report)
        check_readme_blocks(root / LAYER, args.mode, blocks(report), TITLE, FULL_RECIPE,
                            "model_events_decision_recovery.py")
        return
    report = run(root, args.mode)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    splice_readme_blocks(root / LAYER, args.mode, blocks(report), TITLE, FULL_RECIPE)


if __name__ == "__main__":
    main()
