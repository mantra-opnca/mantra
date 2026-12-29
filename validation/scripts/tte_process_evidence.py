#!/usr/bin/env python3
"""Evidence for the event processes of a `time_to_event` endpoint (issue #401).

    python3 validation/scripts/tte_process_evidence.py [ROOT] --mode smoke|full [--arms A,B]

For each arm the reference (`tte_process_oracle.py`) draws data sets, and MANTRA's own commands read
them: `evaluate-population` against the reference's marginal likelihood at three points, `fit`
against the reference's own estimate and the truth, `simulate` against the exact marginal law of an
event time, and `vpc` against independently computed curves. Beside each, the reference scores the
plausible wrong implementation the arm must reject. Smoke mode (every `just validation`) fits one
data set an arm and writes `reports/processes_smoke.json`; full mode fits many and writes
`reports/processes.json`. Criteria are fixed below, before a run.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, kstest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tte_process_oracle as oracle  # noqa: E402
from evidence_provenance import provenance  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402

LAYER = Path("validation/tte_processes")
SEED = 401
SUBJECTS = {"smoke": 150, "full": 300}
REPLICATES = {"smoke": 1, "full": 40}
SIMULATED = {"smoke": 10, "full": 60}
NODES = 15
CRITERIA = {
    # Of the objective, against the reference integral, at `NODES` adaptive nodes.
    "objective_relative": 1e-6,
    # Of an estimate, against the reference's own maximum-likelihood estimate of the same data.
    "estimate_relative": 5e-3,
    # Mean log error over replicates, in its own standard errors.
    "bias_z": 4.0,
    # The simulator's event times against their exact marginal law (Kolmogorov-Smirnov).
    "simulation_p": 1e-3,
    # A predictive check's observed curve against the reference's.
    "curve_absolute": 1e-9,
    # Turnbull's bounds, against the likelihood solved to its optimality condition.
    "turnbull_absolute": 1e-4,
    # The same curves by R's `survival` (full mode). Its interval-censored iteration stops up to
    # about 1e-3 short of the solved optimum, which is what the second limit allows for.
    "r_absolute": 1e-6,
    "r_turnbull_absolute": 3e-3,
    # Of some parameter, the mean shift of the wrong likelihood's estimate from the right one's on
    # the same data sets, in its standard errors, must exceed this.
    "wrong_z": 6.0,
}


def fixed(name):
    return {"op": "fixed", "id": name}


def model(arm):
    gap = arm == "recurrent_gap"
    clock = (
        {"op": "time_since", "anchor": {"kind": "event", "endpoint": "EVENT"}, "select": "last",
         "side": "before", "unit": {"symbol": "h"}}
        if gap else {"op": "time", "unit": {"symbol": "h"}}
    )
    base = {"op": "individual", "id": "H_i"}
    growth = {"op": "multiply", "args": [base, fixed("G"), clock]}
    likelihood = {"kind": "time_to_event", "end_of_follow_up": "FU"}
    outputs = [{"id": "HAZ", "expression": {"op": "add", "args": [base, growth]}}]
    if arm in ("entrant", "origin"):
        likelihood["entry"] = "ENTRY"
    if arm.startswith("recurrent"):
        likelihood["process"] = {"kind": "recurrent", "clock": "gap" if gap else "total"}
    if arm == "assessed":
        likelihood["assessments"] = "VISIT"
    if arm == "causes":
        outputs += [{"id": "BASE", "expression": base}, {"id": "GROWTH", "expression": growth}]
        likelihood["causes"] = {"record_value": "CAUSE", "causes": [
            {"id": "background", "code": 1, "hazard": "BASE"},
            {"id": "drug", "code": 2, "hazard": "GROWTH"}]}

    def parameter(name):
        return {"id": name, "value": oracle.TRUTH[name], "unit": {"symbol": "1/h"},
                "domain": "positive", "role": "structural"}

    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": f"tte-process-{arm.replace('_', '-')}",
            "parameters": [parameter("H0"), parameter("G")],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_H"], "covariance": [[oracle.TRUTH["OMEGA"]]]}],
            "individual_parameters": [{"id": "H_i", "unit": {"symbol": "1/h"},
                "expression": {"op": "multiply", "args": [fixed("H0"),
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_H"}}]}}],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "state", "id": "A"}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"}}],
            "interface": {"outputs": outputs},
            "endpoints": [{"id": "EVENT", "component": "PK",
                "prediction": {"output": {"id": "HAZ"}}, "likelihood": likelihood}],
        },
    }


def moved(package, theta):
    package = json.loads(json.dumps(package))
    for parameter in package["scientific_model"]["parameters"]:
        parameter["value"] = theta[parameter["id"]]
    package["scientific_model"]["random_effects"][0]["covariance"] = [[theta["OMEGA"]]]
    return package


def events(arm, data):
    records = []

    def add(subject, time, kind, order, **fields):
        records.append({"subject": subject, "source_row": len(records), "time": time,
                        "order": order, "kind": kind, **fields})

    caused = arm == "causes"
    for index, s in enumerate(data):
        name = f"S{index + 1:04d}"
        add(name, 0.0, "covariate_value", None, covariate="FU",
            value=oracle.follow_up_end(arm))
        if arm in ("entrant", "origin"):
            add(name, s["entry"], "series_event", 1, series="ENTRY")
        if arm == "assessed":
            low, high = s["window"]
            for visit in s["visits"]:
                add(name, visit, "series_event", 1, series="VISIT")
                if visit == high or (math.isinf(high) and visit == s["visits"][-1]):
                    if math.isinf(high):
                        limits = {"direction": "right", "uloq": low}
                    elif low == 0.0:
                        limits = {"direction": "left", "lloq": high}
                    else:
                        limits = {"direction": "interval", "lloq": low, "uloq": high}
                    add(name, visit, "censored_observation", 2, endpoint="EVENT", **limits)
            continue
        for time in s["events"]:
            extra = {"record_values": {"CAUSE": s["cause"]}} if caused else {}
            add(name, time, "observation", 2, endpoint="EVENT", value=time, **extra)
        if arm.startswith("recurrent") or not s["events"]:
            extra = {"record_values": {"CAUSE": {"missing": "event_free"}}} if caused else {}
            add(name, oracle.FOLLOW_UP, "censored_observation", 2, endpoint="EVENT",
                direction="right", uloq=oracle.FOLLOW_UP, **extra)
    document = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [{"id": "FU", "value": {"type": "numeric", "unit": "h"},
                        "missingness": {"policy": "forbidden"}}],
        "records": records,
    }
    series = {"entrant": "ENTRY", "origin": "ENTRY", "assessed": "VISIT"}.get(arm)
    if series:
        document["series"] = [{"id": series, "value": {"type": "marker"},
                               "missingness": {"policy": "forbidden"}}]
    if caused:
        document["record_values"] = [{"id": "CAUSE", "value": {"type": "numeric", "unit": "1"},
                                      "missingness": {"policy": "explicit_states",
                                                      "states": ["event_free"]}}]
    return document


class Mantra:
    def __init__(self, binary, scratch):
        self.binary, self.scratch = str(binary), scratch

    def write(self, name, value):
        path = self.scratch / name
        path.write_bytes((json.dumps(value)).encode())
        return str(path)

    def run(self, *arguments, output):
        target = self.scratch / output
        done = subprocess.run([self.binary, *arguments, "--output", str(target)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"mantra {arguments[0]}: {done.stderr.strip()[-1500:]}")
        return json.loads(target.read_text())


def law(arm):
    return {"entrant": ["--entry-law", "entrant_population"],
            "origin": ["--entry-law", "origin_population"]}.get(arm, [])


def objective_of(evaluation):
    record = evaluation.get("entry_law") or {}
    parts = record.get("selection")
    return (parts["scored"] - parts["survival_to_entry"]) if parts else evaluation["objective"]


def check_objective(mantra, arm, data, document):
    rows = []
    points = [oracle.TRUTH, {"H0": 0.05, "G": 0.2, "OMEGA": 1.0}, {"H0": 0.12, "G": 0.04, "OMEGA": 0.1}]
    for index, theta in enumerate(points):
        package = mantra.write(f"{arm}-at{index}.model.json", moved(model(arm), theta))
        value = objective_of(mantra.run(
            "evaluate-population", package, document, "--agq-nodes", str(NODES), *law(arm),
            output=f"{arm}-at{index}.json"))
        exact = oracle.nll(arm, data, theta)
        rows.append({"at": theta, "mantra": value, "reference": exact,
                     "relative": abs(value - exact) / abs(exact),
                     "wrong": oracle.nll(arm, data, theta, oracle.WRONG[arm])})
    return rows


def held_request(arm):
    if arm in oracle.ESTIMATES_OMEGA:
        return None
    return {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "random_effect_group", "block": "IIV", "effects": ["ETA_H"]}]}


def fit_one(mantra, arm, replicate, mode):
    rng = np.random.default_rng([SEED, oracle.ARMS.index(arm), replicate])
    data = oracle.simulate(arm, SUBJECTS[mode], rng)
    row = {"replicate": replicate, "events": int(sum(len(s["events"]) for s in data))}
    row["reference"], row["reference_objective"] = oracle.estimate(arm, data)
    row["wrong"], _ = oracle.estimate(arm, data, oracle.WRONG[arm])
    start = {**oracle.TRUTH, "H0": 0.05, "G": 0.2}
    if arm in oracle.ESTIMATES_OMEGA:
        start["OMEGA"] = 0.3
    stem = f"{arm}-{replicate}"
    package = mantra.write(f"{stem}.model.json", moved(model(arm), start))
    document = mantra.write(f"{stem}.events.json", events(arm, data))
    held = held_request(arm)
    extra = ["--held-request", mantra.write(f"{stem}.held.json", held)] if held else []
    try:
        fit = mantra.run("fit", package, document, "--agq-nodes", str(NODES), "--threads", "1",
                         "--no-uncertainty", "--max-iterations", "60", *law(arm), *extra,
                         output=f"{stem}.fit.json")
    except RuntimeError as error:
        return {**row, "failure": str(error)}
    fitted = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
    fitted["OMEGA"] = fit["model"]["random_effects"][0]["covariance"][0][0]
    row.update(converged=fit["converged"], objective=fit["objective"],
               estimate={name: fitted[name] for name in oracle.names(arm)})
    if arm == "origin":
        row["objective_name"] = fit["entry_law"]["objective"]
    return row


def bias(rows, key, arm):
    out = {}
    for name in oracle.names(arm):
        logs = np.array([math.log(r[key][name] / oracle.TRUTH[name]) for r in rows])
        entry = {"mean_log_error": float(logs.mean()), "rmse_log": float(np.sqrt((logs**2).mean()))}
        if len(logs) > 1:
            entry["standard_error"] = float(logs.std(ddof=1) / math.sqrt(len(logs)))
            entry["z"] = entry["mean_log_error"] / entry["standard_error"]
        out[name] = entry
    return out


def paired_shift(rows, arm):
    """The wrong likelihood's estimates less the right one's, both the reference's, by data set."""
    out = {}
    for name in oracle.names(arm):
        d = np.array([math.log(r["wrong"][name] / r["reference"][name]) for r in rows])
        error = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else None
        out[name] = {"mean_log_shift": float(d.mean()),
                     "z": float(d.mean() / error) if error else None}
    return out


def simulated_uniforms(arm, data, simulation):
    """Each simulated event time through its exact marginal law, conditional on the design; a time
    past the end of follow-up is drawn uniform over what is left, from a fixed stream."""
    rng = np.random.default_rng([SEED, 99])
    index = {f"S{i + 1:04d}": s for i, s in enumerate(data)}
    theta, out, causes, seen = oracle.TRUTH, [], [], {}
    for record in simulation["records"]:
        key = (record["replicate"], record["subject"])
        if key in seen:
            continue
        seen[key] = True
        s = index[record["subject"]]
        a = s["entry"]
        happened = record["record_state"] == "observed"
        t = record["time"] if happened else oracle.FOLLOW_UP
        w = oracle.w0(theta, t)
        if arm == "origin":
            alive = oracle.moment(theta, 0, w)[0] / oracle.moment(theta, 0, oracle.w0(theta, a))[0]
        else:
            alive = oracle.moment(theta, 0, w - oracle.w0(theta, a))[0]
        out.append(1.0 - alive if happened else 1.0 - alive * rng.uniform())
        if arm == "causes" and happened:
            causes.append((t, record["cause"]))
    return np.array(out), causes


def same_counts(a, b):
    """The chi-square p-value that two samples of counts, pooled from 10 up, have one law."""
    table = np.array([np.bincount(np.minimum(x, 10), minlength=11) for x in (a, b)])
    return float(chi2_contingency(table[:, table.sum(axis=0) > 0]).pvalue)


def check_simulation(mantra, arm, data, document, mode):
    package = mantra.write(f"{arm}-truth.model.json", model(arm))
    simulation = mantra.run("simulate", package, document, "--replicates", str(SIMULATED[mode]),
                            "--seed", str(SEED), *law(arm), output=f"{arm}.simulation.json")
    out = {"replicates": SIMULATED[mode], "failures": len(simulation.get("failures", []))}
    if arm == "assessed":
        visits = {f"S{i + 1:04d}": s for i, s in enumerate(data)}
        z, variance = 0.0, 0.0
        for record in simulation["records"]:
            s = visits[record["subject"]]
            first = s["visits"][0]
            p = 1.0 - oracle.moment(oracle.TRUTH, 0, oracle.w0(oracle.TRUTH, first))[0]
            z += (record["record_state"] == "censored" and record["time"] == first
                  and record.get("censoring_direction") != "right") - p
            variance += p * (1 - p)
        out["first_visit_z"] = z / math.sqrt(variance)
        return out, simulation
    uniforms, causes = simulated_uniforms(arm, data, simulation)
    out["event_times"] = len(uniforms)
    out["ks_p"] = float(kstest(uniforms, "uniform").pvalue)
    if arm.startswith("recurrent"):
        counts = {}
        for record in simulation["records"]:
            key = (record["replicate"], record["subject"])
            counts[key] = counts.get(key, 0) + (record["record_state"] == "observed")
        out["mean_events"] = float(np.mean(list(counts.values())))
        for name, redrawn in (("count_p", False), ("redrawn_frailty_p", True)):
            reference = oracle.simulate(arm, len(counts), np.random.default_rng([SEED, 7]),
                                        redrawn_frailty=redrawn)
            out[name] = same_counts(list(counts.values()), [len(s["events"]) for s in reference])
    if causes:
        g = oracle.TRUTH["G"]
        t = np.array([c[0] for c in causes])
        drug = np.array([c[1] == "drug" for c in causes], dtype=float)
        for name, scale in (("cause_z", 1.0), ("cumulative_share_z", 0.5)):
            p = scale * g * t / (1 + scale * g * t)
            out[name] = float((drug - p).sum() / math.sqrt((p * (1 - p)).sum()))
    return out, simulation


def check_vpc(mantra, arm, data, document):
    times = [float(t) for t in range(1, 20)]
    request = mantra.write(f"{arm}.vpc-request.json", {
        "schema_version": "mantra.event-process-vpc-request/v1alpha1", "times": times,
        "quantile_type": "type7", "interval": 0.9,
        "design_assumptions": "entry, visits and end of follow-up as observed",
        "failure_policy": "refuse"})
    summary = mantra.run("vpc", str(mantra.scratch / f"{arm}-truth.model.json"), document,
                         "--simulation", str(mantra.scratch / f"{arm}.simulation.json"),
                         "--request", request, output=f"{arm}.vpc.json")
    curves = summary["strata"][0]["curves"]
    out = {"quantity": summary["quantity"], "estimator": summary["estimator"], "points": []}
    solved = oracle.turnbull_bounds(data, times) if arm == "assessed" else None
    exact = None if arm == "assessed" else oracle.observed_curve(arm, data, times)
    for curve in curves:
        for i, point in enumerate(curve["points"]):
            row = {"time": point["time"], "lower": point.get("lower"), "upper": point.get("upper")}
            if curve.get("cause"):
                row["cause"] = curve["cause"]
            if exact is None:
                row["observed_bounds"] = point.get("observed_bounds") or [point["observed"]] * 2
                row["reference_bounds"] = list(solved[i])
            else:
                key = curve.get("cause") or (
                    "count" if arm.startswith("recurrent") else "event_free")
                row.update(observed=point["observed"], reference=exact[i][key])
            out["points"].append(row)
    return out


def compare_with_r(mantra, arms):
    """Every arm's observed curve by R's `survival`, on the data `prepare` drew."""
    def data(arm):
        rng = np.random.default_rng([SEED, 1000 + oracle.ARMS.index(arm)])
        return oracle.simulate(arm, SUBJECTS["full"], rng)

    end = oracle.FOLLOW_UP
    tables = {}
    for arm in oracle.ARMS:
        rows = []
        for i, s in enumerate(data(arm)):
            if arm == "assessed":
                low, high = s["window"]
                rows.append({"low": low, "high": high if math.isfinite(high) else None})
            elif arm.startswith("recurrent"):
                times = [0.0, *s["events"], end]
                rows += [{"id": i, "start": a, "stop": b, "event": int(b != end)}
                         for a, b in zip(times, times[1:])]
            else:
                rows.append({"entry": s["entry"], "time": s["events"][0] if s["events"] else end,
                             "event": len(s["events"]), "cause": s["cause"] or 0})
        tables[arm] = rows
    times = sorted({p["time"] for p in arms["entrant"]["vpc"]["points"]})
    source = mantra.write("survival.in.json", {"times": times, "arms": tables})
    target = mantra.scratch / "survival.out.json"
    subprocess.run(["Rscript", str(Path(__file__).with_name("tte_process_survival.R")), source,
                    str(target)], check=True, capture_output=True, text=True)
    r = json.loads(target.read_text())
    out = {"r": r["r"], "survival": r["survival"], "largest_difference": {}}
    for arm, report in arms.items():
        worst = 0.0
        for point in report["vpc"]["points"]:
            key = point.get("cause") or ("count" if arm.startswith("recurrent") else "event_free")
            value = r["arms"][arm][key][times.index(point["time"])]
            low, high = point.get("observed_bounds") or [point["observed"]] * 2
            worst = max(worst, low - value, value - high)
        out["largest_difference"][arm] = worst
    return out


def publish_arm(mantra, arm, layer):
    """The arm's committed model, events, request, summary and figure (smoke mode only)."""
    for name, target in ((f"{arm}-truth.model.json", f"fixtures/{arm}.model.json"),
                         (f"{arm}.events.json", f"fixtures/{arm}.events.json"),
                         (f"{arm}.vpc-request.json", f"fixtures/{arm}.vpc-request.json"),
                         (f"{arm}.vpc.json", f"reports/summaries/{arm}_smoke.json")):
        path = layer / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((json.dumps(json.loads((mantra.scratch / name).read_text()), indent=1) + "\n").encode())
    (layer / "assets").mkdir(exist_ok=True)
    mantra.run("plot", "vpc", str(layer / f"reports/summaries/{arm}_smoke.json"),
               output=f"{arm}.figure.json")
    subprocess.run([mantra.binary, "plot", "render", str(mantra.scratch / f"{arm}.figure.json"),
                    "--format", "png", "--output", str(layer / "assets" / f"{arm}-smoke.png"),
                    "--width", "1000", "--height", "620"], check=True, capture_output=True)


def prepare(mantra, arm, mode, publish=None):
    """Everything of an arm but its fits."""
    rng = np.random.default_rng([SEED, 1000 + oracle.ARMS.index(arm)])
    data = oracle.simulate(arm, SUBJECTS[mode], rng)
    document = mantra.write(f"{arm}.events.json", events(arm, data))
    out = {"subjects": SUBJECTS[mode], "wrong_implementation": oracle.WRONG[arm]}
    out["objective"] = check_objective(mantra, arm, data, document)
    out["simulation"], _ = check_simulation(mantra, arm, data, document, mode)
    out["vpc"] = check_vpc(mantra, arm, data, document)
    if publish:
        publish_arm(mantra, arm, publish)
    return out


def with_fits(out, arm, rows):
    fitted = [r for r in rows if "failure" not in r]
    converged = [r for r in fitted if r["converged"]]
    out["fits"] = {"planned": len(rows), "generated": len(rows), "fitted": len(fitted),
                   "converged": len(converged), "rows": rows}
    if converged:
        out["fits"]["against_reference"] = max(
            abs(r["estimate"][n] / r["reference"][n] - 1) for r in converged for n in r["estimate"])
        out["fits"]["bias"] = bias(converged, "estimate", arm)
        out["fits"]["wrong_bias"] = bias(rows, "wrong", arm)
        out["fits"]["wrong_shift"] = paired_shift(rows, arm)
    return out


def problems(report):
    found, c = [], CRITERIA
    for arm, r in report["arms"].items():
        def need(ok, what):
            if not ok:
                found.append(f"{arm}: {what}")
        for row in r["objective"]:
            need(row["relative"] <= c["objective_relative"], f"objective off by {row['relative']:.2e}")
            need(abs(row["wrong"] - row["reference"]) > 1.0, "the wrong likelihood is not told apart")
        s = r["simulation"]
        need(s["failures"] == 0, "failed simulations")
        if "ks_p" in s:
            need(s["ks_p"] > c["simulation_p"], f"simulated times off their law, p={s['ks_p']:.1e}")
        else:
            need(abs(s["first_visit_z"]) < c["bias_z"], "simulated assessments off their law")
        if "count_p" in s:
            need(s["count_p"] > c["simulation_p"], "simulated event counts off their law")
            need(s["redrawn_frailty_p"] < c["simulation_p"], "a redrawn frailty is not told apart")
        if "cause_z" in s:
            need(abs(s["cause_z"]) < c["bias_z"], "simulated causes off their law")
            need(abs(s["cumulative_share_z"]) > c["wrong_z"], "cumulative shares not told apart")
        for point in r["vpc"]["points"]:
            if "reference_bounds" in point:
                need(all(abs(a - b) <= c["turnbull_absolute"] for a, b in
                         zip(point["observed_bounds"], point["reference_bounds"])),
                     f"Turnbull bounds off at {point['time']}")
            if "reference" in point:
                need(abs(point["observed"] - point["reference"]) <= c["curve_absolute"],
                     f"observed curve off at {point['time']}")
        f = r["fits"]
        need(f["fitted"] == f["planned"] and f["converged"] == f["planned"],
             f"{f['converged']} of {f['planned']} fits converged")
        if "against_reference" in f:
            need(f["against_reference"] <= c["estimate_relative"],
                 f"estimates off the reference by {f['against_reference']:.1e}")
            if report["mode"] == "full":
                need(all(abs(b["z"]) < c["bias_z"] for b in f["bias"].values()), "biased estimates")
                need(max(abs(b["z"]) for b in f["wrong_shift"].values()) > c["wrong_z"],
                     "the wrong likelihood is not told apart by its estimates")
    for arm, worst in report.get("r_survival", {}).get("largest_difference", {}).items():
        limit = c["r_turnbull_absolute" if arm == "assessed" else "r_absolute"]
        if worst > limit:
            found.append(f"{arm}: off R's survival by {worst:.1e}")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--binary", default="target/release/mantra")
    parser.add_argument("--arms", default=",".join(oracle.ARMS))
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--scratch", help="keep the inputs and outputs here")
    parser.add_argument("--report", help="write the report here instead")
    args = parser.parse_args()
    if args.replicates:
        REPLICATES[args.mode] = args.replicates
    root = Path(args.root).resolve()
    report = {"schema_version": "mantra.tte-process-evidence/v1alpha1", "issue": 401,
              "mode": args.mode, "provenance": provenance(root), "seed": SEED, "truth": oracle.TRUTH,
              "follow_up": oracle.FOLLOW_UP, "agq_nodes": NODES, "criteria": CRITERIA, "arms": {}}
    with tempfile.TemporaryDirectory() as temporary:
        scratch = Path(args.scratch) if args.scratch else Path(temporary)
        scratch.mkdir(parents=True, exist_ok=True)
        mantra = Mantra((root / args.binary).resolve(), scratch)
        arms = args.arms.split(",")
        publish = root / LAYER if args.mode == "smoke" and not args.report else None
        planned = range(REPLICATES[args.mode])
        with ProcessPoolExecutor(args.workers) as pool:
            prepared = {arm: pool.submit(prepare, mantra, arm, args.mode, publish) for arm in arms}
            fits = {arm: [pool.submit(fit_one, mantra, arm, r, args.mode) for r in planned] for arm in arms}
            for arm in arms:
                report["arms"][arm] = with_fits(
                    prepared[arm].result(), arm, [job.result() for job in fits[arm]])
                print(f"{arm}: done", flush=True)
        if args.mode == "full":
            report["r_survival"] = compare_with_r(mantra, report["arms"])
    found = problems(report)
    report["problems"] = found
    path = Path(args.report) if args.report else report_path(root / LAYER / "reports", "processes", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print("\n".join(found) or "every criterion holds")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
