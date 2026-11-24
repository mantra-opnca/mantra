#!/usr/bin/env python3
"""Issue #103: what fitted networks predict, run as `validation/neural_prediction/predeclared.json`
declares it.

Builds every model through the authoring commands, simulates the data from the declared truths with
`mantra simulate`, fits each arm with `mantra fit`, reads each fit's held-out marginal NLL
(`mantra evaluate-population`) and typical predictions (`mantra diagnostics`, `mantra simulate
--no-random-effects --sample-grid`), and writes `validation/neural_prediction/reports/
neural_prediction.json`, from which `render_neural_prediction.py` draws the page. Each fit's typical
predictions are checked against the closed form at the network the renderer evaluates
(`network_eval.py`), so a plotted learned function is the one MANTRA fitted.

`--optimizers` runs the comparison `predeclared_optimizers.json` declares instead (the same data,
models and penalties under rtr, joint-simultaneous, bfgs and rbfgs) into
`reports/neural_prediction_optimizers.json`; `--only-time-dynamics` times its dynamics fit alone,
written nowhere. `--preview` runs reduced budgets into `target/neural_prediction_preview/` (never the committed
report) for a look at the figures before the full run. On demand: `just on-demand
neural-prediction`, about two hours.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402
from network_eval import evaluate as network_eval  # noqa: E402

MANTRA = ROOT / "target/release/mantra"
STUDY = ROOT / "validation/neural_prediction"
GOLDEN = 0.6180339887498949
COVARIATES = (("WT", "kg", 45.0, 115.0), ("AGE", "a", 20.0, 85.0),
              ("CRCL", "mL/min", 15.0, 150.0), ("ALB", "g/L", 28.0, 50.0))
TRUE_CL = ("CL * (covariate(WT) / 70) ^ 0.75 * (0.3 + 0.7 * covariate(CRCL) ^ 2 / "
           "(55 ^ 2 + covariate(CRCL) ^ 2)) * exp(ETA_CL)")
ODE_TRUTH = {"CL": 1.0, "V1": 20.0, "Q": 8.0, "V2": 40.0, "Ka": 1.2, "SIGMA_ADD": 0.1,
             "SIGMA_PROP": 0.1, "VMAX": 8.0, "KMA": 20.0}
ODE_START = dict(ODE_TRUTH, CL=2.0, VMAX=4.0, KMA=40.0, SIGMA_ADD=0.3, SIGMA_PROP=0.2)
ODE_DOSES = (30.0, 120.0, 400.0)


def resident_bytes(pid):
    done = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(done.stdout.strip() or 0) * 1024


def run(argv, timeout=None, memory_budget=None):
    """(stdout, seconds, error): error None, "timeout", "memory_budget" or the failure's reason."""
    start = time.monotonic()
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        process = subprocess.Popen([str(a) for a in argv], stdout=out, stderr=err, text=True)
        while process.poll() is None:
            error = None
            if timeout is not None and time.monotonic() - start > timeout:
                error = "timeout"
            elif memory_budget is not None and resident_bytes(process.pid) > memory_budget:
                error = "memory_budget"
            if error:
                process.kill()
                process.wait()
                return None, time.monotonic() - start, error
            time.sleep(0.1)
        seconds = time.monotonic() - start
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    if process.returncode != 0:
        lines = stderr.strip().splitlines()
        reason = lines[-1] if lines else (f"killed by signal {-process.returncode}"
                                          if process.returncode < 0
                                          else f"exit status {process.returncode}")
        return None, seconds, reason
    return stdout, seconds, None


def mantra(*args):
    out, _, error = run([MANTRA, *args])
    if error:
        sys.exit(f"mantra {' '.join(map(str, args))}: {error}")
    return out


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(document, indent=1) + "\n").encode())


def parameters_of(model):
    return {p["id"]: p["value"]
            for p in json.loads(Path(model).read_text())["scientific_model"]["parameters"]}


# ----------------------------------------------------------------------------------------------
# Covariate scenario


def covariate_base(path, cl):
    shutil.copy(ROOT / "fixtures/one_compartment_oral.model.json", path)
    if cl != 4.0:
        mantra("model", "set-parameter", path, "CL", "--value", cl)


def covariate_truth(path, eta_cl_variance):
    covariate_base(path, 4.0)
    mantra("model", "set-expression", path, "CL_i", "--expression", TRUE_CL)
    if eta_cl_variance != 0.09:
        mantra("model", "set-covariance", path, "ETA_CL", "ETA_V", 0.0)
        mantra("model", "set-covariance", path, "ETA_CL", "ETA_CL", eta_cl_variance)


def covariate_network(path, seed, gain=None):
    covariate_base(path, 3.0)
    args = ["model", "add-network", path, "EFF", "--network-output", "EFFECT:1:positive",
            "--hidden", "5:tanh", "--seed", seed]
    if gain is not None:
        args += ["--init-output-gain", gain]
    for name, unit, lo, hi in COVARIATES:
        args += ["--input", f"{name}:{unit}:{(lo + hi) / 2}:{(hi - lo) / 4}"]
    mantra(*args)
    reads = ", ".join(f"covariate({n})" for n, *_ in COVARIATES)
    mantra("model", "set-expression", path, "CL_i", "--expression",
           f"CL * network(EFF, [{reads}], EFFECT) * exp(ETA_CL)")


def covariate_mechanistic(path):
    covariate_base(path, 3.0)
    mantra("model", "add-parameter", path, "THETA_WT", 1.0, "--unit", "1", "--domain", "real")
    mantra("model", "add-parameter", path, "F0", 0.5, "--unit", "1", "--domain", "bounded:0,1")
    mantra("model", "add-parameter", path, "C50", 80.0, "--unit", "mL/min")
    mantra("model", "set-expression", path, "CL_i", "--expression",
           "CL * (covariate(WT) / 70) ^ THETA_WT * (F0 + (1 - F0) * covariate(CRCL) ^ 2 / "
           "(C50 ^ 2 + covariate(CRCL) ^ 2)) * exp(ETA_CL)")


def covariate_power_law(path):
    covariate_base(path, 3.0)
    mantra("model", "add-parameter", path, "THETA_WT", 1.0, "--unit", "1", "--domain", "real")
    mantra("model", "add-parameter", path, "THETA_CRCL", 0.5, "--unit", "1", "--domain", "real")
    mantra("model", "set-expression", path, "CL_i", "--expression",
           "CL * (covariate(WT) / 70) ^ THETA_WT * (covariate(CRCL) / 90) ^ THETA_CRCL * "
           "exp(ETA_CL)")


def covariate_design(subjects, first=0):
    records, row = [], 0
    for i in range(subjects):
        subject = f"s{first + i + 1:04d}"
        for c, (name, _, lo, hi) in enumerate(COVARIATES):
            u = math.fmod(0.5 + (first + i + 1) * GOLDEN * (c + 1.37), 1.0)
            records.append({"subject": subject, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": name,
                            "value": round(lo + (hi - lo) * u, 2)})
            row += 1
        records.append({"subject": subject, "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": 100.0})
        row += 1
        for t in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0):
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records,
            "covariates": [{"id": n, "value": {"type": "numeric", "unit": u, "lower": 0.0,
                                               "upper": 1000.0},
                            "missingness": {"policy": "forbidden"}}
                           for n, u, *_ in COVARIATES]}


# ----------------------------------------------------------------------------------------------
# Dynamics scenario


def ode_base(path, values):
    document = json.loads((ROOT / "fixtures/generic_ode_multi_route.model.json").read_text())
    model = document["scientific_model"]
    for p in model["parameters"]:
        p["value"] = values[p["id"]]
    model["parameters"].append({"id": "SIGMA_PROP", "value": values["SIGMA_PROP"],
                                "unit": {"symbol": "1"}, "domain": "nonnegative",
                                "role": "residual"})
    model["endpoints"][0]["likelihood"] = {"kind": "combined_normal", "sigma_add": "SIGMA_ADD",
                                           "sigma_prop": "SIGMA_PROP"}
    model["covariates"] = [{"id": "RENAL", "imputation": "step_forward"}]
    write(path, document)
    return document


def ode_saturable():
    renal = {"op": "sqrt", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "RENAL"},
                                   "denominator": {"op": "constant", "value": 60.0}}}
    central = {"op": "state", "id": "Central"}
    return {"op": "divide",
            "numerator": {"op": "multiply", "args": [{"op": "fixed", "id": "VMAX"}, renal, central]},
            "denominator": {"op": "add", "args": [{"op": "fixed", "id": "KMA"}, central]}}


def ode_mechanistic(path, values):
    document = ode_base(path, values)
    model = document["scientific_model"]
    for pid, unit in (("VMAX", "mg/h"), ("KMA", "mg")):
        model["parameters"].append({"id": pid, "value": values[pid], "unit": {"symbol": unit},
                                    "domain": "positive", "role": "structural"})
    derivatives = model["components"][0]["derivatives"]
    derivatives[1] = {"op": "subtract", "left": derivatives[1], "right": ode_saturable()}
    write(path, document)


def ode_network(path, seed):
    ode_base(path, ODE_START)
    mantra("model", "add-network", path, "FLUX", "--input", "A1:mg:60:60",
           "--input", "RENAL:mL/min:60:30", "--hidden", "8:tanh",
           "--network-output", "RATE:mg/h:identity:0:4", "--seed", seed,
           "--init-output-gain", 0.01)
    document = json.loads(Path(path).read_text())
    derivatives = document["scientific_model"]["components"][0]["derivatives"]
    derivatives[1] = {"op": "add", "args": [derivatives[1], {
        "op": "network", "network": "FLUX",
        "inputs": [{"op": "state", "id": "Central"}, {"op": "covariate", "id": "RENAL"}],
        "output": "RATE"}]}
    write(path, document)


def ode_design(subjects, doses, first=0):
    records, row = [], 0
    for i in range(subjects):
        subject = f"s{first + i + 1:04d}"
        dose = doses[i % len(doses)]
        renal = round(30.0 + 90.0 * math.fmod(0.5 + (first + i + 1) * GOLDEN, 1.0), 1)
        for t, value in ((0.0, renal), (12.0, round(renal * 2 / 3, 1))):
            records.append({"subject": subject, "time": t, "order": 0, "source_row": row,
                            "kind": "series_event", "series": "RENAL", "value": value})
            row += 1
        for t, route in ((0.0, "iv"), (12.0, "extravascular")):
            records.append({"subject": subject, "time": t, "order": 1, "source_row": row,
                            "kind": "dose", "administration": route, "amount": dose})
            row += 1
        for t in (0.5, 2.0, 6.0, 11.0, 13.0, 16.0, 20.0, 24.0):
            records.append({"subject": subject, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": 0.0})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records,
            "series": [{"id": "RENAL", "value": {"type": "numeric", "unit": "mL/min",
                                                 "lower": 5.0, "upper": 150.0},
                        "missingness": {"policy": "forbidden"}}]}


# ----------------------------------------------------------------------------------------------
# Shared steps


def simulate_into(model, document, path, seed):
    write(path, document)
    report = json.loads(mantra("simulate", model, path, "--seed", seed))
    values = {(r["subject"], r["source_row"]): r["simulated_observation"]
              for r in report["records"]}
    for record in document["records"]:
        if record["kind"] == "observation":
            record["value"] = round(values[(record["subject"], record["source_row"])], 6)
    write(path, document)


def weight_prior(model, path, sd, prefix):
    write(path, {"schema_version": "mantra.population-prior/v1alpha1",
                 "description": "Issue #103 neural_prediction: the weight penalty",
                 "factors": [{"kind": "scalar", "parameter": pid, "measure": "chart",
                              "chart": "identity_euclidean",
                              "family": {"kind": "normal", "mean": 0.0, "dispersion": {"sd": sd}}}
                             for pid in parameters_of(model) if pid.startswith(prefix)]})


def stop_of(result, budget):
    diagnostics = " ".join(result.get("boundary_diagnostics", []))
    if result["converged"]:
        return "noise_floor" if "resolution" in diagnostics else "converged"
    if len(result["iterations"]) >= budget:
        return "budget"
    return "no_step" if "no_step" in diagnostics else "other"


def fit(model, events, prior, fits, tmp, tag, optimizer="lbfgs"):
    argv = [MANTRA, "fit", model, events, "--optimizer", optimizer,
            "--max-iterations", fits["max_iterations"]]
    if prior is not None:
        argv += ["--population-prior", prior]
    out, seconds, error = run(argv, fits["timeout_seconds"], fits["memory_budget_bytes"])
    if error:
        status = ("refused" if "closure would hold" in error else error
                  if error in ("timeout", "memory_budget") else "failed")
        return {"status": status, "error": error, "seconds": round(seconds, 1)}
    result = json.loads(out)
    package = json.loads(Path(model).read_text())
    package["scientific_model"] = result["model"]
    fitted = tmp / f"{tag}.fitted.model.json"
    write(fitted, package)
    uncertainty = result.get("uncertainty") or {}
    return {"status": "ok", "seconds": round(seconds, 1), "objective": result["objective"],
            "converged": result["converged"], "iterations": len(result["iterations"]),
            "stop": stop_of(result, fits["max_iterations"]),
            "gradient_realization": result.get("gradient_realization"),
            "uncertainty": ("unavailable: " + result["uncertainty_unavailable"]
                            if result.get("uncertainty_unavailable") else
                            "conditional on network weights"
                            if uncertainty.get("conditional_on_network_weights") else
                            "full" if uncertainty else "none"),
            "parameters": {p["id"]: p["value"] for p in result["model"]["parameters"]},
            "fitted": str(fitted)}


def held_out(fitted, events):
    """The marginal NLL of `events` at the fitted model, and each observation's typical
    prediction, in record order."""
    nll = json.loads(mantra("evaluate-population", fitted, events))["objective"]
    residuals = json.loads(mantra("diagnostics", fitted, events))["residuals"]
    typical = [r["pred"] for r in residuals if r["observation"] is not None]
    return nll, typical


def grid_curves(fitted, events, grid):
    report = json.loads(mantra("simulate", fitted, events, "--no-random-effects",
                               "--no-residual-noise", "--seed", 1, "--sample-grid", grid))
    curves = {}
    for record in report["records"]:
        if record.get("grid"):
            curves.setdefault(record["subject"], []).append(record["prediction"])
    return curves


def check_covariate_network(entry, events):
    """The renderer's network, through the oral one-compartment closed form, reproduces MANTRA's
    typical predictions of `events`: the plotted learned function is the fitted one."""
    p = entry["parameters"]
    document = json.loads(Path(entry["fitted"]).read_text())["scientific_model"]
    covariates, rows = {}, []
    for record in json.loads(Path(events).read_text())["records"]:
        if record["kind"] == "covariate_value":
            covariates.setdefault(record["subject"], {})[record["covariate"]] = record["value"]
        elif record["kind"] == "observation":
            rows.append((record["subject"], record["time"]))
    x = np.array([[covariates[s][n] for n, *_ in COVARIATES] for s, _ in rows])
    cl = p["CL"] * network_eval(document, "EFF", x)[:, 0]
    k, ka, v = cl / p["V"], p["Ka"], p["V"]
    t = np.array([time for _, time in rows])
    closed = 100.0 * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))
    worst = float(np.max(np.abs(closed - np.array(entry["typical"])) / np.abs(closed)))
    if worst > 1e-8:
        sys.exit(f"the renderer's network does not reproduce MANTRA's prediction: {worst:e}")
    return worst


class Checkpoint:
    def __init__(self, path, stamp):
        self.path, self.stamp, self.done = path, stamp, {}
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get("stamp") == stamp and not stamp.get("working_tree_dirty", True):
                self.done = saved["done"]
                print(f"resuming {len(self.done)} finished fits from {path}", flush=True)

    def get(self, key, compute):
        if key not in self.done:
            self.done[key] = compute()
            write(self.path, {"stamp": self.stamp, "done": self.done})
        return self.done[key]


def optimizer_study(args):
    """The comparison `predeclared_optimizers.json` declares: the recorded study's covariate seeds
    and validated-penalty arms and its first dynamics seed, refitted by each curvature optimizer."""
    declared = json.loads((STUDY / "predeclared_optimizers.json").read_text())
    reference = json.loads((STUDY / "reports/neural_prediction.json").read_text())
    fits = dict(declared["fits"])
    optimizers, seeds = list(declared["optimizers"]), [1, 2, 3, 4, 5]
    if args.preview:
        fits["max_iterations"], seeds = 20, [1]
    sd_validated = reference["covariate"]["validation"]["chosen_sd"]
    stamp = provenance(ROOT)
    checkpoint = Checkpoint(ROOT / f"target/neural_prediction_optimizers"
                            f"{'_preview' if args.preview else ''}.checkpoint.json",
                            {k: stamp.get(k) for k in ("head", "working_tree_dirty")})
    report = {"schema": "mantra.neural-prediction-optimizers-report/v1", "provenance": stamp,
              "predeclared": declared, "preview": args.preview,
              "reference_provenance": reference["provenance"],
              "covariate": {"held_out_covariates": reference["covariate"]["held_out_covariates"],
                            "validated_sd": sd_validated, "arms": {}},
              "dynamics": {"truth": {"held_out": {
                  "nll": reference["dynamics"]["truth"]["held_out"]["nll"]}}, "arms": {}}}
    tmp = Path(tempfile.mkdtemp(prefix="neural_prediction_optimizers_"))
    try:
        if not args.only_time_dynamics:
            truth = tmp / "cov_truth.model.json"
            covariate_truth(truth, 0.09)
            train, held = tmp / "cov_train.events.json", tmp / "cov_held.events.json"
            simulate_into(truth, covariate_design(200), train, 11)
            simulate_into(truth, covariate_design(100, first=1000), held, 12)
            # The data are the recorded study's: its truth's held-out NLL is reproduced.
            assert held_out(truth, held)[0] == reference["covariate"]["truth"]["held_out_nll"]
            arms = report["covariate"]["arms"]
            for arm, sd, gain in (("seeds", 1.0, None), ("validated_penalty", sd_validated, 0.01)):
                arms[arm] = {}
                for optimizer in optimizers:
                    entries = []
                    for s in seeds:
                        tag = f"cov_{arm}_{optimizer}_seed{s}"

                        def compute(tag=tag, s=s, sd=sd, gain=gain, optimizer=optimizer):
                            model = tmp / f"{tag}.model.json"
                            covariate_network(model, s, gain=gain)
                            prior = tmp / f"{tag}.prior.json"
                            weight_prior(model, prior, sd, "EFF_")
                            entry = fit(model, train, prior, fits, tmp, tag, optimizer)
                            if entry["status"] == "ok":
                                entry["held_out_nll"] = held_out(entry["fitted"], held)[0]
                                entry["networks"] = json.loads(Path(entry["fitted"]).read_text())[
                                    "scientific_model"]["networks"]
                                entry.pop("fitted")
                            return entry
                        entry = checkpoint.get(tag, compute)
                        print(tag, entry["status"], entry.get("stop"), entry.get("seconds"),
                              flush=True)
                        entries.append(entry)
                    arms[arm][optimizer] = entries
        ode_truth = tmp / "ode_truth.model.json"
        ode_mechanistic(ode_truth, ODE_TRUTH)
        training, held_ode = tmp / "ode_training.events.json", tmp / "ode_held.events.json"
        simulate_into(ode_truth, ode_design(40, ODE_DOSES), training, 7)
        simulate_into(ode_truth, ode_design(20, ODE_DOSES, first=100), held_ode, 8)
        assert held_out(ode_truth, held_ode)[0] == report["dynamics"]["truth"]["held_out"]["nll"]
        for optimizer in (optimizers[:1] if args.only_time_dynamics else optimizers):
            tag = f"ode_{optimizer}_seed1"

            def compute(tag=tag, optimizer=optimizer):
                model = tmp / f"{tag}.model.json"
                ode_network(model, 1)
                prior = tmp / f"{tag}.prior.json"
                weight_prior(model, prior, 1.0, "FLUX_")
                entry = fit(model, training, prior, fits, tmp, tag, optimizer)
                if entry["status"] == "ok":
                    entry["held_out"] = {"nll": held_out(entry["fitted"], held_ode)[0]}
                    entry["networks"] = json.loads(Path(entry["fitted"]).read_text())[
                        "scientific_model"]["networks"]
                    entry.pop("fitted")
                return entry
            entry = (compute() if args.only_time_dynamics
                     else checkpoint.get(tag, compute))
            print(tag, entry["status"], entry.get("stop"), entry.get("seconds"),
                  entry.get("iterations"), flush=True)
            report["dynamics"]["arms"][optimizer] = [entry]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if args.only_time_dynamics:
        return
    out_dir = ROOT / "target/neural_prediction_preview" if args.preview else STUDY / "reports"
    write(out_dir / ("neural_prediction_optimizers_preview.json" if args.preview
                     else "neural_prediction_optimizers.json"), report)
    print("wrote", out_dir)


def joint_stops():
    """Why the comparison's joint-simultaneous covariate fits that stopped short stopped: each is
    refitted as the comparison fitted it, its objective asserted equal to the recorded one, and the
    rejection reasons of its last iterations recorded."""
    comparison = json.loads((STUDY / "reports/neural_prediction_optimizers.json").read_text())
    fits = comparison["predeclared"]["fits"]
    stops = []
    tmp = Path(tempfile.mkdtemp(prefix="neural_prediction_joint_stops_"))
    try:
        truth = tmp / "cov_truth.model.json"
        covariate_truth(truth, 0.09)
        train = tmp / "cov_train.events.json"
        simulate_into(truth, covariate_design(200), train, 11)
        for arm, sd, gain in (("seeds", 1.0, None),
                              ("validated_penalty", comparison["covariate"]["validated_sd"], 0.01)):
            for k, recorded in enumerate(comparison["covariate"]["arms"][arm]["joint-simultaneous"]):
                if recorded["status"] != "ok" or recorded["stop"] != "other":
                    continue
                model, prior = tmp / f"{arm}{k}.model.json", tmp / f"{arm}{k}.prior.json"
                covariate_network(model, k + 1, gain=gain)
                weight_prior(model, prior, sd, "EFF_")
                out, _, error = run([MANTRA, "fit", model, train, "--optimizer",
                                     "joint-simultaneous", "--max-iterations",
                                     fits["max_iterations"], "--population-prior", prior],
                                    fits["timeout_seconds"], fits["memory_budget_bytes"])
                assert error is None, error
                result = json.loads(out)
                # The refit is the recorded fit: the same binary on the same inputs.
                assert result["objective"] == recorded["objective"], (arm, k)
                iterations = result["iterations"]
                tail = []
                for it in reversed(iterations):
                    if it.get("rejection_reason") is None:
                        break
                    tail.append(it["rejection_reason"])
                stops.append({"arm": arm, "seed": k + 1, "objective": result["objective"],
                              "iterations": len(iterations),
                              "final_rejection": tail[0] if tail else None,
                              "trailing_rejections": {r: tail.count(r) for r in sorted(set(tail))},
                              "gradient_norm": iterations[-1]["gradient_norm"]})
                print(arm, k + 1, stops[-1]["final_rejection"], stops[-1]["trailing_rejections"],
                      flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write(STUDY / "reports/neural_prediction_joint_stops.json",
          {"schema": "mantra.neural-prediction-joint-stops/v1", "provenance": provenance(ROOT),
           "comparison_provenance": comparison["provenance"], "stops": stops})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true",
                        help="reduced budgets, written under target/ (never the committed report)")
    parser.add_argument("--optimizers", action="store_true",
                        help="the optimizer comparison (predeclared_optimizers.json)")
    parser.add_argument("--only-time-dynamics", action="store_true",
                        help="with --optimizers: time the first optimizer's dynamics fit alone")
    parser.add_argument("--joint-stops", action="store_true",
                        help="refit the comparison's short-stopped joint-simultaneous covariate fits "
                             "and record why they stopped")
    args = parser.parse_args()
    if args.joint_stops:
        joint_stops()
        return
    if args.optimizers:
        optimizer_study(args)
        return
    declared = json.loads((STUDY / "predeclared.json").read_text())
    fits = dict(declared["fits"])
    seeds5, seeds3 = [1, 2, 3, 4, 5], [1, 2, 3]
    if args.preview:
        fits["max_iterations"] = 60
        seeds5, seeds3 = [1, 2], [1]
    out_dir = ROOT / "target/neural_prediction_preview" if args.preview else STUDY / "reports"
    stamp = provenance(ROOT)
    checkpoint = Checkpoint(ROOT / f"target/neural_prediction{'_preview' if args.preview else ''}"
                            ".checkpoint.json",
                            {k: stamp.get(k) for k in ("head", "working_tree_dirty")})
    report = {"schema": "mantra.neural-prediction-report/v1", "provenance": stamp,
              "predeclared": declared, "preview": args.preview, "covariate": {}, "dynamics": {}}
    tmp = Path(tempfile.mkdtemp(prefix="neural_prediction_"))
    try:
        # --- covariate scenario
        truth = tmp / "cov_truth.model.json"
        covariate_truth(truth, 0.09)
        train, held = tmp / "cov_train.events.json", tmp / "cov_held.events.json"
        simulate_into(truth, covariate_design(200), train, 11)
        simulate_into(truth, covariate_design(100, first=1000), held, 12)
        truth_nll, truth_typical = held_out(truth, held)
        cov = report["covariate"]
        cov["truth"] = {"held_out_nll": truth_nll, "typical": truth_typical,
                        "parameters": parameters_of(truth)}
        cov["held_out_covariates"] = [
            [r["value"] for r in json.loads(held.read_text())["records"]
             if r["kind"] == "covariate_value" and r["subject"] == s]
            for s in sorted({r["subject"] for r in json.loads(held.read_text())["records"]})]
        cov["training_covariates"] = [
            [r["value"] for r in json.loads(train.read_text())["records"]
             if r["kind"] == "covariate_value" and r["subject"] == s]
            for s in sorted({r["subject"] for r in json.loads(train.read_text())["records"]})]

        def covariate_fit(tag, build, events, sd=None, gain=None):
            def compute():
                model = tmp / f"{tag}.model.json"
                build(model)
                prior = None
                if sd is not None:
                    prior = tmp / f"{tag}.prior.json"
                    weight_prior(model, prior, sd, "EFF_")
                entry = fit(model, events, prior, fits, tmp, tag)
                if entry["status"] == "ok":
                    entry["held_out_nll"], entry["typical"] = held_out(entry["fitted"], held)
                    if "EFF_L1_W0_0" in entry["parameters"]:
                        entry["network_check"] = check_covariate_network(entry, held)
                return entry
            entry = checkpoint.get(tag, compute)
            print(tag, entry["status"], entry.get("stop"), entry.get("seconds"), flush=True)
            return entry

        arms = cov["arms"] = {}
        arms["mechanistic"] = [covariate_fit("cov_mech", covariate_mechanistic, train)]
        arms["power_law"] = [covariate_fit("cov_power", covariate_power_law, train)]
        arms["seeds"] = [covariate_fit(f"cov_seed{s}", lambda m, s=s: covariate_network(m, s),
                                       train, sd=1.0) for s in seeds5]
        replicates = []
        for r in seeds5:
            events = tmp / f"cov_rep{r}.events.json"
            simulate_into(truth, covariate_design(200), events, 20 + r)
            replicates.append(covariate_fit(f"cov_rep{r}", lambda m: covariate_network(m, 1),
                                            events, sd=1.0))
        arms["data_replicates"] = replicates
        # The validated penalty: fit on subjects 1-150, score 151-200.
        document = json.loads(train.read_text())
        first = {f"s{i:04d}" for i in range(1, 151)}
        fit150, val50 = tmp / "cov_fit150.events.json", tmp / "cov_val50.events.json"
        write(fit150, dict(document, records=[r for r in document["records"]
                                              if r["subject"] in first]))
        write(val50, dict(document, records=[r for r in document["records"]
                                             if r["subject"] not in first]))
        scores = {}
        for sd in (0.1, 0.3, 1.0, 3.0):
            values = []
            for s in seeds5:
                tag = f"cov_val_sd{sd}_seed{s}"

                def compute(s=s, sd=sd, tag=tag):
                    model = tmp / f"{tag}.model.json"
                    covariate_network(model, s, gain=0.01)
                    prior = tmp / f"{tag}.prior.json"
                    weight_prior(model, prior, sd, "EFF_")
                    entry = fit(model, fit150, prior, fits, tmp, tag)
                    if entry["status"] == "ok":
                        entry["validation_nll"] = json.loads(mantra(
                            "evaluate-population", entry["fitted"], val50))["objective"]
                    entry.pop("parameters", None)
                    return entry
                entry = checkpoint.get(tag, compute)
                if entry["status"] == "ok":
                    values.append(entry["validation_nll"])
            scores[str(sd)] = sum(values) / len(values) if values else None
        chosen = min((float(k) for k, v in scores.items() if v is not None),
                     key=lambda k: scores[str(k)])
        cov["validation"] = {"scores": scores, "chosen_sd": chosen}
        arms["validated_penalty"] = [
            covariate_fit(f"cov_validated_seed{s}",
                          lambda m, s=s: covariate_network(m, s, gain=0.01), train, sd=chosen)
            for s in seeds5]
        big = tmp / "cov_n1000.events.json"
        simulate_into(truth, covariate_design(1000), big, 31)
        arms["n1000"] = [covariate_fit(f"cov_n1000_seed{s}",
                                       lambda m, s=s: covariate_network(m, s), big, sd=1.0)
                         for s in seeds5]
        ladder = cov["ladder"] = {}
        for name, variance in (("cv30", 0.09), ("cv10", 0.01), ("cv3", 0.0009)):
            level_truth = tmp / f"cov_{name}_truth.model.json"
            covariate_truth(level_truth, variance)
            events = tmp / f"cov_{name}.events.json"
            simulate_into(level_truth, covariate_design(200), events, 11)
            ladder[name] = {"eta_cl_variance": variance, "fits": [
                covariate_fit(f"cov_{name}_seed{s}", lambda m, s=s: covariate_network(m, s),
                              events, sd=1.0) for s in seeds3]}

        # --- dynamics scenario
        dyn = report["dynamics"]
        ode_truth = tmp / "ode_truth.model.json"
        ode_mechanistic(ode_truth, ODE_TRUTH)
        sets = {"training": (ode_design(40, ODE_DOSES), 7),
                "held_out": (ode_design(20, ODE_DOSES, first=100), 8),
                "extrapolation": (ode_design(12, (1000.0,), first=200), 9)}
        paths = {}
        for name, (document, seed) in sets.items():
            paths[name] = tmp / f"ode_{name}.events.json"
            simulate_into(ode_truth, document, paths[name], seed)
        dyn["doses"] = {name: [r["amount"] for r in json.loads(paths[name].read_text())["records"]
                               if r["kind"] == "dose" and r["administration"] == "iv"]
                        for name in ("held_out", "extrapolation")}

        def readouts(fitted):
            out = {}
            for name in ("held_out", "extrapolation"):
                nll, typical = held_out(fitted, paths[name])
                out[name] = {"nll": nll, "typical": typical,
                             "curves": grid_curves(fitted, paths[name], "0:24:0.25")}
            return out

        dyn["truth"] = dict(readouts(ode_truth), parameters=parameters_of(ode_truth))

        def ode_fit(tag, build, sd=None):
            def compute():
                model = tmp / f"{tag}.model.json"
                build(model)
                prior = None
                if sd is not None:
                    prior = tmp / f"{tag}.prior.json"
                    weight_prior(model, prior, sd, "FLUX_")
                entry = fit(model, paths["training"], prior, fits, tmp, tag)
                if entry["status"] == "ok":
                    entry.update(readouts(entry["fitted"]))
                return entry
            entry = checkpoint.get(tag, compute)
            print(tag, entry["status"], entry.get("stop"), entry.get("seconds"), flush=True)
            return entry

        dyn["arms"] = {
            "mechanistic": [ode_fit("ode_mech", lambda m: ode_mechanistic(m, ODE_START))],
            "linear": [ode_fit("ode_linear", lambda m: ode_base(m, ODE_START))],
            "network": [ode_fit(f"ode_seed{s}", lambda m, s=s: ode_network(m, s), sd=1.0)
                        for s in seeds3],
        }
        # The network's declaration, for the renderer's evaluation of the learned flux.
        for entry in dyn["arms"]["network"] + arms["seeds"][:1]:
            if entry["status"] == "ok":
                entry["networks"] = json.loads(Path(entry["fitted"]).read_text())[
                    "scientific_model"]["networks"]
        for group in list(arms.values()) + [level["fits"] for level in ladder.values()]:
            for entry in group:
                if entry["status"] == "ok" and "networks" not in entry and \
                        "EFF_L1_W0_0" in entry["parameters"]:
                    entry["networks"] = json.loads(Path(entry["fitted"]).read_text())[
                        "scientific_model"]["networks"]
        for group in [*arms.values(), *dyn["arms"].values(),
                      *[level["fits"] for level in ladder.values()]]:
            for entry in group:
                entry.pop("fitted", None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    write(out_dir / ("neural_prediction_preview.json" if args.preview
                     else "neural_prediction.json"), report)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
