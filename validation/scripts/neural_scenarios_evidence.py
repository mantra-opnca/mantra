"""Issue #103: the network scenario study, run as `validation/neural_scenarios/predeclared.json`
declares it.

Five arms beyond the prediction and calibration studies (the same network written by hand, poor
starts, a nearly zero variance, held-out subjects outside the training covariates, a network feeding
a nonlinear ODE) and Stage A of the roughness-penalty question (the learned typical clearance's
bias over 20 data sets, by weight penalty and hidden width). Writes
`validation/neural_scenarios/reports/neural_scenarios.json` with every gate's verdict computed from
what ran. On demand (`just on-demand neural-scenarios`): about 1.5 to 2 hours. `--preview` runs one
data set per arm and a reduced Stage A into `target/neural_scenarios_preview.json`, never the
committed report.
"""

import argparse
import json
import math
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "validation/scripts"))
from evidence_provenance import provenance  # noqa: E402
from network_eval import evaluate as network_eval  # noqa: E402
from neural_calibration_evidence import GRID, SLICES, matrix, truth_clearance  # noqa: E402
from neural_prediction_evidence import (  # noqa: E402
    COVARIATES, GOLDEN, MANTRA, TRUE_CL, covariate_mechanistic, held_out, mantra, run,
    simulate_into, stop_of, weight_prior, write)

STUDY = ROOT / "validation/neural_scenarios"
OWN_STOPS = ("converged", "noise_floor", "no_step")


class Checkpoint:
    """Finished fits by key, one JSON line each, kept only for a run at the same clean head."""

    def __init__(self, path, stamp):
        self.path, self.stamp, self.done, self.lock = path, stamp, {}, threading.Lock()
        clean = not stamp.get("working_tree_dirty", True)
        if clean and path.exists():
            lines = path.read_text().splitlines()
            if lines and json.loads(lines[0]) == stamp:
                for line in lines[1:]:
                    entry = json.loads(line)
                    self.done[entry["key"]] = entry["value"]
                print(f"resuming {len(self.done)} finished entries from {path}", flush=True)
            else:
                path.unlink()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((json.dumps(stamp) + "\n").encode())

    def get(self, key, compute):
        with self.lock:
            if key in self.done:
                return self.done[key]
        value = compute()
        with self.lock:
            self.done[key] = value
            with self.path.open("ab") as out:
                out.write((json.dumps({"key": key, "value": value}) + "\n").encode())
        return value


# ----------------------------------------------------------------------------------------------
# Models


def base(path, cl):
    shutil.copy(ROOT / "fixtures/one_compartment_oral.model.json", path)
    if cl != 4.0:
        mantra("model", "set-parameter", path, "CL", "--value", cl)


def truth_model(path, near_singular=False):
    base(path, 4.0)
    mantra("model", "set-expression", path, "CL_i", "--expression", TRUE_CL)
    if near_singular:
        mantra("model", "set-covariance", path, "ETA_CL", "ETA_V", 0.0)
        mantra("model", "set-covariance", path, "ETA_V", "ETA_V", 0.0004)


def network_model(path, width, seed=1):
    base(path, 3.0)
    args = ["model", "add-network", path, "EFF", "--network-output", "EFFECT:1:positive",
            "--hidden", f"{width}:tanh", "--seed", seed, "--init-output-gain", 0.01]
    for name, unit, lo, hi in COVARIATES:
        args += ["--input", f"{name}:{unit}:{(lo + hi) / 2}:{(hi - lo) / 4}"]
    mantra(*args)
    reads = ", ".join(f"covariate({n})" for n, *_ in COVARIATES)
    mantra("model", "set-expression", path, "CL_i", "--expression",
           f"CL * network(EFF, [{reads}], EFFECT) * exp(ETA_CL)")


def hand_written(network_path, path):
    """`network_path`'s model with its network written out as ordinary expressions from the
    declaration (docs/neural-networks.md), the same parameters, and no network node."""
    package = json.loads(Path(network_path).read_text())
    model = package["scientific_model"]
    network = model.pop("networks")[0]

    def constant(value):
        return {"op": "constant", "value": value}

    def slot(entry):
        return ({"op": "fixed", "id": entry["parameter"]} if "parameter" in entry
                else constant(entry["constant"]))

    h = [{"op": "divide",
          "numerator": {"op": "subtract", "left": {"op": "covariate", "id": i["id"]},
                        "right": constant(i["center"])},
          "denominator": constant(i["scale"])} for i in network["inputs"]]
    for layer in network["layers"]:
        assert layer.get("skip_from") is None
        fan_in, out = len(h), []
        for j in range(layer["width"]):
            terms = [{"op": "multiply", "args": [slot(layer["weights"][j * fan_in + k]), h[k]]}
                     for k in range(fan_in)]
            if layer.get("bias"):
                terms.append(slot(layer["bias"][j]))
            z = {"op": "add", "args": terms}
            act = layer["activation"]
            out.append(z if act == "identity" else {"op": act, "arg": z})
        h = out
    output = network["outputs"][0]
    raw = h[0]
    y = raw if output["transform"] == "identity" else {
        "op": "log1p", "arg": {"op": "exp", "arg": raw}}
    effect = {"op": "add", "args": [constant(output.get("offset", 0.0)),
                                    {"op": "multiply", "args": [constant(output["scale"]), y]}]}
    for entry in model["individual_parameters"]:
        if entry["id"] == "CL_i":
            entry["expression"] = {"op": "multiply", "args": [
                {"op": "fixed", "id": "CL"}, effect,
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}
    write(path, package)


def scaled_start(network_path, path, factor, cl):
    package = json.loads(Path(network_path).read_text())
    for p in package["scientific_model"]["parameters"]:
        if p["id"].startswith("EFF_"):
            p["value"] *= factor
        elif p["id"] == "CL":
            p["value"] = cl
    write(path, package)


def ode_component(path):
    """Replaces the oral one-compartment component with a depot-and-central generic_ode whose
    elimination saturates: CL/V * C / (1 + C / (2 V))."""
    package = json.loads(Path(path).read_text())
    model = package["scientific_model"]

    def ind(i):
        return {"op": "individual", "id": i}

    def state(i):
        return {"op": "state", "id": i}

    absorption = {"op": "multiply", "args": [ind("Ka_i"), state("Depot")]}
    elimination = {"op": "divide",
                   "numerator": {"op": "multiply", "args": [
                       {"op": "divide", "numerator": ind("CL_i"), "denominator": ind("V_i")},
                       state("Central")]},
                   "denominator": {"op": "add", "args": [
                       {"op": "constant", "value": 1.0},
                       {"op": "divide", "numerator": state("Central"),
                        "denominator": {"op": "multiply", "args": [
                            ind("V_i"), {"op": "constant", "value": 2.0}]}}]}}
    model["components"] = [{
        "id": "PK", "kind": "generic_ode", "compartments": ["Depot", "Central"],
        "derivatives": [{"op": "negate", "arg": absorption},
                        {"op": "subtract", "left": absorption, "right": elimination}],
        "dosing": {"mode": "routes",
                   "extravascular": {"compartment": "Depot", "kind": "direct"}}}]
    model["endpoints"][0]["prediction"] = {"compartment": {"id": "Central"}}
    write(path, package)


# ----------------------------------------------------------------------------------------------
# Designs, fits and measures


def design(subjects, first=0, ranges=None):
    """`covariate_design`'s low-discrepancy spread, with `ranges` overriding a covariate's
    (lower, upper)."""
    ranges = ranges or {}
    records, row = [], 0
    for i in range(subjects):
        subject = f"s{first + i + 1:04d}"
        for c, (name, _, lo, hi) in enumerate(COVARIATES):
            lo, hi = ranges.get(name, (lo, hi))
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


def typical(scientific_model, points, network=None):
    """The typical clearance at `points` of a fitted model: by its network (or `network`, the
    declaration a hand-written model was written from), else by the mechanistic form."""
    p = {q["id"]: q["value"] for q in scientific_model["parameters"]}
    x = matrix(points)
    declared = scientific_model.get("networks") or ([network] if network else None)
    if declared:
        values = dict(scientific_model, networks=declared)
        return p["CL"] * network_eval(values, "EFF", x)[:, 0]
    wt, crcl = x[:, 0], x[:, 2]
    return (p["CL"] * (wt / 70.0) ** p["THETA_WT"]
            * (p["F0"] + (1.0 - p["F0"]) * crcl ** 2 / (p["C50"] ** 2 + crcl ** 2)))


def objective_at(model, events):
    return json.loads(mantra("evaluate-population", model, events))["objective"]


def fit(model, events, prior, fits, tmp, tag, uncertainty=True, timeout=None, network=None,
        extra=()):
    argv = [MANTRA, "fit", model, events, "--optimizer", fits["optimizer"],
            "--max-iterations", fits["max_iterations"], "--threads", fits["threads"], *extra]
    if prior is not None:
        argv += ["--population-prior", prior]
    if not uncertainty:
        argv += ["--no-uncertainty"]
    out, seconds, error = run(argv, timeout or fits["timeout_seconds"], fits["memory_budget_bytes"])
    if error:
        return {"status": error if error in ("timeout", "memory_budget") else "failed",
                "error": error, "seconds": round(seconds, 1)}
    result = json.loads(out)
    package = json.loads(Path(model).read_text())
    package["scientific_model"] = result["model"]
    fitted = tmp / f"{tag}.fitted.model.json"
    write(fitted, package)
    entry = {"status": "ok", "seconds": round(seconds, 1), "objective": result["objective"],
             "iterations": len(result["iterations"]),
             "stop": stop_of(result, fits["max_iterations"]),
             "gradient_realization": result.get("gradient_realization"),
             "parameters": {p["id"]: p["value"] for p in result["model"]["parameters"]},
             "omega": result["model"]["random_effects"][0]["covariance"],
             "grid": typical(result["model"], GRID, network).tolist(),
             "crcl_slice": typical(result["model"], SLICES["CRCL"], network).tolist(),
             "fitted": str(fitted)}
    if uncertainty:
        entry["uncertainty"] = (
            {"status": "unavailable", "reason": result["uncertainty_unavailable"]}
            if result.get("uncertainty_unavailable") else
            {"status": "ok", "qualified": result["uncertainty"]["qualification"]["qualified"]}
            if result.get("uncertainty") else {"status": "none"})
    return entry


def own_stop(entry):
    return entry["status"] == "ok" and entry["stop"] in OWN_STOPS


# ----------------------------------------------------------------------------------------------
# The study


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", action="store_true",
                        help="one data set per arm and a reduced Stage A, under target/")
    args = parser.parse_args()
    declared = json.loads((STUDY / "predeclared.json").read_text())
    fits = dict(declared["fits"])
    stage = declared["penalty_and_size"]
    n_hand, n_sing, n_extra, n_stage = 3, 5, 5, 20
    seeds = [1, 2, 3, 4, 5]
    widths, sds = stage["widths"], stage["penalty_sd"]
    if args.preview:
        n_hand, n_sing, n_extra, n_stage, seeds = 1, 1, 1, 3, [1, 2]
        widths, sds = [3, 5], [0.3, None]
        fits["max_iterations"] = 300
    stamp = provenance(ROOT)
    tag = "_preview" if args.preview else ""
    checkpoint = Checkpoint(ROOT / f"target/neural_scenarios{tag}.checkpoint.jsonl",
                            {k: stamp.get(k) for k in ("head", "working_tree_dirty")})
    tmp = Path(tempfile.mkdtemp(prefix="neural_scenarios_"))
    pool = ThreadPoolExecutor(fits["concurrent_fits"])
    try:
        truth, singular = tmp / "truth.model.json", tmp / "singular.model.json"
        truth_model(truth)
        truth_model(singular, near_singular=True)
        mechanistic = tmp / "mechanistic.model.json"
        covariate_mechanistic(mechanistic)
        nets, priors = {}, {}
        for width in sorted(set(widths) | {5}):
            nets[width] = tmp / f"net{width}.model.json"
            network_model(nets[width], width)
            for sd in sds:
                if sd is not None:
                    priors[(width, sd)] = tmp / f"net{width}_sd{sd}.prior.json"
                    weight_prior(nets[width], priors[(width, sd)], sd, "EFF_")
        net5, prior5 = nets[5], priors.get((5, 0.3))
        if prior5 is None:
            prior5 = tmp / "net5_sd0.3.prior.json"
            weight_prior(net5, prior5, 0.3, "EFF_")
        declaration5 = json.loads(net5.read_text())["scientific_model"]["networks"][0]

        def data(kind, r, model, subjects, first=0, ranges=None, seed=None):
            path = tmp / f"{kind}{r}.events.json"
            if not path.exists():
                simulate_into(model, design(subjects, first, ranges), path, seed)
            return path

        def submit(key, compute):
            return pool.submit(lambda: checkpoint.get(key, compute))

        report = {"schema": "mantra.neural-scenarios-report/v1", "provenance": stamp,
                  "predeclared": declared, "preview": args.preview, "arms": {}}

        # Every fit is submitted first, so the pool is never idle, and collected after.
        # --- hand_written
        hand = tmp / "hand.model.json"
        hand_written(net5, hand)
        hand_jobs = {}
        for r in range(1, n_hand + 1):
            train = data("train", r, truth, 200, seed=5000 + r)
            data("held", r, truth, 100, first=1000, seed=6000 + r)
            for arm, model in (("network", net5), ("hand", hand)):
                # Without a network node lbfgs would take the full closure's gradient: the
                # hand-written fit takes the forward-jet implicit adjoint, the same objective's.
                extra = (("--laplace-gradient-backend", "implicit-adjoint") if arm == "hand"
                         else ())
                hand_jobs[(r, arm)] = submit(
                    f"hand/{arm}/{r}",
                    lambda m=model, t=train, a=arm, r=r, x=extra: dict(
                        fit(m, t, prior5, fits, tmp, f"hand_{a}{r}", network=declaration5,
                            timeout=3600, extra=x),
                        start_objective=objective_at(m, t)))

        # --- poor_start
        train1 = data("train", 1, truth, 200, seed=5001)
        good, poor = {}, {}
        for s in seeds:
            seeded = tmp / f"net5_seed{s}.model.json"
            network_model(seeded, 5, seed=s)
            bad = tmp / f"net5_seed{s}_poor.model.json"
            scaled_start(seeded, bad, 3.0, 12.0)
            good[s] = submit(f"poor/good/{s}",
                             lambda m=seeded, s=s: fit(m, train1, prior5, fits, tmp, f"good{s}"))
            poor[s] = submit(f"poor/poor/{s}",
                             lambda m=bad, s=s: fit(m, train1, prior5, fits, tmp, f"poor{s}"))

        # --- near_singular_omega
        singular_jobs = {}
        for r in range(1, n_sing + 1):
            events = data("singular", r, singular, 200, seed=5100 + r)
            singular_jobs[r] = submit(f"singular/{r}", lambda e=events, r=r: fit(
                net5, e, prior5, fits, tmp, f"singular{r}"))

        # --- crcl_extrapolation
        extra_jobs = {}
        for r in range(1, n_extra + 1):
            train = data("extra_train", r, truth, 200, ranges={"CRCL": (30.0, 100.0)},
                         seed=5200 + r)
            data("extra_held", r, truth, 100, first=1000, ranges={"CRCL": (100.0, 150.0)},
                 seed=6200 + r)
            for arm, model, prior in (("network", net5, prior5),
                                      ("mechanistic", mechanistic, None)):
                extra_jobs[(r, arm)] = submit(
                    f"extra/{arm}/{r}",
                    lambda m=model, t=train, p=prior, a=arm, r=r: fit(
                        m, t, p, fits, tmp, f"extra_{a}{r}", uncertainty=False))

        # --- ode_bottleneck_fit
        ode_truth, ode_net = tmp / "ode_truth.model.json", tmp / "ode_net.model.json"
        shutil.copy(truth, ode_truth)
        ode_component(ode_truth)
        shutil.copy(net5, ode_net)
        ode_component(ode_net)
        ode_train = data("ode_train", 1, ode_truth, 200, seed=5301)
        ode = submit("ode/1", lambda: fit(ode_net, ode_train, prior5, fits, tmp, "ode",
                                          uncertainty=False, timeout=3600))

        # --- penalty_and_size (Stage A)
        stage_jobs = {}
        for r in range(1, n_stage + 1):
            train = data("train", r, truth, 200, seed=5000 + r)
            stage_jobs[("mechanistic", None, r)] = submit(
                f"stage/mechanistic/{r}",
                lambda t=train, r=r: fit(mechanistic, t, None, fits, tmp, f"stage_mech{r}",
                                         uncertainty=False))
            for width in widths:
                for sd in sds:
                    stage_jobs[(width, sd, r)] = submit(
                        f"stage/{width}/{sd}/{r}",
                        lambda t=train, w=width, sd=sd, r=r: fit(
                            nets[w], t, priors.get((w, sd)), fits, tmp,
                            f"stage_{w}_{sd}_{r}", uncertainty=False))

        # --- collect
        hand_rows = []
        for r in range(1, n_hand + 1):
            nw, hw = hand_jobs[(r, "network")].result(), hand_jobs[(r, "hand")].result()
            train, held = tmp / f"train{r}.events.json", tmp / f"held{r}.events.json"
            row = {"data_set": r, "network": nw, "hand": hw,
                   "start_gap": abs(nw["start_objective"] - hw["start_objective"])
                   / max(1.0, abs(nw["start_objective"]))}
            if nw["status"] == "ok":
                at_network = tmp / f"hand_at_network{r}.model.json"
                package = json.loads(hand.read_text())
                for p in package["scientific_model"]["parameters"]:
                    p["value"] = nw["parameters"][p["id"]]
                package["scientific_model"]["random_effects"][0]["covariance"] = nw["omega"]
                write(at_network, package)
                a = objective_at(Path(nw["fitted"]), train)
                b = objective_at(at_network, train)
                row["estimate_gap"] = abs(a - b) / max(1.0, abs(a))
                row["network_held_out"] = held_out(Path(nw["fitted"]), held)[0]
            if hw["status"] == "ok":
                row["hand_held_out"] = held_out(Path(hw["fitted"]), held)[0]
            row["network"], row["hand"] = strip(nw), strip(hw)
            hand_rows.append(row)
            print("hand", r, row["start_gap"], row.get("estimate_gap"), flush=True)
        report["arms"]["hand_written"] = hand_rows
        report["arms"]["poor_start"] = {
            "good": {s: strip(f.result()) for s, f in good.items()},
            "poor": {s: strip(f.result()) for s, f in poor.items()}}
        report["arms"]["near_singular_omega"] = {
            r: strip(f.result()) for r, f in singular_jobs.items()}
        rows = []
        for r in range(1, n_extra + 1):
            held = tmp / f"extra_held{r}.events.json"
            row = {"data_set": r, "truth_held_out": held_out(truth, held)[0]}
            for arm in ("network", "mechanistic"):
                entry = dict(extra_jobs[(r, arm)].result())
                if entry["status"] == "ok":
                    entry["held_out"] = held_out(Path(entry["fitted"]), held)[0]
                row[arm] = strip(entry)
            rows.append(row)
        report["arms"]["crcl_extrapolation"] = rows
        report["arms"]["ode_bottleneck_fit"] = strip(ode.result())
        report["penalty_and_size"] = [
            {"width": w, "penalty_sd": sd, "data_set": r, **strip(f.result())}
            for (w, sd, r), f in stage_jobs.items()]
        report["truth_grid"] = truth_clearance(GRID).tolist()
        report["truth_crcl_slice"] = truth_clearance(SLICES["CRCL"]).tolist()
        report["predeclared_slice"] = SLICES["CRCL"]
        report["gates"] = gates(report, declared)
        out = (ROOT / "target/neural_scenarios_preview.json" if args.preview
               else STUDY / "reports/neural_scenarios.json")
        write(out, report)
        print("wrote", out, flush=True)
    finally:
        pool.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


def strip(entry):
    return {k: v for k, v in entry.items() if k != "fitted"}


def gates(report, declared):
    arms = report["arms"]
    out = {}
    hand = arms["hand_written"]
    out["H1"] = all(row["start_gap"] <= 1e-12 and row.get("estimate_gap", 1.0) <= 1e-12
                    for row in hand)
    out["H2"] = all("network_held_out" in row and "hand_held_out" in row
                    and abs(row["hand_held_out"] - row["network_held_out"])
                    <= 0.01 * abs(row["network_held_out"]) for row in hand)
    good = [e for e in arms["poor_start"]["good"].values() if e["status"] == "ok"]
    poor = list(arms["poor_start"]["poor"].values())
    ceiling = max(e["objective"] for e in good) if good else None
    out["P1"] = sum(own_stop(e) for e in poor) >= 4
    out["P2"] = ceiling is not None and sum(
        e["status"] == "ok" and e["objective"] <= ceiling + 1e-6 * max(1.0, abs(ceiling))
        for e in poor) >= 4
    singular = list(arms["near_singular_omega"].values())
    out["N1"] = all(e["status"] == "ok" and math.isfinite(e["objective"]) for e in singular)
    out["N2"] = sum(e["status"] == "ok" and e["omega"][1][1] < 0.01 for e in singular) >= 4
    out["N3"] = all(e["status"] == "ok" and e["uncertainty"]["status"] in ("ok", "unavailable")
                    for e in singular)
    rows = arms["crcl_extrapolation"]
    i130 = next(i for i, p in enumerate(GRID) if p["WT"] == 70.0 and p["CRCL"] == 130.0)
    truth130 = truth_clearance([GRID[i130]])[0]

    def ok(row):
        return row["network"]["status"] == "ok" and row["mechanistic"]["status"] == "ok"
    out["X1"] = sum(ok(r) and r["network"]["held_out"] - r["truth_held_out"]
                    > r["mechanistic"]["held_out"] - r["truth_held_out"] for r in rows) >= 4
    out["X2"] = sum(ok(r) and abs(r["network"]["grid"][i130] - truth130)
                    > abs(r["mechanistic"]["grid"][i130] - truth130) for r in rows) >= 4
    ode = arms["ode_bottleneck_fit"]
    out["O1"] = ode.get("gradient_realization") == "network_reverse"
    out["O2"] = own_stop(ode)
    out = {k: bool(v) for k, v in out.items()}
    out["stage_a"] = stage_a(report)
    return out


def stage_a(report):
    """Each arm's bias at every grid point over its data sets, and whether it is unbiased by the
    declared rule."""
    truth = np.array(report["truth_grid"])
    arms = {}
    for entry in report["penalty_and_size"]:
        arms.setdefault((entry["width"], entry["penalty_sd"]), []).append(entry)
    out = []
    for (width, sd), entries in arms.items():
        ok = [e for e in entries if e["status"] == "ok"]
        rel = np.array([np.array(e["grid"]) / truth - 1.0 for e in ok])
        mean = rel.mean(axis=0) if len(ok) else np.full(len(truth), np.nan)
        se = rel.std(axis=0, ddof=1) / math.sqrt(len(ok)) if len(ok) > 1 else np.full(
            len(truth), np.nan)
        spread = rel.std(axis=0, ddof=1) if len(ok) > 1 else np.full(len(truth), np.nan)
        unbiased = bool(len(ok) == len(entries) and np.all(
            (np.abs(mean) <= 2 * se) | (np.abs(mean) <= 0.05)))
        steady = bool(len(ok) > 1 and np.all(spread <= 0.10))
        out.append({"width": width, "penalty_sd": sd, "fits": len(entries), "ok": len(ok),
                    "own_stops": sum(own_stop(e) for e in entries),
                    "mean_bias": mean.tolist(), "standard_error": se.tolist(),
                    "largest_bias": float(np.max(np.abs(mean))),
                    "largest_sd": float(np.max(spread)), "unbiased": unbiased, "steady": steady,
                    "answers": unbiased and steady})
    return out


if __name__ == "__main__":
    main()
