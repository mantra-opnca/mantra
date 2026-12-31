#!/usr/bin/env python3
"""`mantra qsp` against an external benchmark: Fujita et al. (2010) from the PEtab collection (#329).

Fujita_SciSignal2010 (Benchmarking-Initiative/Benchmark-Models-PEtab, pinned commit below) is an
EGF-EGFR-Akt-S6 mass-action network of nine species and eleven reactions, measured as three scaled
totals under six step doses of EGF. The collection licenses its own content under BSD-3-Clause and
refers models and data to the original publication (Sci. Signal. 3(132):ra56,
doi:10.1126/scisignal.2000810), so none of its files is committed here: this script fetches them
at the pinned commit, refuses any whose sha256 differs from the pinned digest, and writes MANTRA's
inputs in a temporary directory.

What is committed is MANTRA's own transcription: `validation/qsp_calibration/fujita/model.json`
(built by `build.sh` with `mantra model` commands, every value 1.0) and this script. From the
fetched tables the script writes the protocol (one experiment per measured condition, EGF_0,
EGF_rate and EGF_end as covariates), the measurements (each record's known noise SD as the
`WeightedResidualCost` weight `1/sigma^2`) and the package at the published nominal values.

The benchmark's law is a Gaussian with a known SD per record, which is `WeightedResidualCost` on
the identity scale with `known_inverse_variance` weights up to a constant:

    log L = -(C + sum_i 0.5 * ln(2 pi sigma_i^2)).

That identity is how the cost is compared with a log likelihood; the cost is never called one.

Checked, with tolerances stated before the run (`TOLERANCES`):

1. Trajectories: `mantra qsp simulate` at the nominal values against a scipy Radau solution of the
   right-hand side written by hand below (rtol 1e-12), at every measured time.
2. The objective at the nominal values: MANTRA's cost, through the identity, against the reference
   log likelihood AMICI's benchmark tests record for this problem (an independent CVODES value),
   and against the same identity over the oracle's predictions.
3. Calibration: a local `WeightedResidualCost` fit from the nominal values does not move the cost
   by more than the tolerance (the nominal values are the published optimum), a multistart over
   the collection's own box, `[1e-8, 1e8]` for every parameter, reaches it from random starts, and
   a second, local multistart (starts within two decades of each nominal value) reaches it too.

    qsp_fujita.py [ROOT]            run the study (needs network access to github.com)
    qsp_fujita.py [ROOT] --check    check the README against the report only
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe, stamp  # noqa: E402
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/qsp_calibration")
PACKAGE = LAYER / "fujita" / "model.json"
REPORT = LAYER / "reports" / "fujita_petab.json"
FIT_FIGURE = LAYER / "assets" / "fujita_fit.svg"
WATERFALL_FIGURE = LAYER / "assets" / "fujita_waterfall.svg"

REPOSITORY = "https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab"
COMMIT = "49900951a5594a757ad5e651684c7f0a59272881"
PROBLEM = "problems/Fujita_SciSignal2010/v1"
FILES = {
    "conditions.tsv": "8c03ee64c2b66fb62a93dfa0cf55e115bc73d260f5094d13780f1896058e8922",
    "measurements.tsv": "1b954ea16f0c4dc8248337c46b5af5b9da09bda6494494805d07879a13625889",
    "observables.tsv": "d0f72fc7391d5b56923f1b7d441962872b61fb812a27d0392f8f6b2520b7b06d",
    "parameters.tsv": "ad8605c9dc3626b8e03fb562ff1284cab3c7fde79be42eba210c5a2db189f7f7",
    "model.xml": "7c98367f2210b1d10b3e3edbb9d80153f8f010b7f222c6899b5d94bbf44cc6b8",
}
# AMICI's benchmark tests (AMICI-dev/AMICI, tests/benchmark_models/benchmark_models.yaml at the
# commit below) record this log likelihood at the problem's nominal parameters.
AMICI_COMMIT = "3470cbae9a696a4c687b95873d1bc1b498772d0f"
AMICI_LLH = 53.08377736998929

# Stated before the first run.
TOLERANCES = {
    # Relative difference of each prediction from the oracle's, floored at 1e-12 absolute.
    "trajectory_relative": 1e-6,
    # |log L(MANTRA) - log L(AMICI)| and |log L(MANTRA) - log L(oracle)|, nats.
    "llh_vs_amici": 1e-3,
    "llh_vs_oracle": 1e-5,
    # How far a local fit from the nominal values may lower the cost: a fit that finds a lower
    # optimum than the published one is reported, not hidden.
    "local_fit_improvement": 1e-3,
    # A multistart reaches the published optimum when its best cost is within this of the cost at
    # the nominal values.
    "multistart_reach": 1e-2,
}
STARTS = 50
REPRESENTATIVES = 10
# Each fit's iteration budget: the trust region creeps along this model's curved valleys (#413).
POLISH_ITERATIONS = 1000
# The global multistart's start whose polish was probed alone, under rtr's Riemannian step, before
# this run's step and gradient settings were chosen (issues #413, #414). A polish from it that reaches
# the optimum is not evidence from an unknown start.
PROBE_START = 29
# How often searches from unknown starts reach the optimum, from a scratch comparison recorded on issue
# #413 (not this study's report): every method tried reaches it rarely, so the README states the rate
# beside fides's from the same starts instead of calling any routine adequate or inadequate.
UNKNOWN_START_COMPARISON = (
    "From unknown starts, this optimum is found rarely by every method tried here and in the published "
    "benchmarks. In a scratch comparison (#413), a multistart polishing every start under the conventional "
    "trust-region step reached it in 2 of 250 polishes (2 of 5 runs of 50); fides from the same starts "
    "reached it in 3 of the 58 it could evaluate, against MANTRA's 2 of the same 100. Population searches "
    "(GAGE, CMA-ES) did not reach it in 121 polishes. A large multistart with a bound-aware trust-region "
    "polish is the established practice, and MANTRA's matches it; no method, here or published, makes a "
    "single fit from an unknown start reliable. "
)
# The declared stop test (`predicted_decrease_tolerance`, cost units; `docs/qsp.md`, "When it
# stops"): a fit is converged where the decrease a full step predicts, g'G^-1 g / 2, is below it.
# Under these known-variance weights a cost unit is a log-likelihood unit, so this is about 0.5% of
# the 1.92 a 95% profile interval spans. The trust region's own test (a norm below 1e-8, a
# predicted decrease near 5e-17) is far below the cost's evaluation noise under SEARCH, about 3e-6:
# in a run stopped before this one, the local fit ended on a collapsed radius after 975 iterations
# with 3e-3 still predicted, and every polish could only end on its budget or a collapsed radius.
# Chosen after that run, before this one.
PREDICTED_DECREASE = 1e-2
SEED = 2010
LOWER, UPPER = 1e-8, 1e8
# The local search's box: this many decades either side of each nominal value, inside the
# collection's box. It tests the polish near the published optimum, not a global search.
LOCAL_DECADES = 2.0


def fetch(directory):
    sources = []
    for name, digest in FILES.items():
        url = f"https://raw.githubusercontent.com/Benchmarking-Initiative/Benchmark-Models-PEtab/{COMMIT}/{PROBLEM}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
        found = hashlib.sha256(body).hexdigest()
        if found != digest:
            raise SystemExit(f"{name} at {COMMIT[:10]} has sha256 {found}, not the pinned {digest}")
        (directory / name).write_bytes(body)
        sources.append({"file": f"{PROBLEM}/{name}", "sha256": found})
    return sources


def tsv(path):
    return list(csv.DictReader(io.StringIO(path.read_text()), delimiter="\t"))


def inputs(directory, package):
    """MANTRA's protocol, measurements, nominal package and requests from the fetched tables."""
    conditions = {row["conditionId"]: row for row in tsv(directory / "conditions.tsv")}
    measurements = tsv(directory / "measurements.tsv")
    parameters = tsv(directory / "parameters.tsv")
    for row in measurements:
        if row.get("preequilibrationConditionId"):
            raise SystemExit("a pre-equilibrated record: not part of this translation")
        float(row["noiseParameters"])  # a numeric SD; an estimated one is not translated
    measured = sorted({row["simulationConditionId"] for row in measurements})
    times = {}
    for row in measurements:
        key = (row["simulationConditionId"], row["observableId"])
        times.setdefault(key, set()).add(float(row["time"]))
    covariates = [
        ("EGF_0", "ng/mL", "EGF_0"),
        ("EGF_rate", "ng/(mL.s)", "EGF_rate"),
        ("EGF_end", "s", "EGF_end"),
    ]
    protocol = {
        "schema_version": "mantra.qsp-protocol/v1alpha1",
        "id": "fujita-egf-steps",
        "context_of_use": {
            "question": "Does MANTRA reproduce the Fujita_SciSignal2010 benchmark's trajectories, objective and optimum?",
            "intended_outputs": ["pAkt_tot", "pEGFR_tot", "pS6_tot"],
        },
        "units": {"time": "s", "amount": "1", "concentration": "1"},
        "covariates": [
            {
                "id": cid,
                "value": {"type": "numeric", "unit": unit, "lower": 0.0},
                "missingness": {"policy": "forbidden"},
            }
            for cid, unit, _ in covariates
        ],
        "conditions": [
            {
                "id": cid,
                "description": conditions[cid]["conditionName"],
                "values": {name: float(conditions[cid][column]) for name, _, column in covariates},
            }
            for cid in measured
        ],
        "experiments": [
            {
                "id": cid,
                "condition": cid,
                "split": "calibration",
                "initial_state": {"policy": "declared"},
                "outputs": [
                    {"endpoint": endpoint, "times": sorted(times[(cid, endpoint)])}
                    for endpoint in ("pAkt_tot", "pEGFR_tot", "pS6_tot")
                    if (cid, endpoint) in times
                ],
            }
            for cid in measured
        ],
    }
    rows = [
        {
            "experiment": row["simulationConditionId"],
            "endpoint": row["observableId"],
            "time": float(row["time"]),
            "weight": 1.0 / float(row["noiseParameters"]) ** 2,
            "record": {"kind": "observation", "value": float(row["measurement"])},
        }
        for row in measurements
    ]
    document = {
        "schema_version": "mantra.qsp-measurements/v1alpha1",
        "protocol": protocol["id"],
        "rows": rows,
    }
    nominal = {row["parameterId"]: float(row["nominalValue"]) for row in parameters}
    model = json.loads(package.read_text())
    declared = {p["id"] for p in model["scientific_model"]["parameters"] if p["role"] == "structural"}
    if declared != set(nominal):
        raise SystemExit(f"the package's parameters {sorted(declared ^ set(nominal))} differ from the table's")
    for parameter in model["scientific_model"]["parameters"]:
        if parameter["id"] in nominal:
            parameter["value"] = nominal[parameter["id"]]
    residuals = [p["id"] for p in model["scientific_model"]["parameters"] if p["role"] == "residual"]
    sds = [float(row["noiseParameters"]) for row in measurements]
    files = {
        "protocol.json": protocol,
        "measurements.json": document,
        "nominal.model.json": model,
    }
    for name, value in files.items():
        (directory / name).write_bytes((json.dumps(value, indent=2) + "\n").encode())
    return nominal, residuals, sds, rows


def request(residuals, **extra):
    value = {
        "schema_version": "mantra.qsp-calibration-request/v1alpha1",
        "objective": {
            "kind": "weighted_residual_cost",
            "transform": "identity",
            "variance_meaning": "known_inverse_variance",
            "weights": [],
        },
        "held": {
            "schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": r} for r in residuals],
        },
        "dependence": "independent_records",
        "failure_policy": "refuse_trial",
        "optimizer": "rtr",
    }
    value.update(extra)
    return value


def mantra(root, args, directory):
    started = time.perf_counter()
    done = subprocess.run(
        [str(root / "target" / "release" / "mantra"), *args],
        cwd=directory,
        capture_output=True,
        text=True,
    )
    seconds = time.perf_counter() - started
    if done.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed:\n{done.stderr}")
    return seconds


# ---- the oracle: the network written by hand from the SBML's kinetic laws -------------------


def oracle(nominal, condition, output_times):
    import numpy as np
    from scipy.integrate import solve_ivp

    p = nominal
    egf0, rate, end = (float(condition[k]) for k in ("EGF_0", "EGF_rate", "EGF_end"))

    def egf(t):
        return egf0 + rate * t if t <= end else 0.0

    def rhs(t, y):
        egfr, pegfr, pegfr_akt, akt, pakt, s6, pakt_s6, ps6, egf_egfr = y
        e = egf(t)
        v1 = e * egfr * p["reaction_1_k1"] - egf_egfr * p["reaction_1_k2"]
        v2 = akt * pegfr * p["reaction_2_k1"] - pegfr_akt * p["reaction_2_k2"]
        v3 = pegfr_akt * p["reaction_3_k1"]
        v4 = pegfr * p["reaction_4_k1"]
        v5 = s6 * pakt * p["reaction_5_k1"] - pakt_s6 * p["reaction_5_k2"]
        v6 = pakt_s6 * p["reaction_6_k1"]
        v7 = pakt * p["reaction_7_k1"]
        v8 = ps6 * p["reaction_8_k1"]
        v9 = egf_egfr * p["reaction_9_k1"]
        v10 = egfr * p["EGFR_turnover"]
        v11 = 68190.0 * p["EGFR_turnover"]
        return [
            -v1 - v10 + v11,
            -v2 + v3 - v4 + v9,
            v2 - v3,
            -v2 + v7,
            v3 - v5 + v6 - v7,
            -v5 + v8,
            v5 - v6,
            v6 - v8,
            v1 - v9,
        ]

    y0 = [p["init_EGFR"], 0.0, 0.0, p["init_AKT"], 0.0, p["init_S6"], 0.0, 0.0, 0.0]
    horizon = max(output_times)
    stops = sorted({0.0, horizon, *([end] if 0.0 < end < horizon else [])})
    values = {}
    state = np.array(y0, dtype=float)
    for a, b in zip(stops, stops[1:]):
        inside = [t for t in output_times if a <= t <= b]
        sol = solve_ivp(
            rhs, (a, b), state, method="Radau", rtol=1e-12, atol=1e-14, t_eval=inside, dense_output=False
        )
        if not sol.success:
            raise SystemExit(f"the oracle failed: {sol.message}")
        for k, t in enumerate(sol.t):
            values[float(t)] = sol.y[:, k].copy()
        state = sol.y[:, -1] if len(sol.t) and sol.t[-1] == b else solve_ivp(
            rhs, (a, b), state, method="Radau", rtol=1e-12, atol=1e-14
        ).y[:, -1]
    if 0.0 in output_times:
        values[0.0] = np.array(y0, dtype=float)
    out = {}
    for t, y in values.items():
        egfr, pegfr, pegfr_akt, akt, pakt, s6, pakt_s6, ps6, egf_egfr = y
        out[t] = {
            "pAkt_tot": p["scaling_pAkt_tot"] * (pakt + pakt_s6),
            "pEGFR_tot": p["scaling_pEGFR_tot"] * (pegfr + pegfr_akt),
            "pS6_tot": p["scaling_pS6_tot"] * ps6,
        }
    return out


# ---- the study --------------------------------------------------------------------------------

# The comparison's declared solver tolerances. Under the defaults (rtol 1e-8, atol 1e-10) `pS6`,
# about 1e-5 and observed times about 8e4, carries a relative error near 1e-5 from the absolute
# tolerance alone; the default run is recorded beside the declared one, never checked.
TIGHT = ["--generic-ode-rtol", "1e-10", "--generic-ode-atol", "1e-14"]

# The searches' tolerances, chosen on probes of one polish from the best of the global search's 50
# starts (1000 iterations each), before this study was recorded. Under the defaults (atol 1e-10)
# the value is too noisy for the trust region's small predicted decreases and the radius collapsed
# after 6 accepted steps; at 1e-9 / 1e-13 the polish stopped on a plateau; under TIGHT one polish
# crawled for 10 minutes and the next one's first sensitivity solve did not return in 20. At
# 1e-8 / 1e-12 the polish accepted 899 of 1000 trials. Each search's best point is evaluated again
# under TIGHT, and only that value is compared with the published optimum.
#
# Issues #413/#414, chosen after the previous run (no polish from the collection's box reached the
# published optimum) and before this one, from a probe of start 29 of that run alone: the first-order solve's sensitivities are left out of its step-size control,
# as fides's forward-mode gradient leaves them. With them in it, a gradient solve at a point whose
# cost solved ran past the step budget, the trial was refused and the radius collapsed at a cost of
# 436.1; without, the same polish reached 380.41, fides's optimum from that start.
SEARCH = ["--generic-ode-rtol", "1e-8", "--generic-ode-atol", "1e-12",
          "--generic-ode-sensitivity-error-control", "excluded"]


def constant(sds):
    return sum(0.5 * math.log(2.0 * math.pi * s * s) for s in sds)


def oracle_predictions(directory, parameters, rows):
    conditions = {row["conditionId"]: row for row in tsv(directory / "conditions.tsv")}
    predictions = {}
    for cid in sorted({row["experiment"] for row in rows}):
        times = sorted({row["time"] for row in rows if row["experiment"] == cid})
        for t, values in oracle(parameters, conditions[cid], times).items():
            for endpoint, value in values.items():
                predictions[(cid, endpoint, t)] = value
    return predictions


def oracle_llh(directory, parameters, rows, sds):
    predictions = oracle_predictions(directory, parameters, rows)
    cost = sum(
        0.5 * ((row["record"]["value"] - predictions[(row["experiment"], row["endpoint"], row["time"])]) / s) ** 2
        for row, s in zip(rows, sds)
    )
    return -(cost + constant(sds))


def trajectory_deviation(root, directory, nominal, rows, flags):
    mantra(root, ["qsp", "simulate", "nominal.model.json", "protocol.json", "--threads", "1", *flags,
                  "--output", "trajectories.json"], directory)
    predictions = oracle_predictions(directory, nominal, rows)
    worst = {"relative": 0.0}
    for experiment in json.loads((directory / "trajectories.json").read_text())["experiments"]:
        if experiment.get("failure"):
            raise SystemExit(f"{experiment['id']} failed: {experiment['failure']}")
        for endpoint in experiment["endpoints"]:
            for t, value in zip(endpoint["times"], endpoint["values"]):
                reference = predictions[(experiment["id"], endpoint["endpoint"], t)]
                relative = abs(value - reference) / max(abs(reference), 1e-12)
                if relative > worst["relative"]:
                    worst = {"relative": relative, "experiment": experiment["id"],
                             "endpoint": endpoint["endpoint"], "time": t}
    return worst


def fit(root, directory, package, name, value, flags, threads=1):
    (directory / f"{name}.request.json").write_bytes((json.dumps(value, indent=2) + "\n").encode())
    seconds = mantra(root, ["qsp", "fit", package, "protocol.json", "measurements.json",
                            f"{name}.request.json", "--threads", str(threads), *flags,
                            "--output", f"{name}.fit.json"], directory)
    return json.loads((directory / f"{name}.fit.json").read_text()), seconds


def estimates(result, nominal):
    return {e["parameter"]: e["value"] for e in result["estimates"] if e["parameter"] in nominal}


def spectrum(result):
    s = result["wrc"]["metric_spectrum"]
    return {"numerical_rank": s["numerical_rank"], "numerically_zero": s["numerically_zero"],
            "outcome": s["outcome"]}


def box(nominal, local):
    """Each parameter's log range: the collection's, or the local search's around its nominal value."""
    lo, hi = math.log(LOWER), math.log(UPPER)
    if not local:
        return {p: [lo, hi] for p in nominal}
    width = LOCAL_DECADES * math.log(10.0)
    return {p: [max(lo, math.log(v) - width), min(hi, math.log(v) + width)] for p, v in nominal.items()}


def conventional(nominal, local=False):
    """`rtr`'s conventional (Coleman-Li) trust-region step over the search's own box (issue #413),
    for the local fit and every polish: the step fides takes, which reached the published optimum
    from start 29 of the previous run where `rtr`'s Riemannian step stalled."""
    return {"kind": "conventional",
            "bounds": [{"target": {"kind": "parameter", "id": p}, "range": {"chart": r}} for p, r in box(nominal, local).items()]}


def multistart(nominal, local=False):
    return {
        "schema_version": "mantra.global-search-request/v1alpha2",
        "algorithm": {"kind": "multistart", "starts": STARTS, "include_package_start": False,
                      "same_optimum_radius": 1e-3},
        "coordinates": [{"target": {"kind": "parameter", "id": p}, "range": {"chart": r}} for p, r in box(nominal, local).items()],
        "held": "package_values",
        "box_policy": {"kind": "reflect"},
        "budget": {"evaluations": STARTS},
        "seed": SEED,
        "polish": {"optimizer": "rtr", "representatives": REPRESENTATIVES,
                   "alternative_optimum_tolerance": 1e-3},
    }


def write_package(directory, name, values):
    """The nominal package with `values` in place of the nominal ones."""
    model = json.loads((directory / "nominal.model.json").read_text())
    for parameter in model["scientific_model"]["parameters"]:
        if parameter["id"] in values:
            parameter["value"] = values[parameter["id"]]
    (directory / name).write_bytes((json.dumps(model, indent=2) + "\n").encode())


def half_square(norm):
    """The decrease a further full step predicts, g'G^-1 g / 2, from the metric gradient norm."""
    return None if norm is None else 0.5 * norm * norm


def failure_summary(text):
    """`mantra qsp fit`'s refusal of an undefined total, shortened to its count and failure kinds."""
    line = next((l for l in text.splitlines() if "failed at the start point" in l), text.splitlines()[-1])
    head = line.removeprefix("warning: ").split(", so the objective")[0].strip()
    kinds = sorted(set(re.findall(r"ode solver failure \((\w+)\)", line)))
    return head + (f" ({', '.join(kinds)})" if kinds else "")


def search_run(root, directory, label, nominal, residuals, rows, sds, local):
    """One multistart under SEARCH, its best point evaluated again under TIGHT."""
    c = constant(sds)
    value = request(residuals, optimizer="multistart", global_search=multistart(nominal, local),
                    max_iterations=POLISH_ITERATIONS, predicted_decrease_tolerance=PREDICTED_DECREASE,
                    trust_region_step=conventional(nominal, local))
    searched, seconds = fit(root, directory, "unit.model.json", label, value, SEARCH, threads=8)
    search = searched["wrc"]["search"]
    totals = search["report"]["totals"]
    best = estimates(searched, nominal) if searched["total"] is not None else None
    declared = None
    declared_failure = None
    if best is not None:
        write_package(directory, f"{label}.best.model.json", best)
        # A best point far from the optimum may not solve under TIGHT inside the engine's step
        # budget: that is recorded as the re-check's failure, and the search then reaches nothing.
        try:
            again, _ = fit(root, directory, f"{label}.best.model.json", f"{label}_declared",
                           request(residuals, max_iterations=0), TIGHT)
            declared = again["total"]
        except SystemExit as failure:
            declared_failure = failure_summary(str(failure))
    return {
        "starts": STARTS,
        "representatives": REPRESENTATIVES,
        "polish_iterations": POLISH_ITERATIONS,
        "seed": SEED,
        "box": [LOWER, UPPER] if not local else {"decades_either_side": LOCAL_DECADES, "within": [LOWER, UPPER]},
        "totals": {**{k: totals[k] for k in ("requested", "evaluated", "finite")}, "failed": totals.get("failed", {})},
        "polish": [
            {"candidate": f["candidate"], "start_cost": f["start_cost"], "converged": f.get("converged"),
             "reason": f.get("reason"), "iterations": f.get("iterations"),
             "predicted_decrease": half_square(f.get("gradient_norm")),
             "cost": f.get("cost"), "llh": None if f.get("cost") is None else -(f["cost"] + c),
             "failure": f.get("failure")}
            for f in search["polish"]
        ],
        "reason": searched["wrc"]["reason"],
        "cost_search_policy": searched["total"],
        "cost": declared,
        "llh": None if declared is None else -(declared + c),
        "declared_failure": declared_failure,
        "oracle_llh_at_estimates": None if declared is None else oracle_llh(directory, best, rows, sds),
        "log_moves": None if best is None else {p: math.log(best[p] / nominal[p]) for p in nominal},
        "seconds": round(seconds, 1),
    }


# Each record's band under its measurement law: the prediction plus or minus one noise SD.
ONE_SD = math.erf(1.0 / math.sqrt(2.0))


def fitted_figure(root, directory, package, result_file, label):
    """The fitted view at a fit's estimates, drawn by MANTRA's own builder and renderer."""
    flags = [*TIGHT, "--threads", "1"]
    mantra(root, ["qsp", "simulate", package, "protocol.json", "--fit", result_file,
                  "--measurements", "measurements.json", "--request", f"{label}.request.json",
                  "--grid", "121", "--band-level", repr(ONE_SD), *flags, "--output", f"{label}.view.json"],
           directory)
    mantra(root, ["plot", "qsp-fit", f"{label}.view.json", "--output", f"{label}.spec.json"], directory)
    target = root / FIT_FIGURE
    target.parent.mkdir(parents=True, exist_ok=True)
    mantra(root, ["plot", "render", f"{label}.spec.json", "--format", "svg", "--output", str(target),
                  "--width", "1400", "--height", "900"], directory)


def run(root):
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        sources = fetch(directory)
        nominal, residuals, sds, rows = inputs(directory, root / PACKAGE)
        (directory / "unit.model.json").write_bytes((root / PACKAGE).read_bytes())
        c = constant(sds)
        out = {
            "schema_version": "mantra.qsp-fujita-report/v1alpha1",
            "sources": {"repository": REPOSITORY, "commit": COMMIT, "license": "BSD-3-Clause (the collection's own content; the model and data are the publication's)",
                        "files": sources, "amici": {"commit": AMICI_COMMIT, "llh": AMICI_LLH}},
            "tolerances": TOLERANCES,
            "declared_policy": TIGHT,
            "search_policy": SEARCH,
            "predicted_decrease_tolerance": PREDICTED_DECREASE,
            "trust_region_step": "conventional (Coleman-Li) over each search's box, issue #413",
            "polish_iterations": POLISH_ITERATIONS,
            "records": len(rows),
            "experiments": len({row["experiment"] for row in rows}),
            "parameters": len(nominal),
        }
        out["trajectories"] = {
            "declared": trajectory_deviation(root, directory, nominal, rows, TIGHT),
            "default_policy": trajectory_deviation(root, directory, nominal, rows, []),
        }
        oracle_nominal = oracle_llh(directory, nominal, rows, sds)
        evaluations = {}
        for label, flags in (("declared", TIGHT), ("default_policy", [])):
            result, _ = fit(root, directory, "nominal.model.json", f"evaluate_{label}",
                            request(residuals, max_iterations=0), flags)
            evaluations[label] = {"cost": result["total"], "llh": -(result["total"] + c)}
        out["objective"] = {"constant": c, "oracle_llh": oracle_nominal, **evaluations}

        # Fitted under SEARCH as the multistarts' polishes are, then evaluated again under TIGHT.
        # Fitted under TIGHT throughout, the same 1000 iterations ran past 35 minutes.
        local, seconds = fit(root, directory, "nominal.model.json", "local",
                             request(residuals, max_iterations=POLISH_ITERATIONS,
                                     predicted_decrease_tolerance=PREDICTED_DECREASE,
                                     trust_region_step=conventional(nominal)), SEARCH)
        moved = estimates(local, nominal)
        write_package(directory, "local.best.model.json", moved)
        again, _ = fit(root, directory, "local.best.model.json", "local_declared",
                       request(residuals, max_iterations=0), TIGHT)
        out["local_fit"] = {
            "cost_search_policy": local["total"],
            "cost": again["total"],
            "llh": -(again["total"] + c),
            "oracle_llh_at_estimates": oracle_llh(directory, moved, rows, sds),
            "converged": local["wrc"]["converged"],
            "reason": local["wrc"]["reason"],
            "iterations": len(local["wrc"]["iterations"]),
            "predicted_decrease": half_square(local["wrc"].get("gradient_norm")),
            "spectrum": spectrum(again),
            "log_moves": {p: math.log(moved[p] / nominal[p]) for p in nominal},
            "seconds": round(seconds, 1),
        }

        fitted_figure(root, directory, "local.best.model.json", "local_declared.fit.json", "local_declared")
        out["multistart"] = search_run(root, directory, "multistart", nominal, residuals, rows, sds, False)
        out["local_multistart"] = search_run(root, directory, "local_multistart", nominal, residuals, rows, sds, True)
    stamp(out, root)
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_bytes((json.dumps(out, indent=2) + "\n").encode())


def outcomes(report):
    """What the README states, each from the report's numbers."""
    t = report["tolerances"]
    objective, local, search = report["objective"], report["local_fit"], report["multistart"]
    nominal_llh = objective["declared"]["llh"]
    return {
        "trajectories": report["trajectories"]["declared"]["relative"] <= t["trajectory_relative"],
        "llh_vs_amici": abs(nominal_llh - report["sources"]["amici"]["llh"]) <= t["llh_vs_amici"],
        "llh_vs_oracle": abs(nominal_llh - objective["oracle_llh"]) <= t["llh_vs_oracle"],
        # The preregistered reading: a local fit from the nominal values lowers the cost by no more
        # than the tolerance. False here is a finding about the published values, which the oracle
        # is asked to confirm independently.
        "nominal_is_local_optimum": local["llh"] - nominal_llh <= t["local_fit_improvement"],
        "oracle_confirms_local_fit": abs(local["oracle_llh_at_estimates"] - local["llh"]) <= t["llh_vs_oracle"] * 10,
        # Read one-sided: at least as good as the published values, less the tolerance.
        "multistart_reaches_nominal": reaches(search, nominal_llh, t),
        "local_multistart_reaches_nominal": reaches(report["local_multistart"], nominal_llh, t),
    }


def reaches(search, nominal_llh, t):
    return search["llh"] is not None and search["llh"] >= nominal_llh - t["multistart_reach"]


def verify(report):
    o = outcomes(report)
    for key in ("trajectories", "llh_vs_amici", "llh_vs_oracle", "oracle_confirms_local_fit"):
        if not o[key]:
            raise SystemExit(f"{REPORT}: `{key}` does not hold")
    tolerance = report["predicted_decrease_tolerance"]
    fits = [("local fit", report["local_fit"])] + [
        (f"{key} polish from start {f['candidate']}", f)
        for key in ("multistart", "local_multistart") for f in report[key]["polish"] if f["failure"] is None]
    for name, f in fits:
        # Converged means the declared test held; not converged means it ended on its budget or a
        # collapsed radius with more than the tolerance still predicted, as the README says.
        if f["converged"] and not (f["reason"] == "objective_plateau"
                                   or (f["reason"] == "gradient_tolerance" and f["predicted_decrease"] < tolerance)):
            raise SystemExit(f"{REPORT}: the {name} is converged without the declared test holding")
        if not f["converged"] and f["reason"] not in ("max_iterations", "radius_collapsed"):
            raise SystemExit(f"{REPORT}: the {name} stopped on `{f['reason']}`, which the README does not describe")
    for key in ("multistart", "local_multistart"):
        search = report[key]
        totals = search["totals"]
        if totals["finite"] + sum(totals["failed"].values()) != totals["evaluated"]:
            raise SystemExit(f"{REPORT}: the {key}'s denominators do not add up")
        if len(search["polish"]) != min(search["representatives"], totals["finite"]):
            raise SystemExit(f"{REPORT}: the {key} did not polish its best-scored starts")
        if (search["llh"] is None) != (search["declared_failure"] is not None or search["cost_search_policy"] is None):
            raise SystemExit(f"{REPORT}: the {key}'s best point has neither a re-checked value nor its failure")
        if search["llh"] is not None and abs(search["oracle_llh_at_estimates"] - search["llh"]) > 1e-4:
            raise SystemExit(f"{REPORT}: the oracle does not confirm the {key}'s best point")
        best = max((f["llh"] for f in search["polish"] if f["llh"] is not None), default=None)
        if best is not None and search["llh"] is not None and abs(best - search["llh"]) > 1e-1:
            raise SystemExit(f"{REPORT}: the {key}'s best point under the declared policy is not its best polish")
    return o


def number(x, digits=6):
    return "n/a" if x is None else f"{x:.{digits}f}"


def reached(search, nominal_llh, t):
    """How many of a search's polishes end at least as high as the published log L, less the tolerance."""
    return sum(1 for f in search["polish"] if f["llh"] is not None and f["llh"] >= nominal_llh - t["multistart_reach"])


def shows(report, o):
    """What the checks establish and what they do not, read from the report."""
    t = report["tolerances"]
    nominal_llh = report["objective"]["declared"]["llh"]
    wide, local = report["multistart"], report["local_multistart"]
    objective = (
        "**What this shows.** The objective is right: MANTRA's log L at the published values agrees with "
        "AMICI's and the oracle's, and a fit started there ends at log L "
        f"{number(report['local_fit']['llh'], 2)}, the published optimum or just above it. That identifies "
        "the objective, not an optimizer that finds its optimum. "
    )
    if o["multistart_reaches_nominal"]:
        hits = [f["candidate"] for f in wide["polish"]
                if f["llh"] is not None and f["llh"] >= nominal_llh - t["multistart_reach"]]
        found = (
            f"From starts drawn over the collection's box, {len(hits)} of "
            f"{len(wide['polish'])} polishes reached the published optimum "
            f"(start{'s' if len(hits) > 1 else ''} {', '.join(str(h) for h in hits)}). "
        )
        if hits == [PROBE_START]:
            found += (
                f"That one is start {PROBE_START}, the start this run's step and gradient settings were "
                "chosen from, so it shows the settings work where they were tuned, not that they fit this "
                "model from an unknown start. "
            ) + UNKNOWN_START_COMPARISON
        elif PROBE_START in hits:
            found += (
                f"Start {PROBE_START} is the start this run's settings were chosen from; the others were "
                "not looked at before the run. "
            )
    stalled = [f for f in wide["polish"] if f["converged"] and f["llh"] is not None
               and f["llh"] < nominal_llh - t["multistart_reach"]]
    if stalled:
        found += (
            f"{len(stalled)} polish{'es' if len(stalled) > 1 else ''} met the stop test far below it "
            f"(log L down to {number(min(f['llh'] for f in stalled), 0)}"
            + (f", {sum(1 for f in stalled if f['iterations'] == 0)} at the start itself" if any(f['iterations'] == 0 for f in stalled) else "")
            + "): where the observables barely respond to the parameters the predicted decrease is small, "
            "and a gradient test cannot tell such a flat region from an optimum. \"converged\" below is the "
            "stop test's verdict, not a claim that the point is an optimum. "
        )
    else:
        best = max((f["llh"] for f in wide["polish"] if f["llh"] is not None), default=None)
        found = (
            f"From starts drawn over the collection's box no polish reached it (best polish log L "
            f"{number(best, 2)} against {number(nominal_llh, 2)}). "
        ) + UNKNOWN_START_COMPARISON
    near = (
        f"Within {local['box']['decades_either_side']:g} decades of the published values, "
        f"{reached(local, nominal_llh, t)} of {len(local['polish'])} polishes reached it. "
        "What the search lacks, and a comparison with fides from the same starts, are recorded on #413."
    )
    return objective + found + near


def block(report):
    o = verify(report)
    t = report["tolerances"]
    objective, local, search = report["objective"], report["local_fit"], report["multistart"]
    traj = report["trajectories"]
    lines = [
        f"Recorded at {describe(report)} on {report['experiments']} experiments, {report['records']} records and "
        f"{report['parameters']} estimated parameters; Benchmark-Models-PEtab at `{report['sources']['commit'][:10]}`, "
        f"every file checked against its pinned sha256 and none committed. The declared solver tolerances are "
        f"`{' '.join(report['declared_policy'])}`.",
        "",
        table(
            ["Check", "MANTRA", "Reference", "Tolerance", "Holds"],
            ["---", "---:", "---:", "---:", "---"],
            [
                ["Trajectories, largest relative deviation from the oracle", f"{traj['declared']['relative']:.2e}", "scipy Radau, rtol 1e-12", f"{t['trajectory_relative']:.0e}", "yes" if o["trajectories"] else "no"],
                ["Trajectories under the default policy (recorded, not checked)", f"{traj['default_policy']['relative']:.2e}", "the same", "", ""],
                ["log L at the nominal values, against AMICI", number(objective["declared"]["llh"]), number(report["sources"]["amici"]["llh"]), f"{t['llh_vs_amici']:.0e}", "yes" if o["llh_vs_amici"] else "no"],
                ["log L at the nominal values, against the oracle", number(objective["declared"]["llh"]), number(objective["oracle_llh"]), f"{t['llh_vs_oracle']:.0e}", "yes" if o["llh_vs_oracle"] else "no"],
                ["log L at the nominal values, default policy (recorded)", number(objective["default_policy"]["llh"]), number(report["sources"]["amici"]["llh"]), "", ""],
                ["Local fit from the nominal values: log L", number(local["llh"]), number(objective["declared"]["llh"]), f"gain at most {t['local_fit_improvement']:.0e}", "yes" if o["nominal_is_local_optimum"] else "no"],
                ["The oracle at the local fit's estimates", number(local["oracle_llh_at_estimates"]), number(local["llh"]), "", "confirms" if o["oracle_confirms_local_fit"] else "does not confirm"],
                ["Multistart over the collection's box: best log L", number(search["llh"]), number(objective["declared"]["llh"]), f"at least the nominal less {t['multistart_reach']:.0e}", "yes" if o["multistart_reaches_nominal"] else "no"],
                [f"Local multistart, starts within {report['local_multistart']['box']['decades_either_side']:g} decades: best log L", number(report["local_multistart"]["llh"]), number(objective["declared"]["llh"]), f"at least the nominal less {t['multistart_reach']:.0e}", "yes" if o["local_multistart_reaches_nominal"] else "no"],
            ],
        ),
        "",
        shows(report, o),
        "",
        f"![The local fit's trajectories against the records](assets/{FIT_FIGURE.name})",
        "",
        "Each bar is its record's interval under the declared measurement law at the local fit: the "
        "prediction plus or minus the record's noise SD from the benchmark's measurement table (a 68% "
        "band), so a measurement outside its bar lies more than one SD from the model. At the published "
        "values `pEGFR_tot` decays within a few hundred seconds while its records stay raised to 900-1800 s, "
        "many of them outside their bars; this is the published model's fit, which AMICI's value and the oracle's "
        "both reproduce, not a property of this solve.",
        "",
        f"The local fit ran under `{' '.join(report['search_policy'])}`, as the multistarts' polishes do, "
        f"and its point was evaluated again under the declared tolerances (log L "
        f"{number(-(local['cost_search_policy'] + objective['constant']))} under the search's). Run under the "
        f"declared tolerances throughout in an earlier run, under `rtr`'s Riemannian step, the same 1000 "
        f"iterations ran past 35 minutes and were stopped. "
        f"It stopped after {local['iterations']} iterations on `{local['reason']}` (converged: "
        f"{str(local['converged']).lower()}), with {number(local['predicted_decrease'], 4)} of cost still "
        f"predicted by a full step; `J'WJ` at the declared tolerances has numerical rank {local['spectrum']['numerical_rank']} of {report['parameters']} "
        f"({local['spectrum']['numerically_zero']} numerically zero).",
        "",
        f"Both multistarts searched under `{' '.join(report['search_policy'])}` (far from the optimum the "
        f"declared tolerances need many times the solver's steps) and each polished its "
        f"{search['representatives']} best-scored starts for at most {search['polish_iterations']} iterations; each "
        f"best point is evaluated again under the declared tolerances, and only that value is compared above. "
        f"Starts are drawn uniformly on the log scale (seed {search['seed']}): the global search over "
        f"`[{search['box'][0]:.0e}, {search['box'][1]:.0e}]` for every parameter, the local one within "
        f"{report['local_multistart']['box']['decades_either_side']:g} decades of each nominal value."
        + "".join(
            f" The {name}'s best point could not be evaluated under the declared tolerances ({report[key]['declared_failure']}), "
            f"so it reaches nothing above."
            for key, name in (("multistart", "global multistart"), ("local_multistart", "local multistart"))
            if report[key].get("declared_failure")
        ),
        "",
        f"![Each polish's start and end against the published optimum](assets/{WATERFALL_FIGURE.name})",
        "",
        "**The step and the gradient.** Every fit above takes `rtr`'s conventional trust-region step "
        "(Coleman and Li's interior step with fides's acceptance and radius rules, issue #413) over the box "
        "its search draws from, and its first-order solve leaves the sensitivities out of its step-size "
        "control (`--generic-ode-sensitivity-error-control excluded`, issue #414), as fides's forward-mode "
        "gradient does. Both were chosen after the previous run, under `rtr`'s Riemannian step with the "
        "sensitivities in the step control, in which no polish from the collection's box reached the "
        "published optimum; a probe of that run's start 29 alone under these settings reached a cost of "
        "380.41, the cost fides 0.8.2 reaches from the same start. The predicted decrease below is "
        "read from the conventional step's measure, the metric gradient norm under the box's scaling, which "
        "is g'G⁻¹g where no side binds.",
        "",
        f"**What \"converged\" means here.** Every fit above declares a stop test "
        f"(`predicted_decrease_tolerance` {report['predicted_decrease_tolerance']:g}): it is converged where the "
        f"decrease a full step predicts, g'G⁻¹g/2, falls below {report['predicted_decrease_tolerance']:g} of cost. "
        f"Under these known-variance weights that is {report['predicted_decrease_tolerance']:g} log-likelihood "
        f"units, about 0.5% of the 1.92 a 95% profile interval spans. A fit reported not converged ran out of "
        f"its {report['polish_iterations']} iterations (`max_iterations`) or had its trust region collapse "
        f"(`radius_collapsed`) first; the table gives the decrease it still predicted. That is a statement "
        f"about the stop test, not necessarily a failed fit: the trust region creeps along this model's "
        f"curved valleys (#413), and the cost's own evaluation noise under the search tolerances, about 3e-6, "
        f"sets a floor below which no step is resolved. The trust region's default test, a gradient norm "
        f"below 1e-8 (a predicted decrease near 5e-17), sits far below that floor: in a run stopped before "
        f"this one, the local fit ended on a collapsed radius after 975 iterations with 3e-3 still predicted, "
        f"and every polish could only end on its budget or a collapsed radius.",
        "",
    ]
    for key, title in (("multistart", "Global multistart"), ("local_multistart", "Local multistart")):
        r = report[key]
        lines += [
            f"{title}: {r['totals']['evaluated']} starts scored, {r['totals']['finite']} finite and "
            f"{sum(r['totals']['failed'].values())} failed; {r['seconds']:.0f} s.",
            "",
            table(
                ["Start", "Start cost", "Converged", "Stopped on", "Iterations", "Predicted decrease left", "log L", "Failure"],
                ["---:", "---:", "---", "---", "---:", "---:", "---:", "---"],
                [[str(f["candidate"]), number(f["start_cost"], 2), "" if f["converged"] is None else ("yes" if f["converged"] else "no"),
                  f"`{f['reason']}`" if f["reason"] else "", "" if f["iterations"] is None else str(f["iterations"]),
                  "" if f["predicted_decrease"] is None else f"{f['predicted_decrease']:.1e}",
                  number(f["llh"], 4), f["failure"] or ""]
                 for f in r["polish"]],
            ),
            "",
        ]
    lines.pop()
    return "\n".join(lines)


def waterfall(root, report):
    """Each polish's start and end, sorted by its end, against the published optimum."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    import dashboard_style

    dashboard_style.use()
    reference = report["objective"]["declared"]["llh"]
    c = report["objective"]["constant"]
    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    highest = 0.0
    for key, title, color in (("multistart", "global box", dashboard_style.TEAL),
                              ("local_multistart", "local box", dashboard_style.ORANGE)):
        polished = sorted((f for f in report[key]["polish"] if f["llh"] is not None), key=lambda f: -f["llh"])
        failed = [f for f in report[key]["polish"] if f["llh"] is None]
        for rank, f in enumerate(polished, start=1):
            start = reference + f["start_cost"] + c
            end = reference - f["llh"]
            highest = max(highest, start, end)
            axis.plot([rank, rank], [start, end], color=color, linewidth=0.8, alpha=0.6)
            axis.plot(rank, start, marker="o", markerfacecolor="none", color=color, markersize=7,
                      linestyle="none")
            axis.plot(rank, end, marker="o", color=color, markersize=4, linestyle="none",
                      label=f"{title}: end of polish" if rank == 1 else None)
        # A polish that failed has no end: its start is marked where the ranks run out.
        for rank, f in enumerate(failed, start=len(polished) + 1):
            axis.plot(rank, reference + f["start_cost"] + c, marker="x", color=color, markersize=7,
                      linestyle="none", label=f"{title}: polish failed (start)" if rank == len(polished) + 1 else None)
        axis.plot([], [], marker="o", markerfacecolor="none", linestyle="none", color=color,
                  label=f"{title}: start")
    axis.axhline(0.0, color=dashboard_style.TEXT_MUTED, linewidth=0.8, linestyle="--")
    axis.set_yscale("symlog", linthresh=1e-2)
    # Room above the highest start, which autoscaling on this scale puts on the frame's edge.
    axis.set_ylim(top=highest * 4.0)
    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axis.set_xlabel("polish, sorted by its final log L (failed polishes last)")
    axis.set_ylabel("-log L above the published optimum")
    axis.set_title("Fujita_SciSignal2010: each polish's start and end (-log L = C + const)")
    axis.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, borderaxespad=0.0)
    axis.grid(True)
    figure.tight_layout()
    target = root / WATERFALL_FIGURE
    target.parent.mkdir(parents=True, exist_ok=True)
    # The legend sits below the frame; the saved area is grown to hold it.
    figure.savefig(target, bbox_inches="tight")
    plt.close(figure)


def render(root, check):
    report_path = root / REPORT
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if not report_path.exists():
        if check and "qsp-fujita:begin" in text:
            raise SystemExit(f"{REPORT} is missing; run `just on-demand qsp-fujita`")
        return
    report = json.loads(report_path.read_text())
    rendered = replace_block(text, "qsp-fujita", block(report), readme)
    if check:
        for figure in (FIT_FIGURE, WATERFALL_FIGURE):
            if not (root / figure).exists():
                raise SystemExit(f"{figure} is missing; run `just on-demand qsp-fujita`")
    else:
        waterfall(root, report)
    if check:
        if rendered != text:
            raise SystemExit(f"{readme} is not what {REPORT} renders to")
        return
    readme.write_bytes(rendered.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if not args.check:
        run(root)
    render(root, args.check)


if __name__ == "__main__":
    main()
