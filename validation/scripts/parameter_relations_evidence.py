#!/usr/bin/env python3
"""Parameter relations (issue #98): the evidence of `validation/parameter_relations/`.

    python3 validation/scripts/parameter_relations_evidence.py . --mode smoke|full [--workers N]

Every population is simulated here, by NumPy, from the closed-form one-compartment oral model (no
MANTRA code computes a datum), and every fit runs the `mantra` binary as a user would: `mantra fit`
with the default `Rtr` optimizer and its default uncertainty. Each scenario fits the same replicate
datasets under a relation and under the untied model that is its naive control.

Scenarios, with what each one measures:

- **flipflop** (thetas, an ordering): `Ka gt KEL` on sparse early sampling, written as a ratio
  (`Ka = KEL (1 + D)`) and as a difference (`Ka = KEL + D`), against the untied model, in hours and
  again in minutes (every rate divided by 60): recovery of `Ka` and `KEL`, how often the untied fit
  lands on the flip-flop side (`Ka < KEL`), the Wald coverage of `Ka`'s reported standard error,
  iterations and convergence per form and unit (the ratio-or-difference decision gate).
- **sigma_equal** (sigmas, the boundary): two endpoints whose proportional errors are equal in truth,
  fitted `same`, `ge` (a `nonnegative` gap on the square chart, which reaches equality), `gt` (a
  `positive` gap, whose coordinate runs off) and untied: where the gap lands, and the likelihood
  ratio against the untied fit, `chi^2(1)` for `same` and the 50:50 mixture of `0` and `chi^2(1)` for
  `ge` at the boundary.
- **sigma_factor** (sigmas): the second endpoint's scale `1.6` times the first's, `factor` against
  untied: recovery and the coverage of the dependent scale's standard error.
- **theta_factor** (thetas, a vector): two groups with `[CL_B, V_B] = F [CL_A, V_A]`, `F = 1.5`,
  against the four untied parameters: recovery of `CL_B`, its coverage, and the likelihood ratio,
  `chi^2(1)` (the relation saves one parameter).
- **omega_factor** (Omega): `Omega_KA = F Omega_CL` (`variance` form), `F = 2`, against an untied
  diagonal Omega: recovery of `omega^2_KA` and its coverage.

Replicates whose fit fails or does not converge stay in every denominator: a failed fit is a miss in
coverage. The tolerances the verify script holds the full run to are declared below, before the
first full run, in `TOLERANCES`.
"""
import argparse
import concurrent.futures
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--replicates", type=int, default=None,
                    help="override the tier's replicate count (a pilot); the report says so")
args = parser.parse_args()

ROOT = Path(args.root).resolve()
MANTRA = ROOT / "target/release/mantra"
LAYER = ROOT / "validation/parameter_relations"
WORK = ROOT / "target/parameter_relations_work" / args.mode
REPLICATES = {"smoke": 2, "full": 100}[args.mode]
if args.replicates is not None:
    REPLICATES = args.replicates

# Declared before the first full run; `verify_parameter_relations.py` holds the full report to them.
TOLERANCES = {
    # Every relation arm converges on at least this share of replicates.
    "relation_convergence_min": 0.95,
    # 95% Wald coverage of a dependent's reported standard error over 100 replicates: the binomial
    # 99% band around 0.95 is about [0.89, 0.99].
    "coverage_band": [0.88, 1.0],
    # |mean bias| of a relation arm's estimate, relative to the truth.
    "relative_bias_max": 0.10,
    # The likelihood-ratio statistic against chi^2(1): the share above its 0.95 quantile (3.841).
    "lr_exceedance_band": [0.01, 0.12],
    # sigma_equal: the share of `ge` fits whose gap lands at the boundary (D below 1e-4 of the scale).
    "ge_boundary_share_band": [0.3, 0.75],
}

TIME_UNITS = {"h": 1.0, "min": 60.0}


# ---------------------------------------------------------------------------------------------
# Simulation (NumPy only).


def concentration(dose, ka, cl, v, t):
    k = cl / v
    return dose * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def simulate(seed, n, times, truth, omega, endpoints, groups=None):
    """Subjects' records: one oral dose of 100 mg at 0, `times` in hours. `truth` holds the typical
    `CL`, `V`, `Ka` (per group where `groups`), `omega` the diagonal variances of `ETA_CL`, `ETA_V`,
    `ETA_KA`, `endpoints` each endpoint's proportional SD. Returns `(subjects, group_of)`."""
    rng = np.random.default_rng(seed)
    subjects = []
    for i in range(n):
        group = 0 if groups is None else i % 2
        cl = truth["CL"][group] * np.exp(rng.normal(0, np.sqrt(omega[0])))
        v = truth["V"][group] * np.exp(rng.normal(0, np.sqrt(omega[1])))
        ka = truth["Ka"] * np.exp(rng.normal(0, np.sqrt(omega[2])))
        prediction = concentration(100.0, ka, cl, v, np.asarray(times))
        observations = []
        for sd in endpoints:
            noise = rng.normal(0, 1, len(times))
            observations.append(prediction * (1.0 + sd * noise))
        subjects.append({"group": group, "observations": observations})
    return subjects


def events_document(subjects, times, endpoint_ids, unit="h", with_group=False):
    scale = TIME_UNITS[unit]
    records = []
    row = 0
    for i, subject in enumerate(subjects):
        sid = f"S{i:03d}"
        if with_group:
            records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": "GROUP",
                            "value": float(subject["group"])})
            row += 1
        records.append({"subject": sid, "time": 0.0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": 100.0})
        row += 1
        for t_index, t in enumerate(times):
            for e_index, endpoint in enumerate(endpoint_ids):
                record = {"subject": sid, "time": float(t) * scale, "order": None,
                          "source_row": row, "kind": "observation",
                          "value": float(subject["observations"][e_index][t_index])}
                if len(endpoint_ids) > 1:
                    record["endpoint"] = endpoint
                records.append(record)
                row += 1
    document = {"schema_version": "mantra.events/v1alpha5",
                "units": {"time": unit, "amount": "mg", "concentration": "mg/L"},
                "records": records}
    if with_group:
        document["covariates"] = [{"id": "GROUP", "value": {"type": "numeric", "unit": "1",
                                   "lower": 0.0, "upper": 1.0},
                                   "missingness": {"policy": "forbidden"}}]
    return document


# ---------------------------------------------------------------------------------------------
# Models.


def parameter(pid, value, unit, domain="positive", role="structural"):
    return {"id": pid, "value": value, "unit": {"symbol": unit}, "domain": domain, "role": role}


def fixed(pid):
    return {"op": "fixed", "id": pid}


def eta(pid):
    return {"op": "exp", "arg": {"op": "random_effect", "id": pid}}


def mul(*args):
    return {"op": "multiply", "args": list(args)}


def package(parameters, individual, omega, endpoints, relations=None, effects=None):
    effects = effects or ["ETA_CL", "ETA_V", "ETA_KA"]
    model = {
        "id": "parameter-relations",
        "parameters": parameters,
        "random_effects": [{"id": "IIV", "effects": effects, "covariance": omega}],
        "individual_parameters": individual,
        "components": [{"kind": "one_compartment_linear", "id": "PK",
                        "administration": "extravascular_first_order", "clearance": "CL_i",
                        "volume": "V_i", "absorption_rate": "Ka_i"}],
        "endpoints": endpoints,
    }
    if relations:
        model["parameter_relations"] = relations
    return {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": model,
            "data_bindings": [], "capability_requirements": [], "extensions": {}}


def diag(*values):
    n = len(values)
    return [[values[i] if i == j else 0.0 for j in range(n)] for i in range(n)]


def proportional_endpoint(eid, sigma):
    return {"id": eid, "component": "PK", "prediction": "central_concentration",
            "likelihood": {"kind": "proportional_normal", "sigma_prop": sigma}}


def flipflop_model(arm, unit):
    """`CL_i = KEL V exp(eta)`, `Ka_i = Ka exp(eta)`; rates per `unit`."""
    s = TIME_UNITS[unit]
    kel, v, ka = 0.2 / s, 25.0, 0.45 / s
    rate = f"1/{unit}"
    parameters = [parameter("KEL", kel, rate), parameter("V", v, "L"), parameter("Ka", ka, rate),
                  parameter("SIGMA_PROP", 0.12, "1", "nonnegative", "residual")]
    relations = None
    if arm == "ratio":
        parameters.append(parameter("D_KA", ka / kel - 1.0, "1"))
        relations = [{"id": "NO_FLIP_FLOP", "kind": "gt", "dependent": ["Ka"], "source": ["KEL"],
                      "auxiliary": "D_KA", "form": "ratio"}]
    elif arm == "difference":
        parameters.append(parameter("D_KA", ka - kel, rate))
        relations = [{"id": "NO_FLIP_FLOP", "kind": "gt", "dependent": ["Ka"], "source": ["KEL"],
                      "auxiliary": "D_KA", "form": "difference"}]
    individual = [
        {"id": "CL_i", "unit": {"symbol": f"L/{unit}"},
         "expression": mul(fixed("KEL"), fixed("V"), eta("ETA_CL"))},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": mul(fixed("V"), eta("ETA_V"))},
        {"id": "Ka_i", "unit": {"symbol": rate}, "expression": mul(fixed("Ka"), eta("ETA_KA"))},
    ]
    return package(parameters, individual, diag(0.06, 0.06, 0.1),
                   [proportional_endpoint("DV", "SIGMA_PROP")], relations)


def basic_individual():
    return [
        {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": mul(fixed("CL"), eta("ETA_CL"))},
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": mul(fixed("V"), eta("ETA_V"))},
        {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": mul(fixed("Ka"), eta("ETA_KA"))},
    ]


def basic_parameters():
    return [parameter("CL", 3.5, "L/h"), parameter("V", 23.0, "L"), parameter("Ka", 1.0, "1/h")]


def sigma_model(arm, truth_ratio):
    s1, s2 = 0.12, 0.12 * (truth_ratio if arm != "same" else 1.0)
    parameters = basic_parameters() + [
        parameter("S1", 0.12, "1", "nonnegative", "residual"),
        parameter("S2", s2 if arm in ("untied", "factor", "same") else s1, "1", "nonnegative",
                  "residual")]
    relations = None
    if arm == "same":
        relations = [{"id": "R", "kind": "same", "dependent": ["S2"], "source": ["S1"]}]
    elif arm == "factor":
        parameters.append(parameter("F", truth_ratio, "1", "positive", "residual"))
        relations = [{"id": "R", "kind": "factor", "dependent": ["S2"], "source": ["S1"],
                      "auxiliary": "F"}]
    elif arm in ("ge", "gt"):
        # Start inside the relation, the gap at 0.2.
        parameters[-1]["value"] = s1 * 1.2
        parameters.append(parameter("D", 0.2, "1", "nonnegative" if arm == "ge" else "positive",
                                    "residual"))
        relations = [{"id": "R", "kind": arm, "dependent": ["S2"], "source": ["S1"],
                      "auxiliary": "D"}]
    return package(parameters, basic_individual(), diag(0.09, 0.09, 0.16),
                   [proportional_endpoint("DV1", "S1"), proportional_endpoint("DV2", "S2")],
                   relations)


def theta_factor_model(arm):
    group = {"op": "covariate", "id": "GROUP"}

    def by_group(a, b):
        return {"op": "add", "args": [fixed(a), mul(group, {"op": "subtract", "left": fixed(b),
                                                              "right": fixed(a)})]}
    parameters = [parameter("CL_A", 3.5, "L/h"), parameter("V_A", 23.0, "L"),
                  parameter("CL_B", 3.5 * 1.3, "L/h"), parameter("V_B", 23.0 * 1.3, "L"),
                  parameter("Ka", 1.0, "1/h"),
                  parameter("SIGMA_PROP", 0.12, "1", "nonnegative", "residual")]
    relations = None
    if arm == "factor":
        parameters.append(parameter("F", 1.3, "1"))
        relations = [{"id": "SCALE", "kind": "factor", "dependent": ["CL_B", "V_B"],
                      "source": ["CL_A", "V_A"], "auxiliary": "F"}]
    individual = [
        {"id": "CL_i", "unit": {"symbol": "L/h"},
         "expression": mul(by_group("CL_A", "CL_B"), eta("ETA_CL"))},
        {"id": "V_i", "unit": {"symbol": "L"},
         "expression": mul(by_group("V_A", "V_B"), eta("ETA_V"))},
        {"id": "Ka_i", "unit": {"symbol": "1/h"}, "expression": mul(fixed("Ka"), eta("ETA_KA"))},
    ]
    return package(parameters, individual, diag(0.09, 0.09, 0.16),
                   [proportional_endpoint("DV", "SIGMA_PROP")], relations)


def omega_factor_model(arm):
    parameters = basic_parameters() + [
        parameter("SIGMA_PROP", 0.12, "1", "nonnegative", "residual")]
    omega = diag(0.07, 0.07, 0.1)
    relations = None
    if arm == "factor":
        omega = diag(0.07, 0.07, 0.07 * 1.4)
        parameters.append(parameter("F", 1.4, "1"))
        relations = [{"id": "KA_SCALE", "kind": "factor", "dependent": ["ETA_KA"],
                      "source": ["ETA_CL"], "block": "IIV", "auxiliary": "F",
                      "form": "variance"}]
    return package(parameters, basic_individual(), omega,
                   [proportional_endpoint("DV", "SIGMA_PROP")], relations)


# ---------------------------------------------------------------------------------------------
# Scenarios: their data, arms and the quantities each reads.

SCENARIOS = {
    "flipflop": {
        "truth": {"KEL": 0.15, "V": 20.0, "Ka": 0.5},
        "arms": [f"{arm}_{unit}" for unit in ("h", "min") for arm in ("ratio", "difference",
                                                                      "untied")],
        "watch": ["Ka", "KEL"],
    },
    "sigma_equal": {"truth": {"S1": 0.12, "S2": 0.12},
                    "arms": ["untied", "same", "ge", "gt"], "watch": ["S2", "S1"]},
    "sigma_factor": {"truth": {"S1": 0.1, "S2": 0.16}, "arms": ["untied", "factor"],
                     "watch": ["S2", "S1"]},
    "theta_factor": {"truth": {"CL_A": 4.0, "V_A": 20.0, "CL_B": 6.0, "V_B": 30.0},
                     "arms": ["untied", "factor"], "watch": ["CL_B", "V_B", "CL_A"]},
    "omega_factor": {"truth": {"omega_variance[ETA_KA]": 0.18, "omega_variance[ETA_CL]": 0.09},
                     "arms": ["untied", "factor"],
                     "watch": ["omega_variance[ETA_KA]", "omega_variance[ETA_CL]"]},
}


def scenario_data(name, replicate):
    seed = 98_000 + 1000 * list(SCENARIOS).index(name) + replicate
    if name == "flipflop":
        times = [1.0, 3.0, 6.0, 12.0, 24.0]
        truth = {"CL": [0.15 * 20.0], "V": [20.0], "Ka": 0.5}
        subjects = simulate(seed, 60, times, truth, [0.06, 0.06, 0.1], [0.12])
        return subjects, times, ["DV"], False
    if name in ("sigma_equal", "sigma_factor"):
        times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
        sds = [0.12, 0.12] if name == "sigma_equal" else [0.1, 0.16]
        truth = {"CL": [4.0], "V": [20.0], "Ka": 1.2}
        subjects = simulate(seed, 30, times, truth, [0.09, 0.09, 0.16], sds)
        return subjects, times, ["DV1", "DV2"], False
    if name == "theta_factor":
        times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
        truth = {"CL": [4.0, 6.0], "V": [20.0, 30.0], "Ka": 1.2}
        subjects = simulate(seed, 60, times, truth, [0.09, 0.09, 0.16], [0.1], groups=True)
        return subjects, times, ["DV"], True
    times = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    truth = {"CL": [4.0], "V": [20.0], "Ka": 1.2}
    subjects = simulate(seed, 80, times, truth, [0.09, 0.09, 0.18], [0.1])
    return subjects, times, ["DV"], False


def arm_model(name, arm):
    if name == "flipflop":
        form, unit = arm.rsplit("_", 1)
        return flipflop_model(form, unit), unit
    if name == "sigma_equal":
        return sigma_model(arm, 1.0), "h"
    if name == "sigma_factor":
        return sigma_model(arm, 1.6), "h"
    if name == "theta_factor":
        return theta_factor_model(arm), "h"
    return omega_factor_model(arm), "h"


# ---------------------------------------------------------------------------------------------
# Fits.


def run_fit(task):
    name, arm, replicate = task
    directory = WORK / name / arm / f"{replicate:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    subjects, times, endpoints, with_group = scenario_data(name, replicate)
    model, unit = arm_model(name, arm)
    events = events_document(subjects, times, endpoints, unit, with_group)
    model_path = directory / "model.json"
    events_path = directory / "events.json"
    fit_path = directory / "fit.json"
    model_path.write_bytes(json.dumps(model).encode())
    events_path.write_bytes(json.dumps(events).encode())
    started = time.perf_counter()
    done = subprocess.run([str(MANTRA), "fit", str(model_path), str(events_path),
                           "--max-iterations", "300", "--output", str(fit_path)],
                          capture_output=True, text=True)
    seconds = time.perf_counter() - started
    record = {"replicate": replicate, "seconds": round(seconds, 3)}
    if done.returncode != 0 or not fit_path.exists():
        record["failure"] = "command"
        record["message"] = done.stderr.strip().splitlines()[-1:] if done.stderr else []
        return name, arm, record
    fit = json.loads(fit_path.read_text())
    record["converged"] = bool(fit.get("converged"))
    record["iterations"] = len(fit.get("iterations") or [])
    record["objective"] = (fit.get("population_evaluation") or {}).get("objective")
    values = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
    block = fit["model"]["random_effects"][0]
    for i, effect in enumerate(block["effects"]):
        values[f"omega_variance[{effect}]"] = block["covariance"][i][i]
    record["estimates"] = values
    uncertainty = fit.get("uncertainty")
    if uncertainty:
        record["standard_deviations"] = {
            s["descriptor"]["parameter"]: s["natural"].get("standard_deviation")
            for s in uncertainty["parameter_summaries"]}
        record["derivations"] = {
            s["descriptor"]["parameter"]: s["descriptor"]["derivation"]["kind"]
            for s in uncertainty["parameter_summaries"]
            if s["descriptor"]["derivation"]["kind"] != "independent"}
        record["uncertainty_qualified"] = uncertainty["qualification"]["qualified"]
    else:
        record["uncertainty_unavailable"] = fit.get("uncertainty_unavailable")
    shutil.rmtree(directory, ignore_errors=True)
    return name, arm, record


def main():
    if not MANTRA.exists():
        sys.exit(f"{MANTRA} is missing: build it with `cargo build --release -p mantra-cli`")
    if WORK.exists():
        shutil.rmtree(WORK)
    tasks = [(name, arm, r) for name, scenario in SCENARIOS.items()
             for arm in scenario["arms"] for r in range(REPLICATES)]
    results = {name: {arm: [] for arm in scenario["arms"]} for name, scenario in SCENARIOS.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, arm, record in pool.map(run_fit, tasks):
            results[name][arm].append(record)
    for name in results:
        for arm in results[name]:
            results[name][arm].sort(key=lambda r: r["replicate"])
            for record in results[name][arm]:
                record.pop("seconds", None)
    report = {
        "schema_version": "mantra.parameter-relations-evidence/v1alpha1",
        "mode": args.mode,
        "replicates": REPLICATES,
        "replicates_overridden": args.replicates is not None,
        "tolerances": TOLERANCES,
        "scenarios": {name: {"truth": SCENARIOS[name]["truth"], "watch": SCENARIOS[name]["watch"],
                             "arms": results[name]} for name in SCENARIOS},
    }
    evidence_provenance.stamp(report, ROOT)
    path = evidence_tier.report_path(LAYER / "reports", "parameter_relations", args.mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
