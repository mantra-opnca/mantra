"""PMX-CovEval fixed-parameter commutability (issue #318, Stage 8): MANTRA against an independent oracle.

For one scenario of each structural family (and a phase-1 design), every subject's concentration at
every observation record is predicted twice at upstream's true individual parameters
(`appendix/ind_params`):

- by MANTRA: the scenario's binding and base model, with each individual parameter read from the
  subject's true value bound as a covariate (`mantra simulate --no-random-effects
  --no-residual-noise`);
- by an oracle that shares nothing with it: SciPy's LSODA on the three-state ODE of upstream's NONMEM
  model (`$DES` for strm_3/4, ADVAN2/4's system for strm_1/2), from the raw upstream CSV, its ADDL/II
  doses expanded here and records at one time taken in file order.

The report gives the largest and median relative difference per scenario (for the two ODE families
also with MANTRA's integrator at `--generic-ode-rtol 1e-11`, to show what of the gap is its default
tolerance), and the proportional residuals `DV / prediction - 1` of upstream's own simulated
observations: their median and robust spread are upstream's (0 and sigma 0.2) only where both read
the events as upstream's simulator did. A residual beyond 1 (an observation over twice its
prediction, where the prediction is below what upstream's own solver resolves) is listed by row.

    python3 validation/scripts/pmx_coveval_commutability.py . [--check]
"""
import argparse
import concurrent.futures
import copy
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402
import fetch_pmx_coveval  # noqa: E402
import pmx_coveval_port  # noqa: E402

SCENARIOS = [
    "strm_1_statm_2_covm_3_clint_pooled_covs_unchanged",
    "strm_2_statm_2_covm_3_clint_pooled_covs_unchanged",
    "strm_2_statm_2_covm_3_clint_phase1_covs_unchanged",
    "strm_3_statm_2_covm_3_clint_pooled_covs_unchanged",
    "strm_4_statm_2_covm_3_clint_pooled_covs_unchanged",
]
# Upstream's structural constants a family holds fixed in its true model (scenario table).
FIXED = {"3": {"KM": 2.6}, "4": {"VMAX": 25.0, "KM": 2.6}}
TRUE_COLUMNS = {"CL_ind": "CL", "VC_ind": "V", "KA_ind": "KA", "Q_ind": "Q", "VP_ind": "VP",
                "VMAX_ind": "VMAX"}


def true_parameters(checkout, name):
    """Each subject's true individual parameters (constant over time in these scenarios)."""
    out = {}
    with open(checkout / "appendix" / "ind_params" / f"{name}_ind_params.csv", newline="") as f:
        for row in csv.DictReader(f):
            values = {TRUE_COLUMNS[k]: float(v) for k, v in row.items() if k in TRUE_COLUMNS}
            previous = out.setdefault(row["ID"], values)
            if previous != values:
                raise ValueError(f"{name}: subject {row['ID']}'s parameters change over time")
    return out


def rhs(strm, p):
    ka, v = p["KA"], p["V"]
    cl = p.get("CL", 0.0)
    q, vp = p.get("Q", 0.0), p.get("VP", 1.0)
    vmax, km = p.get("VMAX", 0.0), p.get("KM", 1.0)
    mm = strm in ("3", "4")

    def f(_, a):
        c = a[1] / v
        out = ka * a[0] - cl * c - q * c + q * a[2] / vp
        if mm:
            out -= vmax * c / (km + c)
        return [-ka * a[0], out, q * c - q * a[2] / vp]
    return f


def oracle_subject(args):
    """Concentrations at the subject's observation rows, in file order."""
    strm, records, p = args
    events = []  # (time, file position, kind, amount)
    for position, r in enumerate(records):
        t = float(r["TIME"])
        if r["EVID"] == "1":
            amount = float(r["AMT"])
            events.append((t, position, "dose", amount))
            if r["ADDL"] not in (".", ""):
                for k in range(1, int(float(r["ADDL"])) + 1):
                    # An implied dose sorts after every record at its time (none coincide here).
                    events.append((t + k * float(r["II"]), len(records) + position, "dose", amount))
        elif r["EVID"] == "0":
            events.append((t, position, "observation", None))
    events.sort(key=lambda e: (e[0], e[1]))
    f = rhs(strm, p)
    state = np.zeros(3)
    now = events[0][0]
    out = []
    for t, _, kind, amount in events:
        if t > now:
            sol = solve_ivp(f, (now, t), state, method="LSODA", rtol=1e-11, atol=1e-24)
            if not sol.success:
                raise RuntimeError(sol.message)
            state = sol.y[:, -1]
            now = t
        if kind == "dose":
            state[0] += amount
        else:
            out.append(state[1] / p["V"])
    return out


def mantra_predictions(root, checkout, name, truth, work, extra=()):
    """MANTRA's predictions at the true parameters, bound as covariates."""
    port = pmx_coveval_port.transforms_for(checkout, name)
    data = work / f"{name}.csv"
    pmx_coveval_port.derived_dataset(checkout, name, data)
    columns = sorted({k for p in truth.values() for k in p})
    with open(data, newline="") as f:
        rows = list(csv.reader(f))
    with open(data, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(rows[0] + [f"TRUE_{c}" for c in columns])
        for row in rows[1:]:
            writer.writerow(row + [repr(truth[row[0]][c]) for c in columns])
    binding = copy.deepcopy(port["binding"])
    for c in columns:
        unit = pmx_coveval_port.UNITS[c]
        binding["covariate_columns"].append({
            "column": f"TRUE_{c}",
            "declaration": {"id": f"TRUE_{c}", "value": {"type": "numeric", "unit": unit},
                            "missingness": {"policy": "forbidden"}},
            "unit_conversion": {"source_unit": unit, "canonical_unit": unit, "factor": 1.0}})
    model = copy.deepcopy(port["model"])
    sm = model["scientific_model"]
    fixed = FIXED.get(name.split("_")[1], {})
    for ip in sm["individual_parameters"]:
        parameter = ip["id"][:-2]
        if parameter in columns:
            ip["expression"] = {"op": "covariate", "id": f"TRUE_{parameter}"}
        else:
            ip["expression"] = {"op": "fixed", "id": parameter}
            for p in sm["parameters"]:
                if p["id"] == parameter:
                    p["value"] = fixed[parameter]
    paths = {k: work / f"{name}.{k}.json" for k in ("binding", "model", "events", "simulation")}
    paths["binding"].write_bytes((json.dumps(binding)).encode())
    paths["model"].write_bytes((json.dumps(model)).encode())
    mantra = str(Path(root).resolve() / "target/release/mantra")
    for argv in (["bind-data", str(data), "--binding", str(paths["binding"]), "--output", str(paths["events"])],
                 ["simulate", str(paths["model"]), str(paths["events"]), "--no-random-effects",
                  "--no-residual-noise", *extra, "--output", str(paths["simulation"])]):
        result = subprocess.run([mantra, *argv], capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"mantra {argv[0]}: {result.stderr.strip()[-500:]}")
    return json.loads(paths["simulation"].read_text())


def run(root):
    checkout = fetch_pmx_coveval.ensure(root)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        for name in SCENARIOS:
            strm = name.split("_")[1]
            truth = true_parameters(checkout, name)
            with open(checkout / "datasets" / f"{name}_table.csv", newline="") as f:
                records = list(csv.DictReader(f))
            by_subject = {}
            for k, r in enumerate(records):
                by_subject.setdefault(r["ID"], []).append((k, r))
            fixed = FIXED.get(strm, {})
            jobs = [(strm, [r for _, r in rs], {**truth[s], **fixed}) for s, rs in by_subject.items()]
            oracle = dict(zip(by_subject, pool.map(oracle_subject, jobs, chunksize=8)))
            simulation = mantra_predictions(root, checkout, name, truth, Path(tmp))
            row = compare(name, by_subject, oracle, simulation)
            if strm in ("3", "4"):
                # The integrator's default tolerance against a tight one: what of the gap is its.
                tight = compare(name, by_subject, oracle, mantra_predictions(
                    root, checkout, name, truth, Path(tmp), ("--generic-ode-rtol", "1e-11")))
                row["at_generic_ode_rtol_1e-11"] = {k: tight[k] for k in
                                                    ("max_relative_difference", "median_relative_difference")}
            rows.append(row)
            print(f"{name}: max relative difference {row['max_relative_difference']:.2e}", flush=True)
    return rows


def compare(name, by_subject, oracle, simulation):
    """MANTRA's predictions against the oracle's at every observation row, and upstream's residuals.

    `by_subject` holds each subject's `(data row, record)` pairs; MANTRA's records name their data row
    (`source_row`)."""
    predicted = {r["source_row"]: r["prediction"] for r in simulation if r["record_state"] == "observed"}
    differences, residuals = [], []
    for s, records in by_subject.items():
        rows = [k for k, r in records if r["EVID"] == "0"]
        if len(rows) != len(oracle[s]):
            raise RuntimeError(f"{name}: subject {s}: {len(rows)} observations, {len(oracle[s])} oracle values")
        for k, o in zip(rows, oracle[s]):
            if k not in predicted:
                raise RuntimeError(f"{name}: data row {k} has no MANTRA prediction")
            differences.append(abs(predicted[k] - o) / abs(o))
            residuals.append((float(dict(records)[k]["DV"]) / o - 1.0, (k, o)))
    if len(predicted) != len(differences):
        raise RuntimeError(f"{name}: MANTRA predicted {len(predicted)} records, the data hold {len(differences)}")
    kept = [where for _, where in residuals]
    residuals = np.array([r for r, _ in residuals])
    q1, median, q3 = np.percentile(residuals, [25, 50, 75])
    # A residual beyond 1 is an observation more than twice its prediction: upstream's simulated
    # value where the prediction is far below anything its own solver resolves. Named, not dropped.
    far = [{"data_row": k, "prediction": o, "residual": float(r)} for r, (k, o) in zip(residuals, kept) if abs(r) > 1.0]
    return {"scenario": name, "subjects": len(by_subject), "observations": len(differences),
            "max_relative_difference": float(max(differences)),
            "median_relative_difference": float(np.median(differences)),
            "residual_median": float(median), "residual_robust_sd": float((q3 - q1) / 1.3489795003921634),
            "residual_mean": float(residuals.mean()), "residual_sd": float(residuals.std(ddof=1)),
            "residuals_beyond_one": far}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    rows = run(args.root)
    report = {"schema_version": "mantra.pmx-coveval-commutability/v1", "issue": 318,
              "commit": fetch_pmx_coveval.COMMIT, "scenarios": rows}
    report = evidence_provenance.stamp(report, args.root)
    out = Path(args.root) / "validation" / "pmx_coveval" / "reports" / "commutability.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print("wrote", out)


if __name__ == "__main__":
    main()
