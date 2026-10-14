#!/usr/bin/env python3
"""Issue #34: assert what `validation/model_composition/README.md` claims, from its reports.

Every claim the page makes in prose beyond its generated tables is checked here, against the full
reports where they exist and against the smoke reports `just validation` writes every commit, so
neither a rerun nor a code change can leave the page claiming what the code no longer does.

Usage: verify_model_composition.py ROOT
"""

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORTS = ROOT / "validation/model_composition/reports"
PK_EFFECTS = {"ETA_KA", "ETA_KE"}
FAILURES = []


def check(condition, message):
    if not condition:
        FAILURES.append(message)


def omega_claims(report, name):
    initial = report["initial_objective"]
    total = initial["pk"] + initial["biomarker"]
    check(abs(initial["joint"] - total) <= 1e-8 * total,
          f"{name}: the joint objective at the declared point is the sum of the separate ones")
    check(report["chart"]["structured"]["omega_coordinates"] == 6
          and report["chart"]["unstructured"]["omega_coordinates"] == 10,
          f"{name}: the block-diagonal chart has 6 Omega coordinates where the dense one has 10")
    for row in report["optimizers"]:
        label = f"{name}, {row['optimizer']}"
        separate = row["separate"]["objective"]
        check(abs(row["objective_gap"]) <= 1e-8 * separate,
              f"{label}: one fit reaches the separate fits' summed objective")
        check(row["max_abs_cross_covariance"] == 0.0,
              f"{label}: every cross-subsystem covariance is exactly zero")
        check(row["max_parameter_relative_gap"] <= 1e-4,
              f"{label}: every parameter agrees with the separate fits to 1e-4")
        check(row["max_omega_correlation_gap"] <= 1e-3,
              f"{label}: every Omega cell agrees with the separate fits to 1e-3 correlation units")
        check(row["joint"]["converged"] == row["separate"]["converged"],
              f"{label}: one fit converges exactly where the separate fits do")
    control = report["control"]
    check(control["objective"] < control["separate_objective"] - 1.0,
          f"{name}: the unstructured control reaches a different, lower objective")
    check(control["max_omega_correlation_gap"] > 0.05,
          f"{name}: the unstructured control estimates cross-subsystem correlations")
    for cell in report["uncertainty"]["structured"]:
        cross = "covariance" in cell["parameter"] and (
            sum(e in cell["parameter"] for e in PK_EFFECTS) == 1)
        if cross:
            check(cell["derivation"]["kind"] == "fixed_zero" and not cell["has_coordinate"],
                  f"{name}: {cell['parameter']} is reported as a structural zero")
    for cell in report["uncertainty"]["unstructured"]:
        if "covariance" in cell["parameter"]:
            check(cell["derivation"]["kind"] == "independent"
                  and (cell["standard_deviation"] or 0.0) > 0.0,
                  f"{name}: unstructured {cell['parameter']} is estimated with an error")


def lowering_claims(report, name):
    rows = report["rows"]
    check(len(rows) > 100, f"{name}: the oracle covers more than a hundred analytical fixtures")
    for row in rows:
        label = f"{name}, {row['fixture']}"
        if row["status"] == "refused":
            check(bool(row.get("reason")), f"{label}: a refusal states its reason")
            continue
        check(row["status"] in ("lowered", "lowered, not compared"), f"{label}: a known status")
        if row["status"] != "lowered":
            check(bool(row.get("reason")), f"{label}: an uncompared row states why")
            continue
        gaps = row["max_relative_gap"]
        check(gaps["prediction"] <= 1e-7, f"{label}: predictions agree to 1e-7")
        for key in ("conditional_nll", "gradient", "hessian"):
            if key in gaps:
                check(gaps[key] <= 1e-7, f"{label}: {key} agrees to 1e-7")
        objective = row.get("laplace_objective", {})
        resolved = row.get("smallest_prediction_at_modes", 0.0) > 1e3 * report["tolerances"]["atol"]
        if "relative_gap" in objective and resolved:
            check(objective["relative_gap"] <= 1e-8, f"{label}: the Laplace objective agrees to 1e-8")
    kinds = {r["kind"] for r in rows if r["status"] == "lowered" and "hessian" in r["max_relative_gap"]}
    for kind in ("one_compartment_linear", "mammillary_linear", "one_compartment_michaelis_menten",
                 "transit_absorption_linear", "matrix_exponential"):
        check(kind in kinds, f"{name}: {kind} is compared through the joint Hessian")
    check(all(r["status"] == "refused" for r in rows
              if r["kind"] == "one_compartment_zero_order_elimination"),
          f"{name}: zero-order elimination is refused")


def flatten_claims(report, name):
    rows = report["rows"]
    check(len(rows) == 7, f"{name}: seven compositions")
    for row in rows:
        label = f"{name}, {row['composition']}"
        check(row["objective"]["relative_gap"] == 0.0, f"{label}: the objective equals the monolith's")
        for key, value in row["max_relative_gap"].items():
            check(value == 0.0, f"{label}: the {key} equals the monolith's")
        if row["fit"]:
            check(row["fit"]["objective_relative_gap"] == 0.0
                  and row["fit"]["max_parameter_relative_gap"] == 0.0,
                  f"{label}: the fit reaches exactly the monolith's optimum")
            check(row["fit"]["flattened"]["converged"] == row["fit"]["monolith"]["converged"],
                  f"{label}: the fits converge alike")
    by = {r["composition"]: r for r in rows}
    check(by["autoinduction"]["feedback"] == [["pk", "enz"]],
          f"{name}: the autoinduction composition is recorded as feedback")
    check(by["autoinduction"]["children"][0]["inlined_individual_parameters"] == ["pk.CL_i"],
          f"{name}: the state-dependent clearance is inlined")
    check(sorted(by["disconnected_pk_biomarker"]["disconnected"]) == ["bio", "pk"],
          f"{name}: the disconnected pair is recorded as disconnected")
    check(by["auc_driven"]["processing"] == ["processing.AUC"],
          f"{name}: the AUC is a processing state")
    check(by["chain_four"]["states"] == 5, f"{name}: the four-child chain has five states")


def error_claims(report, name):
    for case in report["cases"]:
        check(case["refused"] and case["matched"],
              f"{name}: '{case['case']}' is refused for its own reason")


def step_claims(report, name):
    for trace in report["traces"]:
        check(len(trace["coupled"]) <= 1.1 * len(trace["pk_alone"]),
              f"{name}, {trace['case']}: the coupled solve takes at most 10% more steps than the PK alone")
    for row in report["tolerance"]:
        if row["atol"] == report["defaults"]["atol"]:
            errors = row["max_relative_error"]
            check(errors["pk.CONC"] <= 1e-5 and errors["pd.RESP"] <= 1e-6,
                  f"{name}: at amount scale {row['amount_scale']} the default tolerances keep the "
                  "concentration to 1e-5 and the response to 1e-6")


def main():
    found = False
    for file, claims in [("omega_structure", omega_claims), ("lowering_oracle", lowering_claims),
                         ("flatten_oracle", flatten_claims), ("error_matrix", error_claims),
                         ("step_traces", step_claims)]:
        for suffix in ("", "_smoke"):
            path = REPORTS / f"{file}{suffix}.json"
            if path.exists():
                found = True
                claims(json.loads(path.read_text()), path.name)
    check(found, "no model-composition report found")
    if FAILURES:
        raise SystemExit("validation/model_composition/README.md claims what its reports do not:\n- "
                         + "\n- ".join(FAILURES))
    print("model composition claims hold")


if __name__ == "__main__":
    main()
