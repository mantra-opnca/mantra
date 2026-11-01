#!/usr/bin/env python3
"""Issue #34: assert what `validation/model_composition/README.md` claims, from its reports.

Every claim the page makes in prose beyond its generated tables is checked here, against the full
reports where they exist and against the smoke reports `just validation` writes every commit, so
neither a rerun nor a code change can leave the page claiming what the code no longer does.

Usage: verify_model_composition.py ROOT
"""

import json
import math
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
    check(len(rows) == 11, f"{name}: eleven compositions, four of them processed (issue #317)")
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
    # The README: "The first eight are units."
    check(all("unit" in case["message"] for case in report["cases"][:8])
          and "unit" not in report["cases"][8]["message"],
          f"{name}: the first eight cases, and only those, are refused for their units")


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


def sequential_claims(report, name):
    """Section 5's prose, from the full report and the first run it compares with."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "evidence", Path(__file__).with_name("model_composition_evidence.py"))
    evidence = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evidence)
    summary = evidence.sequential_summary(report)

    def stats(case, mode, pid):
        errors = summary[(case, mode)]["errors"][pid]
        covered = summary[(case, mode)]["covered"][pid]
        bias = 100 * sum(errors) / len(errors)
        rmse = 100 * math.sqrt(sum(e * e for e in errors) / len(errors))
        return bias, rmse, 100 * sum(covered) / len(covered)

    for (case, mode), entry in summary.items():
        check(entry["failed"] == 0 and entry["converged"] == entry["fitted"],
              f"{name}: every {mode} fit of {case} converged")
        for pid in report["truth"][case]:
            check(abs(stats(case, mode, pid)[0]) <= 4.5, f"{name}: {case} {mode} {pid} within 4% bias")
    sequential = [c for c in report["truth"] if (c, "ppp") in summary]
    for case in sequential:
        variance = next(p for p in report["truth"][case] if p.startswith("omega"))
        for pid in report["truth"][case]:
            a, b = stats(case, "simultaneous", pid), stats(case, "ppp_and_d", pid)
            check(abs(a[0] - b[0]) <= 0.5 and abs(a[1] - b[1]) <= 0.5,
                  f"{name}: {case} PPP&D matches the simultaneous fit on {pid}")
            ipp, replay = stats(case, "ipp", pid), stats(case, "replay", pid)
            check(abs(ipp[0] - replay[0]) <= 2 and abs(ipp[1] - replay[1]) <= 2,
                  f"{name}: {case} replay tracks IPP on {pid}")
            check(91 <= ipp[2] <= 97 and 89 <= stats(case, "ippse", pid)[2] <= 97,
                  f"{name}: {case} IPP covers {pid} at 91-97% and IPPSE at 89-97%")
        ppp_rmse = stats(case, "ppp", variance)[1]
        check(all(ppp_rmse > stats(case, m, variance)[1] + 5 for m in evidence.MODE_ORDER if m != "ppp"),
              f"{name}: {case} PPP has the largest variance RMSE")
        ppp_coverage = [stats(case, "ppp", p)[2] for p in report["truth"][case]]
        if case == "effect-compartment Emax":
            check(sum(c >= 98 for c in ppp_coverage) == 4,
                  f"{name}: {case} PPP covers four of six parameters at 98-100%")
        else:
            check(round(min(ppp_coverage)) == 90 and round(max(ppp_coverage)) == 99,
                  f"{name}: {case} PPP coverage runs from 90% to 99%")
        medians = {m: sorted(summary[(case, m)]["seconds"])[50] for m in evidence.MODE_ORDER}
        check(min(medians, key=medians.get) == "ipp" and max(medians, key=medians.get) == "replay",
              f"{name}: {case} IPP is cheapest and replay most expensive")
    first = REPORTS / f"sequential_recovery_{evidence.FIRST_SEQUENTIAL_RUN}.json"
    if first.exists():
        before = evidence.sequential_summary(json.loads(first.read_text()))
        for case in sequential:
            check(before[(case, "ppp_and_d")]["converged"] <= 90,
                  f"{name}: the first run left about one PPP&D fit in ten of {case} unconverged")
            check(before[(case, "replay")]["converged"] <= 60,
                  f"{name}: the first run left 41-48% of the replay fits of {case} unconverged")
        emax = "effect-compartment Emax"
        old = sorted(before[(emax, "replay")]["seconds"])[50]
        new = sorted(summary[(emax, "replay")]["seconds"])[50]
        check(round(old, 1) == 2.4 and round(new, 1) == 3.7,
              f"{name}: replay's Emax median rose from 2.4 s to 3.7 s")


def processed_claims(oracle, reference):
    """Section 6 (issue #317)."""
    name = "processed_oracle.json"
    check(len(oracle["cases"]) == 4 and all(r["passed"] for r in reference["rows"]),
          f"{name}: the four processed compositions agree with the scipy oracle")
    check(all(c["objective"]["bitwise_equal"] for c in oracle["cases"]),
          f"{name}: every population objective is bitwise equal at one and eight threads")
    clock = oracle["clock_monolith"]
    check(clock["objective_relative_gap"] < 1e-8 and clock["max_conditional_nll_relative_gap"] < 1e-7,
          f"{name}: the windowed AUC agrees with the clock-written monolith")
    check(max(r["relative_gap"] for r in oracle["report_agreement"]) < 1e-12,
          f"{name}: the processed Cmax is the metrics report's")
    control = oracle["control"]
    window = control["window_auc"]
    after = [w for t, w in zip(control["time"], window) if t >= 24]
    check(max(after) - min(after) == 0.0 and all(w == 0.0 for t, w in zip(control["time"], window)
                                                 if t < 24),
          f"{name}: the windowed AUC reads 0 before 24 h and one value from then on")
    check(control["cumulative_auc"][-1] > 3 * window[-1],
          f"{name}: the cumulative AUC grows past three times the window's on the same doses")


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
    sequential = REPORTS / "sequential_recovery.json"
    if sequential.exists():
        sequential_claims(json.loads(sequential.read_text()), sequential.name)
    processed = REPORTS / "processed_oracle.json"
    if processed.exists():
        processed_claims(json.loads(processed.read_text()),
                         json.loads((REPORTS / "processed_reference.json").read_text()))
    check(found, "no model-composition report found")
    if FAILURES:
        raise SystemExit("validation/model_composition/README.md claims what its reports do not:\n- "
                         + "\n- ".join(FAILURES))
    print("model composition claims hold")


if __name__ == "__main__":
    main()
