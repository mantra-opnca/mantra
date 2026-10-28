#!/usr/bin/env python3
"""Independent verification of the issue #23 fixed-point report (separate code from
summarize_ferx.py): re-derives every gated comparison row by row from the per-run rows and
tolerances, requires exact agreement with the checked-in report, and runs negative controls that
must make the gate fail. Usage: verify_ferx_report.py REPO_ROOT
"""
import copy
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
ferx = root / "validation/ferx"
tol = json.loads((ferx / "tolerances.json").read_text())
report = json.loads((ferx / "reports/ferx_fixed_point_report.json").read_text())
rows = []
for f in sorted((ferx / "reports").glob("*.rows.jsonl")):
    rows += [json.loads(line) for line in f.read_text().splitlines()]


UNGATED = {json.loads(m.read_text())["case"] for m in (ferx / "cases").glob("*/mapping.json")
           if not json.loads(m.read_text()).get("gated", True)}


CLASS = {json.loads(m.read_text())["case"]: json.loads(m.read_text()).get("tolerance_class", "default")
         for m in (ferx / "cases").glob("*/mapping.json")}


LOWER = {k: v for k, v in tol.get("lower_laplace_objectives", {}).items()
         if not k.startswith("_") and k != "class_overrides"}


def lower_spec(case, oid, q):
    over = tol["lower_laplace_objectives"].get("class_overrides", {}).get(CLASS[case], {}).get(oid, {}).get(q, {})
    return {"pairs": LOWER[oid]["pairs"], **LOWER[oid]["quantities"][q], **over}


def gate_failures(rows):
    """Number of gated (row-pair) violations, computed per row rather than per cell."""
    by = {}
    unavailable = set()
    for r in rows:
        lower = r["objective_id"] in LOWER and r["quantity"] in LOWER[r["objective_id"]]["quantities"]
        key = (r["case"], r["point"], r["objective_id"], r["quantity"], r["subject"], json.dumps(r["index"]))
        if r["value"] is None:
            if lower and r.get("unavailable_reason") and LOWER[r["objective_id"]].get("unavailable_allowed"):
                unavailable.add(key)
            continue
        exact = r["objective_id"] == tol["gated_objective_id"] and r["quantity"] in tol["tolerances"]
        if r["case"] in UNGATED or not (exact or lower):
            continue
        by.setdefault(key, {})[r["tool"]] = r["value"]
    bad = 0
    case_tools = {}
    for r in rows:
        case_tools.setdefault(r["case"], set()).add(r["tool"])
    for case, tools in case_tools.items():
        if case not in UNGATED and not {"mantra", "ferx"} <= tools:
            bad += 1
    for key, vals in by.items():
        case, point, oid, q, sub, idx = key
        if key in unavailable:
            continue
        if oid in LOWER:
            spec = lower_spec(case, oid, q)
        else:
            spec = {**tol["tolerances"][q], **tol.get("class_overrides", {}).get(CLASS[case], {}).get(q, {})}
        for a, b in spec.get("pairs", tol["pairs"]):
            if a not in case_tools[case] or b not in case_tools[case]:
                continue
            if (a in vals) != (b in vals) or (a not in vals and b not in vals):
                bad += (a in vals) != (b in vals)
                continue
            va, vb = vals[a], vals[b]
            kind = spec.get("kind", "abs_rel")
            if kind == "both_true":
                bad += not (va and vb)
            elif kind == "both_below_atol":
                bad += not (abs(va) <= spec["atol"] and abs(vb) <= spec["atol"])
            else:
                bad += not (abs(va - vb) <= spec["atol"] + spec["rtol"] * abs(vb))
    return bad


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)


KNOWN = {(t["case"], pt, q, tuple(f["pair"]))
         for f in json.loads((ferx / "known_findings.json").read_text())["findings"] for t in f["targets"] for pt in t["points"]
         for q in t.get("quantities", f.get("quantities", [f.get("quantity")]))}

# 1. The report's headline counts must equal the independent recomputation.
real_bad = gate_failures([r for r in rows if (r["case"], r["point"], r["quantity"]) not in {(k[0], k[1], k[2]) for k in KNOWN}])
check(real_bad == 0, f"{real_bad} gated row-pair violations outside the declared known findings")
only_known = gate_failures([r for r in rows if (r["case"], r["point"], r["quantity"]) in {(k[0], k[1], k[2]) for k in KNOWN}])
check(only_known > 0 or not KNOWN, "a declared known finding no longer fails; remove it from known_findings.json")
check(report["n_failed"] == 0, "checked-in report disagrees: it records failures")
check(report["n_rows"] == len(rows), "report row count differs from rows on disk")
check(all(c["pass"] or c["known_finding"] for c in report["cells"] if c["gated"]), "a gated report cell fails and is not a known finding")
check(len({(c["case"], c["point"], c["quantity"], tuple(c["pair"])) for c in report["known_findings"]}) == len(KNOWN),
      "report known findings differ from known_findings.json")
# MANTRA's censored contribution is tail-stable (issue #249): its Q error against the 60-digit oracle must stay at rounding level.
# The pre-fix A&S 7.1.26 polynomial was off by 1e-4 relative at the same points.
oracle = json.loads((ferx / "reports/bloq_oracle.json").read_text())["q_error_vs_oracle"]
check(len(oracle) > 0 and all(r["mantra"] <= 1e-12 for r in oracle), "MANTRA's censored Q error against the 60-digit oracle exceeds 1e-12")
check(sum(c["n"] for c in report["cells"]) > 0, "report is empty")


# 2. Negative controls: each plausible wrong implementation must trip the gate.
def mutate(fn):
    out = copy.deepcopy(rows)
    for r in out:
        if r["value"] is not None:
            fn(r)
    return gate_failures(out)


controls = {
    "missing_2pi_constant_in_q": lambda r: r.update(value=r["value"] - r.get("normalization_offset", 0.0))
    if r["tool"] == "ferx" and r["quantity"] in ("q_at_eta", "mode_q") else None,
    "laplace_term_shifted_by_half_nat": lambda r: r.update(value=r["value"] - 0.5)
    if r["tool"] == "ferx" and r["quantity"] == "laplace_subject" else None,
    "hessian_off_by_1e-4_relative": lambda r: r.update(value=r["value"] * (1 + 1e-4))
    if r["tool"] == "ferx" and r["quantity"] == "hessian" else None,
    "objective_off_by_1e-4_relative": lambda r: r.update(value=r["value"] * (1 + 1e-4))
    if r["tool"] == "ferx" and r["quantity"] == "objective_total" and r["objective_id"] == tol["gated_objective_id"] else None,
    "unconverged_mode_reported_converged_false": lambda r: r.update(value=False)
    if r["tool"] == "mantra" and r["quantity"] == "mode_converged" else None,
    "missing_ferx_rows": lambda r: r.update(tool="dropped")
    if r["tool"] == "ferx" and r["quantity"] == "score" else None,
    # Issue #222: the lower-Laplace arms trip on the plausible wrong comparisons too.
    "lower_laplace_missing_2pi_constant": lambda r: r.update(value=r["value"] - r.get("normalization_offset", 0.0))
    if r["tool"] == "ferx" and r["objective_id"] in LOWER and r["quantity"] == "subject_nll" else None,
    "lower_laplace_subject_off_by_1e-4_relative": lambda r: r.update(value=r["value"] * (1 + 1e-4))
    if r["tool"] == "mantra" and r["objective_id"] in LOWER and r["quantity"] == "subject_nll" else None,
}


def swapped_interaction(rows):
    """FeRx's FOCE and FOCE-I values exchanged: an interaction flag read the wrong way round."""
    out = copy.deepcopy(rows)
    swap = {"foce_conditional_gaussian": "focei_expected_curvature",
            "focei_expected_curvature": "foce_conditional_gaussian"}
    for r in out:
        if r["tool"] == "ferx" and r["objective_id"] in swap:
            r["objective_id"] = swap[r["objective_id"]]
    return gate_failures(out)


if LOWER and any(r["objective_id"] in LOWER for r in rows):
    n = swapped_interaction(rows)
    check(n > 0, "negative control 'foce_focei_swapped' did not fail the gate")
    print(f"negative control foce_focei_swapped: {n} violations (expected > 0)")
for name, fn in controls.items():
    n = mutate(fn)
    check(n > 0, f"negative control '{name}' did not fail the gate")
    print(f"negative control {name}: {n} violations (expected > 0)")
print(f"OK: {len(rows)} rows, {len(report['cells'])} cells, all gates pass, {len(controls)} negative controls trip")
