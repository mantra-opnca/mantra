#!/usr/bin/env python3
"""Summarise issue #23 per-run rows into validation/ferx/reports/ferx_fixed_point_report.json.

Only the rows and tolerances.json are read. Rows are never filtered: a missing counterpart row
is a failure entry, not a skipped pair. Usage: summarize_ferx.py REPO_ROOT
"""
import collections
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
ferx = root / "validation/ferx"
tol = json.loads((ferx / "tolerances.json").read_text())


def load_rows():
    rows = []
    for f in sorted((ferx / "reports").glob("*.rows.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines()]
    return rows


LOWER = {k: v for k, v in tol.get("lower_laplace_objectives", {}).items() if not k.startswith("_") and k != "class_overrides"}


def spec_for(tol, case_class, oid, q):
    """The tolerance a gated cell is held to, or None for an ungated one: the exact-Laplace objective
    under `tolerances`, and each issue #222 lower-Laplace objective under its own block."""
    if oid == tol["gated_objective_id"]:
        return {**(tol["tolerances"].get(q) or {}), **tol.get("class_overrides", {}).get(case_class, {}).get(q, {})} or None
    if oid in LOWER and q in LOWER[oid]["quantities"]:
        over = tol["lower_laplace_objectives"].get("class_overrides", {}).get(case_class, {}).get(oid, {}).get(q, {})
        return {"pairs": LOWER[oid]["pairs"], **LOWER[oid]["quantities"][q], **over}
    return None


def unavailable_allowed(oid):
    return LOWER.get(oid, {}).get("unavailable_allowed", False)


def summarize(rows, tol):
    cells = collections.defaultdict(lambda: collections.defaultdict(dict))
    unavailable = collections.Counter()
    for r in rows:
        if r["value"] is None:
            if r.get("unavailable_reason") and unavailable_allowed(r["objective_id"]):
                # A declared, named unavailability (FeRx has no Jacobian for its FO emulation):
                # the cell is reported as not comparable, never gated as a pass.
                unavailable[(r["case"], r["point"], r["objective_id"], r["quantity"])] += 1
                key = (r["case"], r["point"], r["objective_id"], r["quantity"])
                cells[key][(r["subject"], json.dumps(r["index"]))]["_unavailable"] = True
            continue  # unavailable value: the declared pair then has an unmatched side -> failure
        key = (r["case"], r["point"], r["objective_id"], r["quantity"])
        cells[key][(r["subject"], json.dumps(r["index"]))][r["tool"]] = r["value"]
    tools_in_case = collections.defaultdict(set)
    for r in rows:
        tools_in_case[r["case"]].add(r["tool"])
    errored = {r["case"] for r in rows if r["quantity"] == "evaluation_error"}
    for case, tools in tools_in_case.items():
        if case in errored:
            continue  # MANTRA refused to evaluate: reported under evaluation_errors, never silently gated
        assert {"mantra", "ferx"} <= tools, f"{case}: both tools must have rows, got {sorted(tools)}"
    known = {(t["case"], pt, q, tuple(f["pair"]))
             for f in json.loads((ferx / "known_findings.json").read_text())["findings"] for t in f["targets"] for pt in t["points"]
             for q in t.get("quantities", f.get("quantities", [f.get("quantity")]))}
    gated, classes = {}, {}
    for m in (ferx / "cases").glob("*/mapping.json"):
        mj = json.loads(m.read_text())
        gated[mj["case"]] = mj.get("gated", True)
        classes[mj["case"]] = mj.get("tolerance_class", "default")
    out = []
    for (case, point, oid, q), items in sorted(cells.items()):
        spec = spec_for(tol, classes[case], oid, q)
        if spec is None:
            continue
        for a, b in spec.get("pairs", tol["pairs"]):
            if a not in tools_in_case[case] or b not in tools_in_case[case]:
                continue  # comparator not part of this case (e.g. no closed form beyond Tier 0)
            n = worst_abs = worst_rel = 0
            missing = 0
            not_comparable = 0
            ok = True
            for vals in items.values():
                if vals.get("_unavailable"):
                    not_comparable += 1
                    continue
                if a not in vals or b not in vals:
                    if a in vals or b in vals:
                        missing += 1
                    continue
                va, vb = vals[a], vals[b]
                n += 1
                kind = spec.get("kind", "abs_rel")
                if kind == "both_true":
                    ok &= bool(va) and bool(vb)
                elif kind == "both_below_atol":
                    ok &= abs(va) <= spec["atol"] and abs(vb) <= spec["atol"]
                    worst_abs = max(worst_abs, abs(va), abs(vb))
                else:
                    d = abs(va - vb)
                    worst_abs = max(worst_abs, d)
                    worst_rel = max(worst_rel, d / max(1.0, abs(vb)))
                    ok &= d <= spec["atol"] + spec["rtol"] * abs(vb)
            if n == 0 and missing == 0 and not_comparable == 0:
                continue
            cell = {"case": case, "point": point, "objective_id": oid, "quantity": q,
                    "pair": [a, b], "n": n, "max_abs": worst_abs, "max_rel": worst_rel,
                    "unmatched": missing, "gated": gated[case] and not_comparable == 0,
                    "pass": bool(ok and missing == 0 and not_comparable == 0),
                    "known_finding": (case, point, q, (a, b)) in known}
            if not_comparable:
                cell["not_comparable"] = not_comparable
            out.append(cell)
    return out


if __name__ == "__main__":
    rows = load_rows()
    cells = summarize(rows, tol)
    arms = [
        {k: r[k] for k in ("case", "point", "objective_id", "value")}
        for r in rows
        if r["quantity"] == "objective_total" and r["objective_id"] != tol["gated_objective_id"]
        and r["objective_id"] not in LOWER
    ]
    report = {
        "approximation_arms": arms,
        "evaluation_errors": [{k: r[k] for k in ("case", "point", "tool", "objective_id", "reason")} for r in rows if r["quantity"] == "evaluation_error"],
        "schema": "mantra.ferx-fixed-point-report/v1",
        "n_rows": len(rows), "n_cells": len(cells),
        "n_failed": sum(not c["pass"] and c["gated"] and not c["known_finding"] for c in cells),
        "failures": [c for c in cells if not c["pass"] and c["gated"] and not c["known_finding"]],
        "known_findings": [c for c in cells if not c["pass"] and c["gated"] and c["known_finding"]],
        "ungated_information_arms": sorted({c["case"] for c in cells if not c["gated"]}),
        "cells": cells,
    }
    (ferx / "reports/ferx_fixed_point_report.json").write_bytes((json.dumps(report, indent=1) + "\n").encode())
    print(f"{report['n_cells']} cells, {report['n_failed']} failed")
