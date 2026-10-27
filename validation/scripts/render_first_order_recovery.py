#!/usr/bin/env python3
"""Render `validation/first_order_recovery/README.md` (the pilot, `--mode full`) or
`README.smoke.md` (`--mode smoke`) from its report (issue #305). Every planned run is in the
tables: a failed or not-run arm counts against its arm. `--check` writes nothing and fails when the
page is out of date.

    python3 validation/scripts/render_first_order_recovery.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import render, table  # noqa: E402

KINDS = ("ordinary", "adverse", "eigen")


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "first_order_recovery"
    stem = "ablation" if args.mode == "smoke" else "pilot"
    report = json.loads(evidence_tier.report_path(layer / "reports", stem, args.mode).read_text())
    runs = report["runs"]
    arms = report["summary"]["arms"]
    planned = len(runs)
    accounted = sum(entry["planned"] for kinds in arms.values() for entry in kinds.values())
    if planned != accounted:
        raise SystemExit(f"first_order_recovery: {planned} runs but {accounted} in the summary")
    rows = []
    for arm, kinds in arms.items():
        for kind in KINDS:
            if kind not in kinds:
                continue
            e = kinds[kind]
            low, high = e["recovered_interval"]
            row = [f"`{arm}`", kind, str(e["planned"]), str(e["recovered"]),
                   f"{fmt(low)}-{fmt(high)}" if low is not None else "-", str(e["failed"]), str(e["not_run"])]
            # A wall time is a measurement of one machine on one run: the every-commit page, which
            # a rerun must reproduce, does not state one.
            if args.mode == "full":
                row += [fmt(e["median_wall_seconds"]), fmt(e["p90_wall_seconds"])]
            rows.append(row)
    header = ["arm", "starts", "planned", "recovered", "95% interval (Wilson)", "failed", "not run"]
    if args.mode == "full":
        header += ["median wall s", "p90 wall s"]
    summary = table(header, ["---", "---"] + ["---:"] * (len(header) - 2), rows)
    by_fixture = {}
    tolerance = report["summary"]["reference_basin_nats_used"]
    for r in runs:
        key = (r["fixture"], r["arm"])
        entry = by_fixture.setdefault(key, [0, 0])
        entry[0] += 1
        if (r.get("status") == "ran" and r["converged"] and r["conditional_hessian_flagged"] == 0
                and r["reference_gap"] is not None and abs(r["reference_gap"]) <= tolerance):
            entry[1] += 1
    fixtures = sorted({f for f, _ in by_fixture})
    arm_names = list(arms)
    fixture_rows = [[f"`{f}`"] + [f"{by_fixture.get((f, a), [0, 0])[1]}/{by_fixture.get((f, a), [0, 0])[0]}"
                                  for a in arm_names] for f in fixtures]
    per_fixture = table(["fixture"] + [f"`{a}`" for a in arm_names], ["---"] + ["---:"] * len(arm_names),
                        fixture_rows)
    references = table(["fixture", "reference objective", "reference converged"], ["---", "---:", "---"],
                       [[f"`{f}`", fmt(v["objective"], 4), str(v["converged"]).lower()]
                        for f, v in sorted(report["references"].items())])
    skipped_rows = [[f"`{f}`", f"`{e['start']}`", e["reason"]]
                    for f, entries in sorted(report.get("skipped_starts", {}).items()) for e in entries]
    skipped = table(["fixture", "start", "why it is no model"], ["---", "---", "---"], skipped_rows) \
        if skipped_rows else "None: every generated start is a model."
    blocks = {"summary": summary, "per-fixture": per_fixture, "references": references, "skipped": skipped}
    render(evidence_tier.readme_path(layer, args.mode), blocks, args.check,
           f"python3 validation/scripts/render_first_order_recovery.py --mode {args.mode}")


if __name__ == "__main__":
    main()
