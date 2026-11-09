#!/usr/bin/env python3
"""Render the tuning sweep evidence's tables into `validation/tuning/README.md` from
`reports/tuning.json` (issue #176). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_tuning.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def scenario(report, key):
    return next(s for s in report["scenarios"] if s["key"] == key)


def claims_block(report):
    rows = []
    for s in report["scenarios"]:
        for claim in s["claims"]:
            rows.append([s["key"], claim["claim"], "holds" if claim["holds"] else "**fails**"])
    return table(["Scenario", "Claim", "Result"], ["---", "---", "---"], rows)


def dry_run_block(report):
    facts = scenario(report, "dry_run")["facts"]
    rows = []
    for t in facts["tuples"]:
        what = t["disposition"]
        if t["candidate"]:
            what += f" ({t['candidate']})"
        if t["reason"]:
            what += f": {t['reason']}"
        rows.append([str(t["index"]), " / ".join(t["values"]), what])
    counts = facts["counts"]
    estimate = facts["estimate"]
    lead = (f"{counts['tuples']} tuples: {counts['candidates']} candidates, {counts['duplicates']} "
            f"duplicates, {counts['infeasible']} infeasible. Running them would take "
            f"{estimate['attempts']} attempts ({estimate['attempts_per_candidate']} per candidate).")
    notes = "\n".join(f"- {n}" for n in facts["notes"])
    return lead + "\n\n" + table(["Tuple", "Values", "Resolves to"], ["---:", "---", "---"], rows) + \
        "\n\nThe plan's notes:\n\n" + notes


def metric(c, key, digits=4):
    m = c["metrics"].get(key)
    return "" if m is None else f"{m['value']:.{digits}f}"


def sweep_block(report):
    facts = scenario(report, "sweep")["facts"]
    rows = []
    for c in facts["candidates"]:
        trials = ", ".join(f"{k} x{v}" for k, v in c["trials"].items())
        why = (c["reason"] or "; ".join(f"{k}: {v}" for k, v in c["unscored"].items())).split(" (hint:")[0]
        rows.append([c["label"], c["status"], metric(c, "objective"), metric(c, "aic"), metric(c, "bic"),
                     metric(c, "held_out_objective", 7), str(c["counted_coordinates"]), trials, why])
    outcome = facts["outcome"]
    lead = (f"Outcome: **{outcome['kind']}** {outcome['selected'] or outcome['reason']} "
            f"({outcome['study']}; stop `{outcome['stop']}`). The decision recorded "
            f"{facts['decision']['counts']['excluded']} exclusions over the comparison of every "
            f"full-data attempt (standings: {', '.join(f'{n} {k}' for k, n in facts['comparison_standings'].items())}).")
    return lead + "\n\n" + table(
        ["Candidate", "Status", "Objective (nats)", "AIC", "BIC", "Held-out (nats)", "k", "Trials", "Why"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---", "---"], rows)


def rules_block(report):
    cases = scenario(report, "selection_rules")["facts"]["cases"]
    rows = []
    for name, case in cases.items():
        o = case["outcome"]
        statuses = ", ".join(f"{k} {v}" for k, v in case["statuses"].items())
        rows.append([name, o["study"], o["kind"], o["selected"] or o["reason"],
                     "yes" if o["decision"] else "no", statuses])
    return table(["Rule", "Study", "Outcome", "Selected or why", "Decision recorded", "Statuses"],
                 ["---", "---", "---", "---", "---", "---"], rows)


def stopping_block(report):
    cases = scenario(report, "stopping")["facts"]["cases"]
    rows = []
    for name, case in cases.items():
        o = case["outcome"]
        rows.append([name, o["stop"], str(o["considered"]), str(case["not_considered_after_stop"]),
                     o["selected"] or o["reason"], case["digest"]])
    return table(["Run", "Stop", "Considered", "Not considered after stop", "Selected", "Outcome digest"],
                 ["---", "---", "---:", "---:", "---", "---"], rows)


def mixture_block(report):
    facts = scenario(report, "mixture_count")["facts"]
    rows = [[c["label"], c["status"], metric(c, "objective"), metric(c, "bic"), str(c["counted_coordinates"])]
            for c in facts["candidates"]]
    outcome = facts["outcome"]
    return f"Outcome: **{outcome['kind']}** {outcome['selected'] or outcome['reason']}.\n\n" + table(
        ["Candidate", "Status", "Objective (nats)", "BIC", "k"], ["---", "---", "---:", "---:", "---:"], rows)


def determinism_block(report):
    facts = scenario(report, "determinism")["facts"]["resume"]
    sweep = scenario(report, "sweep")["facts"]
    rows = [
        ["concurrency 3, `--threads 2`", sweep["digest"]],
        ["fresh, concurrency 1, `--threads 1`", sweep["digest"] + " (equal)"],
        ["interrupted (driver cancelled) and resumed", sweep["digest"] + " (equal)"],
    ]
    lead = ("Cancelling the driver " + ("cancelled" if facts["driver_cancelled_a_trial"] else "did not cancel")
            + " the trial it had in flight; the resume " + ("kept the cancelled attempt on record and ran it again"
            if facts["cancelled_attempts_retained"] else "found no cancelled attempt")
            + f", and duplicated {facts['duplicated_completed_trials']} completed trials.")
    return lead + "\n\n" + table(["Execution", "Outcome digest"], ["---", "---"], rows)


def storage_block(report):
    s = scenario(report, "storage")["facts"]["storage"]
    e = scenario(report, "rerun_export")["facts"]["export"]
    rows = [
        ["events document", f"{s['events_document_bytes']} bytes"],
        ["copies of it in the project store", str(s["events_objects"])],
        ["run records (every trial)", str(s["run_records"])],
        ["completed full-data runs", str(s["completed_full_runs"])],
        ["copies of it if each were a standalone bundle", str(s["materialized_full_runs_events_copies"])],
        ["export: artifacts", ", ".join(e["artifact_kinds"])],
        ["export: verifies with the project moved away", "yes" if e["valid_without_project"] else "no"],
    ]
    return table(["Quantity", "Value"], ["---", "---"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "tuning"
    report = json.loads((layer / "reports" / "tuning.json").read_text())
    render(
        layer / "README.md",
        {
            "claims": claims_block(report),
            "dry-run": dry_run_block(report),
            "sweep": sweep_block(report),
            "rules": rules_block(report),
            "stopping": stopping_block(report),
            "mixture": mixture_block(report),
            "determinism": determinism_block(report),
            "storage": storage_block(report),
        },
        args.check,
        "python3 validation/scripts/render_tuning.py",
    )


if __name__ == "__main__":
    main()
