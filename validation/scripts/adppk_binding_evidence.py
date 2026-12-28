"""CDISC ADPPK import (issue #428, validation/adppk_binding/README.md, docs/adppk-import.md).

Two synthetic tables are imported through `mantra bind-data --adppk-request` and held to:

- `expected-events.json`, written by hand from the table and the request, never from an import;
- an ordinary data binding of a table converted by hand (`equivalent.csv`, `equivalent.binding.json`);
- the same `mantra simulate` predictions and `mantra evaluate-point` value, gradient and Hessian of
  `LaplaceContinuous` from all three documents, bit for bit, at 1 and 8 threads.

The state table is listed whole by the `adppk_state_table` example and held to the rules as this file
states them. Plausible wrong readings of the same tables are built as controls and must differ, and
edited tables and requests must be refused by row and rule with no event document written.

    python3 validation/scripts/adppk_binding_evidence.py [ROOT] [--target DIR]
"""

import argparse
import collections
import copy
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import evidence_provenance  # noqa: E402

COHORTS = ["single", "pooled"]
THREADS = [1, 8]
BINARIES = {}


def mantra(root, *args, threads=None):
    """`threads` sizes the process's own pool, which is how a command without `--threads` is set."""
    env = {**os.environ, "RAYON_NUM_THREADS": str(threads)} if threads else None
    return subprocess.run([str(BINARIES["mantra"]), *map(str, args)], cwd=root, capture_output=True, text=True,
                          env=env)


def ran(done):
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(done.args)} failed: {done.stderr.strip()}")
    return done.stdout


def helper(root, *args):
    return ran(subprocess.run([str(BINARIES["states"]), *map(str, args)], cwd=root, capture_output=True, text=True))


# --- The state table, stated independently ------------------------------------------------------


def oracle(facts, policy):
    """The first statement that applies, in the order a reader of the request would check a row."""
    # A reset row and a reset-then-dose row (issue #495) carry what a dose row may: no value, no flag.
    record = {"dose": ("dose_record", "dose"), "reset": ("reset_record", "reset"),
              "reset_then_dose": ("reset_then_dose_record", "reset_then_dose")}.get(facts["event"])
    dose = record is not None
    number = facts["value"] in ("number", "number_outside_limits")
    blank = facts["value"] == "missing"
    flagged_missing = facts["missing_flag"] == "missing"
    sides = {"none": [], "below": ["below"], "above": ["above"], "both": ["below", "above"]}[facts["quantification"]]
    excluded = facts["exclusion"] == "flagged"
    if dose:
        statements = [
            (facts["exclusion"] != "none", "excluded_dose", None),
            (bool(sides), "quantification_flag_on_dose", None),
            (number, "value_on_dose", None),
            (True, *record),
        ]
    else:
        side = sides[0] if len(sides) == 1 else None
        rule = policy[side] if side else None
        left_right = {"below": "left", "above": "right"}.get(side)
        statements = [
            (facts["exclusion"] == "flag_without_reason", "exclusion_without_reason", None),
            (facts["exclusion"] == "reason_without_flag", "reason_without_exclusion", None),
            (len(sides) == 2, "both_quantification_flags", None),
            (side and excluded and not policy["exclude_quantification_overlap"],
             "exclusion_overlaps_quantification", None),
            (side and not excluded and rule == "refuse", "no_censoring_rule", None),
            (side and not excluded and facts["limit"] == "absent", "limit_absent", None),
            (side and not excluded and facts["limit"] == "invalid", "limit_invalid", None),
            (side and not excluded and number, "number_beside_quantification_flag", None),
            (blank and not flagged_missing, "observed_without_value", None),
            (side and excluded, "excluded_over_quantification", "excluded_observation"),
            (excluded, "excluded_record", "excluded_observation"),
            (side and flagged_missing and rule == "censor", "missing_flag_beside_quantification_flag", None),
            (side and flagged_missing, f"{side}_limit_censored_over_missing", f"{left_right}_censored_observation"),
            (side, f"{side}_limit_censored", f"{left_right}_censored_observation"),
            (blank, "missing_record", "missing_observation"),
            (flagged_missing, "missing_with_value", None),
            (facts["value"] == "number_outside_limits", "unflagged_outside_limits", None),
            (True, "observed_record", "observation"),
        ]
    return next((rule, state) for applies, rule, state in statements if applies)


def state_table(root):
    cells, disagreements, counts = 0, [], collections.Counter()
    grid = {}
    shown = {"below": "censor_over_missing_flag", "above": "censor_over_missing_flag",
             "exclude_quantification_overlap": False}
    for line in helper(root, "states").splitlines():
        facts, policy, rule, state = json.loads(line)
        cells += 1
        counts[state or "refused"] += 1
        if (rule, state) != oracle(facts, policy):
            disagreements.append({"facts": facts, "policy": policy, "mantra": [rule, state],
                                  "oracle": oracle(facts, policy)})
        if policy == shown and facts["limit"] == "valid" and facts["exclusion"] in ("none", "flagged"):
            key = f"{facts['event']}|{facts['exclusion']}|{facts['quantification']}|{facts['value']}|{facts['missing_flag']}"
            grid[key] = {"rule": rule, "state": state}
    rules = [json.loads(line) for line in helper(root, "rules").splitlines()]
    return {"cells": cells, "disagreements": len(disagreements), "first_disagreements": disagreements[:5],
            "cells_by_state": dict(sorted(counts.items())), "shown_policy": shown, "grid": grid, "rules": rules}


# --- The two cohorts ----------------------------------------------------------------------------


def pruned(value):
    """A document without its null and empty fields, which a hand-written file leaves out."""
    if isinstance(value, dict):
        kept = {k: pruned(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v is not None and v != [] and v != {}}
    if isinstance(value, list):
        return [pruned(v) for v in value]
    return float(value) if isinstance(value, int) and not isinstance(value, bool) else value


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def evaluated(root, layer, cohort, events, threads):
    model = layer / f"{cohort}.model.json"
    predictions = ran(mantra(root, "simulate", model, events, "--threads", threads, threads=threads))
    point = json.loads(ran(mantra(root, "evaluate-point", model, events, "--point", layer / f"{cohort}.point.json",
                                  "--chart", "natural", threads=threads)))
    return json.loads(predictions), {"subjects": point["subjects"], "population": point["population"]}


def largest_difference(a, b):
    """The largest absolute difference between two JSON values; infinite where their shape differs."""
    if isinstance(a, dict) and isinstance(b, dict):
        return max((largest_difference(a[k], b[k]) for k in a), default=0.0) if a.keys() == b.keys() else math.inf
    if isinstance(a, list) and isinstance(b, list):
        return max(map(largest_difference, a, b), default=0.0) if len(a) == len(b) else math.inf
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b)
    return 0.0 if a == b else math.inf


def cohort_evidence(root, layer, work, cohort):
    imported = work / f"{cohort}.events.json"
    provenance = work / f"{cohort}.import-report.json"
    ran(mantra(root, "bind-data", layer / f"{cohort}.adppk.csv", "--adppk-request", layer / f"{cohort}.request.json",
               "--output", imported, "--provenance-output", provenance,
               "--resolved-binding-output", work / f"{cohort}.binding.json",
               "--normalized-output", work / f"{cohort}.normalized.csv"))
    generic, replayed = work / f"{cohort}.generic.json", work / f"{cohort}.replayed.json"
    ran(mantra(root, "bind-data", layer / f"{cohort}.equivalent.csv", "--binding",
               layer / f"{cohort}.equivalent.binding.json", "--output", generic))
    ran(mantra(root, "bind-data", work / f"{cohort}.normalized.csv", "--binding", work / f"{cohort}.binding.json",
               "--output", replayed))
    by_hand = layer / f"{cohort}.expected-events.json"
    documents = {"import": imported, "by_hand": by_hand, "generic": generic}
    loaded = {name: pruned(json.loads(path.read_text())) for name, path in documents.items()}
    fingerprints = {name: helper(root, "fingerprint", path).strip() for name, path in documents.items()}
    reference = evaluated(root, layer, cohort, imported, 1)
    comparisons = []
    for name, path in documents.items():
        for threads in THREADS:
            if (name, threads) == ("import", 1):
                continue
            other = evaluated(root, layer, cohort, path, threads)
            comparisons.append({"document": name, "threads": threads,
                                "predictions": largest_difference(reference[0], other[0]),
                                "point": largest_difference(reference[1], other[1])})
    report = json.loads(provenance.read_text())
    return {
        "fingerprints": fingerprints,
        "whole_document_equals_by_hand": loaded["import"] == loaded["by_hand"],
        "bytes_equal_generic": imported.read_bytes() == generic.read_bytes(),
        "bytes_equal_replay": imported.read_bytes() == replayed.read_bytes(),
        "objective": reference[1]["population"]["objective"],
        "coordinates": reference[1]["population"]["coordinates"],
        "gradient": reference[1]["population"]["gradient"],
        "predictions": len(reference[0]),
        "comparisons": comparisons,
        "reconciliation": report["reconciliation"],
        "assessment": report["assessment"],
        "rows": [{k: r[k] for k in ("row", "subject", "rule", "state", "canonical_indices")} for r in report["rows"]],
        "records": report["records"],
    }, imported, report


# --- Wrong readings of the same tables ----------------------------------------------------------


def controls(root, layer, work, cohort, events_path, report):
    """Each document an import that made the mistake would write, and what it does to the fit."""
    events = json.loads(events_path.read_text())
    out = []

    def add(name, change):
        document = copy.deepcopy(events)
        changed = change(document)
        path = work / f"{cohort}.{len(out)}.control.json"
        path.write_bytes(json.dumps(document).encode())
        point = evaluated(root, layer, cohort, path, 1)[1]
        out.append({"control": name, "changed_records": changed, "objective": point["population"]["objective"],
                    "fingerprint": helper(root, "fingerprint", path).strip()})

    def censored(replacement):
        def change(document):
            hits = [r for r in document["records"] if r["kind"] == "censored_observation" and "lloq" in r]
            for record in hits:
                record.update(replacement(record.pop("lloq")))
            return len(hits)
        return change

    add("below-limit records read as missing", censored(lambda limit: {"kind": "missing_observation"}))
    add("below-limit records read as zero", censored(lambda limit: {"kind": "observation", "value": 0.0}))
    add("below-limit records read as half the limit",
        censored(lambda limit: {"kind": "observation", "value": limit / 2}))
    if cohort == "pooled":
        def repeated(document):
            """Every annotated observation row's repeated amount given again as a bolus."""
            dosed = {r["subject"]: r for r in document["records"] if r["kind"] == "dose"}
            hits = [r for r in report["rows"] if "dose_annotation_dropped" in r["normalizations"]]
            for row in hits:
                own = next(r for r in document["records"] if r["source_row"] == row["row"]
                           and r["kind"].endswith("observation"))
                extra = copy.deepcopy(dosed[row["subject"]])
                extra.update({"source_row": len(document["records"]) + 1000, "time": own["time"], "order": 30000 + row["row"]})
                document["records"].append(extra)
            # A dose event has one place in the document: by time, then order, then row.
            document["records"].sort(key=lambda r: (r["subject"], r["time"], r.get("order") or 0, r["source_row"]))
            return len(hits)
        add("repeated dose amounts given as doses", repeated)
    return out


# --- Refusals -----------------------------------------------------------------------------------


def cells(row, **values):
    def change(rows, request):
        rows[row].update(values)
    return change


def ask(path, value):
    def change(rows, request):
        at = request
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
    return change


BELOW = ["observations", "below_limit", "on_flag"]
REFUSALS = [
    ("a below-limit row marked missing, with no rule for the pair", "single",
     ask([*BELOW, "missing_flag"], "refuse"), "missing_flag_beside_quantification_flag"),
    ("a below-limit flag with no censoring rule", "single", ask(BELOW, {"action": "refuse"}), "no_censoring_rule"),
    ("a below-limit flag with no limit", "single", cells(0, ALLOQ="."), "limit_absent"),
    ("a below-limit flag beside a number", "single", cells(0, DV="25", AVAL="25"), "number_beside_quantification_flag"),
    ("both quantification flags raised", "single", cells(0, ALQFL="Y", ALQFN="1"), "both_quantification_flags"),
    ("a value under its limit, unflagged", "single", cells(4, DV="25", AVAL="25"), "unflagged_outside_limits"),
    ("a flag and its numeric partner disagree", "single", cells(0, BLQFN="0"), "paired_flags_disagree"),
    ("DV and AVAL disagree", "single", cells(2, AVAL="1251"), "value_copy_disagrees"),
    ("a value beside a raised missing flag", "single", cells(2, MDV="1"), "missing_with_value"),
    ("no value and no missing flag", "single", cells(5, MDV="0"), "observed_without_value"),
    ("an excluded dose", "single", cells(1, EXCLF="1", EXCLFCOM="Vomited"), "excluded_dose"),
    ("an exclusion with no reason", "single", cells(10, EXCLFCOM=""), "exclusion_without_reason"),
    ("an active steady-state flag", "single", cells(1, SS="1"), "structural_column_active"),
    ("a reset event code the request does not map", "single", cells(1, EVID="3"), "event_code_unmapped"),
    ("an undeclared -99", "single", cells(2, AFRLT="-99"), "sentinel_undeclared"),
    ("an unmapped analyte", "pooled", cells(3, DVID="IMPURITY"), "analyte_unmapped"),
    ("an unmapped observation unit", "pooled", cells(3, AVALU="nmol/L"), "unit_unmapped"),
    ("an unmapped route", "pooled", cells(2, ROUTE="TOPICAL"), "route_unmapped"),
    ("an annotated amount no dose row gave", "pooled", cells(3, AMT="75"), "dose_field_on_observation"),
    ("a subject identifier shared by two studies", "pooled",
     ask(["identity", "key"], {"rule": "subject"}), "subject_collision"),
    ("a rate that contradicts the duration", "pooled", cells(8, RATE="30"), "infusion_fields_disagree"),
    ("a negative rate code", "pooled", cells(8, RATE="-2"), "rate_code_unsupported"),
]


def refusals(root, layer, work):
    out = []
    for name, cohort, change, rule in REFUSALS:
        rows = list(csv.DictReader(io.StringIO((layer / f"{cohort}.adppk.csv").read_text())))
        request = json.loads((layer / f"{cohort}.request.json").read_text())
        before = copy.deepcopy(rows)
        change(rows, request)
        edited = {k: v for old, new in zip(before, rows) for k, v in new.items() if old[k] != v}
        text = io.StringIO()
        writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        source, asked = work / "refused.csv", work / "refused.request.json"
        source.write_bytes(text.getvalue().encode())
        asked.write_bytes(json.dumps(request).encode())
        events, provenance = work / "refused.events.json", work / "refused.report.json"
        for path in (events, provenance):
            path.unlink(missing_ok=True)
        done = mantra(root, "bind-data", source, "--adppk-request", asked, "--output", events,
                      "--provenance-output", provenance)
        report = json.loads(provenance.read_text())
        named = next((r for r in report["refusals"] if r["rule"] == rule), {})
        found = [r["rule"] for r in report["refusals"]]
        out.append({"case": name, "cohort": cohort, "rule": rule, "rules_found": sorted(set(found)),
                    "row": named.get("row"), "edited_cells": edited, "message": named.get("message"),
                    "holds": done.returncode != 0 and rule in found and not events.exists()
                    and report["status"] != "success"})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--target", default="target/release", help="the folder holding the built binaries")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    target = root / args.target
    BINARIES.update({"mantra": target / "mantra", "states": target / "examples" / "adppk_state_table"})
    layer = root / "validation" / "adppk_binding" / "fixtures"
    reports = layer.parent / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": "mantra.adppk-binding-evidence/v1", "states": state_table(root), "cohorts": {}}
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        for cohort in COHORTS:
            evidence, events, provenance = cohort_evidence(root, layer, work, cohort)
            evidence["controls"] = controls(root, layer, work, cohort, events, provenance)
            report["cohorts"][cohort] = evidence
            (reports / f"{cohort}.events.json").write_bytes(events.read_bytes())
            (reports / f"{cohort}.import-report.json").write_bytes((json.dumps(provenance, indent=2) + "\n").encode())
        report["refusals"] = refusals(root, layer, work)
    failures = []
    if report["states"]["disagreements"]:
        failures.append("the state table disagrees with the oracle")
    for cohort, e in report["cohorts"].items():
        checks = {
            "fingerprints": len(set(e["fingerprints"].values())) == 1,
            "document by hand": e["whole_document_equals_by_hand"],
            "generic bytes": e["bytes_equal_generic"],
            "replay bytes": e["bytes_equal_replay"],
            "predictions and derivatives": all(c["predictions"] == 0 and c["point"] == 0 for c in e["comparisons"]),
            "reconciliation": e["reconciliation"]["complete"],
            "controls": all(c["changed_records"] and c["fingerprint"] != e["fingerprints"]["import"]
                            and abs(c["objective"] - e["objective"]) > 1e-3 for c in e["controls"]),
        }
        failures += [f"{cohort}: {name}" for name, held in checks.items() if not held]
    failures += [f"refusal: {r['case']} ({r['rules_found']})" for r in report["refusals"] if not r["holds"]]
    report["failures"] = failures
    evidence_provenance.stamp(report, root)
    (reports / "adppk_binding.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{report['states']['cells']} state cells, {len(report['refusals'])} refusals, "
          f"{sum(len(e['comparisons']) for e in report['cohorts'].values())} comparisons: all hold")


if __name__ == "__main__":
    main()
