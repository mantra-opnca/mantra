#!/usr/bin/env python3
"""Independent oracle for occasion schedules (issue #52).

Reimplements the documented occasion-rule semantics (docs/model-ir.md, "Occasion-level random
effects") directly over the compiled records written by
`cargo run -p mantra-engine --example iov_occasion_gallery`, without reading the production
schedule, and compares record-to-group assignment, group labels and occasion lists, structural
informativeness, and explicit rejections for every named and randomized case.

Outputs:
- validation/iov/reports/occasion_oracle_comparison.json
- validation/iov/reports/occasion_oracle_summary.csv
Exits nonzero on any disagreement.
"""

import csv
import json
import pathlib
import struct
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
REPORTS = ROOT / "validation" / "iov" / "reports"
GALLERY = REPORTS / "occasion_gallery.json"

INCLUDED = {"observation", "censored_observation"}


class Rejected(Exception):
    pass


def series_key(record, rule):
    if "missing" in record:
        if rule.get("missing_value") == "as_level":
            return "missing:" + record["missing"]
        raise Rejected("missing")
    value = record.get("value")
    if value is None:
        return "marker"
    if isinstance(value, str):
        return "level:" + value
    return "number:%016x" % struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def tag_key(tag, rule):
    if isinstance(tag, dict):
        if rule.get("missing_value") == "as_level":
            return "missing:" + tag["missing"]
        raise Rejected("missing")
    return "level:" + tag


def display(key, ordinal):
    if key is None:
        return "occasion %d" % (ordinal + 1)
    if key.startswith("level:"):
        return key[len("level:"):]
    if key.startswith("missing:"):
        return "missing(%s)" % key[len("missing:"):]
    if key.startswith("administration:"):
        return key
    return key


def oracle(rule, records, mutation=None):
    trigger = rule["trigger"]
    sharing = rule["sharing"]
    pooled = (sharing["mode"] == "pooled_by_key") != (mutation == "sharing_swapped")
    kind = trigger["kind"]
    if mutation == "change_as_occurrence" and kind == "series_change":
        kind = "series_occurrence"

    boundaries = []  # (record index, key or None)
    last_series = None
    last_dose_key = None
    doses_seen = 0
    for index, record in enumerate(records):
        if kind in ("series_occurrence", "series_change"):
            if record["kind"] != "series_event" or record["series"] != trigger["series"]:
                continue
            if kind == "series_occurrence":
                boundaries.append((index, series_key(record, rule) if pooled or trigger["kind"] == "series_change" else None))
            else:
                key = series_key(record, rule)
                if key != last_series:
                    last_series = key
                    boundaries.append((index, key))
        elif record["kind"] == "dose":
            nth = trigger.get("every_nth")
            if nth is not None:
                if (doses_seen + (1 if mutation == "nth_off_by_one" else 0)) % nth == 0:
                    boundaries.append((index, None))
            elif trigger.get("administration_change"):
                key = "administration:" + record["administration"]
                if key != last_dose_key:
                    last_dose_key = key
                    boundaries.append((index, key))
            elif trigger.get("tag_change"):
                key = tag_key(record["tags"][trigger["tag_change"]], rule)
                if key != last_dose_key:
                    last_dose_key = key
                    boundaries.append((index, key))
            else:
                boundaries.append((index, None))
            doses_seen += 1

    first = boundaries[0][0] if boundaries else len(records)
    early = [r for r in records[:first] if r["kind"] != "series_event"]
    if not boundaries and not early and records:
        raise Rejected("series_only")
    policy = rule["before_first_boundary"]
    if mutation == "policy_swapped":
        policy = {"own_occasion": "join_first", "join_first": "own_occasion"}.get(policy, policy)
    own = False
    if early:
        if policy == "reject":
            raise Rejected("before_first_boundary")
        if policy == "join_first" and not boundaries:
            raise Rejected("nothing_to_join")
        own = policy == "own_occasion"

    # Occasions -> groups.
    occasion_group = []
    group_labels = []
    group_occasions = defaultdict(list)
    by_key = {}
    if own:
        occasion_group.append(0)
        group_labels.append("<before_first_boundary>")
    for index, key in boundaries:
        ordinal = len(occasion_group)
        if pooled:
            if key not in by_key:
                by_key[key] = len(group_labels)
                group_labels.append(display(key, ordinal))
            occasion_group.append(by_key[key])
        else:
            occasion_group.append(len(group_labels))
            group_labels.append(display(key, ordinal))
    for occasion, group in enumerate(occasion_group):
        group_occasions[group].append(occasion)

    # Records -> occasions. A boundary record opens its occasion; earlier records use occasion 0.
    starts = {index: n + (1 if own else 0) for n, (index, _) in enumerate(boundaries)}
    current = 0
    record_group = []
    for index in range(len(records)):
        # Mutation: a boundary opens its occasion only after the trigger record itself.
        if index in starts and mutation != "trigger_in_previous_occasion":
            current = starts[index]
        record_group.append(occasion_group[current])
        if index in starts and mutation == "trigger_in_previous_occasion":
            current = starts[index]

    included = [i for i, r in enumerate(records) if r["kind"] in INCLUDED]
    last_included = included[-1] if included else None
    informativeness = []
    for group in range(len(group_labels)):
        members = [i for i, g in enumerate(record_group) if g == group]
        included_kinds = INCLUDED | ({"missing_observation"} if mutation == "missing_counts_as_included" else set())
        if any(records[i]["kind"] in included_kinds for i in members):
            informativeness.append("directly_observed")
        elif members and last_included is not None and last_included >= members[0]:
            informativeness.append("carry_over_only")
        else:
            informativeness.append("structurally_non_informative")
    return {
        "record_group": record_group,
        "labels": group_labels,
        "occasions": [group_occasions[g] for g in range(len(group_labels))],
        "informativeness": informativeness,
    }


REJECTION_MARKERS = {
    "missing": "missing_value: reject",
    "before_first_boundary": "before its first occasion boundary",
    "nothing_to_join": "no occasion boundary to join",
    "series_only": "only series events",
}


MUTATIONS = [
    "sharing_swapped",
    "change_as_occurrence",
    "nth_off_by_one",
    "policy_swapped",
    "trigger_in_previous_occasion",
    "missing_counts_as_included",
]


def compare(case, mutation=None):
    production = case["schedule"]
    try:
        expected = oracle(case["rule"], case["records"], mutation)
    except Rejected as rejection:
        reason = rejection.args[0]
        ok = "error" in production and REJECTION_MARKERS[reason] in production["error"]
        return ok, "rejected:" + reason, None if ok else production
    if "error" in production:
        return False, "accepted", production["error"]
    actual = {
        "record_group": production["record_group"],
        "labels": [group["label"] for group in production["groups"]],
        "occasions": [group["occasions"] for group in production["groups"]],
        "informativeness": [group["informativeness"] for group in production["groups"]],
    }
    ok = actual == expected
    return ok, "accepted", None if ok else {"expected": expected, "actual": actual}


def main():
    if not GALLERY.exists():
        print("missing %s; run the iov_occasion_gallery example first" % GALLERY, file=sys.stderr)
        return 1
    gallery = json.loads(GALLERY.read_text())
    rows = []
    mismatches = []
    tallies = defaultdict(Counter)
    for case in gallery["cases"] + gallery["randomized"]:
        ok, outcome, detail = compare(case)
        rule_name = "/".join(case["name"].split("/")[:3]) if case["category"] == "randomized" else case["name"]
        tallies[(case["category"], rule_name)]["cases"] += 1
        tallies[(case["category"], rule_name)]["agree"] += int(ok)
        tallies[(case["category"], rule_name)][outcome.split(":")[0]] += 1
        if case["schedule"].get("groups"):
            tallies[(case["category"], rule_name)]["groups"] += len(case["schedule"]["groups"])
        if not ok:
            mismatches.append({"name": case["name"], "outcome": outcome, "detail": detail})
    for (category, rule_name), counts in sorted(tallies.items()):
        rows.append({
            "category": category,
            "rule": rule_name,
            "cases": counts["cases"],
            "accepted": counts["accepted"],
            "rejected": counts["rejected"],
            "groups": counts["groups"],
            "agree": counts["agree"],
        })
    # Mutation sensitivity: each plausible wrong implementation must disagree with production on
    # some cases, or this oracle would not be able to detect that defect.
    sensitivity = []
    for mutation in MUTATIONS:
        disagreements = sum(
            0 if compare(case, mutation)[0] else 1
            for case in gallery["cases"] + gallery["randomized"]
        )
        sensitivity.append({"mutation": mutation, "disagreeing_cases": disagreements})
        if disagreements == 0:
            mismatches.append({"name": "mutation:" + mutation, "outcome": "undetected", "detail": None})
    total = sum(row["cases"] for row in rows)
    agree = sum(row["agree"] for row in rows)
    comparison = {
        "schema_version": "mantra.iov-occasion-oracle-comparison/v1alpha1",
        "seed": gallery["seed"],
        "total_cases": total,
        "agreeing_cases": agree,
        "mismatches": mismatches,
        "mutation_sensitivity": sensitivity,
        "by_rule": rows,
    }
    (REPORTS / "occasion_oracle_comparison.json").write_bytes((json.dumps(comparison, indent=2) + "\n").encode())
    with (REPORTS / "occasion_oracle_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("occasion oracle: %d/%d cases agree" % (agree, total))
    for entry in sensitivity:
        print("  mutation %-30s disagrees on %d cases" % (entry["mutation"], entry["disagreeing_cases"]))
    for mismatch in mismatches[:10]:
        print(json.dumps(mismatch)[:2000], file=sys.stderr)
    return 0 if not mismatches else 1


if __name__ == "__main__":
    sys.exit(main())
