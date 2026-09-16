#!/usr/bin/env python3
"""Checks the shrinkage/EBE diagnostic evidence for issue #52 Stage 3, toward Decision Gate 2.

Usage: verify_iov_shrinkage.py ROOT --mode smoke|full

Reads validation/iov/reports/shrinkage_{mode}.json and fails on any of:

- the threshold sweep's provenance-filtered pooled shrinkage exceeding the naive (unfiltered)
  number once something is pinned (the direction should run the other way: naive pooling
  collapses spread by folding in coordinates pinned at their conditional prior mean, which should
  *overstate* shrinkage relative to the provenance-filtered, estimated-only number);
- provenance counts not summing to the total coordinate count anywhere a report states one;
- a per-index bucket below the low-n guard reporting a shrinkage percentage instead of `None`, or
  a well-supported bucket reporting `None`;
- a marginalized coordinate/group reporting a fabricated posterior variance or information
  distance instead of `None`;
- the coupled (kappa-on-CL) placement not shrinking less than the decoupled (kappa-on-V) one
  (issue #52 Stage 2 RQ3's own finding: a kappa sharing eta's own parameter borrows posterior
  curvature a decoupled kappa cannot);
- the geometry-first candidate reporting a marginalized or pinned count with a fabricated value in
  a slot that must be `None`.

Also reports (without failing the build on it) the IOV-rich design's rank correlation between
reported posterior variance and actual recovery error against the known kappa draws — a genuine
Decision Gate 2 input, not a pass/fail gate, since a single simulated draw per occasion is an
inherently noisy estimate of the *expected* squared error a posterior variance actually predicts.

Exits nonzero with every hard failure listed.
"""

import argparse
import json
import pathlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
report = json.loads(
    (ROOT / "validation" / "iov" / "reports" / f"shrinkage_{args.mode}.json").read_text()
)
designs = report["designs"]
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


def spearman(xs, ys):
    n = len(xs)
    if n < 2:
        return None

    def rank(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        for position, index in enumerate(order):
            ranks[index] = float(position)
        return ranks

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    sx = sum((v - mx) ** 2 for v in rx) ** 0.5
    sy = sum((v - my) ** 2 for v in ry) ** 0.5
    if sx == 0 or sy == 0:
        return None
    return cov / (sx * sy)


# --- Threshold sweep: provenance-filtered vs. naive unfiltered pooled shrinkage ------------------

sweep = designs["threshold_sweep"]["sweep"]
for row in sweep:
    summary = row["provenance_summary"]
    if summary["pinned"] > 0 and summary["estimated"] > 0:
        check(
            row["filtered_sd_shrinkage_percent"] <= row["naive_unfiltered_sd_shrinkage_percent"] + 1e-9,
            f"threshold_sweep: at threshold={row['threshold']}, provenance-filtered shrinkage "
            f"({row['filtered_sd_shrinkage_percent']:.3f}%) exceeds naive unfiltered "
            f"({row['naive_unfiltered_sd_shrinkage_percent']:.3f}%) — naive pooling should never "
            "understate shrinkage relative to the filtered number",
        )

# At the lowest threshold, some occasions should still be estimated (the design has two rich
# occasions); at the highest, everything should be pinned.
lowest = sweep[0]
highest = sweep[-1]
check(
    lowest["provenance_summary"]["estimated"] > 0,
    f"threshold_sweep: expected some estimated coordinates at the lowest threshold, got "
    f"{lowest['provenance_summary']}",
)
check(
    highest["provenance_summary"]["estimated"] == 0
    and highest["provenance_summary"]["pinned"] > 0,
    f"threshold_sweep: expected everything pinned at the highest threshold, got "
    f"{highest['provenance_summary']}",
)


def check_provenance_counts_consistent(subjects, provenance_summary, label):
    estimated = pinned = marginalized = 0
    for entry in subjects:
        for coordinate in entry["provenance"]:
            if coordinate["kind"] == "estimated":
                estimated += 1
            elif coordinate["kind"] == "pinned":
                pinned += 1
            else:
                marginalized += 1
    check(
        estimated == provenance_summary["estimated"]
        and pinned == provenance_summary["pinned"]
        and marginalized == provenance_summary["marginalized"],
        f"{label}: per-coordinate provenance tally {estimated}/{pinned}/{marginalized} disagrees "
        f"with the reported summary {provenance_summary}",
    )


def check_no_fabricated_values(subjects, label):
    for entry in subjects:
        for variance, coordinate in zip(entry["kappa_posterior_variance"], entry["provenance"]):
            if coordinate["kind"] == "marginalized":
                check(
                    variance is None,
                    f"{label}: subject {entry['subject']} group {entry['group']} is marginalized "
                    f"but reports posterior_variance={variance}",
                )
        has_marginalized = any(c["kind"] == "marginalized" for c in entry["provenance"])
        if has_marginalized and entry.get("information_distance") is not None:
            failures.append(
                f"{label}: subject {entry['subject']} group {entry['group']} has a marginalized "
                f"coordinate but reports information_distance={entry['information_distance']}"
            )


for design_name, design in designs.items():
    candidates = design.get("candidates")
    placements = design.get("placements")
    reports = []
    if candidates is not None:
        reports.append((design_name, candidates))
    if placements is not None:
        for placement_name, placement in placements.items():
            reports.append((f"{design_name}/{placement_name}", placement["candidates"]))
    for label, candidate_reports in reports:
        for candidate_name, diag in candidate_reports.items():
            check_provenance_counts_consistent(
                diag["subjects"], diag["provenance_summary"], f"{label}/{candidate_name}"
            )
            check_no_fabricated_values(diag["subjects"], f"{label}/{candidate_name}")

# --- Per-index low-n guard -----------------------------------------------------------------------

per_index = designs["heterogeneous_k"]["candidates"]["per_index"]["kappa_shrinkage"][0]
for bucket in per_index["buckets"]:
    if bucket["low_n"]:
        check(
            bucket["sd_shrinkage_percent"] is None and bucket["var_shrinkage_percent"] is None,
            f"heterogeneous_k: low-n bucket index={bucket['index']} "
            f"(n={bucket['estimated_count']}) reports a shrinkage percentage instead of None",
        )
    else:
        check(
            bucket["sd_shrinkage_percent"] is not None and bucket["var_shrinkage_percent"] is not None,
            f"heterogeneous_k: well-supported bucket index={bucket['index']} "
            f"(n={bucket['estimated_count']}) reports None instead of a shrinkage percentage",
        )

# --- Coupled vs. decoupled placement (issue #52 Stage 2 RQ3) ------------------------------------

placements = designs["coupled_vs_decoupled"]["placements"]
coupled_pv = placements["kappa_on_cl"]["candidates"]["posterior_variance"]["kappa_shrinkage"][0]
decoupled_pv = placements["kappa_on_v"]["candidates"]["posterior_variance"]["kappa_shrinkage"][0]
check(
    coupled_pv["mean_individual_shrinkage_percent"]
    < decoupled_pv["mean_individual_shrinkage_percent"] - 1.0,
    "coupled_vs_decoupled: kappa-on-CL should shrink less than kappa-on-V (it shares eta's own "
    f"posterior curvature), got coupled={coupled_pv['mean_individual_shrinkage_percent']:.2f}% "
    f"vs decoupled={decoupled_pv['mean_individual_shrinkage_percent']:.2f}%",
)

# --- IOV-rich: recovery correlation (reported, not gated — see module docstring) ----------------

recovery = designs["iov_rich"]["recovery"]
posterior_variances = [entry["posterior_variance"] for entry in recovery]
squared_errors = [entry["squared_error"] for entry in recovery]
correlation = spearman(posterior_variances, squared_errors)
print(
    f"iov_rich: n={len(recovery)} Spearman(posterior_variance, squared_error)="
    f"{correlation:.3f}" if correlation is not None else "iov_rich: correlation undefined"
)
# A single simulated draw per occasion is a noisy estimate of the *expected* error a posterior
# variance actually predicts (see module docstring) — this only guards against a sign flip large
# enough to suggest the formula itself is backwards, not against Monte Carlo noise.
check(
    correlation is None or correlation > -0.3,
    f"iov_rich: posterior variance and recovery error are strongly anti-correlated "
    f"({correlation:.3f}) — this would suggest the posterior-variance formula has the wrong sign",
)

if failures:
    print(f"verify_iov_shrinkage ({args.mode}): {len(failures)} failure(s)")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print(f"verify_iov_shrinkage ({args.mode}): OK")
