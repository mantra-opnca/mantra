#!/usr/bin/env python3
"""Checks the variance-component evidence for issue #52 Stage 2 (RQ2-RQ4).

Usage: verify_iov_variance_components.py ROOT --mode smoke|full|cohort

Reads validation/iov/reports/variance_components_{mode}.json and fails on any of:

- the linear control's design matrix disagreeing with the kernel it is supposed to describe;
- `joint_laplace` disagreeing with the exact Gaussian marginal on that control (Laplace is exact
  for a model linear in its latent vector, so this is a real equality, not a tolerance);
- the two searches disagreeing about that control's own minimizer;
- the occasion-aware objective failing to approach the eta-only objective as pi -> 0, or its gap
  failing to shrink with pi^2;
- an observed-information entry disagreeing between its two finite-difference steps;
- a subject dropped from any denominator (evaluated + failed must equal the total);
- a composed profile point far below its `joint_laplace` reference at a pi where the reference
  itself converged on every subject (a composed value below the reference means the reference's own
  search failed, and the report must show that).

Exits nonzero with every failure listed.
"""

import argparse
import json
import pathlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full", "cohort"], default="smoke")
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
report = json.loads(
    (ROOT / "validation" / "iov" / "reports" / f"variance_components_{args.mode}.json").read_text()
)
sections = report["sections"]
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


def finite(value):
    return isinstance(value, (int, float)) and value == value and abs(value) != float("inf")


if args.mode != "cohort":
    linear = sections["linear_control"]["result"]
    check(
        linear["design_matrix_max_abs_kernel_mismatch"] < 1e-9,
        "linear control: the design matrix disagrees with the kernel by "
        f"{linear['design_matrix_max_abs_kernel_mismatch']:.3g}",
    )
    joint_difference = linear["max_abs_difference"]["joint_laplace"]
    check(
        joint_difference < 1e-8,
        "linear control: joint_laplace must equal the exact Gaussian marginal, but differs by "
        f"{joint_difference:.3g} nats",
    )
    reference_estimate = linear["reference_estimate"]
    joint_estimate = linear["joint_laplace_estimate"]
    for name in ("omega", "pi"):
        relative = abs(joint_estimate[name] - reference_estimate[name]) / reference_estimate[name]
        check(
            relative < 1e-6,
            f"linear control: {name} estimate differs from the exact marginal's by {relative:.3g} "
            "relative",
        )

    # pi -> 0: the gap to the eta-only objective must shrink, and roughly like pi^2.
    continuity = sections["continuity"]["result"]
    rows = [r for r in continuity["rows"] if finite(r.get("joint_minus_eta_only"))]
    check(len(rows) >= 3, "continuity: too few evaluable rows")
    gaps = [(r["pi"], abs(r["joint_minus_eta_only"])) for r in rows]
    gaps.sort(key=lambda row: -row[0])
    for (pi_high, gap_high), (pi_low, gap_low) in zip(gaps, gaps[1:]):
        check(
            gap_low < gap_high,
            f"continuity: the gap grew as pi fell from {pi_high} to {pi_low} "
            f"({gap_high:.3g} -> {gap_low:.3g})",
        )
        # The Laplace kappa contribution is O(pi^2 * information); allow a wide band around it.
        ratio = gap_low / gap_high
        expected = (pi_low / pi_high) ** 2
        check(
            ratio < 4.0 * expected,
            f"continuity: the gap at pi={pi_low} is {ratio:.3g} of the gap at pi={pi_high}, far "
            f"above the pi^2 expectation {expected:.3g}",
        )
    smallest = gaps[-1]
    check(
        smallest[1] < 1e-1,
        f"continuity: the gap at pi={smallest[0]} is still {smallest[1]:.3g} nats",
    )

    # Decision Gate 1: the nats screening rule must track joint_laplace into the boundary, where the
    # relative rule does not. This is the check that would have caught the defect Gate 1 fixed: the
    # relative rule pins every coordinate once 1/pi^2 dominates, so its error stops shrinking with pi
    # even as the quantity it is approximating does.
    screened = [
        r
        for r in continuity["rows"]
        if finite(r.get("composed_nats_screening_minus_joint"))
        and finite(r.get("composed_minus_joint"))
    ]
    check(len(screened) >= 3, "continuity: too few rows with both screening rules")
    for row in screened:
        nats = abs(row["composed_nats_screening_minus_joint"])
        relative = abs(row["composed_minus_joint"])
        # Never worse than the rule it replaces, allowing for rounding where the two agree exactly.
        check(
            nats <= relative + 1e-9,
            f"continuity: at pi={row['pi']} the nats screening rule is {nats:.3g} nats from "
            f"joint_laplace against the relative rule's {relative:.3g}",
        )
        # And bounded on its own terms. Where the exact gain is large enough to be worth keeping,
        # the composed value must stay below the eta-only objective as the exact one does, rather
        # than rising above it the way the relative rule did. Deeper into the boundary the rule
        # legitimately pins everything — each coordinate's own gain really is below the threshold —
        # so there only the size of the miss is checked, against the gain itself.
        gain = row.get("composed_nats_screening_minus_eta_only")
        exact_gain = row.get("joint_minus_eta_only")
        if finite(gain) and finite(exact_gain):
            if exact_gain < -0.1:
                check(
                    gain < 0.0,
                    f"continuity: at pi={row['pi']} the nats screening rule puts the composed "
                    f"objective {gain:.3g} above the eta-only objective, where the exact value is "
                    f"{exact_gain:.3g} below it",
                )
            else:
                check(
                    abs(gain) <= abs(exact_gain) + 1e-2,
                    f"continuity: at pi={row['pi']} the nats screening rule misses the eta-only "
                    f"objective by {gain:.3g}, more than the {exact_gain:.3g} gain it approximates",
                )

    # Decision Gate 1's guards (README section 7). The far root is the case the per-subject nats
    # tolerance cannot see, so these are the checks that the guards, not the tolerance, catch it.
    guards = sections["guards"]["result"]
    chosen = min(guards["mode_guard_sweep"])
    prefix = "nats_screening_mode_guard_"
    for row in guards["rows"]:
        variants = {v["variant"]: v for v in row["variants"]}
        # Rust prints 3.0 as "3", so match the sweep's tightest limit by value, not by spelling.
        def limit_of(name):
            suffix = name[len(prefix) :]
            try:
                return float(suffix)
            except ValueError:
                return None

        guard_keys = [n for n in variants if n.startswith(prefix) and limit_of(n) is not None]
        guard_key = min(guard_keys, key=limit_of)
        check(
            limit_of(guard_key) == chosen,
            f"guards: the tightest swept mode guard is {guard_key}, not the reported {chosen}",
        )
        baseline = variants["relative_screening_tol_0_01"]["offset_vs_joint"]
        guarded = variants[guard_key]["offset_vs_joint"]
        # The combined row must use the same guard as the tightest swept one, or the table reads as
        # though the chosen guard were weaker than it is.
        combined = variants.get("nats_screening_mode_guard_and_budget")
        if combined is not None and finite(guarded) and finite(combined["offset_vs_joint"]):
            # The budget re-runs blocks until its own estimate of the carry-over error is within the
            # budget, so adding it to the mode guard may cost at most that estimate.
            check(
                abs(combined["offset_vs_joint"]) <= abs(guarded) + guards["population_budget_nats"] + 1e-6,
                f"guards: at pi={row['pi']} the mode-guard-and-budget row is "
                f"{combined['offset_vs_joint']:.3g} nats out, worse than the mode guard alone at "
                f"{guarded:.3g} by more than the {guards['population_budget_nats']:g} nat budget — "
                "it is probably not using the same limit",
            )
        if not (finite(baseline) and finite(guarded)):
            continue
        # The tightest swept guard must never be worse than no guard, and must bound the offset
        # where an unguarded run is far out.
        check(
            abs(guarded) <= abs(baseline) + 1e-6,
            f"guards: at pi={row['pi']} the mode guard at {chosen} leaves {guarded:.3g} nats "
            f"against {baseline:.3g} unguarded",
        )
        if abs(baseline) > 1.0:
            check(
                abs(guarded) < 1.0,
                f"guards: at pi={row['pi']} an unguarded run is {baseline:.3g} nats out and the "
                f"mode guard at {chosen} still leaves {guarded:.3g}",
            )
    # The budget must bring the population estimate within itself whenever it re-runs anything,
    # and must never re-run without being over.
    budget = guards["population_budget_nats"]
    for row in guards["rows"]:
        for variant in row["variants"]:
            if "budget" not in variant["variant"]:
                continue
            before = variant["estimated_carry_over_error_nats"]
            after = variant["estimated_carry_over_error_nats_after_budget"]
            reruns = variant["budget_reruns"]
            if reruns:
                check(
                    after <= budget + 1e-9,
                    f"guards: at pi={row['pi']} the budget re-ran {reruns} subjects and still "
                    f"leaves {after:.3g} nats against a budget of {budget:.3g}",
                )
            else:
                check(
                    before <= budget + 1e-9,
                    f"guards: at pi={row['pi']} the population estimate is {before:.3g} nats, over "
                    f"the {budget:.3g} budget, but nothing was re-run",
                )

    for row in sections["information"]["result"]["rows"]:
        check(
            row["max_relative_step_disagreement"] < 0.25,
            f"information: {row['design']} disagrees between its finite-difference steps by "
            f"{row['max_relative_step_disagreement']:.3g} relative",
        )
        check(
            row["population"]["positive_definite"],
            f"information: {row['design']} has a non-positive-definite population information",
        )

    for row in sections["recovery"]["result"]["rows"]:
        for replicate in row["replicates"]:
            for name, estimate in replicate["estimates"].items():
                tally = estimate["tally"]
                # An evaluation a search tried and could not complete (a block with no Laplace term
                # is refused by name, issue #276) stays in the tally; what the report must still show
                # is an estimate that finished at a finite objective.
                check(
                    0 <= tally["failed_evaluations"] <= tally["evaluations"] and finite(estimate["objective"])
                    and (tally["failed_evaluations"] == 0 or tally["failure_messages"]),
                    f"recovery: {row['design']} pi={row['pi_true']} replicate "
                    f"{replicate['replicate']} {name} finished at {estimate['objective']} with "
                    f"{tally['failed_evaluations']} of {tally['evaluations']} evaluations failed",
                )
else:
    cohort = sections["cohort"]["result"]
    for variant, entry in cohort["variants"].items():
        for name, profile in entry["profiles"].items():
            for row in profile["rows"]:
                # A point that could not evaluate a subject has no objective (the subject is not
                # dropped from a sum) and names the subject, so a finite objective means every
                # subject is in it. Only the full-width reference may fail: it is the search whose
                # blocks have no Laplace term where a mode search ends short (issue #276).
                lost = row["failed_subjects"]
                check(
                    (lost == 0) == finite(row["objective"]),
                    f"cohort {variant} {name}: pi={row['pi']} has {lost} failed subjects and objective {row['objective']}",
                )
                check(
                    len(row["failures"]) == lost,
                    f"cohort {variant} {name}: pi={row['pi']} names {len(row['failures'])} of {lost} failed subjects",
                )
                check(
                    lost == 0 or name == "joint_laplace",
                    f"cohort {variant} {name}: pi={row['pi']} lost {lost} subjects, which only the full-width reference may",
                )

        # A composed value below the reference is only legitimate where the reference's own
        # full-width search did not converge; the report records that per point.
        reference = {row["pi"]: row for row in entry["profiles"]["joint_laplace"]["rows"]}
        for name, profile in entry["profiles"].items():
            if name == "joint_laplace":
                continue
            for row in profile["rows"]:
                pi = row["pi"]
                if reference[pi]["objective"] is None:
                    continue  # nothing to compare with: the reference's own failure is the finding
                gap = row["objective"] - reference[pi]["objective"]
                check(
                    gap > -1.0 or reference[pi]["non_converged_subjects"] > 0,
                    f"cohort {variant} {name}: pi={pi} is {-gap:.3g} nats below a reference that "
                    "converged on every subject",
                )

if failures:
    print(f"verify_iov_variance_components ({args.mode}): {len(failures)} failure(s)")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)
print(f"verify_iov_variance_components ({args.mode}): OK")
