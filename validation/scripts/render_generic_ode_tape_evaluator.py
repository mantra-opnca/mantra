#!/usr/bin/env python3
"""Render the measured results of `validation/generic_ode_tape_evaluator/README.md` from its reports
(issue #174; the study is issues #136 and #123): the current profile, its per-order solver telemetry,
the derived per-call figures, the leaf-frame ranking, and the three kept revisions' comparison
(`reports/*_d69d9be6.json`: after increments 1-3; `*_a9e0ca24.json`: after increments 4/5; the
unsuffixed reports: after increments 6/7, the current code). It also asserts what the page states of
the three revisions: the same final objective and the same solver counts, so a speed change moved no
result. `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_generic_ode_tape_evaluator.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

STEM = "generic_ode_tape_evaluator"
ORDERS = ["value", "first", "second", "higher"]
# (report suffix, label) oldest first; the unsuffixed pair is the current code.
REVISIONS = [
    ("_d69d9be6", "`d69d9be6`", "after increments 1-3"),
    ("_a9e0ca24", "`a9e0ca24`", "after increments 4/5 (the tape)"),
    ("", "`e45ab35d` (current)", "after increments 6/7"),
]
COUNTS = ["solves", "segment_targets", "steps", "error_test_failures", "newton_iterations",
          "linear_solver_setups", "mean_augmented_state_width"]
TOP_FRAMES = 10


class Reports:
    def __init__(self, layer):
        self.dir = layer / "reports"

    def load(self, kind, suffix=""):
        return json.loads((self.dir / f"{STEM}_{kind}{suffix}.json").read_text())


def seconds(ns):
    return f"{ns / 1e9:.2f} s"


def telemetry_block(profile):
    rows = []
    for order in ORDERS:
        t = profile["telemetry_by_order"][order]
        rows.append([order, f"{t['solves']:,}", f"{t['steps']:,}", f"{t['newton_iterations']:,}",
                     f"{t['linear_solver_setups']:,}", f"{t['mean_augmented_state_width']:.1f}"])
    return table(["order", "solves", "steps", "Newton iterations", "LU setups", "mean augmented width"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def run_block(profile, allocations):
    rows = [
        ["fit wall time (pprof run)", seconds(profile["fit_wall_time_ns"])],
        ["pprof samples", f"{profile['pprof_total_samples']:,}"],
        ["map and tree-walk self-time share", f"{100 * profile['map_and_tree_walk_self_time_share']:.1f}%"],
        ["RHS/Jacobian calls, lower bound (pprof run)", f"{profile['rhs_and_jacobian_calls_lower_bound']:,}"],
        ["ns per call attributable to map and tree-walk, upper bound",
         f"{profile['ns_per_rhs_or_jacobian_call_upper_bound']:.1f}"],
        ["total allocations (allocation-counting run)", f"{allocations['total_allocations']:,}"],
        ["total allocated bytes", f"{allocations['total_allocated_bytes']:,}"],
        ["RHS/Jacobian calls, lower bound (allocation-counting run)",
         f"{allocations['rhs_and_jacobian_calls_lower_bound']:,}"],
        ["allocations per call, upper bound", f"{allocations['allocations_per_call_upper_bound']:.1f}"],
        ["bytes per call, upper bound", f"{allocations['bytes_per_call_upper_bound']:,.0f}"],
    ]
    return table(["metric", "value"], ["---", "---:"], rows)


def frames_block(profile):
    frames = profile["top_self_time_frames"][:TOP_FRAMES]
    total = profile["pprof_total_samples"]
    rows = [[f"`{f['function']}`", f["samples"], f"{100 * f['samples'] / total:.1f}%"] for f in frames]
    return table(["leaf frame", "samples", "share of all samples"], ["---", "---:", "---:"], rows)


def revisions_block(reports):
    rows = []
    for suffix, label, stage in REVISIONS:
        p, a = reports.load("profile", suffix), reports.load("allocations", suffix)
        rows.append([label, stage, seconds(p["fit_wall_time_ns"]), f"{p['pprof_total_samples']:,}",
                     f"{100 * p['map_and_tree_walk_self_time_share']:.1f}%",
                     f"{p['ns_per_rhs_or_jacobian_call_upper_bound']:.0f}", f"{a['total_allocations']:,}",
                     f"{a['total_allocated_bytes']:,}", f"{a['allocations_per_call_upper_bound']:.1f}",
                     f"{a['bytes_per_call_upper_bound']:,.0f}"])
    first, last = (reports.load("profile", REVISIONS[0][0]), reports.load("profile", REVISIONS[-1][0]))
    first_a, last_a = (reports.load("allocations", REVISIONS[0][0]), reports.load("allocations", REVISIONS[-1][0]))
    body = table(["revision", "state", "fit wall time", "pprof samples", "map and tree-walk share",
                  "ns per call (upper bound)", "allocations", "allocated bytes", "allocations per call",
                  "bytes per call"], ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)
    change = (f"From `d69d9be6` to the current code the fit wall time falls {100 * (1 - last['fit_wall_time_ns'] / first['fit_wall_time_ns']):.0f}%, "
              f"the allocation count {100 * (1 - last_a['total_allocations'] / first_a['total_allocations']):.0f}% and the "
              f"allocated bytes {100 * (1 - last_a['total_allocated_bytes'] / first_a['total_allocated_bytes']):.0f}%.")
    return f"{body}\n\n{change}"


def identical_block(reports):
    """The three revisions return the same fit: the same final objective, solver counts and call
    counts. A speed change that moved one is not the pure performance change the page states."""
    profiles = [reports.load("profile", s) for s, _, _ in REVISIONS]
    allocs = [reports.load("allocations", s) for s, _, _ in REVISIONS]
    for key in ("final_objective", "total_newton_iterations", "total_linear_solver_setups",
                "rhs_and_jacobian_calls_lower_bound"):
        if len({p[key] for p in profiles}) != 1:
            raise SystemExit(f"generic_ode_tape_evaluator: the profile reports disagree on {key}: {[p[key] for p in profiles]}")
    for key in ("final_objective", "total_newton_iterations", "total_linear_solver_setups",
                "rhs_and_jacobian_calls_lower_bound"):
        if len({a[key] for a in allocs}) != 1:
            raise SystemExit(f"generic_ode_tape_evaluator: the allocation reports disagree on {key}: {[a[key] for a in allocs]}")
    for order in ORDERS:
        for count in COUNTS:
            if len({p["telemetry_by_order"][order][count] for p in profiles}) != 1:
                raise SystemExit(f"generic_ode_tape_evaluator: {order} {count} differs between revisions")
    p, a = profiles[-1], allocs[-1]
    return (f"All three revisions return the same fit. The profile run's final objective is "
            f"`{p['final_objective']!r}` and its total Newton iterations {p['total_newton_iterations']:,}; the allocation-counting "
            f"run's final objective is `{a['final_objective']!r}` and its total Newton iterations "
            f"{a['total_newton_iterations']:,}. Every per-order solve, step, error-test, Newton-iteration and LU-setup "
            "count in the telemetry table is also the same in all three, so the changes are pure performance changes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / STEM
    reports = Reports(layer)
    profile, allocations = reports.load("profile"), reports.load("allocations")
    render(
        layer / "README.md",
        {
            "run": run_block(profile, allocations),
            "telemetry": telemetry_block(profile),
            "frames": frames_block(profile),
            "revisions": revisions_block(reports),
            "identical": identical_block(reports),
        },
        args.check,
        "python3 validation/scripts/render_generic_ode_tape_evaluator.py",
    )


if __name__ == "__main__":
    main()
