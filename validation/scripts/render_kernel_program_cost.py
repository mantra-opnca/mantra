#!/usr/bin/env python3
"""Render the kernel-program study's tables and figures (issue #425) into
`validation/kernel_program/README.md` from `reports/kernel_program_cost.json` and
`reports/tape_program_cost.json`, and assert what the
page's prose states about the numbers. `--check` writes nothing and fails when the page is out of
date.

    python3 validation/scripts/render_kernel_program_cost.py [ROOT] [--check] [--report FILE --figure FILE]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

STUDY = "validation/kernel_program"
NAMES = {"value": "Observation term", "first_order": "Term and gradient", "second_order": "Term, gradient and Hessian",
         "simulation": "Predictions"}
GATED = {"first_order": 3.0, "value": 2.0, "simulation": 2.0}
OPERATIONS = ("value", "first_order", "second_order", "simulation")


def seconds(value):
    if value < 0.01:
        return f"{value * 1000:.2f} ms"
    if value < 1.0:
        return f"{value * 1000:.0f} ms"
    return f"{value:.2f} s"


def times(value):
    return f"{value:.1f}x"


def need(condition, message):
    if not condition:
        raise SystemExit(f"kernel_program report: {message}")


def single(report):
    return [run for run in report["runs"] if run["threads"] == 1]


def gain(run, operation):
    best = run["best_seconds"][operation]
    return best["engine_seconds"] / best["fused_seconds"]


def headroom(run, operation):
    """How much faster the bit-held hand-written kernel is than the program."""
    best = run["best_seconds"][operation]
    return best["fused_seconds"] / best["pinned_ceiling_seconds"]


def compiled_gain(run, operation):
    """The program with its steps compiled, against the program: over one is faster."""
    best = run["best_seconds"][operation]
    return best["fused_seconds"] / best["jit_seconds"]


def step_gain(row):
    return row["engine_nanoseconds"] / row["compiled_nanoseconds"]


def validated(report, protocol_bytes):
    need(report["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest(),
         "the protocol changed after the report was computed")
    need(report["working_tree_dirty"] is False, "the report was not computed on a committed tree")
    need(single(report), "no single-thread run")
    for run in single(report):
        for operation, floor in GATED.items():
            need(gain(run, operation) >= floor,
                 f"{operation} at {run['draws_per_subject']} draws is under its {floor}x gate")
        need(gain(run, "second_order") > 1.0, "the second-order program is no faster than the engine")
        for operation in OPERATIONS:
            best = run["best_seconds"][operation]
            need(compiled_gain(run, operation) < 1.0,
                 f"compiled steps are not slower than the program at {operation}: the page says they are")
            need(best["jit"]["refused"] == 0 and best["jit"]["timed_steps_by_the_engine"] == 0,
                 f"a timed step of {operation} was not run by a compiled program")
            need(best["jit"]["timed_steps_on_kept_factors"] > best["jit"]["timed_steps_compiled"] / 2,
                 f"under half the steps of {operation} recur: the page says most do")
        for operation in ("value", "first_order", "simulation"):
            best = run["best_seconds"][operation]
            need(best["engine_seconds"] > best["jit_seconds"],
                 f"compiled steps are slower than the per-subject function at {operation}")
        best = run["best_seconds"]["first_order"]
        need(best["fused_seconds"] < min(best[f"engine_lanes_{lanes}_seconds"] for lanes in (2, 4, 8)),
             "a lane pass is faster than the program on one thread")
    for row in report["steps"]:
        if row["intervals"] == "recurring":
            need(step_gain(row) < 1.0, f"a compiled step on a recurring interval is not slower: {row['order']}")
        if row["intervals"] == "distinct" and (row["order"].endswith("6 coordinates")
                                               or row["order"].startswith("second order")):
            need(step_gain(row) > 1.0, f"a compiled step is not faster where the page says it is: {row['order']}")
        if row["intervals"] == "series arm" and row["order"] == "value":
            need(step_gain(row) > 3.0, "the compiled series arm at value is not several times the engine's")
        need(row["interpreted_nanoseconds"] > 3 * row["compiled_nanoseconds"],
             f"the interpreter is within three times the compiled step: {row['order']}")
    breadth = report["breadth"]
    for operation in breadth["operations"].values():
        need(operation["in_program"] + sum(operation["refused"].values()) == breadth["models"],
             "a package is neither in a program nor refused")
        need(operation["in_program"] >= 180, "fewer than 180 packages have a program")


def environment_block(report):
    machine = report["machine"]
    rows = [
        ["Revision", f"`{report['head'][:8]}`"],
        ["Date", report["date"]],
        ["Processor", f"{machine['cpu']}, {machine['logical_cores']} logical cores"],
        ["Machine state", machine["state"]],
        ["Workload", f"300 subjects, {report['runs'][0]['records']:,} records"],
    ]
    return table(["", ""], ["---", "---"], rows)


def gates_block(report):
    rows = []
    for run in single(report):
        for operation in ("value", "first_order", "simulation"):
            best = run["best_seconds"][operation]
            rows.append([
                NAMES[operation], f"{best['items']:,}", seconds(best["engine_seconds"]), seconds(best["fused_seconds"]),
                times(gain(run, operation)), f">= {GATED[operation]:.0f}x", seconds(best["pinned_ceiling_seconds"]),
                times(headroom(run, operation)),
            ])
    return table(["Operation", "Items", "Engine", "Program", "Program over engine", "Gate", "Bit-held hand-written kernel",
                  "Hand-written over program"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def ratio(value):
    return f"{value:.2f}x"


def jit_block(report):
    rows = []
    seen = set()
    for run in single(report):
        for operation in OPERATIONS:
            best = run["best_seconds"][operation]
            # The second-order pass runs at one size, whatever the run's.
            if (operation, best["items"]) in seen:
                continue
            seen.add((operation, best["items"]))
            jit = best["jit"]
            rows.append([
                NAMES[operation], f"{best['items']:,}", seconds(best["engine_seconds"]), seconds(best["fused_seconds"]),
                seconds(best["jit_seconds"]), ratio(compiled_gain(run, operation)), str(jit["arms"]),
                f"{jit['compile_seconds'] * 1000:.1f} ms",
                f"{100 * jit['timed_steps_on_kept_factors'] / jit['timed_steps_compiled']:.0f}%",
            ])
    return table(["Operation", "Items", "Engine", "Program", "Program, steps compiled", "Compiled over program",
                  "Arms compiled", "Compile time", "Steps on kept factors"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def steps_block(report):
    names = {"distinct": "no interval recurs", "recurring": "every interval recurs", "series arm": "series arm"}
    rows = [[row["order"], names[row["intervals"]], f"{row['operations']:,}", f"{row['engine_nanoseconds']:.1f} ns",
             f"{row['compiled_nanoseconds']:.1f} ns", ratio(step_gain(row)), f"{row['interpreted_nanoseconds']:.0f} ns",
             f"{row['compile_milliseconds']:.1f} ms"] for row in report["steps"]]
    return table(["Carrier", "Intervals", "Operations", "Engine's step", "Compiled step", "Compiled over engine",
                  "Interpreted", "Compile time"], ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def second_order_block(report):
    rows = []
    for run in report["runs"]:
        best = run["best_seconds"]["second_order"]
        rows.append([str(run["threads"]), f"{best['items']:,}", seconds(best["engine_seconds"]),
                     seconds(best["fused_seconds"]), times(gain(run, "second_order")), seconds(best["ceiling_seconds"])])
    rows = [row for index, row in enumerate(rows) if row not in rows[:index]]
    return table(["Threads", "Items", "Engine", "Program", "Program over engine", "Hand-written kernel, packed Hessian"],
                 ["---:", "---:", "---:", "---:", "---:", "---:"], rows)


def lanes_block(report):
    rows = []
    for run in report["runs"]:
        best = run["best_seconds"]["first_order"]
        rows.append([str(run["threads"]), f"{best['items']:,}", seconds(best["engine_seconds"]),
                     *(seconds(best[f"engine_lanes_{lanes}_seconds"]) for lanes in (2, 4, 8)),
                     seconds(best["fused_seconds"])])
    return table(["Threads", "Items", "Engine, per subject", "Engine, 2 lanes", "4 lanes", "8 lanes", "Program"],
                 ["---:"] * 7, rows)


def threads_block(report):
    rows = []
    for run in report["runs"]:
        if run["threads"] == 1:
            continue
        for operation in ("value", "first_order", "simulation"):
            best = run["best_seconds"][operation]
            rows.append([NAMES[operation], str(run["threads"]), f"{best['items']:,}", seconds(best["engine_seconds"]),
                         seconds(best["fused_seconds"]), times(gain(run, operation))])
    return table(["Operation", "Threads", "Items", "Engine", "Program", "Program over engine"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def breadth_block(report):
    breadth = report["breadth"]
    reasons = sorted({reason for operation in breadth["operations"].values() for reason in operation["refused"]})
    order = ("value_and_simulation", "first_order", "second_order")
    rows = [["**In a program**", *(f"**{breadth['operations'][name]['in_program']}**" for name in order)]]
    for reason in reasons:
        label = f"No program: `{reason}` kernel" if reason in breadth["kernels"] else f"No program: {reason}"
        rows.append([label, *(str(breadth["operations"][name]["refused"].get(reason, 0)) for name in order)])
    rows.append(["Compiling packages", *(str(breadth["models"]) for _ in order)])
    return table(["", "Observation term and predictions", "Gradient", "Gradient and Hessian"], ["---", "---:", "---:", "---:"],
                 rows)


def tape_validated(report, protocol_bytes):
    need(report["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest(),
         "the tape protocol changed after the tape report was computed")
    need(report["working_tree_dirty"] is False, "the tape report was not computed on a committed tree")
    need(len({row["model"] for row in report["calls"]}) >= 100, "fewer than 100 tapes were timed")
    for row in report["calls"]:
        need(row["heap_walk_nanoseconds"] > 2 * row["compiled_nanoseconds"],
             f"a compiled tape is within twice the heap walk: {row['model']} at width {row['width']}")
    for width in TAPE_WIDTHS:
        rows = tape_calls(report, width)
        need(median(row["walk_nanoseconds"] / row["compiled_nanoseconds"] for row in rows) > 3.0,
             f"the compiled tape is not several times the fixed-width walk at width {width}")
        if width:
            need(median(row["interpreted_nanoseconds"] / row["walk_nanoseconds"] for row in rows) > 1.0,
                 f"the interpreted program is not slower than the fixed-width walk at width {width}")
    stepped = tape_solves(report, True)
    need(len(stepped) >= 40, "fewer than 40 packages have a tape program")
    without = [row["model"] for row in report["solves"] if not row["affine"] and not row["cranelift"]["programs"]]
    need(without == ["validation/clocks/fixtures/sine_elimination.model.json"],
         f"the packages not proved affine with no program are not the one the page names: {without}")
    for row in report["solves"]:
        need((row["interpreter"]["programs"] > 0) == (row["cranelift"]["programs"] > 0),
             f"{row['model']}: one back end has a program and the other none")
        for arm in ("interpreter", "cranelift"):
            need(row[arm]["walked"] == 0, f"{row['model']}: a tape evaluation left its program")
    for index in range(3):
        gains = tape_gains(stepped, "cranelift", index)
        need(min(gains) > 1.0, f"a compiled tape slows a solve at {TAPE_OPERATIONS[index]}")
        need(tape_total(stepped, "cranelift", index) > 1.2,
             f"compiled tapes gain under 1.2x over the solves at {TAPE_OPERATIONS[index]}")
    need(tape_total(stepped, "interpreter", 2) < 1.0, "the interpreted program does not slow first-order solves")
    need(min(tape_gains(stepped, "interpreter", 0)) > 1.0, "the interpreted program slows a value solve")
    for arm in ("interpreter", "cranelift"):
        for index in range(3):
            need(0.9 < tape_total(tape_solves(report, False), arm, index) < 1.1,
                 "the solves that evaluate no tape moved by more than a tenth")


TAPE_WIDTHS = (0, 1, 3, 7)
TAPE_OPERATIONS = ("Observation term", "Predictions", "Term and gradient")


def median(values):
    import statistics

    return statistics.median(values)


def tape_calls(report, width):
    return [row for row in report["calls"] if row["width"] == width]


def tape_solves(report, programmed):
    """The packages whose solves ran a tape program, or those whose solves ran none."""
    return [row for row in report["solves"] if (row["cranelift"]["programs"] > 0) == programmed]


def tape_gains(rows, arm, index):
    return [row["walk_seconds"][index] / row[arm]["seconds"][index] for row in rows]


def tape_total(rows, arm, index):
    return sum(row["walk_seconds"][index] for row in rows) / sum(row[arm]["seconds"][index] for row in rows)


def tape_environment_block(report):
    rows = [
        ["Revision", f"`{report['head'][:8]}`"],
        ["Date", report["date"]],
        ["Processor", f"{report['machine']['cpu']}, {report['machine']['logical_cores']} logical cores"],
        ["Tapes timed one call at a time", str(len({row["model"] for row in report["calls"]}))],
        ["Packages paired with an event document", str(len(report["solves"]))],
        ["of them with a tape program in their solves", str(len(tape_solves(report, True)))],
        ["of them with none", str(len(tape_solves(report, False)))],
    ]
    return table(["", ""], ["---", "---"], rows)


def tape_calls_block(report):
    rows = []
    for width in TAPE_WIDTHS:
        calls = tape_calls(report, width)

        def middle(key, calls=calls):
            return f"{median(row[key] for row in calls):.1f} ns"

        rows.append([
            "value" if width == 0 else f"value and {width} derivative{'' if width == 1 else 's'}", str(len(calls)),
            middle("heap_walk_nanoseconds"), middle("walk_nanoseconds"), middle("interpreted_nanoseconds"),
            middle("compiled_nanoseconds"),
            times(median(row["heap_walk_nanoseconds"] / row["compiled_nanoseconds"] for row in calls)),
            times(median(row["walk_nanoseconds"] / row["compiled_nanoseconds"] for row in calls)),
            f"{median(row['compile_milliseconds'] for row in calls):.2f} ms",
            f"{max(row['compile_milliseconds'] for row in calls):.1f} ms",
        ])
    return table(["Carrier", "Tapes", "Walk, heap carrier", "Walk, fixed carrier", "Program, interpreted",
                  "Program, compiled", "Compiled over heap walk", "Compiled over fixed walk", "Compile time",
                  "Longest compile"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def tape_solves_block(report):
    rows = []
    for label, programmed in (("With a tape program", True), ("With none", False)):
        group = tape_solves(report, programmed)
        for index, operation in enumerate(TAPE_OPERATIONS):
            row = [label, operation, str(len(group)), seconds(sum(one["walk_seconds"][index] for one in group))]
            for arm in ("interpreter", "cranelift"):
                gains = tape_gains(group, arm, index)
                row += [ratio(tape_total(group, arm, index)), ratio(median(gains)),
                        f"{min(gains):.2f}x to {max(gains):.2f}x"]
            rows.append(row)
    return table(["Packages", "Operation", "Count", "Tape walked", "Interpreted, all", "median", "range",
                  "Compiled, all", "median", "range"],
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


TAPE_BLOCKS = {"tape-environment": tape_environment_block, "tape-calls": tape_calls_block,
               "tape-solves": tape_solves_block}
BLOCKS = {"environment": environment_block, "gates": gates_block, "jit": jit_block, "steps": steps_block,
          "second-order": second_order_block,
          "lanes": lanes_block, "threads": threads_block, "breadth": breadth_block}


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    run = single(report)[-1]
    operations = ("value", "first_order", "second_order", "simulation")
    arms = [("engine_seconds", "Engine, per-subject function"), ("fused_seconds", "Kernel program (same bits)"),
            ("jit_seconds", "Kernel program, steps compiled by Cranelift (same bits)"),
            ("pinned_ceiling_seconds", "Hand-written kernel, engine's exp and ln"),
            ("ceiling_seconds", "Hand-written kernel, platform exp and ln")]
    figure_, axis = plt.subplots(figsize=(11.0, 5.0))
    width = 0.17
    for series, (key, label) in enumerate(arms):
        xs, ys = [], []
        for index, operation in enumerate(operations):
            best = run["best_seconds"][operation]
            if key in best:
                xs.append(index + (series - 2.0) * width)
                ys.append(best[key] / best["items"] * 1e6)
        bars = axis.bar(xs, ys, width * 0.92, color=style.SERIES[series], label=label)
        for bar, y in zip(bars, ys):
            axis.annotate(f"{y:.1f}", (bar.get_x() + bar.get_width() / 2, y), ha="center", va="bottom",
                          xytext=(0, 2), textcoords="offset points", fontsize=8)
    axis.set_yscale("log")
    axis.set_ylim(top=axis.get_ylim()[1] * 2.2)
    axis.set_xticks(range(len(operations)), [NAMES[operation] for operation in operations])
    axis.set_ylabel("Microseconds per subject pass (log scale)")
    axis.set_title(f"One subject's kernel pass at a latent vector, one thread ({run['draws_per_subject']} vectors per subject)")
    axis.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    figure_.tight_layout()
    figure_.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(figure_)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report")
    parser.add_argument("--figure")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.report:
        figure(json.loads(Path(args.report).read_text()), args.figure)
        return
    report = json.loads((root / STUDY / "reports/kernel_program_cost.json").read_text())
    validated(report, (root / STUDY / "protocol.json").read_bytes())
    blocks = {name: build(report) for name, build in BLOCKS.items()}
    tapes = json.loads((root / STUDY / "reports/tape_program_cost.json").read_text())
    tape_validated(tapes, (root / STUDY / "tape_protocol.json").read_bytes())
    blocks.update({name: build(tapes) for name, build in TAPE_BLOCKS.items()})
    render(root / STUDY / "README.md", blocks, args.check, "python3 validation/scripts/render_kernel_program_cost.py .")
    if not args.check:
        figure(report, root / STUDY / "assets/kernel_program_cost.png")


if __name__ == "__main__":
    main()
