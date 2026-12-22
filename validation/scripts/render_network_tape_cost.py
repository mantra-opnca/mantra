#!/usr/bin/env python3
"""Render the network-tape study's tables and figure (issue #425) into
`validation/kernel_program/README.md` from `reports/network_tape_cost.json`, and assert what the
page's prose states about the numbers. Until the study is recorded each table says so. `--check`
writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_network_tape_cost.py [ROOT] [--check] [--report FILE --figure FILE [--tables]]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402
from render_kernel_program_cost import need, seconds, times  # noqa: E402

STUDY = "validation/kernel_program"
CARRIERS = {
    ("network_forward", "bdf"): "Order 3, call fused, `rodas4_jet` (default)",
    ("network_forward", "tsit45_jet"): "Order 3, call fused, `tsit45_jet`",
    ("closure_third", "bdf"): "Order 3, dense, call by its operations",
    ("closure", "bdf"): "Order 4, call by its operations",
}
PENDING = "Not recorded yet: `just on-demand network-tape-cost` writes this table."


def ran(report):
    return [row for row in report["gradients"] if row["status"] == "ok"]


def carrier(row):
    return CARRIERS[(row["arm"], row["stepper"])]


def gain(row):
    return min(row["walked_seconds"]) / min(row["compiled_seconds"])


def compile_time(row):
    return sum(program["record_seconds"] + program["compile_seconds"] for program in row["programs"])


def break_even(row):
    """Gradients whose saving pays for the compilation."""
    saved = min(row["walked_seconds"]) - min(row["compiled_seconds"])
    return compile_time(row) / saved if saved > 0 else None


def millions(value):
    return f"{value / 1e6:.2f} M" if value >= 1e5 else f"{value:,}"


def memory(value):
    return f"{value / 2**20:,.0f} MiB"


def validated(report, protocol_bytes):
    need(report["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest(),
         "the network protocol changed after the network report was computed")
    need(report["working_tree_dirty"] is False, "the network report was not computed on a committed tree")
    need(not report["quick"], "a preview is no recorded run")
    for row in ran(report):
        name = f"{row['tier']} q{row['random_effects']} {carrier(row)}"
        need(gain(row) >= 1.0, f"compiled code is slower than the walk: {name}")
        need(not row["closed"] and not row["refused"], f"a tape was walked: {name}: {row['closed']}")
        need(all(program["looped"] for program in row["programs"]), f"a network tape without loops: {name}")


def environment_block(report):
    return table(["", ""], ["---", "---"], [
        ["Revision", f"`{(report['head'] or 'none')[:8]}`"], ["Date", report["date"]],
        ["Processor", f"{report['machine']['cpu']}, {report['machine']['logical_cores']} logical cores"],
        ["Machine state", report["machine"]["state"]],
        ["Study time", seconds(report["study_seconds"])]])


def gradients_block(report):
    rows = []
    for row in report["gradients"]:
        head = [carrier(row), str(row["weights"]), str(row["random_effects"])]
        if row["status"] != "ok":
            rows.append([*head, row["error"], *[""] * 6])
            continue
        pays = break_even(row)
        rows.append([*head, seconds(min(row["walked_seconds"])), seconds(min(row["compiled_seconds"])), times(gain(row)),
                     seconds(compile_time(row)), "never" if pays is None else f"{pays:.2f}",
                     memory(row["walked_peak_rss_bytes"]), memory(row["peak_rss_bytes"])])
    return table(["Carrier", "Weights", "Random effects", "Gradient, walked", "Gradient, compiled", "Gain",
                  "Record and compile", "Gradients to pay for it", "Peak memory, walked", "Peak memory, compiled"],
                 ["---", *["---:"] * 9], rows) + (
        "\n\n![One gradient by network weights, its tape walked and compiled](assets/network_tape_cost.png)")


def largest(row):
    return max(row["programs"], key=lambda program: program["operations_run"])


def operations_block(report):
    rows = []
    for row in ran(report):
        # Both steppers of the fused carrier run one program.
        if row["stepper"] != "bdf":
            continue
        program = largest(row)
        rows.append([carrier(row).replace(", `rodas4_jet` (default)", ""), str(row["weights"]),
                     str(row["random_effects"]), str(program["slots"]), millions(program["operations_run"]),
                     millions(program["operations"]), times(program["operations_run"] / program["operations"]),
                     f"{program['record_seconds'] * 1000:.1f} ms", f"{program['compile_seconds'] * 1000:.0f} ms"])
    return table(["Carrier", "Weights", "Random effects", "Tape slots", "Operations run per call", "Operations compiled",
                  "Run over compiled", "Recording", "Compilation"], ["---", *["---:"] * 8], rows)


def batches_block(report):
    """What one call does at the largest network of each carrier, by what its iterations are over."""
    rows, seen = [], {}
    for row in ran(report):
        if row["stepper"] == "bdf" and row["random_effects"] == max(r["random_effects"] for r in ran(report)):
            seen[row["arm"]] = row
    for row in seen.values():
        program = largest(row)
        coordinates = sum(b["iterations"] for b in program["blocks"] if b["iterations"] > 1 and not b["continues"])
        kinds = {}
        for block in program["blocks"]:
            if block["iterations"] == 1:
                kind = "straight, once per call"
            elif not program["fused"] and block["iterations"] == max(b["iterations"] for b in program["blocks"]):
                kind = "pairs of theta-typed coordinates"
            else:
                kind = "theta-typed coordinates"
            total = kinds.setdefault(kind, [0, 0, 0, 0, 0])
            for index, value in enumerate((0 if block["continues"] else block["iterations"],
                                           block["operations"] * block["iterations"],
                                           block["calls"] * block["iterations"], block["divisions"] * block["iterations"],
                                           (block["loads"] + block["stores"]) * block["iterations"])):
                total[index] += value
        need(coordinates > 1, "a looped program without loops")
        for kind, (iterations, operations, calls, divisions, moved) in kinds.items():
            once = kind.startswith("straight")
            rows.append([f"{carrier(row).replace(', `rodas4_jet` (default)', '')}, {row['weights']} weights", kind,
                         "1" if once else f"{iterations:,}", millions(operations),
                         f"{100 * operations / program['operations_run']:.0f}%", millions(calls), millions(divisions),
                         millions(moved)])
    return table(["Program", "Block", "Independent iterations", "Operations", "Share of the call", "Function calls",
                  "Divisions", "Numbers moved"], ["---", "---", *["---:"] * 6], rows)


def fits_block(report):
    rows = []
    for row in report["fits"]:
        best = row["seconds"]
        rows.append([str(row["weights"]), str(row["threads"]), str(row["iterations"]), seconds(best["no_jit"]),
                     seconds(best["higher_order_walked"]), seconds(best["compiled"]),
                     times(best["higher_order_walked"] / best["compiled"])])
    return table(["Weights", "Threads", "Iterations", "No generated code", "Higher-order tapes walked", "As it is",
                  "Gain of these tapes"], ["---:"] * 7, rows)


BLOCKS = {"network-environment": environment_block, "network-operations": operations_block,
          "network-gradients": gradients_block, "network-fits": fits_block, "network-batches": batches_block}


def figure(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    q = max(row["random_effects"] for row in ran(report))
    figure_, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    for axis, (key, title) in zip(axes.flat, CARRIERS.items()):
        rows = sorted((row for row in ran(report) if (row["arm"], row["stepper"]) == key and row["random_effects"] == q),
                      key=lambda row: row["weights"])
        weights = [row["weights"] for row in rows]
        series = (("Gradient, tape walked", [min(row["walked_seconds"]) for row in rows], style.ORANGE, "o", "-"),
                  ("Gradient, tape compiled", [min(row["compiled_seconds"]) for row in rows], style.TEAL, "s", "-"),
                  ("Recording and compiling, once", [compile_time(row) for row in rows], style.PURPLE, "^", ":"))
        for label, values, color, marker, line in series:
            axis.plot(weights, values, line, color=color, marker=marker, label=label)
        for row in rows:
            axis.annotate(times(gain(row)), (row["weights"], min(row["compiled_seconds"])), ha="center", va="top",
                          xytext=(0, -7), textcoords="offset points", fontsize=8, color=style.TEAL)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(weights, [str(weight) for weight in weights])
        axis.minorticks_off()
        axis.margins(x=0.15, y=0.18)
        subjects = rows[0]["subjects"] if rows else 0
        axis.set_title(f"{title.replace('`', '')}\n{subjects} subjects", fontsize=9)
        axis.set_xlabel("Network weights (log scale)")
        axis.set_ylabel("Seconds (log scale)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure_.legend(handles, labels, frameon=False, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.955), fontsize=9)
    figure_.suptitle(f"One population gradient, one thread, {q} random effect{'s' if q > 1 else ''}; "
                     "numbers are walked over compiled", fontsize=11)
    figure_.tight_layout(rect=(0, 0, 1, 0.93))
    figure_.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(figure_)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report")
    parser.add_argument("--figure")
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.report:
        report = json.loads(Path(args.report).read_text())
        if args.figure:
            figure(report, args.figure)
        if args.tables:
            for name, build in BLOCKS.items():
                print(f"{name}\n{build(report)}\n")
        return
    path = root / STUDY / "reports/network_tape_cost.json"
    command = "python3 validation/scripts/render_network_tape_cost.py ."
    if not path.exists():
        render(root / STUDY / "README.md", {name: PENDING for name in BLOCKS}, args.check, command)
        return
    report = json.loads(path.read_text())
    validated(report, (root / STUDY / "network_protocol.json").read_bytes())
    render(root / STUDY / "README.md", {name: build(report) for name, build in BLOCKS.items()}, args.check, command)
    if not args.check:
        figure(report, root / STUDY / "assets/network_tape_cost.png")


if __name__ == "__main__":
    main()
