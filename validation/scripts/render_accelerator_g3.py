#!/usr/bin/env python3
"""The device crossover study's report and page (issues #425, #88 and #480).

`--rows FILE --smoke FILE --environment FILE` builds `reports/crossover.json` from the full and the smoke
rows `crossover.py` wrote on the CUDA host. It refuses a cell the protocol does not declare, a missing
one, a cell whose two arms gave different bytes, a device arm that solved nothing there, a row of a run
without a device (`--stand-in`) and another compiler than the declared one. Of the smoke rows it keeps
the starts alone, with an empty store of compiled kernels and with a filled one. Without them it renders
the page from the report; `--check` writes nothing and fails when the page is out of date or the report
was made under another protocol.

    python3 validation/scripts/render_accelerator_g3.py [ROOT]
        [--check | --rows FILE --smoke FILE --environment FILE]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "accelerator_g3"))
from crossover import declared, items  # noqa: E402
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_accelerator_g3.py"
KEY = ("case", "workload", "subjects", "draws")
FASTER = 2.0


def digest(protocol):
    return hashlib.sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_rows(path, protocol, mode):
    """The rows of one mode in the protocol's order, or the reason they are not a recorded run."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys, cells = [tuple(row[k] for k in KEY) for row in rows], declared(protocol, mode)
    if sorted(keys) != sorted(cells):
        raise SystemExit(f"{mode}: not the declared cells: missing {sorted(set(cells) - set(keys))}, "
                         f"undeclared {sorted(set(keys) - set(cells))}, or a cell twice")
    for key, row in zip(keys, rows):
        if "stand_in" in row:
            raise SystemExit(f"{mode}: {key} was run without a device")
        if row["same_bytes"] is False or (row["same_bytes"] is None and ended(row)):
            raise SystemExit(f"{mode}: the two arms differ or were not compared, which fails the study: {key}")
        if ended(row):
            if not row["cuda"].get("solved"):
                raise SystemExit(f"{mode}: the device solved nothing: {key}")
            if row["cuda"].get("compiler") != protocol["compiler"]:
                raise SystemExit(f"{mode}: compiled by NVRTC {row['cuda'].get('compiler')}, "
                                 f"not {protocol['compiler']}: {key}")
    rows.sort(key=lambda row: cells.index(tuple(row[k] for k in KEY)))
    return rows


def ended(row):
    return row["warm_ratio"] is not None


def build(protocol_path, rows_path, smoke_path, environment_path):
    protocol = json.loads(protocol_path.read_text())
    starts = [{"case": row["case"], "workload": row["workload"],
               "start_seconds": row["cuda"]["all_start_seconds"]}
              for row in read_rows(smoke_path, protocol, "smoke")]
    return {"study": protocol["id"], "protocol_sha256": digest(protocol_path),
            "environment": json.loads(environment_path.read_text()), "starts": starts,
            "rows": read_rows(rows_path, protocol, "full")}


def groups(rows):
    held = {}
    for row in rows:
        held.setdefault((row["case"], row["workload"]), []).append(row)
    return held


def size(row):
    return items(row["workload"], row["subjects"], row["draws"])


def crossover(rows):
    """The fewest items at which the device is faster by the declared rule, with every other cell of
    as many items or more faster too."""
    slow = [size(row) for row in rows if not ended(row) or row["warm_ratio"] < FASTER]
    return min((size(row) for row in rows if size(row) > max(slow, default=0)), default=None)


def opening(rows):
    """The most that opening the device can have taken, in any cell: it comes before the phases the
    binary times, and is the same step in every process, so no whole run less its phases is shorter."""
    return min(row["cuda"]["seconds"] - sum(row["cuda"]["phase_seconds"]) for row in rows if ended(row))


def bound(row, opened):
    """The warm ratio if the solves had taken no time: what a faster device could reach at most. The
    solve phase holds the compilation, which is the start less the opening."""
    device = row["cuda"]
    before, solving, after = device["phase_seconds"]
    warm = device["seconds"] - device["start_seconds"]
    solves = max(solving - (device["start_seconds"] - opened), 0.0)
    return row["off"]["seconds"] / (warm - min(solves, warm - before - after))


def verify(report, protocol):
    """What must hold whatever the times are, then what the page says in words."""
    rows = report["rows"]
    assert [tuple(row[k] for k in KEY) for row in rows] == declared(protocol, "full")
    assert [(s["case"], s["workload"]) for s in report["starts"]] == [
        (case, workload) for case, workload, _, _ in declared(protocol, "smoke")]
    for row in rows:
        assert row["items"] == size(row) > 0
        for device in ("off", "cuda"):
            assert "failure" in row[device] or len(row[device]["all_seconds"]) == protocol["repeats"]
        assert ended(row) == (not any("failure" in row[device] for device in ("off", "cuda")))
        if ended(row):
            arm = row["cuda"]
            assert row["same_bytes"] is True
            assert arm["compiler"] == protocol["compiler"]
            assert 0 < arm["solved"] <= arm["items"]
            assert arm["items"] - arm["solved"] == sum(arm.get("engine", {}).values())
            assert row["cold_ratio"] <= row["warm_ratio"] <= bound(row, opening(rows)) * (1 + 1e-9)
    verify_prose(rows)


def verify_prose(rows):
    """What the page says in words, in its order."""
    friberg, qsp = "friberg-myelosuppression", "qsp-ligand-receptor-signal"
    small = "indirect-response-type-1"
    cells = {tuple(row[k] for k in KEY): row for row in rows}
    warm = {key: row["warm_ratio"] for key, row in cells.items()}

    def ratio(workload, subjects, draws, case=friberg):
        return round(warm[case, workload, subjects, draws], 1)

    def seconds(workload, subjects, draws, arm):
        return round(cells[friberg, workload, subjects, draws][arm]["seconds"], 1)

    def of(workload, case=friberg):
        return [value for key, value in warm.items() if key[:2] == (case, workload)]

    assert len(rows) == 82 and all(ended(row) for row in rows)
    assert round(sum(row["cuda"]["solved"] for row in rows) / 1e6, 1) == 12.1
    engine = [item for row in rows for item in row["cuda"].get("engine", {}).items()]
    assert {why for why, _ in engine} == {"the step budget"} and sum(n for _, n in engine) == 5
    assert sum(value >= FASTER for value in warm.values()) == 29
    assert sum(value < 1 for value in warm.values()) == 28
    # Where it is faster.
    assert [ratio("importance", 32, 16384, case) for case in (friberg, "neural-w4", small)] == [10.4, 6.1, 5.0]
    assert (ratio("held-out", 32, 64), ratio("draw-bank", 32, 8192)) == (10.4, 9.0)
    assert max(warm.values()) == max(of("importance") + of("held-out"))
    assert [ratio("saem", n, 2) for n in (300, 1000, 3000)] == [1.0, 2.2, 3.2]
    assert [ratio("metropolis-gibbs", n, 4) for n in (300, 1000)] == [1.8, 3.4]
    assert [ratio("variational", n, 4) for n in (300, 3000)] == [2.2, 5.2]
    assert ratio("variational-encoder", 300, 4) == 2.1
    assert [ratio("npag", *n, "tolerance-moderator") for n in ((256, 64), (32, 1024))] == [2.3, 2.4]
    assert round(warm[friberg, "importance-em-second", 32, 64], 2) == 2.25
    assert (seconds("importance-em", 32, 64, "off"), seconds("importance-em-second", 32, 64, "off"),
            seconds("importance-em-second", 32, 64, "cuda")) == (48.3, 10.5, 5.2)
    # Where it is not.
    assert [seconds("saem", 24, 2, arm) for arm in ("cuda", "off")] == [13.0, 1.6]
    assert [seconds("metropolis-gibbs", 24, 4, arm) for arm in ("cuda", "off")] == [11.4, 2.1]
    solving = [cells[friberg, "saem", n, 2]["cuda"]["phase_seconds"][1] for n in (24, 300)]
    assert [round(value, 1) for value in solving] == [11.9, 13.6]
    for workload, subjects, draws, value in (
            ("gage", 100, 20, 0.63), ("multistart", 100, 16, 0.72), ("ess", 100, 5, 0.60),
            ("cma-es", 300, 9, 0.80), ("cma-es", 1000, 9, 1.27), ("surface-bank", 32, 64, 0.52),
            ("surface-bank", 256, 64, 1.34), ("sir", 32, 200, 1.40), ("sir", 256, 200, 1.64),
            ("importance-em", 8, 64, 0.97), ("importance-em", 32, 64, 0.97)):
        assert round(warm[friberg, workload, subjects, draws], 2) == value, (workload, subjects)
    for workload in ("cohort", "surrogate", "abc", "sensitivity"):
        first, second, largest = of(workload, qsp)
        assert max(first, second) < 1 and 1.2 <= round(largest, 1) <= 1.7, workload
    assert round(max(of("search", qsp)), 2) == 0.90
    assert [value >= FASTER for value in of("simulate")] == [False, False, True]
    assert ratio("simulate", 256, 1024) == 2.0 and max(of("simulate", small)) < 1
    assert 1.95 < max(of("predictive")) == warm[friberg, "predictive", 256, 1] < FASTER
    # Against the first run, whose own numbers are in the report of commit 8da06115b.
    assert seconds("simulate", 256, 1024, "cuda") == 13.4 and ratio("simulate", 32, 1024) == 1.7
    phases = cells[friberg, "simulate", 256, 1024]["cuda"]["phase_seconds"]
    assert [round(value, 1) for value in phases] == [1.4, 1.9, 4.1]
    # What a faster card could change.
    most = {key: bound(row, opening(rows)) for key, row in cells.items() if warm[key] < FASTER}
    held = {key for key, value in most.items() if value < FASTER}
    assert (len(held), len(most)) == (28, 53)
    for case, workload in ((small, "simulate"), (friberg, "importance-em"), (friberg, "cma-es"),
                           (friberg, "multistart"), (friberg, "ess")):
        assert all(key in held for key in cells if key[:2] == (case, workload)), workload
    assert (friberg, "metropolis-gibbs", 24, 4) in held
    assert [key for key in cells if key[0] == qsp and key not in held] == [(qsp, "sensitivity", 1, 14)]
    longest = sorted((key for key in most if key not in held), key=lambda k: -cells[k]["off"]["seconds"])
    assert set(longest[:9]) == {(friberg, "sir", 256, 200), (friberg, "sir", 32, 200),
                                (friberg, "surface-bank", 256, 64), (friberg, "metropolis-gibbs", 300, 4),
                                (friberg, "saem", 300, 2), ("neural-w32", "importance", 256, 64),
                                (friberg, "gage", 100, 20), (qsp, "sensitivity", 1, 14),
                                (friberg, "surface-bank", 32, 64)}


CLASSES = ((16, "o", "up to 16 items a subject"), (256, "s", "17 to 256"), (2048, "^", "257 to 2,048"),
           (float("inf"), "v", "over 2,048"))


def mark(row):
    """The marker of a cell: its items a subject, or a diamond where nothing is a subject."""
    if row["case"].startswith("qsp-"):
        return "D"
    return next(shape for most, shape, _ in CLASSES if size(row) / row["subjects"] <= most)


def figure(held, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter
    import dashboard_style as style
    style.use()
    rows = [row for cells in held.values() for row in cells]
    ratios = [row["warm_ratio"] for row in rows if ended(row)]
    low, high = min(0.5, min(ratios)) / 1.4, max(4, max(ratios)) * 1.4
    columns = 4
    lines = -(-len(held) // columns)
    drawing, axes = plt.subplots(lines, columns, figsize=(12, 2.35 * lines + 1), sharex=True, sharey=True,
                                 layout="constrained")
    for axis in axes.flat[len(held):]:
        axis.set_axis_off()
    for axis, ((case, workload), cells) in zip(axes.flat, held.items()):
        axis.axhline(FASTER, color=style.TEXT_LIGHT, linewidth=1, linestyle="--")
        axis.axhline(1, color=style.TEXT_MUTED, linewidth=0.8)
        for row in cells:
            if ended(row):
                axis.plot(size(row), row["warm_ratio"], mark(row), color=style.TEAL, markersize=8,
                          markeredgecolor=style.BG_CARD)
            else:
                axis.plot(size(row), low * 1.2, "x", color=style.TEXT_MUTED, markersize=8)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_yticks([2.0 ** k for k in range(-4, 6) if low <= 2.0 ** k <= high])
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_ylim(low, high)
        axis.grid(True)
        axis.set_title(f"{workload}\n{case}", fontsize=9, loc="left")
    drawing.supxlabel("items (as the page counts them for each workload)", color=style.TEXT_MUTED, fontsize=10)
    drawing.supylabel("host seconds over device seconds, start left out", color=style.TEXT_MUTED,
                      fontsize=10)
    shapes = [(shape, label) for _, shape, label in CLASSES] + [("D", "candidates, no subjects")]
    marks = [Line2D([], [], marker=shape, linestyle="", color=style.TEAL, markersize=8, label=label)
             for shape, label in shapes if any(ended(row) and mark(row) == shape for row in rows)]
    if not all(ended(row) for row in rows):
        marks.append(Line2D([], [], marker="x", linestyle="", color=style.TEXT_MUTED, label="no ratio"))
    marks.append(Line2D([], [], color=style.TEXT_LIGHT, linestyle="--", label="2x, the declared line"))
    drawing.legend(handles=marks, loc="outside upper center", ncols=len(marks), fontsize=9, frameon=False)
    path.parent.mkdir(exist_ok=True)
    drawing.savefig(path, dpi=130)


def seconds(arm):
    return "no time" if "failure" in arm else f"{arm['seconds']:.2f}"


def ratio(value):
    return "none" if value is None else f"{value:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--environment", type=Path)
    args = parser.parse_args()
    folder = args.root / "validation/accelerator_g3"
    path = folder / "reports/crossover.json"
    given = [args.rows, args.smoke, args.environment]
    if any(given) and (not all(given) or args.check):
        parser.error("--rows, --smoke and --environment go together, without --check")
    if args.rows:
        path.parent.mkdir(exist_ok=True)
        report = build(folder / "protocol.json", *given)
        path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    report = json.loads(path.read_text())
    if report["protocol_sha256"] != digest(folder / "protocol.json"):
        raise SystemExit("the report was made under another protocol")
    held = groups(report["rows"])
    verify(report, json.loads((folder / "protocol.json").read_text()))
    if not args.check:
        figure(held, folder / "assets/crossover.png")
    opened = opening(report["rows"])
    cells = [[row["case"], row["workload"], row["subjects"], f"{row['draws']:,}", f"{size(row):,}",
              seconds(row["off"]), seconds(row["cuda"]), ratio(row["cold_ratio"]),
              ratio(row["warm_ratio"]), ratio(bound(row, opened) if ended(row) else None),
              f"{row['cuda'].get('solved', 0):,}", f"{sum(row['cuda'].get('engine', {}).values()):,}"]
             for rows in held.values() for row in rows]
    summary = []
    for (case, workload), rows in held.items():
        at, ratios = crossover(rows), [r["warm_ratio"] for r in rows if ended(r)]
        summary.append([case, workload, f"{at:,}" if at else "none",
                        f"{min(ratios):.2f} to {max(ratios):.2f}" if ratios else "none",
                        sum(not ended(r) for r in rows)])
    environment = [[name, value] for name, value in report["environment"].items()]
    starts = [[s["case"], s["workload"], *("none" if t is None else f"{t:.1f}" for t in s["start_seconds"])]
              for s in report["starts"]]
    render(folder / "README.md", {
        "starts": table(["model", "workload", "first run", "second run"], [":---", ":---", "---:", "---:"],
                        starts),
        "environment": table(["", ""], ["---", "---"], environment),
        "crossover": table(["model", "workload", "faster from (items)", "warm ratios", "cells with no ratio"],
                           [":---", ":---", "---:", "---:", "---:"], summary),
        "cells": table(["model", "workload", "subjects", "draws", "items", "host s", "device s", "cold ratio",
                        "warm ratio", "at most, solves free", "solved on the device", "left to the engine"],
                       [":---", ":---"] + ["---:"] * 10, cells)}, args.check, COMMAND)


if __name__ == "__main__":
    main()
