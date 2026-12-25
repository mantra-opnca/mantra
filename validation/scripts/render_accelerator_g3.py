#!/usr/bin/env python3
"""The device crossover study's report and page (issues #425 and #88).

`--rows FILE --environment FILE` builds `reports/crossover.json` from the rows `crossover.py` wrote on
the CUDA host: it refuses a cell the protocol does not declare, a missing one, and a cell whose two arms
gave different bytes. Without them it renders the page from the report; `--check` writes nothing and
fails when the page is out of date or the report was made under another protocol.

    python3 validation/scripts/render_accelerator_g3.py [ROOT] [--check | --rows FILE --environment FILE]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_accelerator_g3.py"
KEY = ("case", "workload", "subjects", "draws")
FASTER = 2.0


def digest(protocol):
    return hashlib.sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def declared(protocol):
    return [(b["case"], b["workload"], s, d) for b in protocol["full"] for s, d in b["cells"]]


def build(protocol_path, rows_path, environment_path):
    protocol = json.loads(protocol_path.read_text())
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    keys = [tuple(row[k] for k in KEY) for row in rows]
    cells = declared(protocol)
    if sorted(keys) != sorted(cells):
        raise SystemExit(f"not the declared cells: missing {sorted(set(cells) - set(keys))}, "
                         f"undeclared {sorted(set(keys) - set(cells))}, or a cell twice")
    different = [key for key, row in zip(keys, rows) if row["same_bytes"] is False
                 or (row["same_bytes"] is None and row["warm_ratio"] is not None)]
    if different:
        raise SystemExit(f"the two arms differ or were not compared, which fails the study: {different}")
    rows.sort(key=lambda row: cells.index(tuple(row[k] for k in KEY)))
    return {"study": protocol["id"], "protocol_sha256": digest(protocol_path),
            "environment": json.loads(environment_path.read_text()), "rows": rows}


def groups(rows):
    held = {}
    for row in rows:
        held.setdefault((row["case"], row["workload"]), []).append(row)
    return held


def crossover(rows):
    """The fewest items at which the device is faster by the declared rule, with every larger cell
    faster too."""
    found = None
    for row in sorted(rows, key=lambda r: r["subjects"] * r["draws"], reverse=True):
        if row["warm_ratio"] is None or row["warm_ratio"] < FASTER:
            break
        found = row["subjects"] * row["draws"]
    return found


def opening(rows):
    """The most that opening the device can have taken, in any cell: it comes before the phases the
    binary times, and is the same step in every process, so no whole run less its phases is shorter."""
    return min(row["cuda"]["seconds"] - sum(row["cuda"]["phase_seconds"]) for row in rows)


def bound(row, opened):
    """The warm ratio if the solves had taken no time: what a faster device could reach at most. The
    solve phase holds the compilation, which is the start less the opening."""
    device = row["cuda"]
    before, solving, after = device["phase_seconds"]
    warm = device["seconds"] - device["start_seconds"]
    solves = max(solving - (device["start_seconds"] - opened), 0.0)
    return row["off"]["seconds"] / (warm - min(solves, warm - before - after))


def verify(rows, held):
    """What the page says in words."""
    assert all(row["same_bytes"] and row["warm_ratio"] is not None for row in rows)
    assert sum(sum(row["cuda"].get("engine", {}).values()) for row in rows) == 1
    at = {key: crossover(cells) for key, cells in held.items()}
    importance = {case: at[case, "importance"] for case, workload in held if workload == "importance"}
    assert importance == {"friberg-myelosuppression": 32768, "indirect-response-type-1": 262144,
                          "neural-w4": 262144, "neural-w32": 32768}
    assert at["friberg-myelosuppression", "simulate"] == 32768
    assert at["indirect-response-type-1", "simulate"] is None
    assert at["tolerance-moderator", "npag"] == 16384
    best = max(rows, key=lambda row: row["warm_ratio"])
    assert (best["case"], best["subjects"], best["draws"]) == ("friberg-myelosuppression", 32, 16384)
    assert 7 < best["warm_ratio"] < 8
    for row in rows:
        if row["workload"] in ("cohort", "importance-em"):
            assert row["warm_ratio"] < 1
        if row["case"].startswith("neural") and row["subjects"] * row["draws"] == 256:
            assert row["warm_ratio"] < 1.05
    # What a faster device could change.
    opened = opening(rows)
    crossing = [row for row in rows if row["warm_ratio"] < FASTER <= bound(row, opened)]
    assert len(crossing) == 10
    long = [row for row in crossing if row["off"]["seconds"] > 2.2]
    assert [(row["case"], row["subjects"], row["draws"]) for row in long] == [("neural-w4", 2048, 64)]
    for row in rows:
        items = row["subjects"] * row["draws"]
        if (row["workload"] in ("cohort", "importance-em")
                or (row["case"], row["workload"]) == ("indirect-response-type-1", "simulate")
                and items > 2048 or row["case"] == "neural-w32" and items < 32768):
            assert bound(row, opened) < 1.7
    assert max(bound(row, opened) / row["warm_ratio"] for row in rows if row["warm_ratio"] >= FASTER) < 2.5


def figure(held, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter
    import dashboard_style as style
    style.use()
    shapes = ((64, "o", "64 draws a subject"), (1024, "s", "1,024 draws"), (16384, "^", "16,384 draws"),
              (None, "D", "candidates"))
    drawing, axes = plt.subplots(3, 3, figsize=(10.5, 8.6), sharex=True, sharey=True)
    for axis, ((case, workload), rows) in zip(axes.flat, held.items()):
        axis.axhline(FASTER, color=style.TEXT_LIGHT, linewidth=1, linestyle="--")
        axis.axhline(1, color=style.TEXT_MUTED, linewidth=0.8)
        for draws, shape, _ in shapes:
            chosen = [r for r in rows if (None if workload == "cohort" else r["draws"]) == draws]
            axis.plot([r["subjects"] * r["draws"] for r in chosen], [r["warm_ratio"] for r in chosen],
                      shape, color=style.TEAL, markersize=8, markeredgecolor=style.BG_CARD)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_yticks([1, 2, 4, 8])
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_ylim(0.7, 10)
        axis.grid(True)
        axis.set_title(f"{case}\n{workload}", fontsize=10, loc="left")
    drawing.supxlabel("items (subjects x draws, or candidates)", color=style.TEXT_MUTED, fontsize=10)
    drawing.supylabel("host seconds over device seconds, start left out", color=style.TEXT_MUTED,
                      fontsize=10)
    marks = [Line2D([], [], marker=shape, linestyle="", color=style.TEAL, markersize=8, label=label)
             for _, shape, label in shapes]
    marks.append(Line2D([], [], color=style.TEXT_LIGHT, linestyle="--", label="2x, the declared line"))
    drawing.legend(handles=marks, loc="upper center", ncols=5, fontsize=9, frameon=False)
    drawing.tight_layout(rect=(0.01, 0.01, 1, 0.95))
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
    parser.add_argument("--environment", type=Path)
    args = parser.parse_args()
    folder = args.root / "validation/accelerator_g3"
    path = folder / "reports/crossover.json"
    if (args.rows is None) != (args.environment is None) or (args.rows and args.check):
        parser.error("--rows and --environment go together, without --check")
    if args.rows:
        path.parent.mkdir(exist_ok=True)
        report = build(folder / "protocol.json", args.rows, args.environment)
        path.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    report = json.loads(path.read_text())
    if report["protocol_sha256"] != digest(folder / "protocol.json"):
        raise SystemExit("the report was made under another protocol")
    held = groups(report["rows"])
    verify(report["rows"], held)
    if not args.check:
        figure(held, folder / "assets/crossover.png")
    opened = opening(report["rows"])
    cells = [[row["case"], row["workload"], row["subjects"], f"{row['draws']:,}",
              seconds(row["off"]), seconds(row["cuda"]), ratio(row["cold_ratio"]),
              ratio(row["warm_ratio"]), ratio(None if row["warm_ratio"] is None else bound(row, opened)), f"{row['cuda'].get('solved', 0):,}",
              f"{sum(row['cuda'].get('engine', {}).values()):,}"]
             for rows in held.values() for row in rows]
    summary = []
    for (case, workload), rows in held.items():
        at, ended = crossover(rows), [r["warm_ratio"] for r in rows if r["warm_ratio"] is not None]
        summary.append([case, workload, f"{at:,}" if at else "none",
                        f"{min(ended):.2f} to {max(ended):.2f}" if ended else "none",
                        sum(r["warm_ratio"] is None for r in rows)])
    environment = [[name, value] for name, value in report["environment"].items()]
    render(folder / "README.md", {
        "environment": table(["", ""], ["---", "---"], environment),
        "crossover": table(["model", "workload", "faster from (items)", "warm ratios", "cells with no ratio"],
                           [":---", ":---", "---:", "---:", "---:"], summary),
        "cells": table(["model", "workload", "subjects", "draws", "host s", "device s", "cold ratio",
                        "warm ratio", "at most, solves free", "solved on the device", "left to the engine"],
                       [":---", ":---"] + ["---:"] * 9, cells)}, args.check, COMMAND)


if __name__ == "__main__":
    main()
