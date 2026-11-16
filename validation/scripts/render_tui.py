#!/usr/bin/env python3
"""Render validation/tui/README.md's measurement table from reports/stage0_measurements.json (issue #189).

    python3 validation/scripts/render_tui.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_blocks import render, table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report_path = root / "validation/tui/reports/stage0_measurements.json"
    report = json.loads(report_path.read_text())
    rows = []
    for name, run in report["runs"].items():
        rows.append([
            f"`{name}`",
            run["workload"],
            str(run["frames"]),
            str(run["idle_ticks"]),
            f"{run['latency_p50_us'] / 1000:.1f}",
            f"{run['latency_p99_us'] / 1000:.1f}",
            f"{run['mean_changed_cells']:.0f}" if run.get("mean_changed_cells") is not None else "n/a",
            f"{run['peak_rss_mib']:.0f}" if run.get("peak_rss_mib") is not None else "n/a",
        ])
    block = (
        f"Off-screen at {report['terminal']}, release build, {report['hardware']}; revision "
        f"`{report.get('head', 'unknown')[:12]}`. Rendered from "
        "[`reports/stage0_measurements.json`](reports/stage0_measurements.json) by "
        "`validation/scripts/render_tui.py`.\n\n"
        + table(
            ["Run", "Workload", "Frames", "Idle ticks (no redraw)", "Latency p50 (ms)", "Latency p99 (ms)", "Cells changed per redraw", "Peak RSS (MiB)"],
            ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
            rows,
        )
    )
    terminal_path = root / "validation/tui/reports/terminal_rows.json"
    terminal = json.loads(terminal_path.read_text())
    outcome = {"pass": "✓ pass", "fail": "✕ fail", "not driven": "· not driven"}
    # v1alpha1 held one terminal's rows; v1alpha2 holds one entry per terminal.
    terminals = terminal.get("terminals") or [{"terminal": terminal.get("terminal", "tmux"), "rows": terminal.get("rows", [])}]
    rows = []
    for entry in terminals:
        if entry.get("error"):
            rows.append(["(the terminal did not start)", entry["terminal"], f"✕ fail: {entry['error']}"])
        name = entry["terminal"] + (f", {entry['size']}" if entry.get("size") else "")
        for row in entry["rows"]:
            detail = row["detail"].replace("|", "/").replace("\n", " ")
            # A row that was not driven says so in its outcome; its detail is the reason.
            detail = detail.removeprefix("not driven: ")
            rows.append([row["check"], name, f"{outcome.get(row['outcome'], row['outcome'])}: {detail}"])
    terminal_block = (
        "Driven by `crates/mantra-tui/tests/terminal.rs` in each terminal (`just tui-terminal`); revision "
        f"`{terminal.get('head', 'unknown')[:12]}`. Rendered from "
        "[`reports/terminal_rows.json`](reports/terminal_rows.json) by `validation/scripts/render_tui.py`.\n\n"
        + table(["Check", "Terminal", "Outcome"], ["---", "---", "---"], rows)
    )
    render(
        root / "validation/tui/README.md",
        {"measurements": block, "terminal": terminal_block},
        args.check,
        "python3 validation/scripts/render_tui.py",
    )


if __name__ == "__main__":
    main()
