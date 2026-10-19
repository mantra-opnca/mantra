#!/usr/bin/env python3
"""Render the live-status overhead study (issue #76) into `validation/cli_progress/README.md`.

The tables come from `reports/cli_progress.json`, and so does the figure
`assets/cli-progress.{svg,png}`, which a write redraws. `--check` writes nothing, and fails when the
page differs from what the report renders; `just validation` runs it, so a rerun of the study
cannot leave the page describing an older run.

    python3 validation/scripts/render_cli_progress.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import readme_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "What live status costs, and that it changes no result (issue #76)"
MODES = ("off", "auto", "file", "stderr")


def summary_block(report):
    workloads = report["workloads"]
    identical = sum(1 for workload in workloads if workload["results_identical"])
    runs = sum(len(runs) for workload in workloads for runs in workload["runs"].values())
    worst = max(
        abs(workload["modes"][mode]["median_ratio_to_off"] - 1.0)
        for workload in workloads
        for mode in MODES
    )
    rows = [
        ["Workloads whose result is the same bytes in every run of every mode",
         f"{identical} / {len(workloads)}"],
        ["Runs", f"{runs} ({report['repeats']} per mode and workload, modes interleaved)"],
        ["Largest departure of a mode's median wall time from `off`", f"{100 * worst:.1f}%"],
        ["Longest status line written", f"{max_line(report):,} bytes"],
        ["Machine", f"{report['machine']['system']} {report['machine']['machine']}"],
        ["MANTRA revision", f"`{report['head']}`" + (" (dirty)" if report["working_tree_dirty"] else "")],
    ]
    return table(["", ""], ["---", "---"], rows)


def max_line(report):
    return max(
        workload["modes"][mode]["longest_status_line_bytes"]
        for workload in report["workloads"]
        for mode in MODES
    )


def workloads_block(report):
    rows = []
    for workload in report["workloads"]:
        modes = workload["modes"]
        row = [workload["workload"], "yes" if workload["results_identical"] else "**no**"]
        for mode in MODES:
            summary = modes[mode]
            row.append(
                f"{summary['median_seconds']:.3f} s ({summary['median_ratio_to_off']:.3f}x; "
                f"{summary['min_seconds']:.3f}-{summary['max_seconds']:.3f})"
            )
        row.append(str(modes["file"]["status_lines_max"]))
        rows.append(row)
    return table(
        ["Workload", "Result identical", "`off`", "`auto`", "`file`", "`stderr`", "Status lines (`file`)"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def figure(report, assets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import dashboard_style as ds

    ds.use()
    workloads = report["workloads"]
    fig, axes = plt.subplots(1, len(workloads), figsize=(4.2 * len(workloads), 3.6))
    for axis, workload in zip(axes, workloads):
        off = workload["modes"]["off"]["median_seconds"]
        for position, mode in enumerate(MODES):
            ratios = [run["seconds"] / off for run in workload["runs"][mode]]
            axis.scatter([position] * len(ratios), ratios, s=18, color=ds.SERIES[position], alpha=0.8)
            axis.hlines(workload["modes"][mode]["median_ratio_to_off"], position - 0.3, position + 0.3,
                        color=ds.TEXT_LIGHT, linewidth=1.5)
        axis.axhline(1.0, color=ds.TEXT_MUTED, linewidth=0.8, linestyle="--")
        axis.set_xticks(range(len(MODES)), MODES)
        axis.set_title(workload["workload"].split(" (")[0], fontsize=11)
        axis.set_ylabel("wall time / median of off")
        axis.grid(True, axis="y")
    fig.suptitle("Every run's wall time, relative to status off (bar: median)", fontsize=12)
    fig.tight_layout()
    assets.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "png"):
        fig.savefig(assets / f"cli-progress.{extension}", dpi=130,
                    metadata={"Date": None} if extension == "svg" else None)
    plt.close(fig)


def reproduce_block(report):
    runs = [run for workload in report["workloads"] for runs in workload["runs"].values()
            for run in runs]
    seconds = sum(run["seconds"] for run in runs)
    return (
        "```sh\n"
        f"just cli-progress        # runs the study (its {len(runs)} timed runs took {seconds:.0f} s "
        "here), renders this page, verifies it\n"
        "```"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "cli_progress"
    report = json.loads((layer / "reports" / "cli_progress.json").read_text())
    blocks = {"summary": summary_block(report), "workloads": workloads_block(report),
              "reproduce": reproduce_block(report)}
    path = readme_path(layer, "full")
    before = path.read_text()
    splice_readme_blocks(layer, "full", blocks, TITLE, "cli-progress")
    if args.check:
        after = path.read_text()
        path.write_bytes(before.encode())
        if after != before:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_cli_progress.py")
        return
    figure(report, layer / "assets")


if __name__ == "__main__":
    main()
