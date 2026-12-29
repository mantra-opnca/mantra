#!/usr/bin/env python3
"""Render validation/remote_execution/README.md from reports/remote_slurm.json (issue #189, Stage 4).

    python3 validation/scripts/render_remote_execution.py [ROOT] [--check]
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
    path = root / "validation/remote_execution/reports/remote_slurm.json"
    if not path.exists():
        runs = "Not run yet: `just on-demand remote-slurm` writes [`reports/remote_slurm.json`](reports/remote_slurm.json)."
        faults = runs
    else:
        report = json.loads(path.read_text())
        # A cached image has no build time worth stating, so a report that names its engine says that.
        engine = report.get("engine")
        site = (f"the site a `{engine['platform']}` container on {engine['on']}" if engine
                else f"the site's image built in {report['build_seconds']:.0f} s")
        stamp = (
            f"Revision `{(report.get('head') or 'unknown')[:12]}`"
            f"{' (working tree dirty)' if report.get('working_tree_dirty') else ''}; {site}. Rendered from "
            "[`reports/remote_slurm.json`](reports/remote_slurm.json) by "
            "`validation/scripts/render_remote_execution.py`.\n\n"
        )
        rows = [
            [
                run["profile"],
                run["site_check"],
                run["submission"] + (f" (id {run['manager_job_id']})" if run.get("manager_job_id") else ""),
                ", ".join(o.replace("|", "/") for o in run["observations"]),
                run["state"],
                "yes" if run["identical_to_the_direct_run_at_the_site"] else "no",
                f"{run['max_relative_difference_to_this_machine']:.1e}",
            ]
            for run in report["runs"]
        ]
        runs = stamp + table(
            ["Profile", "Site check", "Submission", "Observations (state:raw)", "Job", "Estimates identical to the site's direct run", "Largest relative difference to this machine's run"],
            ["---", "---", "---", "---", "---", "---", "---:"],
            rows,
        )
        chosen = [
            [run["profile"], ", ".join(f"{k} {v}" for k, v in run["resources"].items()),
             ", ".join(run.get("slurm_says") or [])]
            for run in report["runs"] if run.get("resources")
        ]
        if chosen:
            runs += "\n\n" + table(
                ["Profile", "Resources its function chose", "What Slurm says of the job"],
                ["---", "---", "---"], chosen)
        faults = table(
            ["Fault", "Outcome", "What was said"],
            ["---", "---", "---"],
            [[f["fault"], f["outcome"], f["said"].replace("|", "/")] for f in report["faults"]],
        )
    render(
        root / "validation/remote_execution/README.md",
        {"runs": runs, "faults": faults},
        args.check,
        "python3 validation/scripts/render_remote_execution.py .",
    )


if __name__ == "__main__":
    main()
