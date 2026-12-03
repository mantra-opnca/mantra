#!/usr/bin/env python3
"""Render the segmented IOV scaling sections (issue #293) into three pages, from
`validation/parallel/reports/segmented_iov_scaling.json` and its `_memory` companion
(`crates/mantra-fit/examples/segmented_iov_scaling.rs`):

- `validation/parallel/README.md`: the closure's thread sweep, its Amdahl fit, the fit at one and
  at every thread, and the peak heap (block `segmented-iov`);
- `validation/large_scale/README.md`: the cohort and the fit's recovery (block `segmented-iov`);
- `validation/optimizer_scaling/README.md`: the cost by the number of segmentations (block
  `segmented-iov-cost`).

`--check` writes nothing and fails where a page differs from what the reports render.

    python3 validation/scripts/render_segmented_iov_scaling.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import table  # noqa: E402

REPORTS = "validation/parallel/reports"


def amdahl(sweep):
    """`T(n) = serial + parallel / n` by least squares over the median times."""
    xs = [1.0 / row["threads"] for row in sweep]
    ys = [row["median_s"] for row in sweep]
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    parallel = (sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
                / sum((x - x_mean) ** 2 for x in xs))
    serial = y_mean - parallel * x_mean
    return serial, parallel


def mib(value):
    return f"{value / 2 ** 20:.2f} MiB"


def parallel_block(report, memory):
    sweep = report["closure_sweep"]
    one = sweep[0]["median_s"]
    rows = [[row["threads"], f"{row['median_s']:.3f}", f"{one / row['median_s']:.2f}x",
             f"{100 * one / row['median_s'] / row['threads']:.1f}%",
             f"{row['max_abs_difference_from_one_thread']:.1e}"] for row in sweep]
    serial, parallel = amdahl(sweep)
    fits = report["fits"]
    lines = [
        table(["Threads", "Median closure (s)", "Speed-up", "Efficiency",
               "Largest difference from one thread"],
              ["---:", "---:", "---:", "---:", "---:"], rows),
        "",
        f"- **Amdahl fit.** Serial time {serial:.3f} s, parallel fraction "
        f"{parallel / (serial + parallel):.4f}.",
        f"- **The fit.** {fits[0]['seconds']:.1f} s on one thread, {fits[1]['seconds']:.1f} s on "
        f"{fits[1]['threads']} ({fits[0]['seconds'] / fits[1]['seconds']:.2f}x), "
        f"{fits[0]['iterations']} iterations; the two results are "
        f"{'bitwise identical' if report['fit_bitwise_identical'] else 'NOT identical'}.",
    ]
    if memory is not None:
        lines.append(f"- **Peak live Rust heap, one thread.** {mib(memory['closure']['peak_incremental_bytes'])} "
                     f"for one closure, {mib(memory['fit']['peak_incremental_bytes'])} for the fit.")
    return "\n".join(lines)


def large_scale_block(report):
    cohort = report["cohort"]
    truth = report["truth"]
    fit = report["fits"][-1]
    estimates = fit["estimates"]
    rows = []
    for key, label in [("CL", "CL"), ("V", "V"), ("SIGMA_ADD", "sigma"), ("omega2", "omega^2"),
                       ("pi2", "pi^2")]:
        rows.append([label, f"{truth[key]:g}", f"{estimates[key]:.4g}",
                     f"{100 * (estimates[key] - truth[key]) / truth[key]:+.1f}%"])
    counts = cohort["true_counts"]
    return "\n".join([
        f"{cohort['subjects']} subjects, {cohort['records']} records, {cohort['segmentations']} "
        f"admissible segmentations; true counts K = 0, 1, 2 in {counts[0]}, {counts[1]} and "
        f"{counts[2]} subjects. The fit {'converged' if fit['converged'] else 'did NOT converge'} "
        f"in {fit['iterations']} iterations at objective {fit['objective']:.3f}, against "
        f"{report['objective_at_truth']:.3f} at the truth.",
        "",
        table(["Parameter", "Truth", "Estimate", "Relative error"],
              ["---", "---:", "---:", "---:"], rows),
    ])


def cost_block(report):
    rows = [[row["candidates"].replace("_", " "), row["max_breakpoints"], row["segmentations"],
             f"{row['closure_s']:.2f}", f"{row['per_segmentation_ms']:.3f}"]
            for row in report["cost_by_segmentations"]]
    return table(["Candidates", "Kmax", "Segmentations", "Closure (s)",
                  "Per segmentation (ms)"], ["---", "---:", "---:", "---:", "---:"], rows)


def replace_block(text, name, body):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text or end not in text:
        raise SystemExit(f"no {name} block")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    report_file = root / REPORTS / "segmented_iov_scaling.json"
    memory_path = root / REPORTS / "segmented_iov_scaling_memory.json"
    memory = json.loads(memory_path.read_text()) if memory_path.exists() else None
    if report_file.exists():
        report = json.loads(report_file.read_text())
        bodies = [parallel_block(report, memory), large_scale_block(report), cost_block(report)]
    else:
        bodies = ["Not yet run at this revision: `just segmented-iov-scaling` writes it."] * 3
    pages = list(zip(["validation/parallel/README.md", "validation/large_scale/README.md",
                      "validation/optimizer_scaling/README.md"],
                     ["segmented-iov", "segmented-iov", "segmented-iov-cost"], bodies))
    stale = []
    for page, name, body in pages:
        path = root / page
        text = path.read_text()
        rendered = replace_block(text, name, body)
        if args.check:
            if rendered != text:
                stale.append(page)
        elif rendered != text:
            path.write_bytes(rendered.encode())
            print(f"wrote {path}")
    if stale:
        raise SystemExit(f"stale segmented IOV scaling blocks: {', '.join(stale)}")


if __name__ == "__main__":
    main()
