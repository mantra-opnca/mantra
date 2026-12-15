#!/usr/bin/env python3
"""Render `validation/generic_ode_leaf_cost/README.md` from its report (issue #411), and fail where a
stage changed a result: every stage must write the same bytes on each workload, since #411 changes
what a right-hand-side call costs and never what it computes. `--check` writes nothing and fails
when the page is out of date.

    python3 validation/scripts/render_generic_ode_leaf_cost.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "A generic_ode sensitivity solve's per-call leaf bookkeeping (issue #411)"
RECIPE = "generic-ode-leaf-cost"
WORKLOADS = {"fujita": "Fujita local fit", "tier6": "Tier-6 Laplace fit"}


def fail(message):
    raise SystemExit(f"validation/generic_ode_leaf_cost: {message}")


def gate(report):
    for workload in WORKLOADS:
        bits = {s["label"]: s["workloads"][workload]["bits"] for s in report["stages"]}
        if len(set(bits.values())) != 1:
            fail(f"{workload}: the stages' output bytes differ: {bits}")
    # The page says the Fujita fit's median time falls by at least a quarter.
    first, last = (report["stages"][i]["workloads"]["fujita"]["median_seconds"] for i in (0, -1))
    if last > 0.75 * first:
        fail(f"the Fujita fit's median went from {first} s to {last} s, less than the quarter the page states")


def provenance(report):
    return (f"Run at `{(report.get('head') or 'unknown')[:8]}`"
            + (" on a modified tree" if report.get("working_tree_dirty") else "")
            + f", every stage on {report['threads']} thread in one sitting, {report['repeats']} runs of "
            f"each workload per stage, interleaved.")


def cost_block(report):
    base = report["stages"][0]["workloads"]
    rows = []
    for stage in report["stages"]:
        cells = [stage["label"], f"`{stage['revision'][:8]}`", stage["change"]]
        for workload in WORKLOADS:
            w = stage["workloads"][workload]
            cells += [f"{w['median_seconds']:.2f}", f"{min(w['seconds']):.2f}",
                      f"{base[workload]['median_seconds'] / w['median_seconds']:.2f}x"]
        rows.append(cells)
    head = ["stage", "commit", "change"]
    for name in WORKLOADS.values():
        head += [f"{name}: median s", "fastest s", "speed-up (median)"]
    return table(head, ["---", "---", "---"] + ["---:"] * (len(head) - 3), rows)


def bits_block(report):
    first = report["stages"][0]["workloads"]
    return (f"Every stage writes the same bytes: sha256 `{first['fujita']['bits'][:16]}` on the Fujita fit "
            f"and `{first['tier6']['bits'][:16]}` on the tier-6 fit, which this page's renderer checks for "
            f"each stage.")


def reading_block(report):
    first, last = report["stages"][0]["workloads"], report["stages"][-1]["workloads"]
    return (f"The Fujita fit's {report['fujita_iterations']} iterations take "
            f"{first['fujita']['median_seconds']:.2f} s before and {last['fujita']['median_seconds']:.2f} s after "
            f"({first['fujita']['median_seconds'] / last['fujita']['median_seconds']:.2f}x); the tier-6 Laplace "
            f"fit's {report['tier6_iterations']} take {first['tier6']['median_seconds']:.2f} s and "
            f"{last['tier6']['median_seconds']:.2f} s "
            f"({first['tier6']['median_seconds'] / last['tier6']['median_seconds']:.2f}x).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/generic_ode_leaf_cost"
    report = json.loads((layer / "reports" / "generic_ode_leaf_cost.json").read_text())
    gate(report)
    blocks = {"provenance": provenance(report), "cost": cost_block(report), "bits": bits_block(report),
              "reading": reading_block(report)}
    if args.check:
        evidence_tier.check_readme_blocks(layer, "full", blocks, TITLE, RECIPE,
                                          "render_generic_ode_leaf_cost.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE))


if __name__ == "__main__":
    main()
