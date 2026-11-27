#!/usr/bin/env python3
"""Render `validation/first_order_cost/README.md` from its report (issues #341 and #362), and fail
where a stage or a lane count changed a result: every stage, and every lane row of a stage with
lanes, must give the same output bits on both workloads, since both issues change the cost of the
first-order path and never what it computes. `--check` writes nothing and fails when the page is
out of date.

    python3 validation/scripts/render_first_order_cost.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from first_order_cost import rows  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "The general first-order evaluation path's cost (issues #341 and #362)"
RECIPE = "first-order-cost"
WORKLOADS = ("sbc", "large_scale")


def fail(message):
    raise SystemExit(f"validation/first_order_cost: {message}")


def gate(report):
    for workload in WORKLOADS:
        bits = {r["label"]: r[workload]["bits"] for r in rows(report)}
        if len(set(bits.values())) != 1:
            fail(f"{workload}: the stages' output bits differ: {bits}")


def provenance(report):
    stan = report["stan"]
    return (f"Run at `{(report.get('head') or 'unknown')[:8]}`"
            + (" on a modified tree" if report.get("working_tree_dirty") else "")
            + f", every stage on {report['threads']} thread in one sitting. Stan's reference is "
            f"`{stan['report']}` (run at `{(stan['head'] or 'unknown')[:8]}`).")


def stages_block(report):
    rows = []
    for s in report["stages"]:
        commit = f"`{s['revision'][:8]}`" + (f" with [`{s['patch']}`]({s['patch']})" if s.get("patch") else "")
        rows.append([s["label"], commit, s["change"]])
    return table(["stage", "commit", "change"], ["---", "---", "---"], rows)


def cost_block(report):
    base = report["stages"][0]["result"]
    stan = report["stan"]["microseconds_per_gradient"]
    out = []
    for r in rows(report):
        a, b = r["sbc"], r["large_scale"]
        out.append([
            r["label"],
            f"{a['microseconds_per_gradient']:.1f}",
            f"{base['sbc']['microseconds_per_gradient'] / a['microseconds_per_gradient']:.2f}x",
            f"{a['microseconds_per_gradient'] / stan:.2f}",
            f"{a['allocations_per_gradient']:,.0f}",
            f"{b['microseconds_per_subject']:.1f}",
            f"{base['large_scale']['microseconds_per_subject'] / b['microseconds_per_subject']:.2f}x",
            f"{b['allocations_per_subject']:,.0f}",
        ])
    head = ["stage", "posterior: µs per gradient", "speed-up", "against Stan's wall per gradient",
            "allocations per gradient", "cohort: µs per subject", "speed-up", "allocations per subject"]
    return table(head, ["---"] + ["---:"] * (len(head) - 1), out)


def bits_block(report):
    first = report["stages"][0]["result"]
    return (f"Every stage gives the same output bits: `{first['sbc']['bits']}` on the calibration posterior "
            f"(the potential and its {first['sbc']['dimension']}-coordinate gradient) and "
            f"`{first['large_scale']['bits']}` on the cohort (each subject's observation term and joint "
            f"gradient), a hash of every number's bits that this page's renderer checks for each stage "
            f"and each lane count.")


def reading_block(report):
    stages = {s["label"]: s["result"] for s in report["stages"]}
    landed = [s for s in report["stages"] if not s.get("patch")]
    first, last = landed[0]["result"], landed[-1]["result"]
    parked = [s for s in report["stages"] if s.get("patch")]
    stan = report["stan"]["microseconds_per_gradient"]

    def faster(s):
        base = stages[next(x["label"] for x in landed if x["revision"] == s["revision"])]
        return (s["result"]["sbc"]["microseconds_per_gradient"] < base["sbc"]["microseconds_per_gradient"]
                and s["result"]["large_scale"]["microseconds_per_subject"]
                < base["large_scale"]["microseconds_per_subject"])

    kept = [s["label"] for s in parked if faster(s)]
    laned = [r for r in rows(report) if r["kind"] == "lanes"]
    lanes = ""
    if laned:
        best = min(laned, key=lambda r: r["large_scale"]["microseconds_per_subject"])
        sbc_best = min(laned, key=lambda r: r["sbc"]["microseconds_per_gradient"])
        lanes = (f" With the engine passes in lanes the cohort's pass is "
                 f"{best['large_scale']['microseconds_per_subject']:.1f} µs per subject at {best['lanes']} "
                 f"lanes ({last['large_scale']['microseconds_per_subject'] / best['large_scale']['microseconds_per_subject']:.2f}x "
                 f"the stage's own pass per subject), and the sampler's gradient "
                 f"{sbc_best['sbc']['microseconds_per_gradient']:.1f} µs at {sbc_best['lanes']} lanes.")
    return (f"The landed stages take the sampler's gradient from "
            f"{first['sbc']['microseconds_per_gradient']:.1f} to {last['sbc']['microseconds_per_gradient']:.1f} µs "
            f"({first['sbc']['microseconds_per_gradient'] / last['sbc']['microseconds_per_gradient']:.2f}x) and "
            f"{first['sbc']['allocations_per_gradient']:,.0f} to {last['sbc']['allocations_per_gradient']:,.0f} "
            f"allocations, {last['sbc']['microseconds_per_gradient'] / stan:.2f} times Stan's wall time per gradient "
            f"({stan:.1f} µs), and the cohort's first-order pass from "
            f"{first['large_scale']['microseconds_per_subject']:.1f} to "
            f"{last['large_scale']['microseconds_per_subject']:.1f} µs per subject. "
            + ("No parked experiment is faster than the stage it was applied to on both workloads."
               if not kept else "Faster than its stage on both workloads: " + ", ".join(kept) + ".")
            + lanes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/first_order_cost"
    report = json.loads((layer / "reports" / "first_order_cost.json").read_text())
    gate(report)
    blocks = {"provenance": provenance(report), "stages": stages_block(report), "cost": cost_block(report),
              "bits": bits_block(report), "reading": reading_block(report)}
    if args.check:
        evidence_tier.check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_first_order_cost.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE))


if __name__ == "__main__":
    main()
