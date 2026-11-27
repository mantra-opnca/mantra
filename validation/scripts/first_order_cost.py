#!/usr/bin/env python3
"""The general first-order evaluation path's cost, stage by stage (issues #341 and #362).

    uv run python3 validation/scripts/first_order_cost.py [ROOT] fixtures
    uv run python3 validation/scripts/first_order_cost.py [ROOT] run [--redraw]

`fixtures` writes `validation/first_order_cost/fixtures/sbc.{events,prior}.json`: replicate 0 of
`posterior_sbc.py`'s generator (eight subjects, six records each) and the calibration study's prior
in its `mode` convention, so the sampler's evaluation is timed on the posterior #341 profiled.

`run` measures every stage listed in `validation/first_order_cost/stages.json` (a label and the
commit that landed it) in one sitting on this machine: each commit is checked out in a worktree
under `target/`, this tree's `first_order_gradient_cost` example is copied into it (one instrument
for every stage; it reads only interfaces the baseline already had), built there in release with a
shared target directory, and run against this tree's fixtures (an old commit has none). The
example reports microseconds and heap allocations per gradient on the calibration posterior and per
subject on the large-scale cohort, and a hash of every output's bits; every stage must give the
same bits, since #341 changes the cost of the path and never its results. Writes
`reports/first_order_cost.json` and `assets/first_order_cost.{png,svg}`; the README is rendered by
`render_first_order_cost.py`.

A stage may instead be a parked experiment: a commit, a patch under the layer (`patch`) applied on
top of it, and the inline capacity of the patch's derivative storage (`inline`), so a negative
result is measured beside the stages that landed, by the same instrument.

A stage that has the first-order lane passes (issue #362) lists its lane counts (`lanes`): this
tree's `first_order_lane_cost` example is built there too and times both workloads with the engine
passes in lanes at each count, and every lane row must give the stage's bits.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

LAYER = "validation/first_order_cost"
EXAMPLE = "first_order_gradient_cost"
LANE_EXAMPLE = "first_order_lane_cost"
SUPPORT = "crates/mantra-fit/examples/support/first_order_cost.rs"
WORKTREE = "target/first-order-cost-worktree"
TARGET = "target/first-order-cost-target"


def sh(command, cwd, capture=False, env=None):
    result = subprocess.run(command, cwd=cwd, check=True, text=True, env=env,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def fixtures(root):
    import posterior_sbc as sbc

    out = root / LAYER / "fixtures"
    out.mkdir(parents=True, exist_ok=True)
    g = sbc.generate(0)
    (out / "sbc.events.json").write_bytes((json.dumps(sbc.events(g["y"]), indent=1) + "\n").encode())
    (out / "sbc.prior.json").write_bytes((json.dumps(sbc.prior("mode"), indent=1) + "\n").encode())
    print(f"wrote {out.relative_to(root)}/sbc.events.json and sbc.prior.json")


def worktree(root, revision):
    path = root / WORKTREE
    if path.exists():
        sh(["git", "checkout", "-q", "-f", "--detach", revision], path)
        # What a previous stage's patch added (an untracked file) goes too.
        sh(["git", "clean", "-fdq"], path)
    else:
        sh(["git", "worktree", "add", "-q", "--detach", str(path), revision], root)
    return path


def measure(root, stage):
    import os

    tree = worktree(root, stage["revision"])
    (tree / SUPPORT).parent.mkdir(parents=True, exist_ok=True)
    examples = [EXAMPLE] + ([LANE_EXAMPLE] if stage.get("lanes") else [])
    for path in [SUPPORT] + [f"crates/mantra-fit/examples/{name}.rs" for name in examples]:
        (tree / path).write_bytes((root / path).read_bytes())
    if stage.get("patch"):
        # A parked experiment: the stage's commit with the patch applied and its inline capacity set.
        sh(["git", "apply", str(root / LAYER / stage["patch"])], tree)
        if "inline" in stage:
            path = tree / "crates/mantra-model/src/derivatives.rs"
            text = re.sub(r"pub const INLINE: usize = \d+;", f"pub const INLINE: usize = {stage['inline']};",
                          path.read_text())
            path.write_bytes(text.encode())
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / TARGET))
    built = [arg for name in examples for arg in ("--example", name)]
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-fit", *built], tree, env=env)

    def run(name):
        return json.loads(sh([str(root / TARGET / "release" / "examples" / name), str(root)], root, capture=True))

    result = run(EXAMPLE)
    if stage.get("lanes"):
        result["lanes"] = run(LANE_EXAMPLE)
    return result


def rows(report):
    """Every measured row in order: each stage per subject, and each lane count of a stage that has
    lanes after it. `kind` is `landed`, `parked` or `lanes`; `sbc` and `large_scale` hold the
    fields the page and the figure read."""
    out = []
    for s in report["stages"]:
        out.append({"label": s["label"], "kind": "parked" if s.get("patch") else "landed",
                    "sbc": s["result"]["sbc"], "large_scale": s["result"]["large_scale"]})
        lanes = s["result"].get("lanes")
        if lanes:
            for a, b in zip(lanes["sbc"]["lanes"], lanes["large_scale"]["lanes"]):
                out.append({"label": f"{s['label']}, {a['lanes']} lanes", "kind": "lanes", "sbc": a,
                            "large_scale": b, "lanes": a["lanes"]})
    return out


def stan_reference(root):
    """Stan's median wall time per gradient over the Stan comparison's datasets (whole CmdStan
    runs, warm-up and output included, so an upper bound on its evaluation's cost)."""
    import statistics

    path = "validation/posterior_stan/reports/stan.json"
    stan = json.loads((root / path).read_text())
    per = [d["arms"]["stan_nuts"]["seconds"] / d["arms"]["stan_nuts"]["gradients"] for d in stan["datasets"]]
    return {"report": path, "head": stan.get("head"), "datasets": len(per),
            "microseconds_per_gradient": statistics.median(per) * 1e6}


def figure(report, assets):
    import matplotlib.pyplot as plt

    import dashboard_style as style

    style.use()
    measured = rows(report)
    labels = [r["label"] for r in measured]
    panels = [
        ("sbc", "microseconds_per_gradient", "µs per gradient", "Calibration posterior (8 subjects)"),
        ("sbc", "allocations_per_gradient", "allocations per gradient", "Calibration posterior (8 subjects)"),
        ("large_scale", "microseconds_per_subject", "µs per subject", "Large-scale cohort (300 subjects)"),
        ("large_scale", "allocations_per_subject", "allocations per subject", "Large-scale cohort (300 subjects)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (workload, field, unit, title) in zip(axes.flat, panels):
        values = [r[workload][field] for r in measured]
        landed = style.SERIES[0 if "micro" in field else 1]
        palette = {"landed": landed, "parked": style.TEXT_MUTED, "lanes": style.SERIES[2]}
        colors = [palette[r["kind"]] for r in measured]
        bars = ax.bar(range(len(values)), values, color=colors)
        for bar, value in zip(bars, values):
            # Allocations past a thousand in thousands, so neighbouring labels do not run together.
            text = (f"{value:.1f}" if "micro" in field
                    else f"{value / 1000:.2f}k" if value >= 1000 else f"{value:.0f}")
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=9)
        ax.set_ylabel(unit)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(values) * 1.15)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    stan = report["stan"]["microseconds_per_gradient"]
    axes[0, 0].axhline(stan, color=style.PINK, linestyle="--", linewidth=1.2)
    fig.legend(handles=[Patch(color=style.SERIES[0], label="landed stage, time"),
                        Patch(color=style.SERIES[1], label="landed stage, allocations"),
                        Patch(color=style.TEXT_MUTED, label="parked experiment (a patch on its stage)"),
                        Patch(color=style.SERIES[2], label="engine passes in lanes (time and allocations)"),
                        Line2D([], [], color=style.PINK, linestyle="--",
                               label=f"Stan 2.36, wall time per gradient ({stan:.1f} µs)")],
               loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("The first-order evaluation path's cost by stage (issues #341 and #362), one thread",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(assets / f"first_order_cost.{ext}", dpi=150 if ext == "png" else None,
                    metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("action", choices=["fixtures", "run"])
    parser.add_argument("--redraw", action="store_true", help="redraw the figure from the report, running nothing")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / LAYER
    if args.action == "fixtures":
        fixtures(root)
        return
    (layer / "reports").mkdir(parents=True, exist_ok=True)
    (layer / "assets").mkdir(parents=True, exist_ok=True)
    out = layer / "reports" / "first_order_cost.json"
    if args.redraw:
        figure(json.loads(out.read_text()), layer / "assets")
        return
    plan = json.loads((layer / "stages.json").read_text())
    stages = []
    for stage in plan["stages"]:
        print(f"{stage['label']}: {stage['revision'][:10]}", file=sys.stderr)
        stages.append({**stage, "result": measure(root, stage)})
    report = {"schema": "mantra.first-order-cost/v1alpha1", "issues": [341, 362], "threads": 1,
              "stan": stan_reference(root), "stages": stages}
    evidence_provenance.stamp(report, root)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(report, layer / "assets")
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
