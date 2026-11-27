#!/usr/bin/env python3
"""The general first-order evaluation path's cost, stage by stage (issue #341).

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
    example = f"crates/mantra-fit/examples/{EXAMPLE}.rs"
    (tree / example).write_bytes((root / example).read_bytes())
    if stage.get("patch"):
        # A parked experiment: the stage's commit with the patch applied and its inline capacity set.
        sh(["git", "apply", str(root / LAYER / stage["patch"])], tree)
        if "inline" in stage:
            path = tree / "crates/mantra-model/src/derivatives.rs"
            text = re.sub(r"pub const INLINE: usize = \d+;", f"pub const INLINE: usize = {stage['inline']};",
                          path.read_text())
            path.write_bytes(text.encode())
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / TARGET))
    sh(["cargo", "build", "-q", "--release", "-p", "mantra-fit", "--example", EXAMPLE], tree, env=env)
    binary = root / TARGET / "release" / "examples" / EXAMPLE
    return json.loads(sh([str(binary), str(root)], root, capture=True))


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
    stages = report["stages"]
    labels = [s["label"] for s in stages]
    panels = [
        ("sbc", "microseconds_per_gradient", "µs per gradient", "Calibration posterior (8 subjects)"),
        ("sbc", "allocations_per_gradient", "allocations per gradient", "Calibration posterior (8 subjects)"),
        ("large_scale", "microseconds_per_subject", "µs per subject", "Large-scale cohort (300 subjects)"),
        ("large_scale", "allocations_per_subject", "allocations per subject", "Large-scale cohort (300 subjects)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (workload, field, unit, title) in zip(axes.flat, panels):
        values = [s["result"][workload][field] for s in stages]
        landed = style.SERIES[0 if "micro" in field else 1]
        colors = [style.TEXT_MUTED if s.get("patch") else landed for s in stages]
        bars = ax.bar(range(len(values)), values, color=colors)
        for bar, value in zip(bars, values):
            text = f"{value:.1f}" if "micro" in field else f"{value:,.0f}"
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=9)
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
                        Line2D([], [], color=style.PINK, linestyle="--",
                               label=f"Stan 2.36, wall time per gradient ({stan:.1f} µs)")],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("The first-order evaluation path's cost by stage (issue #341), one thread", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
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
    report = {"schema": "mantra.first-order-cost/v1alpha1", "issue": 341, "threads": 1,
              "stan": stan_reference(root), "stages": stages}
    evidence_provenance.stamp(report, root)
    out.write_bytes((json.dumps(report, indent=1) + "\n").encode())
    figure(report, layer / "assets")
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
