#!/usr/bin/env python3
"""Draw the end-to-end project example's revisions and how each came to be (issue #274), from
`validation/project_example/reports/project_example.json`, into
`validation/project_example/assets/revision-graph.svg`.

A box is a revision, coloured by how its history was captured; an arrow points from what a
revision came from to the revision, styled by the relation. The warm start's arrow from a fit
attempt is the one edge whose source is not a revision.

    plot_project_example.py ROOT
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402

CAPTURE = {"recorded": style.TEAL, "asserted": style.BLUE, "unknown": style.ORANGE}
RELATION = {
    "transformed_from": ("-", style.TEXT_LIGHT),
    "composed_from": ("-", style.PURPLE),
    "initialized_from_base": ("-", style.BLUE),
    "initialized_from_attempt": ("--", style.PINK),
    "fit of": (":", style.TEXT_MUTED),
}


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    layer = root / "validation" / "project_example"
    report = json.loads((layer / "reports" / "project_example.json").read_text())
    revisions = {r["revision"]: r for r in report["revisions"]}

    depth = {}

    def depth_of(name):
        if name not in revisions:
            return -1
        if name not in depth:
            parents = [s["source"] for s in revisions[name]["sources"]]
            depth[name] = 1 + max([depth_of(p) for p in parents], default=-1)
        return depth[name]

    for name in revisions:
        depth_of(name)
    # The one attempt a revision came from sits one column after the revision it fitted.
    attempts = sorted({s["source"] for r in revisions.values() for s in r["sources"] if s["source"] not in revisions})
    attempt_revision = {a: next((row["revision"] for row in report["run_table"] if row["attempt"] == a), None) for a in attempts}
    for attempt in attempts:
        depth[attempt] = depth.get(attempt_revision[attempt], 0) + 1
    # Rows: roots in report order of their lines of work, descendants beside their first parent.
    columns = {}
    for name in sorted(depth, key=lambda n: (depth[n], n)):
        columns.setdefault(depth[name], []).append(name)
    lines = ["base", "pk-alternative", "pd-emax", "legacy-run5", "legacy-bundle-model"]
    rank = {}

    def row_key(name):
        if name in rank:
            return rank[name]
        if name in lines:
            rank[name] = lines.index(name) * 10.0
        elif name in revisions and revisions[name]["sources"]:
            parent = revisions[name]["sources"][0]["source"]
            rank[name] = row_key(parent) + 0.5 + sorted(columns[depth[name]]).index(name) * 0.01
        elif name in attempt_revision and attempt_revision[name]:
            rank[name] = row_key(attempt_revision[name]) - 0.6
        else:
            rank[name] = 100.0
        return rank[name]

    position = {}
    for column, names in columns.items():
        for index, name in enumerate(sorted(names, key=row_key)):
            position[name] = (column * 3.2, -index * 1.15)

    style.use()
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_axis_off()
    width, height = 2.5, 0.62
    for name, (x, y) in position.items():
        if name in revisions:
            colour = CAPTURE[revisions[name]["capture"]]
            label = f"{name}\n{revisions[name]['derivation']}"
            face = style.BG_CARD
        else:
            colour = style.PINK
            label = f"{name}\nfit attempt"
            face = style.BG_DARK
        ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                    boxstyle="round,pad=0.04,rounding_size=0.12", linewidth=1.6,
                                    edgecolor=colour, facecolor=face))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, color=style.TEXT_LIGHT)
    for name, revision in revisions.items():
        for source in revision["sources"]:
            if source["source"] not in position:
                continue
            (x0, y0), (x1, y1) = position[source["source"]], position[name]
            linestyle, colour = RELATION[source["relation"]]
            ax.add_patch(FancyArrowPatch((x0 + width / 2, y0), (x1 - width / 2, y1), arrowstyle="-|>",
                                         mutation_scale=11, linestyle=linestyle, color=colour, linewidth=1.3,
                                         connectionstyle="arc3,rad=0.0"))
    for attempt, revision in attempt_revision.items():
        if revision in position and attempt in position:
            (x0, y0), (x1, y1) = position[revision], position[attempt]
            linestyle, colour = RELATION["fit of"]
            ax.add_patch(FancyArrowPatch((x0 + width / 2, y0), (x1 - width / 2, y1), arrowstyle="-|>",
                                         mutation_scale=11, linestyle=linestyle, color=colour, linewidth=1.3))
    xs = [x for x, _ in position.values()]
    ys = [y for _, y in position.values()]
    ax.set_xlim(min(xs) - width, max(xs) + width)
    ax.set_ylim(min(ys) - 1.2, max(ys) + 0.8)
    handles = [Patch(facecolor=style.BG_CARD, edgecolor=c, label=f"capture: {k}") for k, c in CAPTURE.items() if k != "asserted"]
    handles += [Line2D([], [], color=c, linestyle=s, label=r.replace("_", " ")) for r, (s, c) in RELATION.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True, ncol=2)
    ax.set_title("Revisions of the synthetic project and the edges they were derived along", fontsize=11)
    out = layer / "assets" / "revision-graph.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    if len(sys.argv) > 2:
        fig.savefig(sys.argv[2], bbox_inches="tight", dpi=110)
    print(f"wrote {out.relative_to(root)}")


if __name__ == "__main__":
    main()
