#!/usr/bin/env python3
"""Render `validation/saem_time/README.md`'s tables and figure from `reports/saem_time.json` (issue
#462). `--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_saem_time.py [ROOT] [--check] [--mode smoke|full]
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import asset_path, report_path  # noqa: E402
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_saem_time.py"
TOOLS = {"nlmixr2": "nlmixr2", "before": "MANTRA before", "after": "MANTRA after"}


def seconds(report, tool, schedule, key="seconds"):
    return [f[key] for f in report["fits"] if f["tool"] == tool and f["schedule"] == schedule]


def schedules(report):
    return sorted({tuple(f["schedule"]) for f in report["fits"]})


def spread(values):
    return f"{statistics.median(values):.1f} ({min(values):.1f} to {max(values):.1f})"


def times_block(report):
    startup = statistics.median(report["startup"])
    rows = []
    for schedule in map(list, schedules(report)):
        median = {t: statistics.median(seconds(report, t, schedule)) for t in TOOLS}
        rows.append([f"{schedule[0]}+{schedule[1]}", *(spread(seconds(report, t, schedule)) for t in TOOLS),
                     f"{median['before'] / median['nlmixr2']:.2f}",
                     f"{median['after'] / median['nlmixr2']:.2f}",
                     f"{median['after'] / (median['nlmixr2'] - startup):.2f}"])
    return (table(["schedule", *(f"{n} (s)" for n in TOOLS.values()), "ratio before", "ratio after",
                   "ratio after, nlmixr2's start-up taken out"], [":---"] + ["---:"] * 6, rows)
            + f"\n\nnlmixr2's start-up, a fit of one burn-in and one averaging iteration, took "
              f"{spread(report['startup'])} s.")


def threads_block(report):
    counts = sorted({r["threads"] for r in report["scaling"]})
    at = {(r["tool"], r["threads"]): r["seconds"] for r in report["scaling"]}
    return table(["threads", *(f"{n} (s)" for n in TOOLS.values())], ["---:"] * 4,
                 [[n, *(f"{at[t, n]:.1f}" for t in TOOLS)] for n in counts])


def phase_rows(report):
    """[(phase, {arm: processor seconds an iteration})], from the longest schedule's fits."""
    schedule = list(schedules(report)[-1])
    per = {a: statistics.median(seconds(report, a, schedule, "processor_seconds")) / sum(schedule)
           for a in ("before", "after")}
    return [(p, {a: report["profiles"][a][p] * per[a] for a in per})
            for p in report["profiles"]["before"] if p != "samples"]


def phases_block(report):
    rows = phase_rows(report)
    total = {a: sum(r[a] for _, r in rows) for a in ("before", "after")}
    body = [[p, *(f"{r[a]:.3f}" for a in total), *(f"{r[a] / total[a]:.0%}" for a in total)]
            for p, r in rows]
    body.append(["**all**", *(f"**{total[a]:.3f}**" for a in total), "", ""])
    return table(["phase", "before (s an iteration)", "after (s an iteration)", "share before",
                  "share after"], [":---"] + ["---:"] * 4, body)


def residual_block(report):
    rows = []
    for r in report["residual"]:
        show = lambda pair: f"{pair[0]:.3f}, {pair[1]:.4f}"
        rows.append([r["split"], TOOLS[r["tool"]].split()[0], f"{r['schedule'][0]}+{r['schedule'][1]}",
                     r["seed"], show(r["end_of_burn_in"]) if "end_of_burn_in" in r else "not reported",
                     show(r["final"])])
    return table(["split", "tool", "schedule", "seed", "additive, proportional SD at the end of burn-in",
                  "at the end"], ["---:", ":---", ":---", "---:", "---:", "---:"], rows)


def figure(report, path):
    import dashboard_style as style
    import matplotlib.pyplot as plt

    style.use()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    colour = dict(zip(TOOLS, (style.ORANGE, style.TEXT_MUTED, style.TEAL), strict=True))

    ax = axes[0]
    names = [f"{b}+{a}" for b, a in schedules(report)]
    for k, (tool, name) in enumerate(TOOLS.items()):
        values = [seconds(report, tool, list(s)) for s in schedules(report)]
        at = [i + (k - 1) * 0.26 for i in range(len(names))]
        ax.bar(at, [statistics.median(v) for v in values], 0.24, color=colour[tool], label=name)
        for x, v in zip(at, values, strict=True):
            ax.plot([x] * len(v), v, "o", ms=4, mfc=style.BG_DARK, mec=style.TEXT_LIGHT, mew=1)
            ax.annotate(f"{statistics.median(v):.0f}", (x, max(v)), (0, 5), ha="center",
                        textcoords="offset points", fontsize=10)
    ax.set_xticks(range(len(names)), names)
    ax.set(title=f"Whole fit at {report['threads']} threads", ylabel="seconds",
           xlabel="burn-in + averaging iterations")
    ax.plot([], [], "o", ms=4, mfc=style.BG_DARK, mec=style.TEXT_LIGHT, label="one repeat")
    ax.set_ylim(0, 1.3 * max(max(seconds(report, t, list(s))) for t in TOOLS for s in schedules(report)))
    ax.legend(loc="upper left", fontsize=9, ncols=2)

    ax = axes[1]
    bottom = {"before": 0.0, "after": 0.0}
    colours = [style.TEAL, style.BLUE, style.PURPLE, style.PINK, "#64748b", "#334155"]
    for (phase, value), c in zip(phase_rows(report), colours, strict=True):
        ax.bar(["before", "after"], [value["before"], value["after"]], 0.55,
               bottom=[bottom["before"], bottom["after"]], color=c, label=phase)
        for arm in bottom:
            bottom[arm] += value[arm]
    ax.set(title="Processor time of one iteration", ylabel="seconds")
    ax.set_ylim(0, max(bottom.values()) * 1.75)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper center", fontsize=9)

    ax = axes[2]
    counts = sorted({r["threads"] for r in report["scaling"]})
    for tool, name in TOOLS.items():
        ax.plot(counts, [next(r["seconds"] for r in report["scaling"]
                              if r["tool"] == tool and r["threads"] == n) for n in counts],
                "-o", color=colour[tool], label=name)
    schedule = report["scaling"][0]["schedule"]
    ax.set_xticks(counts)
    ax.set_ylim(0)
    ax.set(title=f"The same three by threads, {schedule[0]}+{schedule[1]} iterations", xlabel="threads",
           ylabel="seconds")
    for ax in axes:
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


BLOCKS = {"times": times_block, "threads": threads_block, "phases": phases_block,
          "residual": residual_block}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", default="full", choices=("smoke", "full"))
    args = parser.parse_args()
    study = args.root / "validation/saem_time"
    report = json.loads(report_path(study / "reports", "saem_time", args.mode).read_text())
    if args.mode == "smoke":
        figure(report, asset_path(study / "assets", "saem_time", "png", "smoke"))
        print("\n\n".join(block(report) for block in BLOCKS.values()))
        return
    if not args.check:
        figure(report, asset_path(study / "assets", "saem_time", "png", "full"))
    render(study / "README.md", {k: b(report) for k, b in BLOCKS.items()}, args.check, COMMAND)


if __name__ == "__main__":
    main()
