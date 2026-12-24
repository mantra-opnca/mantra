#!/usr/bin/env python3
"""Render `validation/iwsp/README.md`'s tables and figures from `reports/tracks.json` (issue #447).
`--mode smoke` draws the smoke report's figures and writes no page. `--check` writes nothing and
fails when the page is out of date.

    python3 validation/scripts/render_iwsp.py [ROOT] [--mode smoke] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import iwsp_tracks as T  # noqa: E402
from evidence_tier import asset_path, report_path  # noqa: E402
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_iwsp.py"
ARMS = {"parent": "mechanistic parent", "simple": "simple equation", "trained": "trained network",
        "hand_written": "hand-written network", "enumerated": "best of a fixed list",
        "agent": "agent's network"}
AXES = {"A": "concentration (mg/L)", "B": "amount in the source (mg)",
        "H": "central amount (mg)", "C": "body weight (kg)"}
CURVES = {"A": ["response 1 (%)", "response 2 (%)"],
          "B": ["flux A to B (mg/h)", "flux B to A (mg/h)"],
          "H": [f"renal flux (mg/h), renal function {r}" for r in (30, 60, 90, 120)],
          "C": ["clearance (L/h)"]}


def name(cell):
    return f"{cell['track']}, {cell['truth']}"


def row_of(cell, arm):
    return next((r for r in cell["summary"] if r["arm"] == arm), None)


def number(value, digits=2):
    return "none" if value is None else f"{value:.{digits}f}"


def interval(row):
    if row["lower"] is None:
        return "none"
    return f"{row['gain']:.2f} [{row['lower']:.2f}, {row['upper']:.2f}]"


def gates(cell, audits):
    """Every gate of the protocol for one cell, each true, false or null where it was not read."""
    agent = row_of(cell, "agent")
    if agent is None:
        return {}
    chosen = cell["search"]["agent"]["selected"]
    limits = {"harm": agent["gain"] is not None and agent["gain"] > -0.1}
    if cell["truth"] != "known":
        return limits
    audit = audits.get(f"{cell['track']}-{cell['truth']}", {})
    return {
        "selected": chosen is not None,
        "gain": agent["lower"] is not None and agent["lower"] > 0.1,
        "coverage": agent["coverage"] is not None and 0.80 <= agent["coverage"] <= 0.97,
        "failures": agent["without_a_gain"] <= 1,
        "audit": None if "findings" not in audit else not audit["findings"],
        "rebuild": None if cell.get("rebuild_error") is None else cell["rebuild_error"] <= 0.05,
    }


def verdict(cells, audits):
    known = [gates(c, audits) for c in cells if c["truth"] == "known"]
    every = [g for c in cells for g in gates(c, audits).values()]
    if every and all(g is True for g in every):
        return "supported"
    return "partly_supported" if known and all(g.get("gain") for g in known) else "not_supported"


def tracks(report):
    return {t: [c for c in report["cells"] if c["track"] in cells]
            for t, cells in report["protocol"]["tracks"].items()}


def verdict_block(report, audits):
    words = {True: "pass", False: "**fail**", None: "not read"}
    rows = []
    for track, cells in tracks(report).items():
        for cell in cells:
            g = gates(cell, audits)
            rows.append([track, name(cell), cell["search"]["agent"]["selected"] or "the baseline",
                         ", ".join(f"{k}: {words[v]}" for k, v in g.items()),
                         f"`{verdict(cells, audits)}`" if cell is cells[0] else ""])
    return table(["track", "cell", "the agent's search chose", "gates", "track's verdict"],
                 [":---"] * 5, rows)


def gains_block(report):
    rows = [[name(c), *(interval(row_of(c, a)) + (
        f" ({row_of(c, a)['without_a_gain']} without)" if row_of(c, a)["without_a_gain"] else "")
        for a in ARMS if a != "parent")] for c in report["cells"]]
    return table(["cell", *(ARMS[a] for a in ARMS if a != "parent")], [":---"] + ["---:"] * 5, rows)


def shape_block(report):
    rows = [[name(c), ARMS[r["arm"]], number(r["coverage"]),
             *(number(r["curve_error"][w], 3) if r["curve_error"] else "none"
               for w in ("inside", "beyond")), f"{r['median_fit_seconds']:.2f}"]
            for c in report["cells"] for r in c["summary"]]
    return table(["cell", "arm", "coverage of the 90% interval", "curve error, training range",
                  "curve error, beyond it", "median fit (s)"], [":---"] * 2 + ["---:"] * 4, rows)


def search_block(report):
    rows = []
    for c in report["cells"]:
        for arm in ("agent", "enumerated"):
            s = c["search"][arm]
            counts = {}
            for a in s["attempts"]:
                counts[a["status"]] = counts.get(a["status"], 0) + 1
            rows.append([name(c), ARMS[arm], len(s["attempts"]),
                         ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(counts.items())),
                         number(max((a["gain"] for a in s["attempts"] if a["gain"] is not None),
                                    default=None)),
                         s["selected"] or "the baseline", number(s["hidden_gain"])])
    return table(["cell", "search", "trials", "outcomes", "best visible gain (nats)", "chose",
                  "hidden gain, read once (nats)"],
                 [":---", ":---", "---:", ":---", "---:", ":---", "---:"], rows)


def ablation_block(report):
    rows = [[name(c), r["arm"].replace("without_", "without layer.unit ").replace("_", "."),
             number(r["gain"]), "none" if r["curve_error"] is None else
             number(r["curve_error"]["inside"], 3)]
            for c in report["cells"] for r in c["ablation"] or []]
    return table(["cell", "network", "mean gain per subject over the parent (nats)",
                  "curve error, training range"], [":---", ":---", "---:", "---:"], rows)


def control_block(report):
    rows = [[name(c), c["fully_specified"]["status"].replace("_", " "),
             number(c["fully_specified"]["visible_gain"]),
             number(c["fully_specified"]["hidden_gain"])]
            for c in report["cells"] if c["fully_specified"]]
    return table(["cell", "status", "visible gain (nats)", "hidden gain (nats)"],
                 [":---", ":---", "---:", "---:"], rows)


# ---- figures ----------------------------------------------------------------------------------
def style():
    import dashboard_style as d
    d.use()
    return d, {"parent": d.TEXT_MUTED, "simple": d.PURPLE, "trained": d.BLUE,
               "hand_written": d.PINK, "enumerated": d.ORANGE, "agent": d.TEAL}


def save(fig, path):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def training_edge(cell):
    return {"A": (0.5, 16), "B": (1, 120), "H": (1, 120), "C": (45, 100)}[cell["track"]]


def functions(report, path):
    """Each cell's curves: the truth, the parent and the two searches' choices."""
    import matplotlib.pyplot as plt
    d, colour = style()
    cells = report["cells"]
    panels = [(c, k) for c in cells for k in range(len(CURVES[c["track"]]))]
    columns = 4
    fig, axes = plt.subplots(-(-len(panels) // columns), columns, figsize=(15, 3.1 * -(-len(panels) // columns)))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (cell, k) in zip(axes.flat, panels):
        x, truth = np.array(cell["grid"]), np.array(cell["true_curve"])[k]
        low, high = training_edge(cell)
        ax.axvspan(low, high, color=d.GRID_COLOR, zorder=0)
        for arm in ("parent", "enumerated", "agent"):
            row = row_of(cell, arm)
            if row is None or "curve" not in row:
                continue
            c = {key: np.array(v)[k] for key, v in row["curve"].items()}
            ax.fill_between(x, c["low"], c["high"], color=colour[arm], alpha=0.18, lw=0)
            ax.plot(x, c["median"], color=colour[arm], lw=1.8,
                    ls={"parent": ":", "enumerated": "--"}.get(arm, "-"))
        ax.plot(x, truth, color=d.TEXT_LIGHT, lw=1.1)
        top = max(truth.max(), 1e-9)
        ax.set_ylim(min(0, 1.3 * truth.min()), 1.8 * top)
        ax.set_title(f"{name(cell)}: {CURVES[cell['track']][k]}", fontsize=8.5, loc="left")
        ax.set_xlabel(AXES[cell["track"]], fontsize=8)
        ax.tick_params(labelsize=7.5)
    lines = [plt.Line2D([], [], color=d.TEXT_LIGHT, lw=1.1, label="truth")] + [
        plt.Line2D([], [], color=colour[a], lw=1.8, ls=s, label=ARMS[a])
        for a, s in [("parent", ":"), ("enumerated", "--"), ("agent", "-")]] + [
        plt.Rectangle((0, 0), 1, 1, color=d.GRID_COLOR, label="training range")]
    fig.legend(handles=lines, loc="upper center", ncols=5, fontsize=9.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    save(fig, path)


def gains(report, path):
    """The mean hidden gain per subject over the parent, by cell and arm."""
    import matplotlib.pyplot as plt
    d, colour = style()
    cells = report["cells"]
    arms = [a for a in ARMS if a != "parent"]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(cells) + 1.6))
    for i, cell in enumerate(cells):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=d.GRID_COLOR, alpha=0.6, zorder=0)
        for j, arm in enumerate(arms):
            row = row_of(cell, arm)
            if row is None or row["gain"] is None:
                continue
            y = i + (j - 2) * 0.16
            if row["lower"] is not None:
                ax.plot([row["lower"], row["upper"]], [y, y], color=colour[arm], lw=1.6)
            ax.plot(row["gain"], y, "o", color=colour[arm], ms=5)
    ax.axvline(0, color=d.TEXT_MUTED, lw=1)
    ax.set_xscale("symlog", linthresh=0.5)
    ticks = [-100, -10, -1, 0, 1, 10, 100]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(cells)), [name(c) for c in cells])
    ax.set_ylim(len(cells) - 0.5, -0.5)
    ax.set_xlabel("mean hidden gain per subject over the mechanistic parent (nats, symmetric log); "
                  "bars are 95% t intervals over fresh cohorts")
    ax.legend(handles=[plt.Line2D([], [], color=colour[a], marker="o", lw=1.6, label=ARMS[a])
                       for a in arms], loc="lower center", ncols=5, fontsize=9,
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, path)


def searches(report, path):
    """The best visible gain so far, trial by trial."""
    import matplotlib.pyplot as plt
    d, colour = style()
    cells = report["cells"]
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.6), sharex=True)
    for ax, cell in zip(axes.flat, cells):
        for arm in ("enumerated", "agent"):
            if arm not in cell["search"]:
                continue
            tried = cell["search"][arm]["attempts"]
            x = np.arange(1, len(tried) + 1)
            got = np.array([np.nan if a["gain"] is None else a["gain"] for a in tried])
            best = np.fmax.accumulate(np.fmax(got, 0.0))
            ax.step(x, best, where="post", color=colour[arm], lw=1.8)
            ax.plot(x, got, "o", color=colour[arm], ms=4.5)
            lost = np.isnan(got)
            ax.plot(x[lost], np.zeros(lost.sum()), "x", color=colour[arm], ms=7, mew=1.8)
        ax.axhline(report["protocol"]["selection"]["minimum_gain"], color=d.TEXT_MUTED, lw=1, ls=":")
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(name(cell), fontsize=9.5, loc="left")
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("trial")
    for ax in axes[:, 0]:
        ax.set_ylabel("visible gain (nats)")
    fig.legend(handles=[
        *(plt.Line2D([], [], color=colour[a], marker="o", lw=1.8, label=f"{ARMS[a]}: each trial, and the best so far")
          for a in ("agent", "enumerated")),
        plt.Line2D([], [], color=d.TEXT_LIGHT, marker="x", lw=0, mew=1.8, label="no score"),
        plt.Line2D([], [], color=d.TEXT_MUTED, ls=":", lw=1, label="least gain accepted")],
        loc="upper center", ncols=4, fontsize=9, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, path)


def dynamics(report, path):
    """Track B under the hidden design: the two amounts over time for the known truth, and the
    net flux over both amounts."""
    import matplotlib.pyplot as plt
    d, colour = style()
    cell = next(c for c in report["cells"] if (c["track"], c["truth"]) == ("B", "known"))
    times = np.linspace(0.02, 24, 240)

    def path_of(q1, q2):
        return T.solve(lambda _, y: [-q1(*y) + q2(*y), q1(*y) - q2(*y)], [0.0, 0.0],
                       [(0.0, [250.0, 0.0]), (12.0, [250.0, 0.0])], list(times))

    def fitted(arm):
        have = [next(a for a in row["arms"] if a["arm"] == arm)["estimates"]
                for row in cell["cohorts"]]
        v1, v2 = (float(np.median([e[k] for e in have])) for k in ("V1", "V2"))
        network = None if arm == "parent" else cell["search"][arm]["network"]
        if network is None:
            return lambda a, b: v1 * a / 50, lambda a, b: v2 * b / 50
        f = lambda a, b: T.evaluate(network, [[a, b]])[0]
        return lambda a, b: v1 * f(a, b)[0], lambda a, b: v2 * f(a, b)[1]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    truth = (lambda a, b: 20 * np.tanh(a / 50), lambda a, b: 8 * np.tanh(b / 50))
    true = path_of(*truth)
    # The field: both amounts move by the one net flux, so its level lines are the whole field.
    side, levels, field = np.linspace(0, 350, 36), [-4, 0, 4, 8, 12, 16], axes[2]

    def level_lines(fluxes, shade, dash, width):
        net = [[fluxes[0](a, b) - fluxes[1](a, b) for a in side] for b in side]
        lines = field.contour(side, side, net, levels=levels, colors=[shade], linestyles=dash,
                              linewidths=width)
        return lines

    for arm in ("parent", "enumerated", "agent"):
        if arm != "parent" and arm not in cell["search"]:
            continue
        fluxes = fitted(arm)
        y = path_of(*fluxes)
        if arm != "enumerated":
            level_lines(fluxes, colour[arm], ":" if arm == "parent" else "-", 1.8)
        for ax, column in zip(axes, y.T):
            ax.plot(times, column, color=colour[arm], lw=2,
                    ls={"parent": ":", "enumerated": "--"}.get(arm, "-"), label=ARMS[arm])
    for ax, column, state in zip(axes, true.T, "AB"):
        ax.plot(times, column, color=d.TEXT_LIGHT, lw=1.1, label="truth")
        ax.set_ylabel(f"amount in {state} (mg)")
        ax.set_xlabel("time (h)")
    field.clabel(level_lines(truth, d.TEXT_LIGHT, "-", 1.1), fmt="%d mg/h", fontsize=7.5)
    field.set_xlabel("amount in A (mg)")
    field.set_ylabel("amount in B (mg)")
    field.set_title("net flux from A to B, level lines", fontsize=9.5, loc="left")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    study = Path(args.root) / "validation/iwsp"
    report = json.loads(report_path(study / "reports", "tracks", args.mode).read_text())
    if not args.check:
        for draw in (functions, gains, searches, dynamics):
            draw(report, asset_path(study / "assets", f"iwsp-{draw.__name__}", "svg", args.mode))
    if args.mode == "smoke":
        return
    audits = json.loads((study / "agents/audit.json").read_text())
    render(study / "README.md", {
        "verdicts": verdict_block(report, audits), "gains": gains_block(report),
        "shapes": shape_block(report), "searches": search_block(report),
        "ablations": ablation_block(report), "control": control_block(report),
    }, args.check, COMMAND)


if __name__ == "__main__":
    main()
