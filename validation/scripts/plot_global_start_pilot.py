#!/usr/bin/env python3
"""Figures of the population searches' visual pilot (issue #306): for each comparison fixture, the
observed data beside simulations from each arm's fitted model (a visual predictive check per endpoint
and dose), and each arm's best objective against work, in two scenarios: `near`, the preregistered box
about the truth from an adverse development start, and `wide`, a truth-blind box from its centre.

Arms that reached the same optimum (objectives within 0.01) give the same fitted model and share one
band, labelled with every arm in it. A band is the median over 100 simulated replicates of the 5th
and 95th percentile of the simulated observations in a time bin, the line the median of the 50th;
the white lines are the same percentiles of the observed data, drawn where no record in the bin is
censored. A censored record is drawn as a cross at its limit. A panel's vertical range is the data's
(a decade either side on a log axis), and a fit whose median leaves it entirely is named "off scale". The shading of each fitted model is the
range (5th to 95th percentile over the replicates) of its simulated 5th, 50th and 95th percentiles,
the line the median of the 50th: an observed percentile outside its shading is a misfit, one inside
it is within what the model's own replicates give at this design. A work trace is the best objective
any of the arm's fits or candidates reached so far; the dot is the fit the arm reports, which is
above the trace's end where the lowest objective seen belongs to a fit that did not converge (a
multistart reports its best converged fit).

    python3 validation/scripts/plot_global_start_pilot.py [ROOT]
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ARMS = ["direct", "sobol_multistart", "gage_full", "cma_ipop"]
LABEL = {"direct": "direct rtr", "sobol_multistart": "Sobol' multistart", "gage_full": "gage", "cma_ipop": "cma-es"}
COLOR = {"direct": ds.PINK, "sobol_multistart": ds.BLUE, "gage_full": ds.ORANGE, "cma_ipop": ds.TEAL}
SAME_OPTIMUM = 0.01



def defined(value):
    """A summary value, or NaN where the check left it undefined (`null`)."""
    return float("nan") if value is None else value

def groups(arms):
    """Arms whose fits agree within SAME_OPTIMUM, each group in arm order."""
    found = []
    for arm in arms:
        objective = arm["result"].get("objective")
        if objective is None or arm["bands"] is None or "strata" not in arm["bands"]:
            continue
        for group in found:
            if abs(group[0]["result"]["objective"] - objective) <= SAME_OPTIMUM:
                group.append(arm)
                break
        else:
            found.append([arm])
    return found


def stratum_title(stratum):
    endpoint, dose = stratum.split("|")
    return endpoint if dose == "none" else f"{endpoint}, dose {dose}"


def observed_percentiles(points, edges):
    """Per bin: median time and the 5th/50th/95th observed percentiles, None where censored."""
    rows = []
    for b, edge in enumerate(edges):
        low = edges[b - 1] if b else -np.inf
        cell = [p for p in points if low + 1e-9 < p["time"] <= edge + 1e-9]
        if not cell:
            continue
        times = np.array([p["time"] for p in cell])
        values = np.array([p["value"] for p in cell])
        censored = any(p["censored"] for p in cell)
        rows.append((float(np.median(times)), None if censored else np.percentile(values, [5, 50, 95])))
    return rows


def main():
    root = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), "."))
    layer = root / "validation" / "global_start"
    report = json.loads((layer / "reports" / "comparison_pilot.json").read_text())
    ds.use()
    for (name, fixture), scenario in [(item, s) for item in report["fixtures"].items() for s in ("near", "wide")
                                      if s in item[1]["scenarios"]]:
        arms = fixture["scenarios"][scenario]["arms"]
        strata = sorted(fixture["observed"])
        endpoints = sorted({s.split("|")[0] for s in strata})
        doses = sorted({s.split("|")[1] for s in strata}, key=lambda d: (d == "none", float(d) if d != "none" else 0))
        rows, cols = len(endpoints), len(doses)
        fig = plt.figure(figsize=(3.4 * cols + 4.6, 2.9 * rows + 0.9), constrained_layout=True)
        grid = fig.add_gridspec(rows, cols + 1, width_ratios=[1] * cols + [1.35])
        fits = groups(arms)
        for stratum in strata:
            endpoint, dose = stratum.split("|")
            ax = fig.add_subplot(grid[endpoints.index(endpoint), doses.index(dose)])
            points = fixture["observed"][stratum]
            edges = fixture["time_bins"][stratum]
            for group in fits:
                cells = group[0]["bands"]["strata"].get(stratum, [])
                times = [t for t, _ in observed_percentiles(points, edges)]
                if len(times) != len(cells):
                    times = [c["upper_edge"] for c in cells]
                color = COLOR[group[0]["arm"]]
                label = ", ".join(LABEL[a["arm"]] for a in group)
                # A percentile the check leaves undefined (below the censoring limit, too few
                # values) is a gap in its band, never a value.
                for q, alpha in (("p05", 0.22), ("p50", 0.32), ("p95", 0.22)):
                    ax.fill_between(times, [defined(c[q]["low"]) for c in cells],
                                    [defined(c[q]["high"]) for c in cells],
                                    color=color, alpha=alpha, linewidth=0)
                ax.plot(times, [defined(c["p50"]["median"]) for c in cells], color=color, linewidth=1.4,
                        label=label)
            plain = [p for p in points if not p["censored"]]
            ax.scatter([p["time"] for p in plain], [p["value"] for p in plain], s=6, color=ds.TEXT_MUTED, alpha=0.45, zorder=3)
            limits = [p for p in points if p["censored"]]
            if limits:
                ax.scatter([p["time"] for p in limits], [p["value"] for p in limits], s=14, marker="x",
                           color=ds.TEXT_LIGHT, alpha=0.7, zorder=3, label="censored (at its limit)")
            observed = [(t, q) for t, q in observed_percentiles(points, edges) if q is not None]
            if observed:
                t = [o[0] for o in observed]
                for k, style in [(0, ":"), (1, "-"), (2, ":")]:
                    ax.plot(t, [o[1][k] for o in observed], color=ds.TEXT_LIGHT, linestyle=style, linewidth=1.0,
                            label="observed 5/50/95%" if k == 1 else None)
            values = np.array([p["value"] for p in points])
            low, high = values.min(), values.max()
            if low > 0 and high / low > 50:
                ax.set_yscale("log")
                view = (low / 10, high * 10)
            else:
                pad = 0.5 * (high - low) if high > low else max(abs(high), 1.0)
                view = (low - pad, high + pad)
            ax.set_ylim(*view)
            off = [", ".join(LABEL[a["arm"]] for a in group) for group in fits
                   if not any(c["p50"]["median"] is not None and view[0] <= c["p50"]["median"] <= view[1]
                              for c in group[0]["bands"]["strata"].get(stratum, []))]
            if off:
                ax.text(0.02, 0.97, "off scale: " + "; ".join(off), transform=ax.transAxes, fontsize=6.5,
                        va="top", color=ds.TEXT_LIGHT)
            ax.set_title(stratum_title(stratum), fontsize=9)
            ax.set_xlabel("time", fontsize=8)
            ax.tick_params(labelsize=7)
            if stratum == strata[0]:
                ax.legend(fontsize=6.5, loc="best")
        ax = fig.add_subplot(grid[:, cols])
        # Direct rtr last and dashed: Sobol' multistart's first fit starts where it does.
        for arm in sorted(arms, key=lambda a: a["arm"] == "direct"):
            points = [tuple(p) for p in arm["trace"] if p[1] is not None]
            result = arm["result"]
            if result.get("objective") is not None:
                points.append((float(result["work"]), min([result["objective"]] + [p[1] for p in points])))
            if not points:
                reason = result.get("failed", "no finite objective").split(":")[0]
                ax.plot([], [], color=COLOR[arm["arm"]], linestyle="--" if arm["arm"] == "direct" else "-",
                        label=f"{LABEL[arm['arm']]}: failed ({reason})")
                continue
            trace = np.array(points)
            gap = np.maximum(trace[:, 1] - fixture["reference"], 1e-4)
            ax.step(trace[:, 0], gap, where="post", color=COLOR[arm["arm"]], linewidth=1.5,
                    linestyle="--" if arm["arm"] == "direct" else "-",
                    label=f"{LABEL[arm['arm']]} ({result.get('wall_seconds', 0):.1f} s)")
            if result.get("objective") is not None:
                ax.plot([float(result["work"])], [max(result["objective"] - fixture["reference"], 1e-4)], "o",
                        color=COLOR[arm["arm"]], markersize=5, zorder=4)
        ax.plot([], [], "o", color=ds.TEXT_LIGHT, markersize=5, label="reported fit")
        ax.axhline(0.01, color=ds.TEXT_MUTED, linestyle="--", linewidth=0.8, label="success: within 0.01")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xlabel("work (conditional-objective calls)", fontsize=8)
        ax.set_ylabel("best objective above the reference (floored at 1e-4)", fontsize=8)
        ax.set_title("Best objective against work" + (", adverse start in the box about the truth" if scenario == "near"
                     else ", truth-blind box from its centre"), fontsize=9)
        ax.legend(fontsize=7)
        fig.suptitle(f"{name} ({scenario}): data and simulations from each fitted model", fontsize=11)
        for ext in ("svg", "png"):
            path = layer / "assets" / f"global-start-pilot-{name}-{scenario}.{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    main()
