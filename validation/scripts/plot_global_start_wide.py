#!/usr/bin/env python3
"""Figure of the population searches' wide-box confirmation (issue #306, protocol amendment 4).

Left: each arm's success rate per comparison fixture over its held-out wide boxes, with the Wilson
95% interval. A success is a converged fit, no flagged conditional-Hessian block, within 0.01 of
the reference minimum. Right: the work each arm took on each box (conditional-objective calls), a
filled marker where it succeeded and a hollow one where it did not.

    python3 validation/scripts/plot_global_start_wide.py [ROOT]
"""

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ARMS = ["direct", "multistart", "gage_full", "cma_ipop"]
LABEL = {"direct": "direct rtr", "multistart": "multistart", "gage_full": "gage", "cma_ipop": "cma-es"}
COLOR = {"direct": ds.PINK, "multistart": ds.BLUE, "gage_full": ds.ORANGE, "cma_ipop": ds.TEAL}
Z = 1.959963984540054


def wilson(successes, n):
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return (centre - half, centre + half)


def main():
    root = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), "."))
    layer = root / "validation" / "global_start"
    protocol = json.loads((layer / "protocol.json").read_text())
    names = [f["name"] for f in protocol["fixtures"] if f["role"] == "comparison"]
    runs = []
    for path in [layer / "reports" / "comparison_wide_held_out.jsonl",
                 *(layer / "reports" / f"comparison_wide_held_out_{n}.jsonl" for n in names)]:
        if path.exists():
            runs += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    runs = [r for r in runs if "result" in r]
    fixtures = [n for n in names if any(r["fixture"] == n for r in runs)]
    ds.use()
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    width = 0.8 / len(ARMS)
    for a, arm in enumerate(ARMS):
        rates, lows, highs = [], [], []
        for name in fixtures:
            mine = [r for r in runs if r["fixture"] == name and r["arm"] == arm]
            k = sum(bool(r["result"].get("success")) for r in mine)
            low, high = wilson(k, len(mine))
            rate = k / len(mine) if mine else 0.0
            rates.append(rate)
            lows.append(rate - low)
            highs.append(high - rate)
        x = np.arange(len(fixtures)) + (a - (len(ARMS) - 1) / 2) * width
        left.bar(x, rates, width, color=COLOR[arm], label=LABEL[arm], alpha=0.9)
        left.errorbar(x, rates, yerr=[lows, highs], fmt="none", ecolor=ds.TEXT_LIGHT, elinewidth=0.8, capsize=2)
        for name_index, name in enumerate(fixtures):
            mine = [r for r in runs if r["fixture"] == name and r["arm"] == arm]
            if not mine:
                continue
            work = np.array([max(r["result"].get("work", 0), 1) for r in mine], dtype=float)
            success = np.array([bool(r["result"].get("success")) for r in mine])
            jitter = np.linspace(-0.4, 0.4, len(mine)) * width
            xs = name_index + (a - (len(ARMS) - 1) / 2) * width + jitter
            right.scatter(xs[success], work[success], s=16, color=COLOR[arm], zorder=3,
                          label=LABEL[arm] if name_index == 0 else None)
            right.scatter(xs[~success], work[~success], s=16, facecolors="none", edgecolors=COLOR[arm], zorder=3)
    # A box not run (protocol deviation 1) is in no bar; each label says how many boxes ran in every arm.
    complete = {name: sum(1 for k in {r["start"] for r in runs if r["fixture"] == name}
                          if {r["arm"] for r in runs if r["fixture"] == name and r["start"] == k} >= set(ARMS))
                for name in fixtures}
    for ax in (left, right):
        ax.set_xticks(range(len(fixtures)))
        ax.set_xticklabels([f"{name}\n({complete[name]} boxes)" for name in fixtures], fontsize=8)
    left.set_ylim(0, 1.05)
    left.set_ylabel("success rate over the held-out wide boxes")
    left.set_title("Success per fixture (Wilson 95% interval)", fontsize=10)
    left.legend(fontsize=8, loc="upper right")
    right.set_yscale("log")
    right.set_ylabel("work (conditional-objective calls)")
    right.set_title("Work per box (filled: succeeded, hollow: missed)", fontsize=10)
    right.legend(fontsize=8)
    fig.suptitle("Wide-box confirmation: truth-blind boxes, every arm from the box centre", fontsize=11)
    for ext in ("svg", "png"):
        fig.savefig(layer / "assets" / f"global-start-wide.{ext}", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
