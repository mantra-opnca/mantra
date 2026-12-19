"""Figures of `validation/bayesian_design/` (issue #383), from its report, smoke or full.

    python3 validation/scripts/plot_bayesian_design.py [ROOT] --mode smoke|full

Writes `validation/bayesian_design/assets/<figure>.png` (`<figure>-smoke.png` for the smoke tier).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
import evidence_tier  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
LAYER = Path(args.root) / "validation" / "bayesian_design"
ds.use()
report = json.loads(evidence_tier.report_path(LAYER / "reports", "bayesian_design", args.mode).read_text())
out = LAYER / "assets"
out.mkdir(parents=True, exist_ok=True)
LEGEND = dict(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=9)


def save(fig, name):
    fig.savefig(evidence_tier.asset_path(out, name, "png", args.mode), dpi=110, bbox_inches="tight")
    plt.close(fig)


# 1. The Schur order: Ds of Q against the oracle and against the wrong order, by prior strength.
ds_case = report["oracle"]["cases"]["ds"]
strengths = ["weak", "moderate", "strong"]
fig, (ax, dx) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
x = range(1, len(strengths) + 1)
ax.axhline(ds_case["data_only"], color=ds.TEXT_MUTED, ls=":", lw=1.2, label="data alone (no prior)")
ax.plot(x, [ds_case[s]["oracle"] for s in strengths], "o", ms=13, mfc="none", mec=ds.TEAL, mew=2,
        label="oracle: Schur complement of Q = I + P")
ax.plot(x, [ds_case[s]["criterion"] for s in strengths], "o", ms=5, color=ds.TEAL, label="MANTRA")
ax.plot(x, [ds_case[s]["wrong_order"] for s in strengths], "x", ms=9, mew=2, color=ds.ORANGE,
        label="wrong order: data's Schur complement + prior entry")
ax.set_xticks(list(x), [f"{s} prior" for s in strengths])
ax.set_xlim(0.5, 3.5)
ax.set_ylabel("Ds criterion for BETA (ln)")
ax.set_title("Ds by prior strength")
dx.axhline(0.0, color=ds.TEXT_MUTED, lw=1.0)
dx.plot(x, [ds_case[s]["criterion"] - ds_case[s]["oracle"] for s in strengths], "o", ms=6, color=ds.TEAL)
dx.plot(x, [ds_case[s]["wrong_order"] - ds_case[s]["oracle"] for s in strengths], "x", ms=9, mew=2, color=ds.ORANGE)
dx.set_xticks(list(x), [f"{s} prior" for s in strengths])
dx.set_xlim(0.5, 3.5)
dx.set_ylabel("difference from the oracle (ln)")
dx.set_title("The same, less the oracle")
fig.suptitle("Gaussian oracle: the prior enters before the Schur reduction", y=1.02)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=9)
save(fig, "oracle-schur-order")

# 2. Design ranks against prior strength (bump chart), the constructed pair highlighted.
r = report["ranking"]
cols = list(r["columns"])
designs = sorted(r["columns"]["weak"])
pair = {"rich_12_growth_curve": ds.TEAL, "rich_12_decorrelated": ds.ORANGE}
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for d in designs:
    ranks = [r["ranking"][c].index(d) + 1 for c in cols]
    colour = pair.get(d, ds.TEXT_MUTED)
    ax.plot(range(len(cols)), ranks, "-o", color=colour, lw=2.4 if d in pair else 1.0,
            alpha=1.0 if d in pair else 0.55, ms=5, label=d.replace("_", " ") if d in pair else None)
    ax.annotate(d.replace("_", " "), (len(cols) - 1, ranks[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=colour)
ax.plot([], [], "-o", color=ds.TEXT_MUTED, alpha=0.55, lw=1.0, label="other base designs")
ax.set_xticks(range(len(cols)), ["data alone" if c == "data_only" else f"{c} prior" for c in cols])
ax.set_yticks(range(1, len(designs) + 1))
ax.invert_yaxis()
ax.set_xlim(-0.2, len(cols) - 1 + 1.6)
ax.set_ylabel("rank by Ds for AGE_CL (1 = most informative)")
ax.set_title("Design ranking against prior strength")
ax.legend(ncol=3, **LEGEND)
save(fig, "ranking-against-prior")

# 3. Decision rates with Clopper-Pearson intervals: a panel per fixture, a row per cell.
colour = {"power": ds.TEAL, "false_action_rate": ds.ORANGE}
fixtures = [f for f in ("pediatric", "rare_disease", "subpopulation")
            if any(c["fixture"] == f and c.get("decision") for c in report["matrices"]["cells"])]
groups = {f: [c for c in report["matrices"]["cells"] if c["fixture"] == f and c.get("decision")] for f in fixtures}
fig, axes = plt.subplots(len(fixtures), 1, figsize=(8.6, 0.27 * sum(map(len, groups.values())) + 1.2 * len(fixtures)),
                         gridspec_kw={"height_ratios": [max(len(groups[f]), 2) for f in fixtures]}, squeeze=False)
for ax, f in zip(axes[:, 0], fixtures):
    cells = groups[f]
    for k, c in enumerate(cells):
        n = c["decision"]["counts"]
        for rate in c["decision"]["rates"]:
            i = rate["interval"]
            ax.plot([i["lower"], i["upper"]], [k, k], color=colour[rate["name"]], lw=2.5, solid_capstyle="round")
            ax.plot(rate["rate"], k, "o", color=colour[rate["name"]], ms=5)
        ax.text(1.07, k, f"{n['unresolved']}", va="center", ha="right", fontsize=9, color=ds.TEXT_MUTED,
                transform=ax.get_yaxis_transform())
        ax.text(1.19, k, f"{n['no_posterior']}", va="center", ha="right", fontsize=9, color=ds.TEXT_MUTED,
                transform=ax.get_yaxis_transform())
    ax.text(1.19, -0.8, "unresolved | no posterior", ha="right", va="bottom", fontsize=9, color=ds.TEXT_LIGHT,
            transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(cells)), [c["id"] for c in cells], fontsize=9)
    ax.set_ylim(-0.7, len(cells) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_title(f.replace("_", " "), loc="left", fontsize=10)
axes[-1, 0].set_xlabel("rate of acting (95% Clopper-Pearson interval)")
fig.suptitle(f"Posterior decisions, {report['matrices']['replicates']} replicates per cell", y=1.0)
fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2.5,
                               label=f"{name.replace('_', ' ')} (the condition "
                                     f"{'holds' if name == 'power' else 'does not hold'} at the truth)")
                    for name, c in colour.items()],
           loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False, fontsize=9)
fig.tight_layout()
save(fig, "decision-rates")

# 4. Typical-CL error by target stratum: a cell per row, a stratum per column. A narrow design's
# youngest column is an extrapolation.
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ped = [c for c in report["matrices"]["cells"] if c["fixture"] == "pediatric" and "strata" in c]
values = [[s["rmse_log"] for s in c["strata"]] for c in ped]
cmap = LinearSegmentedColormap.from_list("rmse", [ds.BG_CARD, ds.TEAL, ds.ORANGE])
top = max(max(v) for v in values)
fig, ax = plt.subplots(figsize=(7.6, 0.27 * len(ped) + 1.8))
image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=0.0, vmax=top)
for i, row in enumerate(values):
    for j, v in enumerate(row):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color=ds.BG_DARK if v > 0.45 * top else ds.TEXT_LIGHT)
strata = ped[0]["strata"]
ax.set_xticks(range(len(strata)), [f"{s['stratum'].split('_age')[1].split('_wt')[0]} y\n"
                                   f"{s['stratum'].split('_wt')[1]} kg" for s in strata], fontsize=9)
ax.xaxis.tick_top()
ax.set_yticks(range(len(ped)), [c["id"] for c in ped], fontsize=9)
ax.set_title("RMSE of the log typical CL by target stratum, never pooled", pad=34)
bar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=0.02, fraction=0.025 * 40 / max(len(ped), 10))
bar.set_label("RMSE of log typical CL (colour and printed value)", fontsize=9)
save(fig, "pediatric-strata")

# 5. Sampled cells: how each reading's replicates split.
parts = [("act", ds.TEAL), ("no_act", ds.BLUE), ("unresolved", ds.PURPLE), ("no_posterior", ds.ORANGE)]
rows = []
for c in report["sampled"]["cells"]:
    rows.append((f"{c['cell']}\nlocal Gaussian", c["local"]["decision"]["counts"]))
    for sampler, rec in c["sampled"].items():
        rows.append((f"{c['cell']}\n{sampler}", rec["decision"]["counts"]))
fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.6))
for k, (label, n) in enumerate(rows):
    left = 0
    for part, col in parts:
        ax.barh(k, n[part], left=left, color=col, height=0.6)
        left += n[part]
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel(f"replicates (of {report['sampled']['replicates']})")
ax.set_title("Fixed-design posterior study: every replicate in the denominator")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.legend(handles=[Patch(color=col, label=part.replace("_", " ")) for part, col in parts], ncol=4, **LEGEND)
save(fig, "sampled-readings")
