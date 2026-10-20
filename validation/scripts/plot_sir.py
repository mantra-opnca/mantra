#!/usr/bin/env python3
"""Render issue #108's SIR study: final-resample dOFV curves, df ratios and ESS by arm."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds

args = sys.argv[1:]
ROOT = Path(args[0] if args and not args[0].startswith("--") else ".").resolve()
MODE = args[args.index("--mode") + 1] if "--mode" in args else "full"
if MODE not in ("smoke", "full"):
    print(f"Error: unknown --mode {MODE!r}", file=sys.stderr)
    sys.exit(1)
SUFFIX = "_smoke" if MODE == "smoke" else ""
STUDY = json.loads((ROOT / f"validation/sir/reports/sir_study{SUFFIX}.json").read_text())
ASSETS = ROOT / "validation/sir/assets"
ASSETS.mkdir(parents=True, exist_ok=True)

LABELS = {
    "block_covariance_weighted_adaptation": "Block cov. + weighted adapt.",
    "block_covariance_no_adaptation": "Block cov., no adapt.",
    "block_covariance_psn_compat": "Block cov. + PsN-compat policy",
    "full_observed_geometry_weighted_adaptation": "Full observed geometry",
    "expected_product_geometry_weighted_adaptation": "Expected-product geometry",
    "under_dispersed_proposal_control": "Under-dispersed (control)",
    "under_dispersed_proposal_inflated": "Under-dispersed + inflation",
    "under_dispersed_first_proposal_screened": "Under-dispersed + first-proposal screening",
    "omega_sd_inflated_1_5": "Omega SD x1.5",
}
ARMS = list(LABELS)
COLORS = dict(zip(ARMS, [ds.TEAL, ds.BLUE, ds.PURPLE, ds.ORANGE, ds.PINK, "#ef4444", "#a3e635", "#facc15", "#e2e8f0"]))
CURVE_ARMS = ["block_covariance_weighted_adaptation", "block_covariance_psn_compat", "full_observed_geometry_weighted_adaptation", "under_dispersed_proposal_control"]

ds.use()
fig, axes = plt.subplots(len(STUDY["fixtures"]), 4, figsize=(22, 8.5), constrained_layout=True)
for row, fixture in zip(axes, STUDY["fixtures"]):
    dimension = fixture["dimension"]
    arms = {arm["arm"]: arm for arm in fixture["arms"]}
    curve, ratio, ess, per_iteration = row
    grid = np.linspace(0.005, 0.995, 300)
    curve.plot(grid, stats.chi2.ppf(grid, dimension), "--", color=ds.TEXT_LIGHT, linewidth=2, label=f"χ²({dimension})")
    for name in CURVE_ARMS:
        for index, run in enumerate(arms[name]["runs"]):
            values = np.sort(run["iterations"][-1]["resample_d_ofv_values"])
            curve.step(np.arange(1, len(values) + 1) / len(values), values, where="post", color=COLORS[name], alpha=0.35, linewidth=1, label=LABELS[name] if index == 0 else None)
    curve.set_ylim(0, stats.chi2.ppf(0.995, dimension) * 1.1)
    curve.set_xlabel("probability")
    curve.set_ylabel("resampled dOFV (final iteration)")
    curve.set_title(f"{fixture['fixture'].split('_well')[0]}: resample dOFV vs χ²")
    curve.grid(True)
    curve.legend(fontsize=7, loc="upper left")
    for position, name in enumerate(ARMS):
        finals = [run["iterations"][-1] for run in arms[name]["runs"]]
        jitter = np.linspace(-0.15, 0.15, len(finals))
        ratio.scatter(position + jitter, [f["resample_empirical_df_ratio"] for f in finals], color=COLORS[name], s=22)
        ess.scatter(position + jitter, [f["effective_sample_size"] / f["candidates_successful"] for f in finals], color=COLORS[name], s=22)
    # PsN-style per-iteration view: proposal df (open) and its resample df (filled), by iteration.
    for name in ["block_covariance_weighted_adaptation", "block_covariance_psn_compat", "under_dispersed_proposal_control", "under_dispersed_proposal_inflated"]:
        runs = arms[name]["runs"]
        iterations = len(runs[0]["iterations"])
        x = np.arange(1, iterations + 1)
        proposal = [np.mean([r["iterations"][k]["proposal_mean_d_ofv"] for r in runs]) / dimension for k in range(iterations)]
        resample = [np.mean([r["iterations"][k]["resample_d_ofv_values"] and np.mean(r["iterations"][k]["resample_d_ofv_values"]) for r in runs]) / dimension for k in range(iterations)]
        per_iteration.plot(x, proposal, "o--", color=COLORS[name], mfc="none", label=f"{LABELS[name]}: proposal")
        per_iteration.plot(x, resample, "o-", color=COLORS[name], label=f"{LABELS[name]}: SIR resample")
    per_iteration.axhline(1.0, color=ds.TEXT_LIGHT, linestyle=":", linewidth=1)
    per_iteration.set_yscale("log")
    per_iteration.set_xticks(range(1, len(STUDY["schedule"]) + 1))
    per_iteration.set_xlabel("SIR iteration")
    per_iteration.set_ylabel("apparent df ratio  mean(dOFV) / D")
    per_iteration.set_title("Proposal vs resample df per iteration")
    per_iteration.legend(fontsize=6)
    per_iteration.grid(True)
    ratio.axhline(1.0, color=ds.TEXT_LIGHT, linestyle="--", linewidth=1)
    ratio.set_yscale("log")
    ratio.set_ylabel("empirical df ratio  mean(dOFV) / D")
    ratio.set_title("Final resample width (1 = chi-square)")
    ess.set_yscale("log")
    ess.set_ylabel("ESS / successful candidates")
    ess.set_title("Effective sample size (secondary)")
    for axis in (ratio, ess):
        axis.set_xticks(range(len(ARMS)))
        axis.set_xticklabels([LABELS[name] for name in ARMS], rotation=35, ha="right", fontsize=7)
        axis.grid(True, axis="y")
fig.suptitle(f"Issue #108 SIR provider — {MODE} study, {STUDY['seeds']} seeds, schedule {[(s['candidates'], s['resamples']) for s in STUDY['schedule']]}")
name = f"sir-study{'-smoke' if MODE == 'smoke' else ''}"
fig.savefig(ASSETS / f"{name}.svg")
fig.savefig(ASSETS / f"{name}.png", dpi=130)
print(f"wrote {ASSETS / (name + '.svg')}")

# ---- Tables (regenerated with the plot; the README embeds the full-mode output) ---------------
ORACLE = json.loads((ROOT / f"validation/sir/reports/external_oracle{SUFFIX}.json").read_text())
lines = []
for fixture in STUDY["fixtures"]:
    lines += [f"### {fixture['fixture']} (D = {fixture['dimension']}, {fixture['subjects']} subjects)", "",
              "Per-iteration apparent df ratio `mean(dOFV)/D` (mean over seeds) — proposal → SIR resample, and the share of seeds whose resample df is below the proposal's:", "",
              "| arm | " + " | ".join(f"it {k + 1}" for k in range(len(STUDY["schedule"]))) + " |",
              "|---|" + "---|" * len(STUDY["schedule"])]
    for entry in ORACLE["per_iteration_df"]:
        if entry["fixture"] != fixture["fixture"]:
            continue
        cells = [f"{it['proposal_df_ratio']:.2f} → {it['resample_df_ratio']:.2f} ({it['fraction_resample_below_proposal']:.0%})" for it in entry["iterations"]]
        lines.append(f"| {LABELS[entry['arm']]} | " + " | ".join(cells) + " |")
    lines += ["", "Final-iteration summary over seeds:", "",
              "| arm | resample adequate | final df ratio [min, max] | proposal under-dispersed | mean ESS | mean max weight |", "|---|---|---|---|---|---|"]
    for row in ORACLE["study"]:
        if row["fixture"] != fixture["fixture"]:
            continue
        lines.append(f"| {LABELS[row['arm']]} | {row['final_resample_adequate_fraction']:.0%} | {row['final_mean_df_ratio']:.2f} [{row['final_df_ratio_min']:.2f}, {row['final_df_ratio_max']:.2f}] | {row['final_proposal_under_dispersed_fraction']:.0%} | {row['final_mean_ess']:.0f} | {row['final_mean_max_weight']:.3f} |")
    lines.append("")
(ROOT / f"validation/sir/reports/sir_tables{SUFFIX}.md").write_bytes("\n".join(lines).encode())
