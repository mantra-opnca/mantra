#!/usr/bin/env python3
"""Figures of the MIE bioequivalence evidence (issue #237), from its study report.

* `gmr-draws`: each metric's per-draw typical-subject GMRs under the geometric and the SIR arm,
  with each arm's 90% interval and the 0.80-1.25 limits;
* `design-rates`: the design smoke's BE rate of every candidate and truth with its Clopper-Pearson
  interval;
* `calibration` (full tier, once an arm has run): type-I error and power by design and arm;
* `nca-comparison` (full tier, once `just mie-be-nca` has run): MIE against NCA + ABE on the
  same studies.

    python3 validation/scripts/plot_mie_bioequivalence.py ROOT --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as style  # noqa: E402
import evidence_tier  # noqa: E402


def gmr_figure(study, path):
    metrics = [m["metric"] for m in study["analyses"]["typical_geometric"]["metrics"]]
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.6), sharey=False)
    arms = [("geometric", style.TEAL), ("sir", style.ORANGE)]
    for index, (axis, metric) in enumerate(zip(axes, metrics)):
        values = {arm: np.array(study["draw_gmrs"][arm])[:, index] for arm, _ in arms}
        low = min(v.min() for v in values.values())
        high = max(v.max() for v in values.values())
        bins = np.linspace(low, high, 31)
        for (arm, colour) in arms:
            axis.hist(values[arm], bins=bins, color=colour, alpha=0.55, label=f"{arm} draws")
            decision = study["analyses"][f"typical_{arm}"]["metrics"][index]
            for bound in (decision["lower"], decision["upper"]):
                axis.axvline(bound, color=colour, linewidth=1.4, linestyle="--")
        for limit in (0.8, 1.25):
            if low - 0.05 <= limit <= high + 0.05:
                axis.axvline(limit, color=style.PINK, linewidth=1.6)
        axis.set_title(metric, fontsize=11)
        axis.set_xlabel("typical-subject T/R ratio per parameter draw", fontsize=9)
        axis.tick_params(labelsize=9)
        axis.grid(True)
    axes[0].set_ylabel("draws", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=style.TEXT_MUTED, linestyle="--"),
                plt.Line2D([], [], color=style.PINK)]
    labels += ["90% interval (each arm)", "limit 0.80"]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def design_figure(study, path):
    rows = study["design"]["characteristics"]
    labels = [f"{r['candidate']}\n{r['truth']}" for r in rows]
    rates = [r["be_rate"] for r in rows]
    lower = [r["be_rate"] - r["be_interval"]["lower"] for r in rows]
    upper = [r["be_interval"]["upper"] - r["be_rate"] for r in rows]
    colours = [style.ORANGE if r["role"] != "alternative" else style.TEAL for r in rows]
    fig, axis = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(rows))
    axis.bar(x, rates, color=colours, alpha=0.8)
    axis.errorbar(x, rates, yerr=[lower, upper], fmt="none", ecolor=style.TEXT_LIGHT, capsize=4)
    axis.axhline(0.05, color=style.PINK, linewidth=1.2, linestyle="--")
    axis.axhline(0.8, color=style.PURPLE, linewidth=1.2, linestyle="--")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, fontsize=9)
    axis.set_ylabel("BE pass rate (all studies)", fontsize=10)
    axis.set_ylim(0, 1.05)
    axis.grid(True, axis="y")
    handles = [plt.Rectangle((0, 0), 1, 1, color=style.ORANGE),
               plt.Rectangle((0, 0), 1, 1, color=style.TEAL),
               plt.Line2D([], [], color=style.PINK, linestyle="--"),
               plt.Line2D([], [], color=style.PURPLE, linestyle="--")]
    axis.legend(handles, ["null truth (type-I error)", "alternative truth (power)",
                          "nominal 5%", "power target 80%"],
                fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration_reports(layer):
    """Each arm's full calibration report, else its reduced one (`calibration_<arm>_reduced.json`)."""
    reports = {}
    for arm in ("geometric", "sir", "population"):
        for reduced in (False, True):
            path = layer / "reports" / f"calibration_{arm}{'_reduced' if reduced else ''}.json"
            if path.exists():
                reports[arm] = (json.loads(path.read_text()), reduced)
                break
    return reports


def calibration_figure(layer, path):
    """Type-I error at each null truth and power at the alternative, by design, per arm; a reduced
    arm (100 studies a cell) in hollow markers with its own, wider acceptance region."""
    reports = calibration_reports(layer)
    if not reports:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colours = {"geometric": style.TEAL, "sir": style.ORANGE, "population": style.PURPLE}
    labels = sorted({(c["candidate"], c["truth"].split("_")[0])
                     for report, _ in reports.values() for c in report["characteristics"]})
    x = np.arange(len(labels))
    handles = []
    regions = {}
    for arm_index, (arm, (report, reduced)) in enumerate(reports.items()):
        rows = report["characteristics"]
        offset = (arm_index - (len(reports) - 1) / 2) * 0.28
        for axis, roles in ((axes[0], ("null_lower", "null_upper")), (axes[1], ("alternative",))):
            for role_index, (role, marker) in enumerate(zip(roles, ("o", "s"))):
                values, low, high = [], [], []
                for candidate, variability in labels:
                    c = next((r for r in rows if r["candidate"] == candidate
                              and r["truth"].startswith(variability) and r["role"] == role), None)
                    values.append(c["be_rate"] if c else np.nan)
                    low.append(c["be_rate"] - c["be_interval"]["lower"] if c else 0)
                    high.append(c["be_interval"]["upper"] - c["be_rate"] if c else 0)
                shift = (role_index - (len(roles) - 1) / 2) * 0.12
                axis.errorbar(x + offset + shift, values, yerr=[low, high], fmt=marker, capsize=3,
                              color=colours[arm], markerfacecolor="none" if reduced else colours[arm])
        studies = report["request"]["replicates"]
        handles.append(plt.Line2D([], [], color=colours[arm], marker="o", linestyle="none",
                                  markerfacecolor="none" if reduced else colours[arm],
                                  label=f"{arm}{' (reduced)' if reduced else ''}, {studies} studies a cell"))
        if report["assessments"] and report["assessments"][0]["type_one_error"]:
            regions[studies] = report["assessments"][0]["type_one_error"][0]["region"]
    for studies, region in sorted(regions.items(), reverse=True):
        if studies == max(regions):
            axes[0].axhspan(region[0], region[1], color=style.PINK, alpha=0.15)
            handles.append(matplotlib.patches.Patch(
                color=style.PINK, alpha=0.3,
                label=f"type-I acceptance, {studies} studies [{region[0]:.3f}, {region[1]:.3f}]"))
        else:
            for bound in region:
                axes[0].axhline(bound, color=style.PINK, linestyle=":", linewidth=1.4)
            handles.append(plt.Line2D([], [], color=style.PINK, linestyle=":",
                                      label=f"type-I acceptance, {studies} studies "
                                            f"[{region[0]:.3f}, {region[1]:.3f}]"))
    axes[1].axhline(0.8, color=style.BLUE, linestyle="--", linewidth=1.2)
    handles += [
        plt.Line2D([], [], color=style.TEXT_MUTED, marker="o", linestyle="none",
                   label="true GMR 0.80 (left), 0.90 (right)"),
        plt.Line2D([], [], color=style.TEXT_MUTED, marker="s", linestyle="none",
                   label="true GMR 1.25 (left)"),
        plt.Line2D([], [], color=style.TEXT_MUTED, linestyle="none", marker="|",
                   markersize=12, label="Clopper-Pearson 95% interval"),
        plt.Line2D([], [], color=style.BLUE, linestyle="--", label="power target 0.80"),
    ]
    axes[0].set_ylabel("type-I error (all studies)", fontsize=10)
    axes[1].set_ylabel("power (all studies)", fontsize=10)
    axes[0].set_title("true GMR at a limit: share declared bioequivalent", fontsize=10)
    axes[1].set_title("true GMR 0.90: share declared bioequivalent", fontsize=10)
    for axis in axes:
        axis.grid(True)
        axis.set_xticks(x)
        axis.set_xticklabels([f"{c} {v}" for c, v in labels], fontsize=9, rotation=30, ha="right")
    fig.legend(handles=handles, fontsize=9, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def nca_figure(layer, path):
    """MIE against the NCA comparator on the same studies: each cell's BE rate under both, and
    each study's log GMR point estimates (MIE's median draw against the ABE contrast)."""
    source = layer / "reports" / "nca_comparison.json"
    if not source.exists():
        return False
    report = json.loads(source.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.9, 1]})
    cells = report["cells"]
    x = np.arange(len(cells))
    handles = []
    for offset, key, colour, label in ((-0.12, "mie", style.TEAL, "MIE (geometric, typical subject)"),
                                       (0.12, "nca", style.ORANGE, "NCA + ABE (PKNCA, nlme)")):
        values = [c[key]["rate"] for c in cells]
        low = [c[key]["rate"] - c[key]["interval"][0] for c in cells]
        high = [c[key]["interval"][1] - c[key]["rate"] for c in cells]
        handles.append(axes[0].errorbar(x + offset, values, yerr=[low, high], fmt="o",
                                        color=colour, capsize=3, label=label))
    # One group of ticks per design, the design named above its group.
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"{c['truth'].split('_')[0]} var\nGMR {int(c['truth'].split('_')[1]) / 100:.2f}"
         for c in cells], fontsize=9)
    designs = [c["candidate"] for c in cells]
    starts = [i for i, d in enumerate(designs) if i == 0 or designs[i - 1] != d]
    for i, first in enumerate(starts):
        last = (starts[i + 1] if i + 1 < len(starts) else len(cells)) - 1
        if first:
            axes[0].axvline(first - 0.5, color=style.TEXT_MUTED, linewidth=0.8)
        axes[0].text((first + last) / 2, 1.04, designs[first], ha="center", va="bottom",
                     fontsize=10, transform=axes[0].get_xaxis_transform())
    axes[0].set_xlim(-0.5, len(cells) - 0.5)
    handles.append(axes[0].axhline(0.05, color=style.PINK, linestyle=":", linewidth=1.2,
                                   label="nominal type-I error 5%"))
    handles.append(axes[0].axhline(0.8, color=style.PURPLE, linestyle="--", linewidth=1.2,
                                   label="power target 0.80"))
    axes[0].set_ylabel("share declared bioequivalent (all studies)", fontsize=10)
    axes[0].set_title("BE rate per cell, with Clopper-Pearson 95% intervals", fontsize=11,
                      pad=26)
    markers = {d["id"]: m for d, m in zip(report["designs"], ("o", "s", "^"))}
    # Not the left panel's colours, which there mean MIE and NCA.
    colours = (style.BLUE, style.PINK, "#facc15")
    for colour, (design, marker) in zip(colours, markers.items()):
        pairs = [s["log_gmr"]["auclast"] for s in report["studies"]
                 if s["candidate"] == design and "auclast" in s["log_gmr"]]
        handles.append(axes[1].scatter([p["nca"] for p in pairs], [p["mie"] for p in pairs],
                                       s=12, marker=marker, color=colour, alpha=0.6,
                                       label=f"study, {design}"))
    lims = axes[1].get_xlim()
    handles.append(axes[1].plot(lims, lims, color=style.TEXT_LIGHT, linewidth=1.0,
                                linestyle="--", label="identity")[0])
    axes[1].set_xlabel("NCA ABE log GMR estimate (AUClast)", fontsize=10)
    axes[1].set_ylabel("MIE median-draw log GMR (model AUC0-24)", fontsize=10)
    axes[1].set_title("each study's AUC log GMR, MIE against NCA", fontsize=11, pad=26)
    for axis in axes:
        axis.grid(True)
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation/mie_bioequivalence"
    report = evidence_tier.report_path(layer / "reports", "study", args.mode)
    if not report.exists():
        print(f"plot_mie_bioequivalence: no {report.name}; nothing to plot")
        return
    study = json.loads(report.read_text())
    style.use()
    assets = layer / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    gmr_figure(study, evidence_tier.asset_path(assets, "gmr-draws", "png", args.mode))
    design_figure(study, evidence_tier.asset_path(assets, "design-rates", "png", args.mode))
    if args.mode == "full":
        calibration_figure(layer, evidence_tier.asset_path(assets, "calibration", "png", "full"))
        nca_figure(layer, evidence_tier.asset_path(assets, "nca-comparison", "png", "full"))
    print(f"wrote figures under {assets}")


if __name__ == "__main__":
    main()
