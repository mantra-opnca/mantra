#!/usr/bin/env python3
"""Variance-component evidence (RQ2-RQ4) for issue #52 Stage 2.

Usage: plot_iov_variance_components.py ROOT --mode smoke|full|cohort

Reads validation/iov/reports/variance_components_{mode}.json.

Outputs (each .png and .svg) under validation/iov/assets/:
- smoke/full: variance-components-profiles-{mode}.png the pi profile against the 3D oracle, the pi -> 0
                                                 gap to the eta-only objective, and each composed
                                                 treatment's offset from joint along a fine profile
              variance-components-information-{mode}.png observed information in (log omega^2, log pi^2):
                                                 population eigenvalues and correlation by design,
                                                 and the per-subject spread behind them
              variance-components-recovery-{mode}.png omega and pi estimates against truth per design
                                                 and treatment, with boundary hits marked
- cohort:     variance-components-cohort.png      the K = 181 cohort's pi profile per variant
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full", "cohort"], default="smoke")
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
IOV = ROOT / "validation" / "iov"
ASSETS = IOV / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads((IOV / "reports" / f"variance_components_{args.mode}.json").read_text())
sections = report["sections"]

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
# Same assignments as the other IOV plots where treatments overlap.
TREATMENTS = [
    ("joint_laplace", "joint_laplace", "#3987e5"),
    ("composed_tol_0_01", "composed, 0.01 nats", "#199e70"),
    ("composed_tol_0_1", "composed, 0.1 nats", "#e0559b"),
]
# Decision Gate 1's chosen policy, where a section runs it alongside the three above.
GATE1 = ("composed_gate1_default", "Gate 1 default", "#e8b84a")
GUARD_LABELS = {
    "relative_screening_tol_0_01": "relative screening",
    "nats_screening_tol_0_01": "nats screening",
    "nats_screening_mode_guard_6": "+ mode guard 6",
    "nats_screening_mode_guard_4": "+ mode guard 4",
    "nats_screening_mode_guard_3": "+ mode guard 3",
    "nats_screening_population_budget": "+ population budget",
    "nats_screening_mode_guard_and_budget": "+ mode guard 3 and budget",
}

plt.rcParams.update(
    {
        "figure.facecolor": BG_PAGE,
        "axes.facecolor": BG_CARD,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
        "grid.color": GRID,
        "legend.facecolor": BG_CARD,
        "legend.edgecolor": GRID,
    }
)


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(True, linewidth=0.6, alpha=0.6)


def profiles():
    oracle = sections["oracle_profile"]["result"]
    continuity = sections["continuity"]["result"]
    smoothness = sections["profile_smoothness"]["result"]
    fig, (oracle_ax, limit_ax, offset_ax) = plt.subplots(1, 3, figsize=(16.5, 5.0))
    fig.subplots_adjust(wspace=0.42)

    pis = [row["pi"] for row in oracle["rows"]]
    oracle_ax.plot(pis, [row["oracle_nll"] for row in oracle["rows"]], "o-", color="#e8b84a", label="3D quadrature oracle")
    oracle_ax.plot(
        pis,
        [row["joint_laplace_nll"] for row in oracle["rows"]],
        "s--",
        color=TREATMENTS[0][2],
        label="joint_laplace",
    )
    oracle_ax.set_xscale("log")
    style(oracle_ax, "π", "population NLL (nats)", f"K = 2 profile, ω at truth ({oracle['subjects']} subjects)")
    oracle_ax.legend(fontsize=8)
    twin = oracle_ax.twinx()
    twin.plot(pis, [row["laplace_minus_oracle"] for row in oracle["rows"]], ":", color=MUTED)
    twin.set_ylabel("Laplace − oracle (nats)", color=MUTED, labelpad=2)
    twin.tick_params(colors=MUTED)

    # The IOV signal itself, against each screening rule's error in approximating it. Where a
    # rule's curve rises above the blue one, its error exceeds the whole signal it is approximating.
    rows = [r for r in continuity["rows"] if r.get("joint_minus_eta_only") is not None]
    limit_ax.plot(
        [r["pi"] for r in rows],
        [abs(r["joint_minus_eta_only"]) for r in rows],
        "o-",
        color=TREATMENTS[0][2],
        label="IOV signal: |joint_laplace − eta-only|",
    )
    for key, label, color, marker in (
        ("composed_minus_joint", "relative screening error", TREATMENTS[1][2], "^--"),
        ("composed_nats_screening_minus_joint", "nats screening error", GATE1[2], "v-"),
    ):
        err = [r for r in continuity["rows"] if r.get(key) is not None]
        if not err:
            continue
        limit_ax.plot(
            [r["pi"] for r in err],
            [max(abs(r[key]), 1e-12) for r in err],
            marker,
            color=color,
            label=label,
            markersize=5,
        )
    reference = [(r["pi"], abs(rows[0]["joint_minus_eta_only"]) * (r["pi"] / rows[0]["pi"]) ** 2) for r in rows]
    limit_ax.plot([p for p, _ in reference], [v for _, v in reference], ":", color=MUTED, label="π² reference")
    limit_ax.set_xscale("log")
    limit_ax.set_yscale("log")
    style(limit_ax, "π", "nats", f"π → 0: signal vs screening error ({continuity['design']})")
    limit_ax.legend(fontsize=7)

    grid = smoothness["pi_grid"]
    for key, label, color in TREATMENTS[1:]:
        entry = smoothness["profiles"].get(key)
        if entry is None:
            continue
        offsets = entry.get("offset_vs_joint")
        if offsets is None:
            continue
        offset_ax.plot(grid, offsets, "o-", color=color, label=label, markersize=4)
    offset_ax.axhline(0.0, color=MUTED, linewidth=0.8)
    offset_ax.set_xscale("log")
    offset_ax.set_yscale("symlog", linthresh=0.01)
    style(offset_ax, "π", "composed − joint_laplace (nats)", f"profile offset ({smoothness['design']})")
    offset_ax.legend(fontsize=8)
    save(fig, f"variance-components-profiles-{args.mode}")


def guards():
    """Decision Gate 1's guards: what each does to the population offset (README section 7)."""
    result = sections["guards"]["result"]
    rows = result["rows"]
    pis = [r["pi"] for r in rows]
    names = [v["variant"] for v in rows[0]["variants"]]
    fig, (offset_ax, dist_ax) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    fig.subplots_adjust(wspace=0.32)

    # Coincident series (the two screening rules and the loosest guard) share the earliest colours
    # by design; the guards that actually diverge get distinct hues.
    palette = {
        "relative_screening_tol_0_01": "#3987e5",
        "nats_screening_tol_0_01": "#199e70",
        "nats_screening_mode_guard_6": "#9ca3af",
        "nats_screening_mode_guard_4": "#e0559b",
        "nats_screening_mode_guard_3": "#e8b84a",
        "nats_screening_population_budget": "#f0714f",
        "nats_screening_mode_guard_and_budget": "#a78bfa",
    }
    for name in names:
        offsets, dists = [], []
        for row in rows:
            entry = next(v for v in row["variants"] if v["variant"] == name)
            offsets.append(entry["offset_vs_joint"])
            dists.append(entry["max_block_mode_prior_distance"])
        label = GUARD_LABELS.get(name, name.replace("_", " "))
        color = palette.get(name, MUTED)
        offset_ax.plot(pis, offsets, "o-", color=color, label=label, markersize=4)
        dist_ax.plot(pis, dists, "o-", color=color, label=label, markersize=4)

    offset_ax.axhline(0.0, color=MUTED, linewidth=0.8)
    offset_ax.set_yscale("symlog", linthresh=0.01)
    style(
        offset_ax,
        "π",
        "composed − joint_laplace (nats)",
        f"population offset ({result['design']}, {result['subjects']} subjects)",
    )
    offset_ax.legend(fontsize=7, ncol=2, loc="lower left")

    for limit in result["mode_guard_sweep"]:
        dist_ax.axhline(limit, color=MUTED, linestyle=":", linewidth=0.8)
    style(dist_ax, "π", "furthest kept block mode (prior sd)", "what the mode guard gates on")
    dist_ax.legend(fontsize=7)
    save(fig, f"variance-components-guards-{args.mode}")


def information():
    rows = sections["information"]["result"]["rows"]
    fig, (eigen_ax, subject_ax) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fig.subplots_adjust(wspace=0.42)
    labels = [row["design"] for row in rows]
    positions = range(len(rows))
    eigen_ax.bar(
        [p - 0.2 for p in positions],
        [row["population"]["eigenvalues"][0] for row in rows],
        width=0.4,
        color="#5bb8d4",
        label="smallest eigenvalue",
    )
    eigen_ax.bar(
        [p + 0.2 for p in positions],
        [row["population"]["eigenvalues"][1] for row in rows],
        width=0.4,
        color="#3987e5",
        label="largest eigenvalue",
    )
    eigen_ax.set_yscale("log")
    eigen_ax.set_xticks(list(positions))
    eigen_ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    style(eigen_ax, "", "eigenvalue of the population information", "(log ω², log π²) information at truth")
    eigen_ax.legend(fontsize=8)
    twin = eigen_ax.twinx()
    twin.plot(
        list(positions),
        [row["population"]["asymptotic_correlation_log_omega2_log_pi2"] for row in rows],
        "o:",
        color="#e0559b",
    )
    twin.set_ylabel("asymptotic ω–π correlation", color="#e0559b", labelpad=2)
    twin.tick_params(colors="#e0559b")

    for index, row in enumerate(rows):
        smallest = [pair[0] for pair in row["per_subject_eigenvalues"]]
        subject_ax.scatter(
            [index + 0.08 * ((i % 7) - 3) for i in range(len(smallest))],
            smallest,
            s=12,
            alpha=0.75,
            color="#199e70",
        )
    subject_ax.axhline(0.0, color="#e0559b", linewidth=0.9, label="indefinite below this line")
    subject_ax.set_xticks(list(positions))
    subject_ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    subject_ax.set_yscale("symlog", linthresh=0.01)
    style(subject_ax, "", "smallest per-subject eigenvalue", "individual vs population identifiability")
    subject_ax.legend(fontsize=8)
    save(fig, f"variance-components-information-{args.mode}")


def recovery():
    rows = sections["recovery"]["result"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))
    fig.subplots_adjust(wspace=0.25)
    for ax, name, truth_key in zip(axes, ("omega", "pi"), ("omega_true", "pi_true")):
        labels = []
        for index, row in enumerate(rows):
            # Every recovery cell is sparse-sampled, so the sampling word carries no information.
            short = (
                row["design"].replace("kappa_on_", "κ:").replace("_sparse", "").replace("_", " ")
            )
            labels.append(f"{short}\nπ={row['pi_true']}")
            for offset, (key, label, color) in zip((-0.18, 0.0, 0.18), TREATMENTS):
                values, bounded = [], []
                for replicate in row["replicates"]:
                    estimate = replicate["estimates"].get(key)
                    if estimate is None:
                        continue
                    values.append(estimate[name])
                    bounded.append(estimate["at_pi_bound"])
                if not values:
                    continue
                xs = [index + offset for _ in values]
                ax.scatter(
                    xs,
                    values,
                    s=18,
                    color=color,
                    label=label if index == 0 else None,
                    marker="o",
                )
                # Boundary hits are a statement about π, so they are marked on that panel only.
                boundary = [(x, v) for x, v, b in zip(xs, values, bounded) if b]
                if boundary and name == "pi":
                    ax.scatter(
                        [x for x, _ in boundary],
                        [v for _, v in boundary],
                        s=60,
                        facecolors="none",
                        edgecolors="#e8b84a",
                        label="at the π bound" if index == 0 and key == TREATMENTS[0][0] else None,
                    )
            ax.plot(
                [index - 0.3, index + 0.3],
                [row[truth_key]] * 2,
                color=MUTED,
                linewidth=1.2,
            )
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(labels, fontsize=8)
        if name == "pi":
            ax.set_yscale("symlog", linthresh=1e-3)
        style(ax, "", f"{name} estimate", f"{name}: estimates against truth (grey)")
        ax.legend(fontsize=8)
    save(fig, f"variance-components-recovery-{args.mode}")


def cohort():
    variants = sections["cohort"]["result"]["variants"]
    fig, axes = plt.subplots(
        2, len(variants), figsize=(7.0 * len(variants), 9.0), squeeze=False
    )
    fig.subplots_adjust(hspace=0.32)
    for column, (variant, entry) in enumerate(variants.items()):
        ax, offset_ax = axes[0][column], axes[1][column]
        joint = {
            row["pi"]: row["objective"] for row in entry["profiles"]["joint_laplace"]["rows"]
        }
        for key, label, color in [*TREATMENTS, GATE1]:
            profile = entry["profiles"].get(key)
            if profile is None:
                continue
            rows = [row for row in profile["rows"] if row["objective"] is not None]
            pis = [row["pi"] for row in rows]
            values = [row["objective"] for row in rows]
            ax.plot(pis, values, "o-", color=color, label=label, markersize=4)
            # Where each treatment puts its own minimum — the thing the profile is for.
            best = min(range(len(rows)), key=lambda i: values[i])
            ax.plot([pis[best]], [values[best]], "*", color=color, markersize=15)
            if key != "joint_laplace":
                offsets = [
                    v - joint[p] for p, v in zip(pis, values) if joint.get(p) is not None
                ]
                offset_ax.plot(
                    [p for p in pis if joint.get(p) is not None],
                    offsets,
                    "o-",
                    color=color,
                    label=label,
                    markersize=4,
                )
        eta_only = entry["eta_only"]["objective"]
        if eta_only is not None:
            ax.axhline(eta_only, color=MUTED, linestyle=":", label="eta-only (π = 0)")
        if entry["pi_true"]:
            ax.axvline(entry["pi_true"], color=MUTED, linestyle="--", label="true π")
        ax.set_xscale("log")
        style(ax, "π", "population NLL (nats)", f"K = 181 cohort, {variant} (★ = minimum)")
        ax.legend(fontsize=8)

        offset_ax.axhline(0.0, color=MUTED, linewidth=0.8)
        offset_ax.set_xscale("log")
        offset_ax.set_yscale("symlog", linthresh=0.01)
        style(
            offset_ax,
            "π",
            "composed − joint_laplace (nats)",
            "screening bias, where the minimum is decided",
        )
        offset_ax.legend(fontsize=8)
    save(fig, "variance-components-cohort")


if args.mode == "cohort":
    cohort()
else:
    profiles()
    guards()
    information()
    recovery()
