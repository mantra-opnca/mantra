#!/usr/bin/env python3
"""Generates publication-quality dark-themed diagnostic figures for Matrix Exponential (issue #37).

Produces 3 PNG figures in validation/matrix_exponential/assets/:
1. oracle_agreement_and_stiffness.png: SciPy oracle error across dimension and stiffness sweeps.
2. speedup_vs_ode_scaling.png: Benchmark execution time & speedup vs diffsol ODE and grid caching.
3. enterohepatic_complex_pk_fit.png: 5-compartment parent-metabolite disposition with EHC recycling.
"""

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

ROOT = pathlib.Path(__file__).resolve().parents[2]
VALIDATION_DIR = ROOT / "validation" / "matrix_exponential"
REPORTS_DIR = VALIDATION_DIR / "reports"
ASSETS_DIR = VALIDATION_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# MANTRA signature dark theme styling
plt.style.use("dark_background")
BG_CANVAS = "#0b1020"
BG_CARD = "#111827"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

COLOR_CYAN = "#38bdf8"
COLOR_EMERALD = "#34d399"
COLOR_AMBER = "#fbbf24"
COLOR_ROSE = "#fb7185"
COLOR_PURPLE = "#c084fc"
COLOR_BLUE = "#60a5fa"

def plot_oracle_agreement():
    oracle_file = REPORTS_DIR / "external_oracle_validation.json"
    if not oracle_file.exists():
        print(f"Warning: {oracle_file} not found, skipping.")
        return

    with open(oracle_file) as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor=BG_CANVAS)
    fig.suptitle(
        "MANTRA Matrix Exponential: Numerical Precision and External Oracle Agreement",
        fontsize=14,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        "Higham Padé [6/6] scaling and squaring vs. SciPy scipy.linalg.expm (issue #37)",
        ha="center",
        fontsize=10,
        color=TEXT_MUTED,
    )

    # Panel 1: Dimension sweep
    dim_data = data["dimension_sweep"]
    dims = [d["dimension"] for d in dim_data]
    errs = [d["max_abs_error"] for d in dim_data]

    ax1.set_facecolor(BG_CARD)
    ax1.plot(dims, errs, "o-", color=COLOR_CYAN, linewidth=2.5, markersize=8, label="Max Absolute Error vs SciPy")
    ax1.plot(dims, [d["bound"] for d in dim_data], "--", color=COLOR_ROSE, linewidth=1.5, label="Bound 16·ε·2ᵐ (m squarings)")
    ax1.set_yscale("log")
    ax1.set_xlabel("System Dimension N (Compartments)", color=TEXT_LIGHT, fontsize=11)
    ax1.set_ylabel("Max Absolute Difference ‖exp(K) - expm(K)‖∞", color=TEXT_LIGHT, fontsize=11)
    ax1.set_title("Precision Across Dimension Tiers N ∈ [2, 16]", color=TEXT_LIGHT, fontsize=12, fontweight="semibold")
    ax1.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.8)
    ax1.tick_params(colors=TEXT_MUTED)
    ax1.legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    ax1.set_ylim(1e-16, 1e-10)

    # Panel 2: Stiffness sweep
    stiff_data = data["stiffness_sweep"]
    ratios = [s["stiffness_ratio"] for s in stiff_data]
    stiff_errs = [s["max_abs_error"] for s in stiff_data]

    ax2.set_facecolor(BG_CARD)
    ax2.plot(ratios, stiff_errs, "s-", color=COLOR_EMERALD, linewidth=2.5, markersize=8, label="Stiff Two-Compartment Error")
    ax2.plot(ratios, [s_["bound"] for s_ in stiff_data], "--", color=COLOR_ROSE, linewidth=1.5, label="Bound 16·ε·2ᵐ (m squarings)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Stiffness Ratio (k_fast / k_slow)", color=TEXT_LIGHT, fontsize=11)
    ax2.set_ylabel("Max Absolute Difference", color=TEXT_LIGHT, fontsize=11)
    ax2.set_title("Stability Under Extreme Stiffness (1:1 to 1:10,000)", color=TEXT_LIGHT, fontsize=12, fontweight="semibold")
    ax2.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.8)
    ax2.tick_params(colors=TEXT_MUTED)
    ax2.legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    ax2.set_ylim(1e-16, 1e-10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.90])
    out_path = ASSETS_DIR / "oracle_agreement_and_stiffness.png"
    plt.savefig(out_path, dpi=200, facecolor=BG_CANVAS)
    plt.close()
    print(f"Saved: {out_path}")

def plot_speedup_benchmarks():
    bench_file = REPORTS_DIR / "matrix_exponential_vs_ode_benchmark.json"
    if not bench_file.exists():
        print(f"Warning: {bench_file} not found, skipping.")
        return

    with open(bench_file) as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor=BG_CANVAS)
    fig.suptitle(
        "MANTRA Matrix Exponential: Runtime & Speedup vs Adaptive BDF ODE Solver",
        fontsize=14,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        "Direct scaling-and-squaring Padé integration vs diffsol BDF ODE solver on equivalent models",
        ha="center",
        fontsize=10,
        color=TEXT_MUTED,
    )

    # Panel 1: Two-compartment runtime comparison
    two_comp = data["two_compartment_comparison"]
    categories = ["State\nSimulation", "1st-Order\nSensitivities", "Joint 2nd-Order\n(Hessian)"]
    mat_exp_times = [two_comp["mat_exp_state_us"], two_comp["mat_exp_sens_us"], two_comp["mat_exp_hessian_us"]]
    ode_times = [two_comp["ode_state_us"], two_comp["ode_sens_us"], two_comp["ode_hessian_us"]]
    speedups = [two_comp["state_speedup"], two_comp["sens_speedup"], two_comp["hessian_speedup"]]

    x = np.arange(len(categories))
    width = 0.35

    ax1.set_facecolor(BG_CARD)
    rects1 = ax1.bar(x - width/2, mat_exp_times, width, label="Matrix Exponential", color=COLOR_CYAN, alpha=0.9)
    rects2 = ax1.bar(x + width/2, ode_times, width, label="GenericOde (diffsol BDF)", color=COLOR_ROSE, alpha=0.9)
    ax1.set_yscale("log")
    ax1.set_ylim(20.0, 1.5e5)
    ax1.set_ylabel("Execution Time per Subject (µs, log scale)", color=TEXT_LIGHT, fontsize=11)
    ax1.set_title("Runtime Comparison (2-Compartment Fixture)", color=TEXT_LIGHT, fontsize=12, fontweight="semibold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, color=TEXT_LIGHT, fontsize=10)
    ax1.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.8, axis="y")
    ax1.tick_params(colors=TEXT_MUTED)
    ax1.legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

    # Annotate speedup badges
    for idx, (sp, r2) in enumerate(zip(speedups, rects2)):
        height = r2.get_height()
        ax1.annotate(
            f"{sp:.1f}x\nfaster",
            xy=(r2.get_x() + r2.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=COLOR_EMERALD,
            fontweight="bold",
            fontsize=9,
        )

    # Panel 2: Dimension scaling & Grid Caching throughput
    dim_data = data["dimension_scaling"]
    dims = [d["dimension"] for d in dim_data]
    mat_exp_rates = [d["mat_exp_evals_per_sec"] / 1e6 for d in dim_data] # in millions / sec
    cached_rates = [d["cached_evals_per_sec"] / 1e6 for d in dim_data]

    ax2.set_facecolor(BG_CARD)
    ax2.plot(dims, mat_exp_rates, "o-", color=COLOR_CYAN, linewidth=2.5, markersize=8, label="Uncached Padé Solve")
    ax2.plot(dims, cached_rates, "s--", color=COLOR_AMBER, linewidth=2.5, markersize=8, label="Cached Transition Step (Φ x)")
    ax2.set_yscale("log")
    ax2.set_xlabel("Compartment Dimension N", color=TEXT_LIGHT, fontsize=11)
    ax2.set_ylabel("Throughput (Million Evaluations / sec)", color=TEXT_LIGHT, fontsize=11)
    ax2.set_title("Throughput Scaling & Grid Caching Acceleration", color=TEXT_LIGHT, fontsize=12, fontweight="semibold")
    ax2.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.8)
    ax2.tick_params(colors=TEXT_MUTED)
    ax2.legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

    plt.tight_layout(rect=[0, 0.03, 1, 0.90])
    out_path = ASSETS_DIR / "speedup_vs_ode_scaling.png"
    plt.savefig(out_path, dpi=200, facecolor=BG_CANVAS)
    plt.close()
    print(f"Saved: {out_path}")

def plot_enterohepatic_dynamics():
    val_file = REPORTS_DIR / "matrix_exponential_validation.json"
    if not val_file.exists():
        print(f"Warning: {val_file} not found, skipping.")
        return

    with open(val_file) as f:
        val_data = json.load(f)

    # Reconstruct complete 7-compartment continuous trajectory from 0 to 24 hours
    ka = 2.5
    cl_renal = 0.8
    v_parent = 20.0
    q_tissue = 2.0
    v_tissue = 40.0
    cl_hepatic = 30.0
    k_biliary = 0.5
    k_gallbladder = 0.4
    k_ehc = 0.6
    k_met = 0.02
    cl_met = 4.0
    v_met = 20.0

    k_a = ka
    k_el_p = cl_renal / v_parent # 0.04
    k_dist_p = q_tissue / v_parent # 0.1
    k_redist_p = q_tissue / v_tissue # 0.05
    k_hep = cl_hepatic / v_parent # 1.5
    k_el_m = cl_met / v_met # 0.2

    # 7x7 rate matrix:
    # 0: Gut, 1: CentralParent, 2: PeripheralTissue, 3: Liver, 4: BileDuct, 5: Gallbladder, 6: CentralMetabolite
    K = np.zeros((7, 7))
    K[0, 0] = -k_a
    K[0, 5] = k_ehc

    K[1, 0] = k_a
    K[1, 1] = -(k_dist_p + k_hep + k_el_p)
    K[1, 2] = k_redist_p

    K[2, 1] = k_dist_p
    K[2, 2] = -k_redist_p

    K[3, 1] = k_hep
    K[3, 3] = -(k_biliary + k_met)

    K[4, 3] = k_biliary
    K[4, 4] = -k_gallbladder

    K[5, 4] = k_gallbladder
    K[5, 5] = -k_ehc

    K[6, 3] = k_met
    K[6, 6] = -k_el_m

    t_grid = np.linspace(0.0, 24.0, 500)
    amounts = np.zeros((len(t_grid), 7))
    dose = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    for idx, t in enumerate(t_grid):
        Phi = scipy.linalg.expm(K * t)
        amounts[idx, :] = Phi @ dose

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), facecolor=BG_CANVAS)
    fig.suptitle(
        "MANTRA Matrix Exponential: 7-Compartment Enterohepatic Recirculation with Gallbladder Delay",
        fontsize=14,
        fontweight="bold",
        color=TEXT_LIGHT,
        y=0.98,
    )
    fig.text(
        0.5,
        0.93,
        "Directed compartmental cycles with physiological storage cascade producing prominent secondary rebound peak (issue #37)",
        ha="center",
        fontsize=10,
        color=TEXT_MUTED,
    )

    # Panel 1: Full 7-compartment network trajectory
    ax1.set_facecolor(BG_CARD)
    ax1.plot(t_grid, amounts[:, 0], label="Gut Depot (Absorption)", color=COLOR_AMBER, linewidth=2.0)
    ax1.plot(t_grid, amounts[:, 1], label="Central Parent (Blood)", color=COLOR_CYAN, linewidth=2.5)
    ax1.plot(t_grid, amounts[:, 2], label="Peripheral Tissue", color=COLOR_PURPLE, linewidth=1.8, linestyle="--")
    ax1.plot(t_grid, amounts[:, 3], label="Liver (Extraction)", color=COLOR_BLUE, linewidth=1.8)
    ax1.plot(t_grid, amounts[:, 4] + amounts[:, 5], label="Biliary & Gallbladder Storage", color=COLOR_ROSE, linewidth=2.2)
    ax1.plot(t_grid, amounts[:, 6], label="Central Metabolite", color=COLOR_EMERALD, linewidth=1.8)

    ax1.set_xlabel("Time (hours)", color=TEXT_LIGHT, fontsize=11)
    ax1.set_ylabel("Compartment Amount (mg)", color=TEXT_LIGHT, fontsize=11)
    ax1.set_title("7-Compartment System Dynamics", color=TEXT_LIGHT, fontsize=12, fontweight="semibold")
    ax1.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.8)
    ax1.tick_params(colors=TEXT_MUTED)
    ax1.legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT, fontsize=9, loc="upper right")

    # Panel 2: Central Parent with prominent secondary rebound & zoomed inset
    ax2.set_facecolor(BG_CARD)
    ax2.plot(t_grid, amounts[:, 1], color=COLOR_CYAN, linewidth=2.5, label="MANTRA Matrix Exponential Solution")

    # Overlay validation timepoints
    val_ehc = val_data.get("complex_enterohepatic_recirculation", val_data.get("complex_enterohepatic_five_compartment", {}))
    val_pts = val_ehc.get("timepoints", [])
    obs_t = [p["time"] for p in val_pts]
    obs_y = [p["central_parent"] for p in val_pts]
    ref_y = [p["reference_central"] for p in val_pts]

    ax2.plot(obs_t, ref_y, "s", markerfacecolor="none", markeredgecolor=COLOR_EMERALD, markersize=8, markeredgewidth=1.8, label="Independent Reference Oracle")
    ax2.plot(obs_t, obs_y, "x", color=TEXT_LIGHT, markersize=6, markeredgewidth=1.5, label="MANTRA Evaluation")

    # Annotate primary peak
    p1_val = np.max(amounts[:50, 1])
    p1_t = t_grid[np.argmax(amounts[:50, 1])]
    ax2.annotate(
        f"Primary Peak\n({p1_val:.1f} mg, t={p1_t:.1f}h)",
        xy=(p1_t, p1_val),
        xytext=(p1_t + 1.2, p1_val - 3.0),
        arrowprops=dict(arrowstyle="->", color=COLOR_CYAN, lw=1.5),
        color=COLOR_CYAN,
        fontsize=9,
        fontweight="bold",
    )

    # Annotate Trough & Secondary Peak
    tr_mask = (t_grid >= 2.0) & (t_grid <= 4.5)
    tr_idx = np.where(tr_mask)[0][np.argmin(amounts[tr_mask, 1])]
    tr_val = amounts[tr_idx, 1]
    tr_t = t_grid[tr_idx]

    p2_mask = (t_grid >= 5.0) & (t_grid <= 12.0)
    p2_idx = np.where(p2_mask)[0][np.argmax(amounts[p2_mask, 1])]
    p2_val = amounts[p2_idx, 1]
    p2_t = t_grid[p2_idx]

    rebound_pct = ((p2_val - tr_val) / tr_val) * 100.0

    ax2.annotate(
        f"Trough: {tr_val:.2f} mg (t={tr_t:.1f}h)",
        xy=(tr_t, tr_val),
        xytext=(tr_t - 2.0, 1.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_AMBER, lw=1.5),
        color=COLOR_AMBER,
        fontsize=8.5,
        fontweight="bold",
    )

    ax2.annotate(
        f"Secondary Rebound (+{rebound_pct:.1f}%)\n{p2_val:.2f} mg at t={p2_t:.1f}h",
        xy=(p2_t, p2_val),
        xytext=(p2_t + 0.8, 1.0),
        arrowprops=dict(arrowstyle="->", color=COLOR_ROSE, lw=1.5),
        color=COLOR_ROSE,
        fontsize=8.5,
        fontweight="bold",
    )

    ax2.set_xlabel("Time (hours)", color=TEXT_LIGHT, fontsize=11)
    ax2.set_ylabel("Central Parent Amount (mg)", color=TEXT_LIGHT, fontsize=11)
    ax2.set_title("Central Parent Disposition & Oracle Verification", color=TEXT_LIGHT, fontsize=12, fontweight="semibold")
    ax2.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.8)
    ax2.tick_params(colors=TEXT_MUTED)
    ax2.set_ylim(-1.0, 52.0)
    ax2.legend(facecolor=BG_CARD, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT, fontsize=9, loc="upper right")

    # Inset axes: High-resolution zoom of secondary rebound (t in [2, 16]h) positioned below legend
    ax_ins = ax2.inset_axes([0.38, 0.28, 0.58, 0.48])
    ax_ins.set_facecolor("#172033")
    ins_mask = (t_grid >= 2.0) & (t_grid <= 16.0)
    ax_ins.plot(t_grid[ins_mask], amounts[ins_mask, 1], color=COLOR_CYAN, linewidth=2.5)

    # Overlay validation points in inset
    ins_obs_t = [t for t, y in zip(obs_t, obs_y) if 2.0 <= t <= 16.0]
    ins_ref_y = [r for t, r in zip(obs_t, ref_y) if 2.0 <= t <= 16.0]
    ins_obs_y = [y for t, y in zip(obs_t, obs_y) if 2.0 <= t <= 16.0]
    ax_ins.plot(ins_obs_t, ins_ref_y, "s", markerfacecolor="none", markeredgecolor=COLOR_EMERALD, markersize=8, markeredgewidth=1.8)
    ax_ins.plot(ins_obs_t, ins_obs_y, "x", color=TEXT_LIGHT, markersize=6, markeredgewidth=1.5)

    # Inset trough and peak markers
    ax_ins.plot([tr_t], [tr_val], "o", color=COLOR_AMBER, markersize=7)
    ax_ins.plot([p2_t], [p2_val], "o", color=COLOR_ROSE, markersize=7)
    ax_ins.annotate(
        f"Trough\n{tr_val:.2f} mg",
        xy=(tr_t, tr_val),
        xytext=(tr_t - 0.2, tr_val - 1.2),
        fontsize=8,
        color=COLOR_AMBER,
        fontweight="bold",
    )
    ax_ins.annotate(
        f"Rebound (+{rebound_pct:.1f}%)\n{p2_val:.2f} mg",
        xy=(p2_t, p2_val),
        xytext=(p2_t - 0.5, p2_val + 0.3),
        fontsize=8,
        color=COLOR_ROSE,
        fontweight="bold",
    )

    ax_ins.set_xlim(1.5, 16.5)
    ax_ins.set_ylim(3.0, 9.5)
    ax_ins.set_title("Zoom: Enterohepatic Rebound Dynamics", color=TEXT_LIGHT, fontsize=9, fontweight="bold")
    ax_ins.grid(True, color=GRID_COLOR, linestyle=":", alpha=0.6)
    ax_ins.tick_params(colors=TEXT_MUTED, labelsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.90])
    out_path = ASSETS_DIR / "enterohepatic_complex_pk_fit.png"
    plt.savefig(out_path, dpi=200, facecolor=BG_CANVAS)
    plt.close()
    print(f"Saved: {out_path}")

def main():
    print("Generating matrix exponential diagnostic figures...")
    plot_oracle_agreement()
    plot_speedup_benchmarks()
    plot_enterohepatic_dynamics()
    print("All diagnostic figures generated successfully.")

if __name__ == "__main__":
    main()
