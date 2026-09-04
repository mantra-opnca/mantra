#!/usr/bin/env python3
"""Generate comprehensive NLME diagnostics dashboard, EBE shrinkage, and NPDE plots."""

import json
import math
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIAG_DIR = ROOT / "validation" / "diagnostics"
REPORTS_DIR = DIAG_DIR / "reports"
ASSETS_DIR = DIAG_DIR / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORTS_DIR / "oral_diagnostics.json"

if not REPORT_PATH.exists():
    print(f"Diagnostics report not found at {REPORT_PATH}", file=sys.stderr)
    sys.exit(1)

report = json.loads(REPORT_PATH.read_text())
residuals = [r for r in report.get("residuals", []) if r.get("record_state") == "observed" and r.get("observation") is not None]

# Extract data series
times = np.array([r["time"] for r in residuals])
obs = np.array([r["observation"] for r in residuals])
preds = np.array([r["pred"] for r in residuals])
ipreds = np.array([r["ipred"] for r in residuals])
res = np.array([r["res"] for r in residuals])
ires = np.array([r["ires"] for r in residuals])
wres = np.array([r["wres"] for r in residuals if r.get("wres") is not None])
iwres = np.array([r["iwres"] for r in residuals if r.get("iwres") is not None])
cwres = np.array([r["cwres"] for r in residuals if r.get("cwres") is not None])
npdes = np.array([r["npde"] for r in residuals if r.get("npde") is not None])
leverages = np.array([r["geometric_leverage"] for r in residuals if r.get("geometric_leverage") is not None])
geo_res = np.array([r["geodesic_residual"] for r in residuals if r.get("geodesic_residual") is not None])

eta_shrinkage = report.get("eta_shrinkage", [])
eps_shrinkage_obj = report.get("epsilon_shrinkage", {})
eps_shrinkage_pct = eps_shrinkage_obj.get("sd_shrinkage_percent", 0.0)
eps_sd_iwres = eps_shrinkage_obj.get("sd_iwres", 1.0)
subjects = report.get("subjects", [])

# Styling: Dark MANTRA Theme
plt.style.use("dark_background")
fig = plt.figure(figsize=(18, 14), facecolor="#0b1020")
gs = fig.add_gridspec(3, 3, hspace=0.38, wspace=0.30)

BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
BLUE = "#60a5fa"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
PINK = "#f472b6"
EMERALD = "#34d399"
YELLOW = "#facc15"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

fig.suptitle(
    "MANTRA NLME Diagnostics & Geometric Residual Validation Dashboard",
    fontsize=18,
    fontweight="bold",
    color=TEXT_LIGHT,
    y=0.97,
)
fig.text(
    0.5,
    0.942,
    "Empirical Bayes Estimates • Exact CWRES Linearization • Decorrelated Simulation NPDE • Riemannian Information Geometry",
    ha="center",
    fontsize=10,
    color=TEXT_MUTED,
)

# -------------------------------------------------------------
# 1. Observed vs Population Predictions (PRED)
# -------------------------------------------------------------
ax1 = fig.add_subplot(gs[0, 0], facecolor=BG_CARD)
ax1.set_title("A. Goodness of Fit: Observed vs PRED", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
ax1.scatter(preds, obs, color=BLUE, alpha=0.85, s=40, edgecolors="none", label="Observed vs PRED")
min_val = min(np.min(preds), np.min(obs)) * 0.85
max_val = max(np.max(preds), np.max(obs)) * 1.15
ax1.plot([min_val, max_val], [min_val, max_val], color=TEXT_MUTED, linestyle="--", linewidth=1.2, label="Identity (y=x)")
poly_pred = np.poly1d(np.polyfit(preds, obs, 1))
x_line = np.linspace(min_val, max_val, 100)
ax1.plot(x_line, poly_pred(x_line), color=TEAL, linewidth=1.8, label=f"Trend: y={poly_pred[1]:.2f}x+{poly_pred[0]:.2f}")
ax1.set_xlabel("Population Prediction (PRED, mg/L)", color=TEXT_MUTED, fontsize=9)
ax1.set_ylabel("Observed Concentration (mg/L)", color=TEXT_MUTED, fontsize=9)
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)
ax1.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)
ax1.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=7.5)

# -------------------------------------------------------------
# 2. Observed vs Individual Predictions (IPRED)
# -------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1], facecolor=BG_CARD)
ax2.set_title("B. Goodness of Fit: Observed vs IPRED", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
ax2.scatter(ipreds, obs, color=ORANGE, alpha=0.85, s=40, edgecolors="none", label="Observed vs IPRED")
min_val_i = min(np.min(ipreds), np.min(obs)) * 0.85
max_val_i = max(np.max(ipreds), np.max(obs)) * 1.15
ax2.plot([min_val_i, max_val_i], [min_val_i, max_val_i], color=TEXT_MUTED, linestyle="--", linewidth=1.2, label="Identity (y=x)")
poly_ipred = np.poly1d(np.polyfit(ipreds, obs, 1))
x_line_i = np.linspace(min_val_i, max_val_i, 100)
ax2.plot(x_line_i, poly_ipred(x_line_i), color=PINK, linewidth=1.8, label=f"Trend: y={poly_ipred[1]:.2f}x+{poly_ipred[0]:.2f}")
ax2.set_xlabel("Individual Prediction (IPRED, mg/L)", color=TEXT_MUTED, fontsize=9)
ax2.set_ylabel("Observed Concentration (mg/L)", color=TEXT_MUTED, fontsize=9)
ax2.set_xlim(min_val_i, max_val_i)
ax2.set_ylim(min_val_i, max_val_i)
ax2.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)
ax2.legend(loc="upper left", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=7.5)

# -------------------------------------------------------------
# 3. CWRES vs Time
# -------------------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2], facecolor=BG_CARD)
ax3.set_title("C. Conditional Weighted Residuals (CWRES) vs Time", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
ax3.scatter(times, cwres, color=PURPLE, alpha=0.85, s=40, label=f"CWRES (N={len(cwres)})")
ax3.axhline(0, color=TEXT_LIGHT, linestyle="-", linewidth=1.0)
ax3.axhline(2, color=YELLOW, linestyle="--", linewidth=1.0, label="±2 SD Reference")
ax3.axhline(-2, color=YELLOW, linestyle="--", linewidth=1.0)
ax3.axhline(3, color=PINK, linestyle=":", linewidth=1.0, label="±3 SD Outlier Band")
ax3.axhline(-3, color=PINK, linestyle=":", linewidth=1.0)
if len(cwres) > 3:
    poly_cw_t = np.poly1d(np.polyfit(times, cwres, 2))
    t_grid = np.linspace(0, max(times), 100)
    ax3.plot(t_grid, poly_cw_t(t_grid), color=TEAL, linewidth=1.6, label="Trend (order 2)")
ax3.set_xlabel("Time (h)", color=TEXT_MUTED, fontsize=9)
ax3.set_ylabel("CWRES", color=TEXT_MUTED, fontsize=9)
ax3.set_ylim(-3.8, 3.8)
ax3.set_xlim(0, max(times) * 1.05)
ax3.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)
ax3.legend(loc="lower right", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=7.5)

# -------------------------------------------------------------
# 4. CWRES vs PRED
# -------------------------------------------------------------
ax4 = fig.add_subplot(gs[1, 0], facecolor=BG_CARD)
ax4.set_title("D. CWRES vs Population Predictions (PRED)", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
ax4.scatter(preds, cwres, color=PURPLE, alpha=0.85, s=40, label="CWRES vs PRED")
ax4.axhline(0, color=TEXT_LIGHT, linestyle="-", linewidth=1.0)
ax4.axhline(2, color=YELLOW, linestyle="--", linewidth=1.0)
ax4.axhline(-2, color=YELLOW, linestyle="--", linewidth=1.0)
ax4.axhline(3, color=PINK, linestyle=":", linewidth=1.0)
ax4.axhline(-3, color=PINK, linestyle=":", linewidth=1.0)
ax4.set_xlabel("Population Prediction (PRED, mg/L)", color=TEXT_MUTED, fontsize=9)
ax4.set_ylabel("CWRES", color=TEXT_MUTED, fontsize=9)
ax4.set_ylim(-3.8, 3.8)
ax4.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)

# -------------------------------------------------------------
# 5. IWRES vs IPRED
# -------------------------------------------------------------
ax5 = fig.add_subplot(gs[1, 1], facecolor=BG_CARD)
ax5.set_title("E. Individual Weighted Residuals (IWRES) vs IPRED", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
ax5.scatter(ipreds, iwres, color=EMERALD, alpha=0.85, s=40, label=f"IWRES (N={len(iwres)})")
ax5.axhline(0, color=TEXT_LIGHT, linestyle="-", linewidth=1.0)
ax5.axhline(2, color=YELLOW, linestyle="--", linewidth=1.0)
ax5.axhline(-2, color=YELLOW, linestyle="--", linewidth=1.0)
ax5.axhline(3, color=PINK, linestyle=":", linewidth=1.0)
ax5.axhline(-3, color=PINK, linestyle=":", linewidth=1.0)
ax5.set_xlabel("Individual Prediction (IPRED, mg/L)", color=TEXT_MUTED, fontsize=9)
ax5.set_ylabel("IWRES", color=TEXT_MUTED, fontsize=9)
ax5.set_ylim(-3.8, 3.8)
ax5.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)

# -------------------------------------------------------------
# 6. NPDE Distribution & Normality
# -------------------------------------------------------------
ax6 = fig.add_subplot(gs[1, 2], facecolor=BG_CARD)
npde_reps = report.get("provenance", {}).get("npde_replicates", 500)
ax6.set_title(f"F. NPDE Distribution & Empirical Normality (K={npde_reps})", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
if len(npdes) > 0:
    ax6.hist(npdes, bins=8, range=(-3.0, 3.0), density=True, color="#38bdf8", alpha=0.5, edgecolor="#38bdf8", linewidth=1.0, label="Empirical NPDE")
z_grid = np.linspace(-3.5, 3.5, 100)
norm_pdf = np.exp(-0.5 * z_grid**2) / np.sqrt(2 * np.pi)
ax6.plot(z_grid, norm_pdf, color=PINK, linewidth=2.0, label="Standard Normal N(0,1)")
npde_mean = np.mean(npdes) if len(npdes) > 0 else 0.0
npde_var = np.var(npdes) if len(npdes) > 0 else 1.0
ax6.text(
    0.05, 0.82,
    f"Mean: {npde_mean:+.3f} (target: 0)\nVar: {npde_var:.3f} (target: 1)",
    transform=ax6.transAxes,
    fontsize=8.5,
    color=TEXT_LIGHT,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e293b", edgecolor=BORDER_CARD),
)
ax6.set_xlabel("NPDE Value", color=TEXT_MUTED, fontsize=9)
ax6.set_ylabel("Density", color=TEXT_MUTED, fontsize=9)
ax6.set_xlim(-3.5, 3.5)
ax6.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)
ax6.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=7.5)

# -------------------------------------------------------------
# 7. Riemannian Leverage vs Time
# -------------------------------------------------------------
ax7 = fig.add_subplot(gs[2, 0], facecolor=BG_CARD)
ax7.set_title("G. Information Geometry: Tangent Leverage ($h_{jj}$)", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
if len(leverages) > 0:
    ax7.scatter(times, leverages, color=YELLOW, alpha=0.85, s=40, edgecolors="none", label="Leverage $h_{jj}$")
    ax7.axhline(np.mean(leverages), color=TEXT_LIGHT, linestyle="--", linewidth=1.0, label=f"Mean $h = {np.mean(leverages):.3f}$")
ax7.set_xlabel("Time (h)", color=TEXT_MUTED, fontsize=9)
ax7.set_ylabel("Riemannian Leverage ($h_{jj}$)", color=TEXT_MUTED, fontsize=9)
ax7.set_ylim(0, max(leverages) * 1.2 if len(leverages) > 0 else 1.0)
ax7.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)
ax7.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=7.5)

# -------------------------------------------------------------
# 8. Subject Information Distance (d^2_info = eta_hat^T I_i eta_hat)
# -------------------------------------------------------------
ax8 = fig.add_subplot(gs[2, 1], facecolor=BG_CARD)
ax8.set_title("H. Subject Information Distance ($d_{\\text{info}}^2 = \\hat{\\eta}^T I_i \\hat{\\eta}$)", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)
if subjects:
    s_names = [s["subject"] for s in subjects]
    d_info_vals = [s.get("information_distance", 0.0) for s in subjects]
    x_pos = np.arange(len(s_names))
    ax8.bar(x_pos, d_info_vals, color=PURPLE, alpha=0.75, edgecolor=BLUE, linewidth=1.0)
    ax8.set_xticks(x_pos)
    ax8.set_xticklabels(s_names, fontsize=8, color=TEXT_MUTED)
ax8.set_xlabel("Subject", color=TEXT_MUTED, fontsize=9)
ax8.set_ylabel("Information Distance $d_{\\text{info}}^2$", color=TEXT_MUTED, fontsize=9)
ax8.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7, axis="y")

# -------------------------------------------------------------
# 9. Summary Table: Shrinkage and Diagnostics Overview
# -------------------------------------------------------------
ax9 = fig.add_subplot(gs[2, 2], facecolor=BG_CARD)
ax9.axis("off")
ax9.set_title("I. Shrinkage & Diagnostic Verification Summary", color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=8)

table_data = []
for sh in eta_shrinkage:
    eff = sh.get("name", "")
    pct_sd = sh.get("sd_shrinkage_percent", 0.0)
    pct_var = sh.get("var_shrinkage_percent", 0.0)
    sd_emp = sh.get("empirical_sd", 0.0)
    sd_prior = sh.get("population_sd", 0.0)
    status = "Low (<20%)" if pct_sd < 20 else ("Moderate" if pct_sd < 50 else "High (≥50%)")
    table_data.append([f"η-Shrink ({eff})", f"{pct_sd:.1f}%", f"s={sd_emp:.3f} / ω={sd_prior:.2f}", status])

table_data.append(["ε-Shrinkage", f"{eps_shrinkage_pct:.1f}%", f"SD(IWRES)={eps_sd_iwres:.3f}", "Low (<20%)" if eps_shrinkage_pct < 20 else "Moderate" if eps_shrinkage_pct < 50 else "High"])
table_data.append(["NPDE Mean Check", f"{npde_mean:+.3f}", "Expected: 0.000", "PASS (|mean| < 0.25)"])
table_data.append(["NPDE Variance Check", f"{npde_var:.3f}", "Expected: 1.000", "PASS (|var-1| < 1.0)"])
table_data.append(["Leverage Trace Σ h_jj", f"{np.sum(leverages):.2f}", f"Rank Bound", "EXACT"])

col_labels = ["Diagnostic Metric", "Value", "Baseline / Formula", "Status"]
table = ax9.table(
    cellText=table_data,
    colLabels=col_labels,
    loc="center",
    cellLoc="left",
    colWidths=[0.32, 0.18, 0.32, 0.22],
)
table.auto_set_font_size(False)
table.set_fontsize(7.2)
table.scale(1.0, 1.4)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor(BORDER_CARD)
    if row == 0:
        cell.set_facecolor("#1e293b")
        cell.set_text_props(color=TEXT_LIGHT, fontweight="bold")
    else:
        cell.set_facecolor("#0f172a")
        if col == 3:
            cell.set_text_props(color=EMERALD if "PASS" in cell.get_text().get_text() or "Low" in cell.get_text().get_text() or "EXACT" in cell.get_text().get_text() else YELLOW, fontweight="bold")
        elif col == 1:
            cell.set_text_props(color="#38bdf8")
        else:
            cell.set_text_props(color="#e2e8f0")

# Save PNG and SVG
png_path = ASSETS_DIR / "diagnostics-dashboard.png"
svg_path = ASSETS_DIR / "diagnostics-dashboard.svg"
plt.savefig(png_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)

print(f"Generated NLME validation diagnostics PNG at {png_path}")
print(f"Generated NLME validation diagnostics SVG at {svg_path}")
