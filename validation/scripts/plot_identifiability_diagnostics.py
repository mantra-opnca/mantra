#!/usr/bin/env python3
"""Generate identifiability and prior projection diagnostic figures for validation/identifiability/."""

import json
import math
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
IDENT_DIR = ROOT / "validation" / "identifiability"
REPORTS_DIR = IDENT_DIR / "reports"
ASSETS_DIR = IDENT_DIR / "assets"
FIXTURES_DIR = IDENT_DIR / "fixtures"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)

shrink_report = json.loads((REPORTS_DIR / "shrink_to_prior_mean_evaluation.json").read_text())
strict_report = json.loads((REPORTS_DIR / "strict_error_evaluation.json").read_text())
ignore_report = json.loads((REPORTS_DIR / "ignore_policy_evaluation.json").read_text())
model_spec = json.loads((FIXTURES_DIR / "sparse_trough_population.model.json").read_text())
events_spec = json.loads((FIXTURES_DIR / "sparse_trough_population.events.json").read_text())

# Styling matching repository standard dark theme
plt.style.use("dark_background")
BG_PAGE = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
CYAN = "#38bdf8"
RED = "#f87171"
GREEN = "#34d399"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5), facecolor=BG_PAGE)
fig.suptitle("MANTRA Issue #77: Unidentifiable Random Effect Detection & Subspace Prior Projection",
             fontsize=14, fontweight="bold", color=TEXT_LIGHT, y=0.98)
fig.text(0.5, 0.93,
         "Data Fisher Information screening F_i(0) separates identifiable manifolds from prior projection subspaces",
         ha="center", fontsize=10, color=TEXT_MUTED)

# ==============================================================================
# Panel 1: Objective Surface & Prior Projection Geometry (subject-trough)
# ==============================================================================
ax1.set_facecolor(BG_CARD)
ax1.set_title("A. Objective Surface & Prior Projection\n(subject-trough: η_CL vs η_Ka)",
              fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)

# Analytical oral 1-cpt with CL, V, Ka
dose = 100.0
cl_base = 4.0
v_base = 20.0
ka_base = 10.0
sigma_add = 0.05
sigma_prop = 0.10

# Fixed eta_v at mode
s_trough_eval = shrink_report["subjects"][1]
eta_v_mode = s_trough_eval["eta"][1]

# Prior covariance
omega = np.array(model_spec["scientific_model"]["random_effects"][0]["covariance"])
omega_inv = np.linalg.inv(omega)

# Active vs Unidentifiable coordinates: A={0, 1} (CL, V), U={2} (Ka)
# Conditional regression line: eta_Ka = Omega_UA Omega_AA^-1 [eta_CL, eta_V]^T
omega_aa = omega[:2, :2]
omega_ua = omega[2, :2]
omega_aa_inv = np.linalg.inv(omega_aa)
proj_coeffs = omega_ua @ omega_aa_inv

trough_times = [16.0, 24.0]
trough_obs = [0.21, 0.04]

def oral_cpt(cl, v, ka, t):
    k = cl / v
    if abs(ka - k) < 1e-6:
        return (dose / v) * ka * t * math.exp(-k * t)
    return (dose / v) * (ka / (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))

def nll_trough(e_cl, e_ka):
    cl = cl_base * math.exp(e_cl)
    v = v_base * math.exp(eta_v_mode)
    ka = ka_base * math.exp(e_ka)

    # Data log-likelihood
    nll_data = 0.0
    for t, y_obs in zip(trough_times, trough_obs):
        y_hat = oral_cpt(cl, v, ka, t)
        var = sigma_add**2 + (sigma_prop * y_hat)**2
        res = y_obs - y_hat
        nll_data += 0.5 * (math.log(2.0 * math.pi * var) + (res**2) / var)

    # Prior penalty 0.5 * eta^T Omega^-1 eta
    eta_vec = np.array([e_cl, eta_v_mode, e_ka])
    nll_prior = 0.5 * float(eta_vec.T @ omega_inv @ eta_vec)
    return nll_data + nll_prior

grid_n = 60
e_cl_vals = np.linspace(-0.02, 0.02, grid_n)
e_ka_vals = np.linspace(-0.02, 0.02, grid_n)
E_CL, E_KA = np.meshgrid(e_cl_vals, e_ka_vals)
Z = np.zeros_like(E_CL)

for i in range(grid_n):
    for j in range(grid_n):
        Z[i, j] = nll_trough(E_CL[i, j], E_KA[i, j])

# Center around minimum
z_min = np.min(Z)
Z_rel = Z - z_min

levels = np.linspace(0.001, 0.05, 12)
cs = ax1.contour(E_CL, E_KA, Z_rel, levels=levels, cmap="viridis", alpha=0.8, linewidths=1.2)
ax1.clabel(cs, inline=True, fontsize=7, fmt="%.3f")

# Prior projection line: eta_Ka = proj_coeffs[0]*eta_cl + proj_coeffs[1]*eta_v_mode
line_cl = np.linspace(-0.018, 0.018, 100)
line_ka = proj_coeffs[0] * line_cl + proj_coeffs[1] * eta_v_mode
ax1.plot(line_cl, line_ka, color=CYAN, linestyle="--", linewidth=2.0,
         label=r"Prior Projection $\eta_{Ka} = \Omega_{UA}\Omega_{AA}^{-1}\eta_A$")

# Mark modes
s_shrink_eta = s_trough_eval["eta"]
s_ignore_eval = ignore_report["subjects"][1]
s_ignore_eta = s_ignore_eval["eta"]

ax1.scatter([s_shrink_eta[0]], [s_shrink_eta[2]], color=GREEN, s=90, zorder=5,
            edgecolor=TEXT_LIGHT, linewidth=1.5, label="ShrinkToPriorMean Mode")
ax1.scatter([s_ignore_eta[0]], [s_ignore_eta[2]], color=ORANGE, s=70, marker="x", zorder=5,
            linewidth=2.0, label="Ignore (Unconstrained) Mode")

ax1.set_xlabel(r"$\eta_{CL}$ (identified coordinate)", color=TEXT_LIGHT, fontsize=10)
ax1.set_ylabel(r"$\eta_{Ka}$ (unidentifiable coordinate)", color=TEXT_LIGHT, fontsize=10)
ax1.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.5)
ax1.legend(loc="upper left", fontsize=8, facecolor=BG_PAGE, edgecolor=BORDER_CARD)

# ==============================================================================
# Panel 2: Data Fisher Information Screening F_i(0) across Population
# ==============================================================================
ax2.set_facecolor(BG_CARD)
ax2.set_title("B. Data Fisher Information F_i(0)\nvs Screening Threshold (τ = 0.01)",
              fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)

subjects = ["subject-rich", "subject-trough", "subject-unobserved"]
# F_i(0) values computed in oracle validation:
fim_diag = {
    "subject-rich": [562.32, 322.32, 0.2051],
    "subject-trough": [165.55, 80.28, 0.00645],
    "subject-unobserved": [1e-6, 1e-6, 1e-6], # plotted at 1e-6 floor for log scale
}

x_pos = np.arange(len(subjects))
width = 0.25

rects1 = ax2.bar(x_pos - width, [fim_diag[s][0] for s in subjects], width,
                 label=r"$F_{CL}$ (Clearance)", color=TEAL, edgecolor=BORDER_CARD)
rects2 = ax2.bar(x_pos, [fim_diag[s][1] for s in subjects], width,
                 label=r"$F_V$ (Volume)", color=PURPLE, edgecolor=BORDER_CARD)
rects3 = ax2.bar(x_pos + width, [fim_diag[s][2] for s in subjects], width,
                 label=r"$F_{Ka}$ (Absorption)", color=ORANGE, edgecolor=BORDER_CARD)

# Color the clamped/unidentifiable bars in red outline
ax2.bar(x_pos[1] + width, fim_diag["subject-trough"][2], width, color=RED, alpha=0.6,
        edgecolor=RED, hatch="//")
for shift, col in [(-width, TEAL), (0, PURPLE), (width, ORANGE)]:
    ax2.bar(x_pos[2] + shift, 1e-6, width, color=RED, alpha=0.6,
            edgecolor=RED, hatch="//")

# Screening threshold line
tau = 0.01
ax2.axhline(tau, color=RED, linestyle="--", linewidth=1.8,
            label=r"Threshold $\tau = 0.01$ (Clamping Boundary)")

ax2.set_yscale("log")
ax2.set_ylim(1e-4, 2e3)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(["Rich Sampling\n(7 obs)", "Trough-Only\n(2 obs, t≥16h)", "Unobserved\n(0 obs)"],
                    color=TEXT_LIGHT, fontsize=9.5)
ax2.set_ylabel(r"Information Curvature $F_{i, kk}(0)$", color=TEXT_LIGHT, fontsize=10)
ax2.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.5, which="both")
ax2.legend(loc="upper right", fontsize=8, facecolor=BG_PAGE, edgecolor=BORDER_CARD)

# Annotation for unidentifiable
ax2.annotate("Unidentifiable Ka\n(F_Ka = 0.0065 < 0.01)\n→ Clamped to Prior",
             xy=(x_pos[1] + width, 0.0065), xytext=(x_pos[1] + 0.1, 0.08),
             arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
             fontsize=8, color=RED, fontweight="bold")

# ==============================================================================
# Panel 3: Policy Comparison & Invariant Verification Table
# ==============================================================================
ax3.set_facecolor(BG_CARD)
ax3.set_title("C. Runtime Policy Evaluation Summary\n(Provenance & Invariant Audit)",
              fontsize=11, fontweight="bold", color=TEXT_LIGHT, pad=10)
ax3.axis("off")

table_data = [
    ["Subject", "Ignore (Default)", "ShrinkToPriorMean", "StrictError"],
    ["subject-rich", "3/3 active\n4 iters, OK", "3/3 active\n4 iters, OK", "3/3 active\n4 iters, OK"],
    ["subject-trough", "3/3 active\nill-conditioned", "2/3 active\nETA_KA clamped\n9 iters, OK", "REJECTED\nIdentifiabilityCheck\nFail stage recorded"],
    ["subject-unobserved", "3/3 active\n0 grad, dummy", "0/3 active\nAll clamped\n0 iters, ΔL≡0.0", "REJECTED\nIdentifiabilityCheck\nFail stage recorded"],
    ["Provenance", "identified_dims: None", "dim: 3, 2, 0\nclamped_etas explicit", "failures reported\nwith stage & kind"],
]

table = ax3.table(cellText=table_data, loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(8.5)
table.scale(1.0, 2.1)

# Format table cells
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor(BORDER_CARD)
    if row == 0:
        cell.set_facecolor("#1e293b")
        cell.set_text_props(weight="bold", color=TEXT_LIGHT)
    elif col == 0:
        cell.set_facecolor("#161f33")
        cell.set_text_props(weight="bold", color=CYAN)
    elif col == 2:
        cell.set_facecolor("#0d2e28")
        cell.set_text_props(color=GREEN)
    elif col == 3:
        cell.set_facecolor("#2e1318" if row in [2, 3] else "#111827")
        cell.set_text_props(color=RED if row in [2, 3] else TEXT_LIGHT)
    else:
        cell.set_facecolor(BG_CARD)
        cell.set_text_props(color=TEXT_MUTED)

plt.tight_layout(rect=[0, 0.03, 1, 0.92])

out_png = ASSETS_DIR / "identifiability_diagnostics.png"
out_svg = ASSETS_DIR / "identifiability_diagnostics.svg"
plt.savefig(out_png, dpi=200, facecolor=BG_PAGE)
plt.savefig(out_svg, facecolor=BG_PAGE)
print(f"Generated assets:\n  {out_png}\n  {out_svg}")
