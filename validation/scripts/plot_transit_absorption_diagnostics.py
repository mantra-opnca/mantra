#!/usr/bin/env python3
"""Create transit_absorption diagnostic figures for validation/transit_absorption/ (issue #62).

Generates:
  1. Single-dose continuous Savic vs. fixed Erlang transit trajectories (0-24 h),
     illustrating how continuous N smoothly interpolates between integer Erlang stages.
  2. Multi-dose 60-dose superposition and steady-state kinetics (0-744 h) for both
     1-compartment fixed Erlang N=3 and 2-compartment continuous Savic N=2.5 models,
     with independent oracle validation points overlaid.
"""

import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
VALIDATION_DIR = ROOT / "validation" / "transit_absorption"
REPORTS_DIR = VALIDATION_DIR / "reports"
ASSETS_DIR = VALIDATION_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("dark_background")
BG_CANVAS = "#0b1020"
BG_CARD = "#111827"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

# Single-dose analytical evaluator for 1-compartment linear PK with transit absorption:
# C(t) = (Dose / V) * (ktr^N / Gamma(N)) * exp(-mu * t) * int_0^t tau^(N-1) exp(-(ktr - mu) tau) dtau
def evaluate_single_dose_1comp(t_arr, dose=100.0, cl=4.0, v=20.0, ktr=1.5, n=3.0):
    mu = cl / v
    delta = ktr - mu
    from scipy.integrate import quad
    from scipy.special import gamma

    c_vals = []
    prefactor = (dose / v) * (ktr**n) / gamma(n)
    for t in t_arr:
        if t <= 0.0:
            c_vals.append(0.0)
            continue
        if delta * t >= 45.0:
            # Asymptotic regime
            val = math.exp(-mu * t) * ((ktr / delta)**n) * gamma(n) / (ktr**n)
            c_vals.append((dose / v) * val)
        else:
            def integrand(tau):
                return (tau**(n - 1.0)) * math.exp(-delta * tau)
            integ, _ = quad(integrand, 0.0, min(t, (n + 40.0) / max(delta, 1e-6)), epsabs=1e-15, epsrel=1e-12)
            c_vals.append(prefactor * math.exp(-mu * t) * integ)
    return np.array(c_vals)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), facecolor=BG_CANVAS)
fig.suptitle(
    "MANTRA Transit Absorption: Continuous Savic vs. Fixed Erlang Dynamics",
    fontsize=14,
    fontweight="bold",
    color=TEXT_LIGHT,
    y=0.98,
)
fig.text(
    0.5,
    0.925,
    "Closed-form modal convolution with zero catastrophic cancellation and exact asymptotic closure (issue #62)",
    ha="center",
    fontsize=10,
    color=TEXT_MUTED,
)

# ---------------------------------------------------------------------------
# Panel 1: Single-dose continuous Savic vs. fixed Erlang trajectories
# ---------------------------------------------------------------------------
ax1.set_facecolor(BG_CARD)
ax1.set_title("Single-Dose Dynamics (Continuous Interpolation of Delay)", fontsize=11, color=TEXT_LIGHT, pad=10)

t_dense = np.linspace(0.05, 20.0, 300)

# Fixed Erlang integer stages
erlang_cases = [(1.0, "#38bdf8", "Erlang N = 1 (classic 1st-order)", ":"),
                (2.0, "#818cf8", "Erlang N = 2", "--"),
                (3.0, "#c084fc", "Erlang N = 3", "-."),
                (5.0, "#f472b6", "Erlang N = 5", "-")]

for n_val, color, label, style in erlang_cases:
    c_line = evaluate_single_dose_1comp(t_dense, dose=100.0, cl=4.0, v=20.0, ktr=1.5, n=n_val)
    ax1.plot(t_dense, c_line, color=color, linestyle=style, linewidth=1.8, label=label, alpha=0.85)

# Continuous Savic fractional values
savic_cases = [(0.5, "#34d399", "Savic N = 0.5 (sub-first order)"),
               (1.5, "#fbbf24", "Savic N = 1.5 (fractional stage)"),
               (2.5, "#fb923c", "Savic N = 2.5 (continuous estimate)")]

for n_val, color, label in savic_cases:
    c_line = evaluate_single_dose_1comp(t_dense, dose=100.0, cl=4.0, v=20.0, ktr=1.5, n=n_val)
    ax1.plot(t_dense, c_line, color=color, linestyle="-", linewidth=2.4, label=label)

ax1.set_xlabel("Time after dose (h)", color=TEXT_MUTED, fontsize=9.5)
ax1.set_ylabel("Central Concentration (mg/L)", color=TEXT_MUTED, fontsize=9.5)
ax1.tick_params(colors=TEXT_MUTED)
ax1.grid(True, color=GRID_COLOR, linewidth=0.6)
for spine in ax1.spines.values():
    spine.set_color(GRID_COLOR)

legend1 = ax1.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor=GRID_COLOR, fontsize=8.2)
for text in legend1.get_texts():
    text.set_color(TEXT_LIGHT)

# ---------------------------------------------------------------------------
# Panel 2: Multi-dose 60-dose accumulation & steady-state trajectory
# ---------------------------------------------------------------------------
ax2.set_facecolor(BG_CARD)
ax2.set_title("Multi-Dose 60-Dose Steady-State Kinetics (0–744 h)", fontsize=11, color=TEXT_LIGHT, pad=10)

# Load validation reports
fixed_n_rep = json.loads((REPORTS_DIR / "one_compartment_transit_fixed_n.json").read_text())
savic_rep = json.loads((REPORTS_DIR / "two_compartment_transit_savic.json").read_text())

# Plot simulation lines across early, intermediate, and steady-state regimes
t_fixed = [r["time"] for r in fixed_n_rep["rows"]]
c_fixed_prod = [r["production_prediction"] for r in fixed_n_rep["rows"]]
c_fixed_oracle = [r["quadrature_oracle"] for r in fixed_n_rep["rows"]]

t_savic = [r["time"] for r in savic_rep["rows"]]
c_savic_prod = [r["production_prediction"] for r in savic_rep["rows"]]
c_savic_oracle = [r["quadrature_oracle"] for r in savic_rep["rows"]]

# Plot production lines
ax2.plot(t_fixed, c_fixed_prod, color="#c084fc", linewidth=1.8, label="1-Comp Fixed Erlang N = 3.0 (Production)", zorder=3)
ax2.scatter(t_fixed, c_fixed_oracle, color="#ffffff", s=22, marker="o", facecolors="none", edgecolors="#c084fc", linewidths=1.5, label="Independent Oracle Points (Fixed N)", zorder=4)

ax2.plot(t_savic, c_savic_prod, color="#fb923c", linewidth=2.0, label="2-Comp Savic N = 2.5 (Production)", zorder=3)
ax2.scatter(t_savic, c_savic_oracle, color="#ffffff", s=22, marker="s", facecolors="none", edgecolors="#fb923c", linewidths=1.5, label="Independent Oracle Points (Savic)", zorder=4)

# Annotation for steady state and dose pruning
ax2.axvline(x=696.0, color="#64748b", linestyle=":", linewidth=1.2, alpha=0.7)
ax2.text(698.0, 5.2, "Steady-state\ncycles (dose 58–60)", color="#94a3b8", fontsize=8.0)

ax2.set_xlabel("Time (h)", color=TEXT_MUTED, fontsize=9.5)
ax2.set_ylabel("Central Concentration (mg/L)", color=TEXT_MUTED, fontsize=9.5)
ax2.tick_params(colors=TEXT_MUTED)
ax2.grid(True, color=GRID_COLOR, linewidth=0.6)
for spine in ax2.spines.values():
    spine.set_color(GRID_COLOR)

legend2 = ax2.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor=GRID_COLOR, fontsize=8.2)
for text in legend2.get_texts():
    text.set_color(TEXT_LIGHT)

fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.91))
png_path = ASSETS_DIR / "transit-absorption-trajectories.png"
svg_path = ASSETS_DIR / "transit-absorption-trajectories.svg"

fig.savefig(png_path, dpi=180)
fig.savefig(svg_path)
plt.close(fig)

print(f"Generated {png_path}")
print(f"Generated {svg_path}")
