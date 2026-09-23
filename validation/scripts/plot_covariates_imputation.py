#!/usr/bin/env python3
"""Dashboard for the issue #60 Stage 3 declared-imputation (`step_backward`/`smooth`) extension.

A: `step_backward` (NOCB) trajectory — three declared weights (WT1 at t1, WT2 at t2, WT3 at t2's
successor is flat) against the hand closed-form oracle, showing the *next* value governs each
interior gap (the opposite of `step_forward`'s *previous*-value choice on the same gap shape).

B: `smooth` trajectory — the exact power-linear closed-form oracle against `one_compartment_linear`
(resampled-at-every-event approximation) and `generic_ode` (true continuous evaluation), plus the
Stage 2 `step_forward` curve on the identical two declared points for visual contrast (a smooth
process vs. a step approximation of it). B2 additionally overlays the `smooth` `log`-curve toggle's
own exact oracle, read against the same `linear`-curve oracle as its baseline — the two curves
disagree away from the shared endpoints, showing the `curve` toggle actually changes the
interpolated value rather than being dead grammar.

C: max relative error vs. oracle, log scale, across every Stage 3 method/kernel combination.

D: the leading-gap case `step_backward` exists for — `step_forward` fails outright querying before
its only declared record; `step_backward` resolves it and matches the oracle.

E/F: recovery — `THETA_ALLO` and final objective across the three declared imputations
(`step_forward`, `step_backward`, `smooth`), fit against data simulated from a genuinely
`smooth`-imputed (continuous) truth.
"""
import json
import math
import pathlib
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dashboard_style as ds

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "covariates_time_varying"
REPORTS = BASE / "reports"
ASSETS = BASE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

stage3 = json.loads((REPORTS / "stage3_oracle_check.json").read_text())
sb = stage3["step_backward"]
sm = stage3["smooth"]
sml = stage3["smooth_log"]
fits = {m: json.loads((REPORTS / f"fit_{m}.json").read_text()) for m in ("step_forward", "step_backward", "smooth")}

TRUTH_THETA_ALLO = 0.75

ds.use()

fig = plt.figure(figsize=(13, 14))
gs = fig.add_gridspec(4, 2, height_ratios=[2.2, 1.0, 1.3, 1.6], hspace=0.65, wspace=0.32)
ax_a = fig.add_subplot(gs[0:2, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_b2 = fig.add_subplot(gs[1, 1], sharex=ax_b)
ax_c = fig.add_subplot(gs[2, 0])
ax_d = fig.add_subplot(gs[2, 1])
ax_e = fig.add_subplot(gs[3, 0])
ax_f = fig.add_subplot(gs[3, 1])
fig.suptitle(
    "Issue #60 Stage 3: declared imputation (step_backward / smooth)",
    fontsize=13, fontweight="bold", color=ds.TEXT_LIGHT,
)

# Panel A: step_backward trajectory vs. oracle, with the three declared points marked.
sb_times = [p["time"] for p in sb["oracle_curve"]]
ax_a.set_title(
    f"A. step_backward: WT {sb['wt1']:.0f}→{sb['wt2']:.0f}→{sb['wt3']:.1f} kg\n"
    f"declared at t={sb['t1']:.1f}h, {sb['t2']:.1f}h (production CLI output)",
    fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT,
)
ax_a.plot(sb_times, [p["value"] for p in sb["oracle_curve"]], color=ds.TEXT_MUTED, lw=3.2, alpha=0.5, label="Hand closed-form oracle")
ax_a.plot(sb_times, [p["value"] for p in sb["curve"]], color=ds.TEAL, lw=1.6, ls="--", label="mantra simulate (step_backward)")
ax_a.axvline(sb["t1"], color=ds.PURPLE, lw=1.2, ls=":", label="Declared occurrence")
ax_a.axvline(sb["t2"], color=ds.PURPLE, lw=1.2, ls=":")
ax_a.set_xlabel("Time (h)", color=ds.TEXT_LIGHT)
ax_a.set_ylabel("Central concentration", color=ds.TEXT_LIGHT)
ax_a.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6)
ax_a.legend(loc="upper right", fontsize=8, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel B: smooth trajectory vs. oracle, ocl (resampled approximation) and generic_ode (continuous),
# plus the Stage 2 step_forward curve on the *same* two declared points for visual contrast.
sm_times = [p["time"] for p in sm["oracle_curve"]]
step_forward_oracle = json.loads((REPORTS / "oracle_check.json").read_text())
sf_curve = step_forward_oracle["kernel_curves"]["one_compartment_linear"]
ax_b.set_title(
    f"B. smooth: WT {sm['wt1']:.0f}→{sm['wt2']:.1f} kg interpolated to t={sm['t_break']:.1f}h",
    fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT,
)
ax_b.plot(sm_times, [p["value"] for p in sm["oracle_curve"]], color=ds.TEXT_MUTED, lw=3.2, alpha=0.5, label="Exact closed-form oracle")
ax_b.plot(sm_times, [p["value"] for p in sm["one_compartment_linear_curve"]], color=ds.TEAL, lw=1.6, ls="--", label="one_compartment_linear (resampled)")
ax_b.plot(sm_times, [p["value"] for p in sm["generic_ode_curve"]], color=ds.BLUE, lw=1.4, ls="-.", label="generic_ode (continuous)")
ax_b.plot([p["time"] for p in sf_curve], [p["value"] for p in sf_curve], color=ds.ORANGE, lw=1.3, ls=":", alpha=0.85, label="step_forward on same 2 points (Stage 2)")
ax_b.axvline(sm["t_break"], color=ds.PURPLE, lw=1.2, ls=":")
ax_b.set_ylabel("Central concentration", color=ds.TEXT_LIGHT)
ax_b.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6)
ax_b.tick_params(labelbottom=False)
ax_b.legend(loc="upper right", fontsize=7, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel B2: percent difference from the smooth (linear-curve) oracle -- makes `step_forward`'s
# misspecification of the same underlying continuous process visible as a real, non-noise error
# (Stage 2's own A/A2 pairing gives the naive-vs-correct divergence the same treatment), and
# additionally overlays the `log`-curve toggle's own exact oracle read against the *same* linear
# baseline, showing the two curve shapes genuinely disagree between the shared endpoints.
ocl_pct = [100.0 * (c["value"] - o["value"]) / o["value"] for c, o in zip(sm["one_compartment_linear_curve"], sm["oracle_curve"])]
sf_pct = [100.0 * (s["value"] - o["value"]) / o["value"] for s, o in zip(sf_curve, sm["oracle_curve"])]
log_pct = [100.0 * (a["value"] - b["value"]) / b["value"] for a, b in zip(sml["oracle_curve"], sm["oracle_curve"])]
ax_b2.axhline(0.0, color=ds.TEXT_MUTED, lw=1.0)
ax_b2.plot(sm_times, ocl_pct, color=ds.TEAL, lw=1.8, label="smooth, linear (resampled)")
ax_b2.plot(sm_times, sf_pct, color=ds.ORANGE, lw=1.8, label="step_forward on same points")
ax_b2.plot(sm_times, log_pct, color=ds.PINK, lw=1.5, ls="-.", label="smooth, log curve (oracle)")
ax_b2.axvline(sm["t_break"], color=ds.PURPLE, lw=1.2, ls=":")
ax_b2.set_xlabel("Time (h)", color=ds.TEXT_LIGHT)
ax_b2.set_ylabel("% diff. vs.\nsmooth-linear oracle", color=ds.TEXT_LIGHT, fontsize=9)
ax_b2.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6)
ax_b2.legend(loc="upper right", fontsize=7, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel C: max relative error vs. oracle, log scale, every Stage 3 method/kernel combination
# (linear and log curves each checked against their own independent closed-form oracle).
labels = [
    "step_backward\n(ocl)",
    "smooth, linear\n(ocl, approx.)", "smooth, linear\n(generic_ode, exact)",
    "smooth, log\n(ocl, approx.)", "smooth, log\n(generic_ode, exact)",
]
errs = [
    max(sb["max_relative_error"], 1e-17),
    max(sm["one_compartment_linear_max_relative_error"], 1e-17),
    max(sm["generic_ode_max_relative_error"], 1e-17),
    max(sml["one_compartment_linear_max_relative_error"], 1e-17),
    max(sml["generic_ode_max_relative_error"], 1e-17),
]
ax_c.set_title("C. Max relative error vs. oracle (log scale)", fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT)
x = range(len(labels))
ax_c.bar(list(x), [math.log10(e) for e in errs], width=0.55, color=[ds.TEAL, ds.BLUE, ds.PINK, ds.BLUE, ds.PINK])
for i, e in enumerate(errs):
    ax_c.text(i, math.log10(e) + 0.5, f"{e:.1e}", ha="center", fontsize=7.5, color=ds.TEXT_LIGHT)
ax_c.set_xticks(list(x))
ax_c.set_xticklabels(labels, fontsize=7, color=ds.TEXT_MUTED)
ax_c.set_ylabel("log10(max rel. error)", color=ds.TEXT_LIGHT)
ax_c.set_ylim(-16, 2)
ax_c.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")

# Panel D: the leading-gap case -- step_forward fails outright, step_backward resolves it.
lg = sb["leading_gap"]
ax_d.set_title(
    f"D. Leading gap: WT declared only at t={lg['declared_at']:.1f}h,\nqueried at t={lg['query_time']:.1f}h",
    fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT,
)
ax_d.axis("off")
status_lines = [
    ("step_forward:", "FAILS (no value to carry forward from)", ds.ORANGE if lg["step_forward_failed"] else ds.TEAL),
    ("step_backward:", f"succeeds, rel. error {lg['step_backward_relative_error']:.1e}", ds.TEAL),
]
y = 0.75
for label, text, color in status_lines:
    ax_d.text(0.02, y, label, fontsize=10, fontweight="bold", color=ds.TEXT_LIGHT, transform=ax_d.transAxes)
    ax_d.text(0.02, y - 0.16, text, fontsize=9.5, color=color, transform=ax_d.transAxes)
    y -= 0.42
if lg["step_forward_stderr_excerpt"]:
    ax_d.text(
        0.02, 0.02, f"CLI stderr: “{lg['step_forward_stderr_excerpt'][:90]}”",
        fontsize=7.5, color=ds.TEXT_MUTED, transform=ax_d.transAxes, wrap=True,
    )

# Panel E: recovery, THETA_ALLO across the three declared imputations.
methods = ["step_forward", "step_backward", "smooth"]
method_colors = [ds.ORANGE, ds.BLUE, ds.TEAL]
theta_vals = [next(p["value"] for p in fits[m]["model"]["parameters"] if p["id"] == "THETA_ALLO") for m in methods]
ax_e.set_title("E. Recovery: THETA_ALLO (truth continuously smooth)", fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT)
ax_e.bar(range(len(methods)), theta_vals, width=0.5, color=method_colors)
for i, v in enumerate(theta_vals):
    ax_e.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color=ds.TEXT_LIGHT)
ax_e.axhline(TRUTH_THETA_ALLO, color=ds.TEXT_MUTED, lw=1.5, ls="--", label=f"Truth ({TRUTH_THETA_ALLO})")
ax_e.set_xticks(range(len(methods)))
ax_e.set_xticklabels(methods, color=ds.TEXT_MUTED, fontsize=8.5)
ax_e.set_ylabel("THETA_ALLO", color=ds.TEXT_LIGHT)
ax_e.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")
ax_e.legend(loc="lower right", fontsize=7.5, facecolor=ds.BG_CARD, edgecolor=ds.BORDER_CARD, labelcolor=ds.TEXT_LIGHT)

# Panel F: recovery, final objective across the three declared imputations.
obj_vals = [fits[m]["iterations"][-1]["objective"] for m in methods]
ax_f.set_title("F. Recovery: final objective (NLL)", fontsize=10.5, fontweight="bold", color=ds.TEXT_LIGHT)
ax_f.bar(range(len(methods)), obj_vals, width=0.5, color=method_colors)
for i, v in enumerate(obj_vals):
    ax_f.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8.5, color=ds.TEXT_LIGHT)
ax_f.set_xticks(range(len(methods)))
ax_f.set_xticklabels(methods, color=ds.TEXT_MUTED, fontsize=8.5)
ax_f.set_ylabel("Objective (final NLL)", color=ds.TEXT_LIGHT)
ax_f.grid(True, color=ds.GRID_COLOR, ls="--", alpha=0.6, axis="y")

plt.tight_layout(rect=[0, 0, 1, 0.96])
png = ASSETS / "covariates-imputation.png"
svg = ASSETS / "covariates-imputation.svg"
fig.savefig(png, dpi=200, facecolor=ds.BG_DARK)
fig.savefig(svg, facecolor=ds.BG_DARK)
plt.close(fig)
print(f"Saved {png} and {svg}")
