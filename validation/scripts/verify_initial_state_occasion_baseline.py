#!/usr/bin/env python3
"""Independent check of the per-occasion baseline trajectory (issue #105).

Reads validation/initial_state/reports/iov_baseline_trajectory.json (written by
`cargo run -p mantra-engine --example initial_state_occasion_baseline_evidence`), recomputes the
amount A(t) from a hand-derived closed form that shares no code with MANTRA, and compares:

- the analytical kernel and `generic_ode` against the correct oracle (a reset restores the
  baseline drawn with the *active* occasion's kappa);
- both against the plausible wrong alternative (a stale occasion-0 baseline at every reset), which
  the data must be able to tell apart.

Writes validation/initial_state/reports/iov_baseline_oracle_comparison.json and the figure
validation/initial_state/assets/iov-baseline-trajectory.png (.svg). Exits nonzero on disagreement.
"""

import json
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "initial_state"
report = json.loads((BASE / "reports" / "iov_baseline_trajectory.json").read_text())
ASSETS = BASE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

CL, V, A0, DOSE = (report["parameters"][key] for key in ("CL", "V", "A0", "dose"))
latent = report["latent"]
eta = latent[0]
kappa_cl = [latent[1 + 2 * g] for g in range(3)]
kappa_a = [latent[2 + 2 * g] for g in range(3)]
dose_times = report["dose_times"]
reset_times = report["reset_times"]
times = report["times"]


def occasion(t):
    """Occasion index: doses open occasions, so it is the number of doses at or before `t`, minus 1."""
    return max(sum(1 for d in dose_times if d <= t) - 1, 0)


def k(g):
    return CL * math.exp(eta + kappa_cl[g]) / V


def baseline(g, stale):
    return A0 * math.exp(eta + kappa_a[0 if stale else g])


def trajectory(stale):
    """Event-driven closed form. An interval decays under the occasion it *starts* in."""
    events = sorted(
        [(t, "dose") for t in dose_times] + [(t, "reset") for t in reset_times] + [(t, "obs") for t in times],
        key=lambda e: (e[0], {"dose": 0, "reset": 1, "obs": 2}[e[1]]),
    )
    amount, previous, out = baseline(0, stale), 0.0, []
    for t, kind in events:
        amount *= math.exp(-k(occasion(previous)) * (t - previous))
        previous = t
        if kind == "dose":
            amount += DOSE
        elif kind == "reset":
            amount = baseline(occasion(t), stale)
        else:
            out.append(amount)
    return out


oracle = trajectory(stale=False)
stale = trajectory(stale=True)
first_reset = min(reset_times)


def error(values, reference):
    abs_err = max(abs(a - b) for a, b in zip(values, reference))
    rel_err = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(values, reference))
    return abs_err, rel_err


rows = {}
failures = []
# The analytical kernel is closed form; `generic_ode` is an adaptive BDF solve.
tolerance = {"analytical": 1e-12, "ode": 1e-5}
for kernel, values in report["amounts"].items():
    abs_err, rel_err = error(values, oracle)
    stale_abs, stale_rel = error(values, stale)
    rows[kernel] = {
        "max_abs_error_vs_oracle": abs_err,
        "max_rel_error_vs_oracle": rel_err,
        "max_abs_distance_from_stale_baseline_alternative": stale_abs,
        "tolerance_rel": tolerance[kernel],
    }
    if rel_err > tolerance[kernel]:
        failures.append(f"{kernel}: max relative error {rel_err:.3e} > {tolerance[kernel]:.0e}")

post_reset = [i for i, t in enumerate(times) if t > first_reset]
separation = max(abs(oracle[i] - stale[i]) / oracle[i] for i in post_reset)
if separation < 1e-2:
    failures.append(f"oracle and stale alternative differ by only {separation:.2e}; not discriminating")

(BASE / "reports" / "iov_baseline_oracle_comparison.json").write_bytes(
    (json.dumps(
        {
            "issue": 105,
            "oracle": "hand-derived piecewise closed form, occasion-specific baseline at each reset",
            "kernels": rows,
            "max_relative_separation_of_stale_baseline_alternative": separation,
            "passed": not failures,
        },
        indent=2,
    )
    + "\n").encode()
)

BG_PAGE, BG_CARD, GRID, TEXT, MUTED = "#0b1020", "#111827", "#243047", "#e5e7eb", "#9ca3af"
BLUE, ORANGE, GREEN = "#3987e5", "#d95926", "#199e70"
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
    }
)
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, height_ratios=[3, 1.2])
bands = [(0.0, dose_times[1]), (dose_times[1], dose_times[2]), (dose_times[2], max(times))]
for index, (lo, hi) in enumerate(bands):
    for ax in (top, bottom):
        ax.axvspan(lo, hi, color="#1f2937" if index % 2 else "#334155", alpha=0.35, lw=0)
    top.text((lo + hi) / 2, 1.02, f"occasion {index}", transform=top.get_xaxis_transform(),
             ha="center", color=MUTED, fontsize=9)
top.plot(times, stale, color=ORANGE, lw=1.3, ls="--", label="stale occasion-0 baseline at resets (wrong)")
top.plot(times, oracle, color=GREEN, lw=2.2, label="closed-form oracle")
top.plot(times, report["amounts"]["analytical"], color=BLUE, lw=0, marker="o", ms=3.2,
         label="MANTRA analytical kernel")
top.plot(times, report["amounts"]["ode"], color="#c98500", lw=0, marker="x", ms=3.6,
         label="MANTRA generic_ode")
for t in reset_times:
    top.axvline(t, color=TEXT, lw=0.8, ls=":")
    top.text(t, 0.02, " reset", transform=top.get_xaxis_transform(), color=MUTED, fontsize=8)
top.set_ylabel("central amount A(t) (mg)")
top.legend(frameon=False, fontsize=8.5, loc="upper right")
top.grid(color=GRID, lw=0.5)
for kernel, color in (("analytical", BLUE), ("ode", "#c98500")):
    residual = [max(abs(a - b) / max(abs(b), 1e-12), 1e-18) for a, b in zip(report["amounts"][kernel], oracle)]
    bottom.semilogy(times, residual, color=color, lw=1.2, label=f"{kernel}: |error| / oracle")
bottom.set_ylabel("relative error")
bottom.set_xlabel("time (h)")
bottom.legend(frameon=False, fontsize=8.5, loc="center right")
bottom.grid(color=GRID, lw=0.5)
fig.suptitle("Issue #105: a reset restores the active occasion's baseline (A0 · exp(η + κ_A))", color=TEXT, fontsize=11)
fig.tight_layout()
for suffix in ("png", "svg"):
    fig.savefig(ASSETS / f"iov-baseline-trajectory.{suffix}", dpi=150, facecolor=BG_PAGE)

for kernel, row in rows.items():
    print(f"{kernel}: max rel error {row['max_rel_error_vs_oracle']:.3e} (tolerance {row['tolerance_rel']:.0e})")
print(f"stale-baseline alternative separated from oracle by up to {separation:.2%} post-reset")
if failures:
    print("\n".join(failures), file=sys.stderr)
    sys.exit(1)
