#!/usr/bin/env python3
"""Render the multi-endpoint evidence figures and README tables (issue #46).

Reads validation/multi_endpoint/reports/evidence.json (written by the `multi_endpoint_evidence`
engine example), writes PNGs under validation/multi_endpoint/assets/, and rewrites the section of
validation/multi_endpoint/README.md between the `evidence:start` / `evidence:end` markers. Fails if
the exact factorization or the derivative-vs-finite-difference agreement regresses.

Styling follows the dark MANTRA dashboard theme used by the other validation dashboards (teal =
parent, orange = metabolite). Endpoint identity is also carried by marker shape and legends, never
color alone.
"""

import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation" / "multi_endpoint"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
DATA = json.loads((DIR / "reports" / "evidence.json").read_text())

# Dark MANTRA dashboard theme, shared with the other validation dashboards (plot_diagnostics.py etc.).
BG_FIG, BG_CARD, BORDER_CARD = "#0b1020", "#111827", "#243047"
TEXT_LIGHT, TEXT_MUTED, GRID_COLOR = "#f8fafc", "#94a3b8", "#1e293b"
TEAL, ORANGE, PINK = "#2dd4bf", "#fb923c", "#f472b6"
PARENT, METABOLITE = TEAL, ORANGE
COLOR = {"DV_Parent": PARENT, "DV_Metabolite": METABOLITE}
MARKER = {"DV_Parent": "o", "DV_Metabolite": "s"}
LABEL = {"DV_Parent": "Parent (CentralParent)", "DV_Metabolite": "Metabolite (CentralMetabolite)"}

plt.style.use("dark_background")
fig = plt.figure(figsize=(18, 14.5), facecolor=BG_FIG)
gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.20, height_ratios=[1, 1, 1.55])
fig.suptitle("MANTRA Multi-Endpoint Validation: Parent / Metabolite on One Structural Component",
             fontsize=18, fontweight="bold", color=TEXT_LIGHT, y=0.975)
fig.text(0.5, 0.945, "Issue #46 Stage 1 • conditionally independent endpoints • each record scored on its own "
         "readout and error model • 12-subject cohort, values at eta = 0",
         ha="center", fontsize=10, color=TEXT_MUTED)


def card(position, title):
    ax = fig.add_subplot(position, facecolor=BG_CARD)
    ax.set_title(title, color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=9, loc="left")
    ax.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(BORDER_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    return ax


def callout(ax, xy, text, xytext, color=TEXT_LIGHT, **kw):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=8, color=color, ha=kw.pop("ha", "left"),
                bbox=dict(boxstyle="round,pad=0.35", fc="#1e293b", ec=BORDER_CARD),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.9, alpha=0.8), **kw)


# A/B. Per-time observation spread (min-max) with the median, against the eta = 0 prediction.
for column, (endpoint, letter) in enumerate([("DV_Parent", "A"), ("DV_Metabolite", "B")]):
    ax = card(gs[0, column], f"{letter}. {LABEL[endpoint]}: cohort spread vs prediction")
    rows = [r for r in DATA["predictions"] if r["endpoint"] == endpoint]
    first = sorted({r["subject"] for r in rows})[0]
    ref = sorted((r for r in rows if r["subject"] == first), key=lambda r: r["time"])
    ax.plot([r["time"] for r in ref], [r["prediction"] for r in ref], color=COLOR[endpoint], lw=2.2,
            zorder=3, label="prediction at eta = 0")
    by_time = {}
    for r in rows:
        if r["state"] == "observed" and r["observation"] is not None:
            by_time.setdefault(r["time"], []).append(r["observation"])
    times = sorted(by_time)
    lo = [min(by_time[t]) for t in times]
    hi = [max(by_time[t]) for t in times]
    med = [sorted(by_time[t])[len(by_time[t]) // 2] for t in times]
    jitter = [(i - 5.5) * 0.05 for i in range(12)]
    xs_all, ys_all = [], []
    for t in times:
        for k, value in enumerate(by_time[t]):
            xs_all.append(t + jitter[k % 12])
            ys_all.append(value)
    ax.scatter(xs_all, ys_all, s=16, marker=MARKER[endpoint], color=COLOR[endpoint], alpha=0.55,
               edgecolors="none", zorder=2, label=f"observed, one point per subject ({len(xs_all)})")
    ax.vlines(times, lo, hi, color=COLOR[endpoint], alpha=0.35, lw=1.0, zorder=2)
    ax.scatter(times, med, s=42, marker=MARKER[endpoint], color=BG_CARD, edgecolors=COLOR[endpoint],
               linewidths=1.6, zorder=4, label="observed median")
    excluded = [r for r in rows if r["state"] == "excluded" and r["observation"] is not None]
    for r in excluded:
        ax.scatter([r["time"]], [r["observation"]], s=70, marker="x", color=TEXT_LIGHT, lw=1.8, zorder=5)
        callout(ax, (r["time"], r["observation"]), f"excluded row, {r['subject']}\n(kept out of the objective)",
                (r["time"] - 6.5, r["observation"] + (max(hi) * 0.25)), ha="left")
    for r in [r for r in rows if r["state"] == "censored"]:
        ax.scatter([r["time"]], [r["lloq"]], s=80, marker="v", facecolors="none", edgecolors=TEXT_LIGHT,
                   lw=1.5, zorder=5)
        callout(ax, (r["time"], r["lloq"]), f"censored at LLOQ, {r['subject']}\n(-ln Phi contribution)",
                (r["time"] - 9.5, max(hi) * 0.30), ha="left")
    ax.set_xlabel("time (h)", fontsize=9)
    ax.set_ylabel("amount (mg)", fontsize=9)
    ax.legend(loc="upper right", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=7.5)

# C. Per-record data NLL per subject: a dumbbell, so unequal record counts do not distort the comparison.
rows = DATA["nll_by_subject"]
ax = card(gs[1, 0], "C. Data NLL per record, by subject (dumbbell = the two endpoints of one subject)")
ys = list(range(len(rows)))[::-1]
for y, r in zip(ys, rows):
    a = r["data_nll_parent"] / r["records_parent"]
    b = r["data_nll_metabolite"] / r["records_metabolite"]
    ax.plot([a, b], [y, y], color=TEXT_MUTED, lw=1.6, alpha=0.6, zorder=2)
    ax.scatter([a], [y], s=70, color=PARENT, marker="o", zorder=3, edgecolors=BG_CARD, linewidths=1.2)
    ax.scatter([b], [y], s=70, color=METABOLITE, marker="s", zorder=3, edgecolors=BG_CARD, linewidths=1.2)
ax.axvline(0, color=TEXT_MUTED, lw=0.8, ls=":")
ax.set_yticks(ys, [r["subject"] for r in rows])
ax.set_xlabel("data NLL / records on that endpoint", fontsize=9)
ax.scatter([], [], color=PARENT, marker="o", s=60, label="Parent (additive normal)")
ax.scatter([], [], color=METABOLITE, marker="s", s=60, label="Metabolite (additive normal)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, facecolor=BG_CARD,
          edgecolor=BORDER_CARD, fontsize=8)

# D. Finite-difference step grid against the expected O(h^2) truncation law.
grid = DATA["finite_difference_grid"]
steps = [g["step"] for g in grid]
errors = [g["max_scaled_error"] for g in grid]
ax = card(gs[1, 1], "D. Exact joint gradient vs central finite differences (all 15 coordinates)")
ax.loglog(steps, errors, color=PINK, lw=2.2, marker="o", ms=7, zorder=3, label="max scaled error")
anchor = next(e for h, e in zip(steps, errors) if h == 1e-2)
ax.loglog([1e-4, 1e-2], [anchor * 1e-4, anchor], color=TEXT_LIGHT, lw=1.2, ls="--", zorder=4,
          label="O(h^2) truncation law")
ax.set_xlim(4e-8, 3e-2)
ax.axvspan(4e-8, 3e-6, color="#f87171", alpha=0.10, lw=0)
ax.text(0.03, 0.30, "round-off regime\n(subtractive cancellation)", transform=ax.transAxes, color="#f87171",
        fontsize=8, va="center")
ax.text(0.62, 0.20, "truncation regime\nerror falls as h^2", transform=ax.transAxes, color=TEXT_MUTED,
        fontsize=8, va="center")
best_i = min(range(len(errors)), key=errors.__getitem__)
ax.annotate(f"best {errors[best_i]:.1e}\nat h = {steps[best_i]:g}", xy=(steps[best_i], errors[best_i]),
            xytext=(0.56, 0.03), textcoords="axes fraction", fontsize=8, color=TEXT_LIGHT,
            bbox=dict(boxstyle="round,pad=0.35", fc="#1e293b", ec=BORDER_CARD),
            arrowprops=dict(arrowstyle="-", color=TEXT_LIGHT, lw=0.9, alpha=0.8))
ax.set_xlabel("finite-difference step h", fontsize=9)
ax.set_ylabel("max scaled error", fontsize=9)
ax.legend(loc="upper center", bbox_to_anchor=(0.42, 0.98), facecolor=BG_CARD, edgecolor=BORDER_CARD,
          fontsize=7.5)

# E. Gradient attribution: one row per coordinate, parent vs metabolite, ordered by combined magnitude.
grad = sorted(DATA["gradient_by_endpoint"], key=lambda g: abs(g["multi"]))
ax = card(gs[2, :], "E. Which endpoint pulls each coordinate, and in which direction "
                    "(cohort-summed gradient at eta = 0; the white tick is the multi-endpoint gradient)")
ys = list(range(len(grad)))
ax.set_xscale("symlog", linthresh=1.0)
for y, g in zip(ys, grad):
    ax.plot([g["parent"], g["metabolite"]], [y, y], color=TEXT_MUTED, lw=1.4, alpha=0.5, zorder=2)
    ax.scatter([g["multi"]], [y], marker="|", s=260, color=TEXT_LIGHT, lw=2, zorder=4)
    for value, color, marker in [(g["parent"], PARENT, "o"), (g["metabolite"], METABOLITE, "s")]:
        if value == 0:
            ax.scatter([0], [y], s=70, marker=marker, facecolors="none", edgecolors=color, lw=1.5, zorder=3)
        else:
            ax.scatter([value], [y], s=80, marker=marker, color=color, zorder=3, edgecolors=BG_CARD,
                       linewidths=1.2)
ax.axvline(0, color=TEXT_LIGHT, lw=0.8, alpha=0.6)
ax.set_yticks(ys, [g["coordinate"].replace("log ", "") for g in grad])
ax.set_xlabel("gradient (symmetric log axis, linear within +/-1)", fontsize=9)
ax.scatter([], [], color=PARENT, marker="o", s=60, label="Parent endpoint alone")
ax.scatter([], [], color=METABOLITE, marker="s", s=60, label="Metabolite endpoint alone")
ax.scatter([], [], marker="|", s=120, color=TEXT_LIGHT, label="Multi-endpoint objective")
ax.scatter([], [], s=60, facecolors="none", edgecolors=TEXT_MUTED, label="Exactly 0 (endpoint does not see it)")
ax.legend(loc="lower right", facecolor=BG_CARD, edgecolor=BORDER_CARD, fontsize=8)
names = [g["coordinate"].replace("log ", "") for g in grad]
ax.set_xlim(-2200, 2200)
ticks = [-1000, -100, -10, -1, 0, 1, 10, 100, 1000]
ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
ax.minorticks_off()
kb_i = names.index("K_BILIARY")
ax.annotate("K_BILIARY: the endpoints pull in\nopposite directions; the combined\ngradient follows the metabolite",
            xy=(grad[kb_i]["parent"], kb_i), xytext=(0.77, 0.27), textcoords="axes fraction", fontsize=8,
            color=TEXT_LIGHT, bbox=dict(boxstyle="round,pad=0.4", fc="#1e293b", ec=BORDER_CARD),
            arrowprops=dict(arrowstyle="-", color=TEXT_LIGHT, lw=0.9, alpha=0.8))
vm_i = names.index("V_MET")
ax.annotate("CL_MET and V_MET: equal and opposite.\nOnly CL_MET / V_MET enters an endpoint\nthat reads an amount, so the two\nare not identifiable apart",
            xy=(grad[vm_i]["metabolite"], vm_i), xytext=(0.02, 0.42), textcoords="axes fraction",
            fontsize=8, color=TEXT_LIGHT, bbox=dict(boxstyle="round,pad=0.4", fc="#1e293b", ec=BORDER_CARD),
            arrowprops=dict(arrowstyle="-", color=TEXT_LIGHT, lw=0.9, alpha=0.8))
ax.set_ylim(-0.7, len(grad) - 0.3)

fig.savefig(ASSETS / "multi-endpoint-dashboard.png", dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
fig.savefig(ASSETS / "multi-endpoint-dashboard.svg", bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close(fig)

# README tables.
best = min(g["max_scaled_error"] for g in grid)
factor = DATA["worst_factorization_residual"]
if factor > 1e-9:
    sys.exit(f"factorization residual regressed: {factor:.3e}")
if best > 1e-5:
    sys.exit(f"exact gradient vs finite differences regressed: best {best:.3e}")
worst_sum = max(abs(g["sum_minus_multi"]) for g in grad)
if worst_sum > 1e-8:
    sys.exit(f"endpoint gradients no longer sum to the multi-endpoint gradient: {worst_sum:.3e}")


def fmt(x):
    return "0" if x == 0 else f"{x:.4g}" if abs(x) >= 0.01 else f"{x:.2e}"


lines = [
    "Regenerated by `just validation` (`multi_endpoint_evidence` example, then "
    "`validation/scripts/plot_multi_endpoint.py`, which rewrites this section and fails on regression). "
    "All values are at `eta = 0` on the 12-subject cohort.",
    "",
    f"**Exact factorization.** Across all subjects the multi-endpoint data term equals the sum of the two "
    f"endpoint-filtered single-endpoint objectives to {factor:.1e} (worst absolute residual); the "
    f"endpoint gradients sum to the multi-endpoint gradient to {worst_sum:.1e}.",
    "",
    "![Multi-endpoint validation dashboard](assets/multi-endpoint-dashboard.png)",
    "",
    "| Subject | Parent records | Metabolite records | Parent data NLL | Metabolite data NLL | Multi data NLL | Factorization residual |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for r in DATA["nll_by_subject"]:
    lines.append(
        f"| {r['subject']} | {r['records_parent']} | {r['records_metabolite']} | "
        f"{fmt(r['data_nll_parent'])} | {fmt(r['data_nll_metabolite'])} | {fmt(r['data_nll_multi'])} | "
        f"{r['factorization_residual']:.1e} |"
    )
lines += [
    "",
    "| Coordinate | Parent gradient | Metabolite gradient | Multi gradient | Parent + metabolite - multi |",
    "|---|---:|---:|---:|---:|",
]
for g in grad:
    lines.append(
        f"| {g['coordinate']} | {fmt(g['parent'])} | {fmt(g['metabolite'])} | {fmt(g['multi'])} | "
        f"{g['sum_minus_multi']:.1e} |"
    )
lines += [
    "",
    "Three things this table shows directly:",
    "",
]
by_name = {g["coordinate"]: g for g in grad}
kb = by_name["log K_BILIARY"]
lines += [
    f"- **Endpoints inform disjoint parameters.** `log CL_MET`, `log V_MET` and `log SIGMA_MET` carry a "
    f"parent gradient of exactly 0; `log SIGMA_ADD` carries a metabolite gradient of exactly 0 — each "
    f"endpoint's residual coordinate moves only its own records.",
    f"- **Endpoints can pull a shared parameter in opposite directions.** `log K_BILIARY` has a parent "
    f"gradient of {fmt(kb['parent'])} and a metabolite gradient of {fmt(kb['metabolite'])} at the starting "
    f"point, so the combined gradient ({fmt(kb['multi'])}) is dominated by the metabolite endpoint. This is "
    f"the metric-scale question Stage 2 must settle before an optimizer is trusted on these models.",
    f"- **`CL_MET` and `V_MET` are not separately identifiable from amount data.** Their metabolite gradients "
    f"({fmt(by_name['log CL_MET']['metabolite'])} and {fmt(by_name['log V_MET']['metabolite'])}) are equal and "
    f"opposite because only `k_el_m = CL_MET / V_MET` enters an endpoint that reads a compartment amount. "
    f"This is a property of the model/endpoint pairing, not of the multi-endpoint code.",
    "",
    "| Step | Max scaled error, exact joint gradient vs central finite differences (subject-01, all 15 coordinates) |",
    "|---:|---:|",
]
for g in grid:
    lines.append(f"| {g['step']:g} | {g['max_scaled_error']:.2e} |")
lines += ["", f"Best agreement {best:.1e}: truncation error falls with the step until round-off takes over, the usual U-shape."]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    marker = "## Cohort fixture and CLI reports"
    text = text.replace(marker, "## Measured evidence\n\n" + block + "\n\n" + marker, 1)
readme.write_bytes(text.encode())
print(f"wrote figures and README evidence (factorization {factor:.1e}, FD best {best:.1e})")
