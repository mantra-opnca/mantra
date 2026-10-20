#!/usr/bin/env python3
"""Render the built-in normal-family residual model evidence (issue #188 for the two newest kinds).

Reads validation/likelihood/reports/evidence.json (written by the `residual_model_evidence`
example) and regenerates, in validation/likelihood/:

  assets/residual-models-accuracy.{png,svg}  variance/Fisher-weight accuracy per kind, log scale
  assets/residual-models-recovery.{png,svg}  parameter-recovery forest plot through the default Rtr
  README.md between the `evidence:start` / `evidence:end` markers: the accuracy and recovery tables

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/likelihood"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads((DIR / "reports/evidence.json").read_text())
cases = evidence["cases"]
recovery = evidence["recovery"]

TOL = 1e-9
RECOVERY_TOL = 0.35
for c in cases:
    assert c["variance_max_rel_error"] < TOL, (c, "variance")
    assert c["fisher_weight_max_rel_error"] < TOL, (c, "fisher weight")
for r in recovery:
    assert abs(r["median"] - r["truth"]) / abs(r["truth"]) < RECOVERY_TOL, (r["scenario"], r["parameter"])


def sci(v):
    return "0" if v == 0 else f"{v:.1e}"


# ---- accuracy figure -------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9.5, 3.8))
x = range(len(cases))
v_err = [max(c["variance_max_rel_error"], 1e-18) for c in cases]
i_err = [max(c["fisher_weight_max_rel_error"], 1e-18) for c in cases]
width = 0.38
ax.bar([i - width / 2 for i in x], v_err, width, color=ds.TEAL, label="variance rel. error")
ax.bar([i + width / 2 for i in x], i_err, width, color=ds.ORANGE, label="Fisher weight rel. error")
ax.set_yscale("log")
ax.axhline(TOL, color=ds.PINK, lw=1, ls="--", label=f"tolerance ({TOL:.0e})")
ax.set_xticks(list(x))
ax.set_xticklabels([c["kind"] for c in cases], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("max relative error vs. independent reference")
ax.set_title("Built-in normal-family residual models: production vs. independent reference", fontsize=11)
ax.legend(fontsize=8)
ax.grid(True, axis="y")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"residual-models-accuracy.{ext}", dpi=140)
plt.close(fig)

# ---- recovery figure --------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(recovery) + 1.2))
labels = [f"{r['scenario']} / {r['parameter']}" for r in recovery]
y = range(len(recovery))
for i, r in enumerate(recovery):
    ax.plot([r["truth"], r["truth"]], [i - 0.3, i + 0.3], color=ds.PINK, lw=2, zorder=3)
    ax.plot(r["median"], i, "o", color=ds.TEAL, ms=7, zorder=4)
ax.set_yticks(list(y))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("estimate")
ax.set_title("Parameter recovery through the default Rtr (pink = truth, teal = median)", fontsize=11)
ax.grid(True, axis="x")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"residual-models-recovery.{ext}", dpi=140)
plt.close(fig)

# ---- README evidence block ---------------------------------------------------------------------

lines = [
    "### Accuracy against an independent reference",
    "",
    "`variance` and the closed-form Fisher weight, evaluated across a grid of predictions, compared to a "
    "value computed from the documented formula, hand-coded independently in "
    "`crates/mantra-fit/examples/residual_model_evidence.rs` (it never calls "
    f"`ResidualError::variance`/`fisher_weight`). Limit `{sci(TOL)}` on both.",
    "",
    "| kind | max variance rel. error | max Fisher weight rel. error |",
    "|---|--:|--:|",
]
for c in cases:
    lines.append(f"| `{c['kind']}` | {sci(c['variance_max_rel_error'])} | {sci(c['fisher_weight_max_rel_error'])} |")
lines += [
    "",
    "### Figure",
    "",
    "![Accuracy](assets/residual-models-accuracy.png)",
    "",
    "### Parameter recovery through the default `Rtr`",
    "",
    f"9 independent datasets (60 subjects, 6 observations each) simulated from the exact sampler at the "
    f"true parameters, refit from a perturbed start. Median must be within {int(RECOVERY_TOL * 100)}% of "
    "the truth.",
    "",
    "| scenario | parameter | truth | median estimate | converged |",
    "|---|---|--:|--:|:-:|",
]
for r in recovery:
    lines.append(
        f"| {r['scenario']} | `{r['parameter']}` | {r['truth']:g} | {r['median']:.3g} "
        f"({100 * (r['median'] - r['truth']) / abs(r['truth']):+.1f}%) | {r['converged']}/{r['fits']} |"
    )
lines += ["", "![Recovery](assets/residual-models-recovery.png)"]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())
print(f"wrote figures and README evidence ({len(cases)} kinds, {len(recovery)} recovery rows)")
