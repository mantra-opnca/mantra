#!/usr/bin/env python3
"""Render the transform-both-sides (dTBS) evidence figure and README table (issue #188).

Reads validation/tbs_likelihoods/reports/evidence.json (written by the `tbs_likelihood_evidence`
example) and regenerates, in validation/tbs_likelihoods/:

  assets/tbs-likelihoods-accuracy.{png,svg}  NLL and Fisher-weight accuracy per case, log scale
  README.md between the `evidence:start` / `evidence:end` markers: the accuracy table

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
DIR = ROOT / "validation/tbs_likelihoods"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads((DIR / "reports/evidence.json").read_text())
cases = evidence["cases"]

TOL = 1e-6
for c in cases:
    assert c["nll_max_rel_error"] < TOL, (c, "nll")
    assert c["fisher_weight_max_rel_error"] < TOL, (c, "fisher weight")


def sci(v):
    return "0" if v == 0 else f"{v:.1e}"


def label(c):
    if c["transform"] == "box_cox":
        return f"box_cox(lambda={c['lambda']:g})"
    if c["transform"] == "tukey_gh":
        return f"tukey_gh(g={c['g']:g}, h={c['h']:g})"
    return f"heavy_tail_t_dist(df={c['df']:g})"


# ---- figure ---------------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 4.2))
x = range(len(cases))
nll_err = [max(c["nll_max_rel_error"], 1e-18) for c in cases]
fisher_err = [max(c["fisher_weight_max_rel_error"], 1e-18) for c in cases]
width = 0.38
ax.bar([i - width / 2 for i in x], nll_err, width, color=ds.TEAL, label="NLL rel. error")
ax.bar([i + width / 2 for i in x], fisher_err, width, color=ds.ORANGE, label="Fisher weight rel. error")
ax.set_yscale("log")
ax.axhline(TOL, color=ds.PINK, lw=1, ls="--", label=f"tolerance ({TOL:.0e})")
ax.set_xticks(list(x))
ax.set_xticklabels([label(c) for c in cases], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("max relative error vs. independent reference")
ax.set_title("transform_both_sides: production vs. independently hand-coded reference formulas")
ax.legend(fontsize=8)
ax.grid(True, axis="y")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"tbs-likelihoods-accuracy.{ext}", dpi=140)
plt.close(fig)

# ---- README evidence block -------------------------------------------------------------------

lines = [
    "### Accuracy against an independent reference",
    "",
    "For each transform family and shape-parameter setting, `observed_nll` and the closed-form Fisher "
    "weight are evaluated across a grid of observation/prediction values and compared to a value computed "
    "from the documented formula, hand-coded independently in "
    "`crates/mantra-fit/examples/tbs_likelihood_evidence.rs` (it never calls the `mantra_model` functions "
    f"that build the production expressions). Limit `{sci(TOL)}` on both.",
    "",
    "| transform | shape parameters | max NLL rel. error | max Fisher weight rel. error |",
    "|---|---|--:|--:|",
]
for c in cases:
    shape = {k: v for k, v in c.items() if k not in ("transform", "nll_max_rel_error", "fisher_weight_max_rel_error")}
    shape_str = ", ".join(f"{k}={v:g}" for k, v in shape.items())
    lines.append(
        f"| `{c['transform']}` | {shape_str} | {sci(c['nll_max_rel_error'])} | {sci(c['fisher_weight_max_rel_error'])} |"
    )
lines += ["", "### Figure", "", "![Accuracy](assets/tbs-likelihoods-accuracy.png)"]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_text(text)
print(f"wrote figure and README evidence ({len(cases)} cases)")
