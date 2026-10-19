"""Renders the mixture-geometry (issue #260) figures and README tables.

Reads `validation/mixture_geometry/reports/evidence.json` (written by
`crates/mantra-fit/examples/mixture_geometry_evidence.rs`), writes

  validation/mixture_geometry/assets/mixture-geometry-q1-predictions.{png,svg}
  validation/mixture_geometry/assets/mixture-geometry-q2-omega.{png,svg}

and splices the generated tables between `<!-- evidence:start -->` and `<!-- evidence:end -->` in
`validation/mixture_geometry/README.md`. Nothing in that block is typed by hand.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import json
import pathlib
import re
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/mixture_geometry"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
E = json.loads((DIR / "reports/evidence.json").read_text())

# Tolerances.
CLOSED_FORM_TOL = 1e-10  # engine per-class prediction vs the closed-form oral formula
PRODUCT_RULE_TOL = 1e-5  # d(weighted)/d(delta) vs prediction term + reassignment term
GRADIENT_FD_RTOL = 1e-3  # analytic Omega gradient vs central difference of the true objective
SUM_TOL = 1e-9  # class shares sum to the information matrix
WEIGHT_FD_RTOL = 1e-4  # weight information vs second difference of the objective


def fmt(value, digits=4):
    return f"{value:.{digits}g}"


# ---- Q1 -------------------------------------------------------------------------------------
q1 = E["q1_prediction_semantics"]
q1_rows = []
for config in q1["configs"]:
    assert config["max_abs_error_vs_closed_form"] < CLOSED_FORM_TOL, config["label"]
    for s in config["subjects"]:
        assert abs(s["product_rule_residual"]) < PRODUCT_RULE_TOL, (config["label"], s["subject"])
        q1_rows.append((config, s))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
for ax, config in zip(axes, q1["configs"]):
    labels, series = [], {"SLOW class": [], "prediction term": [], "reassignment term": [], "posterior-weighted total": []}
    for s in config["subjects"]:
        labels.append(f"subject {s['subject']}\n(generated {s['generated_under']})")
        series["SLOW class"].append(s["per_class_derivative"][0])
        series["prediction term"].append(s["prediction_term"])
        series["reassignment term"].append(s["reassignment_term"])
        series["posterior-weighted total"].append(s["posterior_weighted_derivative"])
    width = 0.2
    for i, (name, values) in enumerate(series.items()):
        positions = [p + (i - 1.5) * width for p in range(len(labels))]
        ax.bar(positions, values, width, label=name, color=ds.SERIES[i])
    ax.axhline(0, color=ds.TEXT_MUTED, linewidth=0.6)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_title(f"{config['label']} classes (CL {config['cl_slow']:g} vs {config['cl_fast']:g})")
    ax.grid(axis="y")
axes[0].set_ylabel("d prediction(t = 4) / d log CL_SLOW")
axes[0].legend(fontsize=8)
fig.suptitle("Posterior-weighted prediction: probe sensitivity splits into prediction and reassignment")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"mixture-geometry-q1-predictions.{ext}", dpi=140)
plt.close(fig)

# ---- Q2 / Q4 --------------------------------------------------------------------------------
q2 = E["q2_omega_overrides"]
for config in q2["configs"]:
    for row in config["gradient_omega_rows"]:
        scale = max(abs(row["finite_difference"]), 1.0)
        assert abs(row["analytic"] - row["finite_difference"]) < GRADIENT_FD_RTOL * scale, (
            config["label"], row["coordinate"], row["analytic"], row["finite_difference"],
        )
override_config = next(c for c in q2["configs"] if c["label"] == "FAST overrides Omega")
assert override_config["class_nll_change_under_base_omega_probe"]["FAST"] == 0.0
every = next(c for c in q2["configs"] if c["label"].startswith("every class"))
assert every["omega_block_max_abs"] == 0.0

q4 = E["q4_class_attribution"]
assert q4["max_abs_sum_error"] < SUM_TOL

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
labels = [c["label"].replace(" Omega", "") for c in q2["configs"]]
for i, class_name in enumerate(("SLOW", "FAST")):
    values = [c["class_nll_change_under_base_omega_probe"][class_name] for c in q2["configs"]]
    ax.bar([p + (i - 0.5) * 0.35 for p in range(len(labels))], values, 0.35, label=class_name, color=ds.SERIES[i])
ax.set_xticks(range(len(labels)), labels, fontsize=8)
ax.set_ylabel("change in the class's summed Laplace NLL")
ax.set_title("A base-Omega probe (+0.3 per coordinate)")
ax.axhline(0, color=ds.TEXT_MUTED, linewidth=0.6)
ax.legend(fontsize=8)
ax.grid(axis="y")

ax = axes[1]
for i, config in enumerate(q2["configs"]):
    xs = [r["finite_difference"] for r in config["gradient_omega_rows"]]
    ys = [r["analytic"] for r in config["gradient_omega_rows"]]
    ax.scatter(xs, ys, label=config["label"], color=ds.SERIES[i], s=28)
lo = min(min(r["finite_difference"] for c in q2["configs"] for r in c["gradient_omega_rows"]), 0)
hi = max(max(r["finite_difference"] for c in q2["configs"] for r in c["gradient_omega_rows"]), 0)
ax.plot([lo, hi], [lo, hi], color=ds.TEXT_MUTED, linewidth=0.8)
ax.set_xlabel("central difference of the true objective")
ax.set_ylabel("analytic gradient")
ax.set_title("Omega gradient rows")
ax.legend(fontsize=7)
ax.grid()

ax = axes[2]
parameters = q4["parameters"]
for i, class_entry in enumerate(q4["classes"]):
    diag = q4["diagonal"][i]
    ax.bar([p + (i - 0.5) * 0.4 for p in range(len(parameters))], diag, 0.4, label=class_entry["class"], color=ds.SERIES[i])
ax.set_xticks(range(len(parameters)), [p.replace("omega_log_cholesky_", "om").replace("log_", "") for p in parameters], rotation=60, fontsize=7)
ax.set_title("Per-class share of the Hessian diagonal")
ax.axhline(0, color=ds.TEXT_MUTED, linewidth=0.6)
ax.legend(fontsize=8)
ax.grid(axis="y")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"mixture-geometry-q2-omega.{ext}", dpi=140)
plt.close(fig)

# ---- Q3 / Q5 --------------------------------------------------------------------------------
q3 = E["q3_fitted_weights"]
fitted, fixed = q3["fitted_weights"], q3["fixed_weights"]
assert abs(fitted["weight_information"] - fitted["weight_information_finite_difference"]) < (
    WEIGHT_FD_RTOL * max(abs(fitted["weight_information_finite_difference"]), 1.0)
)
assert fitted["dimension"] == fixed["dimension"] + 1
q5 = E["q5_curvature"]
assert not q5["curvature_reported"]
assert "curvature_unsupported_for_information_kind" in q5["diagnostic_codes"]

# ---- README block ---------------------------------------------------------------------------
lines = []
lines.append("**Q1 — what a probe prediction means** (two clearance configurations; one slow- and one fast-generated subject; prediction at t = 4 h; probe = log `CL_SLOW`)")
lines.append("")
lines.append("| Classes | Subject | P(SLOW), P(FAST) | per-class d/dδ (SLOW, FAST) | posterior-weighted d/dδ | prediction term | reassignment term |")
lines.append("|---|---|---|---|---|---|---|")
for config, s in q1_rows:
    lines.append(
        f"| {config['label']} | {s['subject']} ({s['generated_under']}) | "
        f"{s['posterior'][0]:.3f}, {s['posterior'][1]:.3f} | "
        f"{fmt(s['per_class_derivative'][0])}, {fmt(s['per_class_derivative'][1])} | "
        f"{fmt(s['posterior_weighted_derivative'])} | {fmt(s['prediction_term'])} | {fmt(s['reassignment_term'])} |"
    )
lines.append("")
worst_closed = max(c["max_abs_error_vs_closed_form"] for c in q1["configs"])
lines.append(
    f"Per-class engine predictions match the closed-form oral formula to {worst_closed:.1e} on every record; "
    "the prior-weighted population-marginal prediction `sum_k w_k * yhat_k` is a function of those same per-class "
    "values and the declared weights (separated classes: "
    f"{fmt(q1['configs'][0]['prior_weighted_prediction_t4'])} at t = 4 h, derivative "
    f"{fmt(q1['configs'][0]['prior_weighted_derivative'])})."
)
lines.append("")
lines.append("![Q1 predictions](assets/mixture-geometry-q1-predictions.png)")
lines.append("")
lines.append("**Q2 — class Omega overrides** (analytic gradient vs central difference of the true class-marginalized objective, per base-Omega coordinate)")
lines.append("")
lines.append("| Configuration | Δ summed NLL, SLOW | Δ summed NLL, FAST | max abs Omega-block information | max abs gradient−FD (Omega rows) | geometry status | Omega diagnostics |")
lines.append("|---|---|---|---|---|---|---|")
for config in q2["configs"]:
    worst = max(abs(r["analytic"] - r["finite_difference"]) for r in config["gradient_omega_rows"])
    omega_codes = [c for c in config["diagnostic_codes"] if "omega" in c] or ["—"]
    change = config["class_nll_change_under_base_omega_probe"]
    lines.append(
        f"| {config['label']} | {fmt(change['SLOW'])} | {fmt(change['FAST'])} | "
        f"{fmt(config['omega_block_max_abs'])} | {worst:.1e} | {config['geometry_status']} | {', '.join(omega_codes)} |"
    )
lines.append("")
lines.append("![Q2 Omega overrides and Q4 attribution](assets/mixture-geometry-q2-omega.png)")
lines.append("")
lines.append("**Q3 — fitted class weights as a coordinate** (`MixtureWeights::Fit`, additive-log-ratio coordinate `ln(w_SLOW / w_FAST)`)")
lines.append("")
lines.append("| Operator | Dimension | Smallest eigenvalue | Weight-coordinate information | Second difference of the objective |")
lines.append("|---|---|---|---|---|")
lines.append(f"| `Fixed` weights (held) | {fixed['dimension']} | {fmt(fixed['eigenvalues'][-1])} | — | — |")
lines.append(
    f"| `Fit` weights | {fitted['dimension']} | {fmt(fitted['eigenvalues'][-1])} | "
    f"{fmt(fitted['weight_information'])} | {fmt(fitted['weight_information_finite_difference'])} |"
)
lines.append("")
lines.append("**Q4 — per-class attribution** (shares of the theta block; they sum to the reported information matrix)")
lines.append("")
lines.append("| Class | Expected subjects | Trace share |")
lines.append("|---|---|---|")
for class_entry in q4["classes"]:
    lines.append(f"| {class_entry['class']} | {class_entry['expected_subjects']:.3f} | {class_entry['trace_fraction']:.3f} |")
lines.append("")
lines.append(f"Largest absolute error of the class shares' sum against the information matrix: {q4['max_abs_sum_error']:.1e}.")
lines.append("")
lines.append(
    f"**Q5 — curvature** on this kind: `curvature` section reported = {q5['curvature_reported']}; "
    "diagnostic `curvature_unsupported_for_information_kind` present."
)
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
readme = DIR / "README.md"
text = readme.read_text()
text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
readme.write_bytes(text.encode())
print(f"wrote {ASSETS} figures and the README evidence block")
