#!/usr/bin/env python3
"""Create the basic-model diagnostic SVG and parameter-recovery JSON."""

import json
import math
import pathlib
import sys


ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASIC = ROOT / "validation" / "basic"
FIT = json.loads((BASIC / "reports" / "simple_population_fit.json").read_text())
UNCERTAINTY = json.loads(
    (BASIC / "reports" / "simple_parameter_uncertainty.json").read_text()
)
TRUTH = json.loads((BASIC / "fixtures" / "simple_truth.model.json").read_text())
truth = {item["id"].lower(): item["value"] for item in TRUTH["scientific_model"]["parameters"]}
estimate = {item["id"].lower(): item["value"] for item in FIT["model"]["parameters"]}
subjects = FIT["population_evaluation"]["subjects"]


def population_prediction(time):
    cl, v, ka = estimate["cl"], estimate["v"], estimate["ka"]
    k = cl / v
    return 100.0 * ka / (v * (ka - k)) * (math.exp(-k * time) - math.exp(-ka * time))


rows = []
for subject in subjects:
    for row in subject["predictions"]:
        if row["observation"] is not None:
            rows.append(
                {
                    **row,
                    "ipred": row["prediction"],
                    "pred": population_prediction(row["time"]),
                }
            )

uncertainty = {
    item["descriptor"]["parameter"].lower(): item
    for item in UNCERTAINTY["parameter_summaries"]
}
recovery = []
for key, label in [
    ("cl", "CL"),
    ("v", "V"),
    ("ka", "Ka"),
    ("sigma_add", "SIGMA_ADD"),
    ("sigma_prop", "SIGMA_PROP"),
]:
    item = uncertainty[key]
    recovery.append(
        {
            "parameter": label,
            "truth": truth[key],
            "estimate": estimate[key],
            "standard_error": item["natural"]["standard_deviation"],
            "relative_standard_error_percent": item["relative_standard_error_percent"],
            "relative_bias_percent": 100.0 * (estimate[key] - truth[key]) / truth[key],
            "uncertainty_provenance": UNCERTAINTY["provenance"],
        }
    )
fixed_effect_recovery = [item for item in recovery if item["parameter"] in ("CL", "V", "Ka")]
residual_recovery = [item for item in recovery if item["parameter"] in ("SIGMA_ADD", "SIGMA_PROP")]

# Omega is fit in a log-Cholesky chart, but recovery and uncertainty are reported for the
# natural-scale lower triangle. Keep zero-truth covariances explicit: relative bias is undefined
# there, just as relative SE is undefined for an exactly zero fitted covariance.
truth_omega = TRUTH["scientific_model"]["random_effects"][0]["covariance"]
estimate_omega = FIT["model"]["random_effects"][0]["covariance"]
eta_ids = TRUTH["scientific_model"]["random_effects"][0]["effects"]
omega_recovery = []
for i, eta_i in enumerate(eta_ids):
    for j in range(i + 1):
        eta_j = eta_ids[j]
        if i == j:
            parameter = f"omega_variance[{eta_i}]"
            kind = "variance"
        else:
            parameter = f"omega_covariance[{eta_i},{eta_j}]"
            kind = "covariance"
        item = uncertainty[parameter.lower()]
        truth_value = truth_omega[i][j]
        estimate_value = estimate_omega[i][j]
        omega_recovery.append(
            {
                "parameter": parameter,
                "kind": kind,
                "eta_i": eta_i,
                "eta_j": eta_j,
                "truth": truth_value,
                "estimate": estimate_value,
                "standard_error": item["natural"]["standard_deviation"],
                "relative_standard_error_percent": item[
                    "relative_standard_error_percent"
                ],
                "relative_bias_percent": (
                    100.0 * (estimate_value - truth_value) / truth_value
                    if abs(truth_value) > 1e-12
                    else None
                ),
                "uncertainty_provenance": UNCERTAINTY["provenance"],
            }
        )
omega_diagonal_recovery = [item for item in omega_recovery if item["kind"] == "variance"]

(BASIC / "reports" / "simple_parameter_recovery.json").write_bytes(
    (json.dumps(
        {
            "fit_converged": FIT["converged"],
            "eta_mode_failures": FIT["population_evaluation"]["failed_subjects"],
            "uncertainty_status": UNCERTAINTY["status"],
            "uncertainty_qualified": UNCERTAINTY["qualification"]["qualified"],
            "uncertainty_counts": UNCERTAINTY["counts"],
            "boundary_diagnostics": FIT["boundary_diagnostics"],
            "parameters": recovery,
            "omega_entries": omega_recovery,
        },
        indent=2,
    )
    + "\n").encode()
)

W, H = 1200, 1030
COLORS = ["#2dd4bf", "#fb923c", "#60a5fa", "#f472b6", "#a78bfa", "#facc15", "#34d399", "#fb7185"]
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    '<rect width="100%" height="100%" rx="18" fill="#0b1020"/>',
    '<text x="48" y="38" fill="#f8fafc" font-family="system-ui,sans-serif" font-size="22" font-weight="700">Built-in one-compartment population validation</text>',
    f'<text x="48" y="60" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="12">Seeded synthetic observations &#183; fitted population/individual predictions, Omega, and residual scales &#183; default geometric covariance RSE</text>',
]


def panel(x, y, w, h, title, subtitle=""):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#111827" stroke="#243047"/>')
    svg.append(f'<text x="{x+18}" y="{y+27}" fill="#e2e8f0" font-family="system-ui,sans-serif" font-size="14" font-weight="700">{title}</text>')
    if subtitle:
        svg.append(f'<text x="{x+18}" y="{y+45}" fill="#64748b" font-family="system-ui,sans-serif" font-size="10">{subtitle}</text>')


def axes(x0, y0, w, h, xmax, ymax, xlabel, ylabel):
    px0, py0, pw, ph = x0 + 52, y0 + 58, w - 72, h - 98
    for i in range(5):
        xx = px0 + i * pw / 4
        yy = py0 + i * ph / 4
        svg.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#1e293b"/>')
        svg.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#1e293b"/>')
    svg.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="#64748b"/>')
    svg.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0+ph}" stroke="#64748b"/>')
    svg.append(f'<text x="{px0+pw/2:.1f}" y="{y0+h-12}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">{xlabel}</text>')
    svg.append(f'<text x="{x0+13}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {x0+13} {py0+ph/2:.1f})" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="10">{ylabel}</text>')
    return (lambda value: px0 + value / xmax * pw), (lambda value: py0 + (1.0 - value / ymax) * ph), px0, py0, pw, ph


# Multiple-subject profiles
panel(35, 80, 1130, 325, "Individual profiles", f"DV points; IPRED lines; {len(subjects)} subjects")
xt, yt, *_ = axes(35, 80, 1130, 325, 24.0, 4.2, "Time (h)", "Concentration (mg/L)")
for index, subject in enumerate(subjects):
    color = COLORS[index % len(COLORS)]
    subject_rows = [row for row in rows if row["subject"] == subject["subject"]]
    points = " ".join(f'{xt(row["time"]):.1f},{yt(row["ipred"]):.1f}' for row in subject_rows)
    svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" opacity="0.85"/>')
    for row in subject_rows:
        svg.append(f'<circle cx="{xt(row["time"]):.1f}" cy="{yt(row["observation"]):.1f}" r="3.4" fill="{color}" stroke="#f8fafc" stroke-width="0.8"/>')


def scatter_panel(x0, title, predictor):
    panel(x0, 425, 350, 300, title, "Identity line shown")
    xs, ys, px0, py0, pw, ph = axes(x0, 425, 350, 300, 4.2, 4.2, predictor.upper(), "DV")
    svg.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0}" stroke="#64748b" stroke-dasharray="5 4"/>')
    for index, subject in enumerate(subjects):
        color = COLORS[index % len(COLORS)]
        for row in rows:
            if row["subject"] == subject["subject"]:
                svg.append(f'<circle cx="{xs(row[predictor]):.1f}" cy="{ys(row["observation"]):.1f}" r="3.5" fill="{color}" opacity="0.82"/>')


scatter_panel(35, "DV vs IPRED", "ipred")
scatter_panel(425, "DV vs PRED", "pred")


def bar_recovery_panel(
    x, y, w, h, title, subtitle, items, label_key, truth_key, estimate_key, se_key=None,
    footer_key=None, footer_label="",
):
    """A truth-tick-vs-estimate-dot bar chart. Item spacing is `chart_w / len(items)`, not a
    fixed pixel step, so it stays inside the panel regardless of how many items are passed —
    the fixed 84px step this replaced silently ran items off the edge of the panel once a
    fifth parameter (SIGMA_PROP) was added to what had been a hardcoded 3-item chart."""
    panel(x, y, w, h, title, subtitle)
    margin = 46
    chart_x0 = x + margin
    chart_w = w - 2 * margin
    chart_y0 = y + 58
    chart_h = h - 100
    svg.append(
        f'<line x1="{chart_x0}" y1="{chart_y0+chart_h}" x2="{chart_x0+chart_w}" y2="{chart_y0+chart_h}" stroke="#64748b"/>'
    )
    slot = chart_w / len(items)
    for index, item in enumerate(items):
        cx = chart_x0 + slot * (index + 0.5)
        se = item.get(se_key, 0.0) if se_key else 0.0
        top_value = max(item[truth_key], item[estimate_key] + se, 1e-12)
        scale = chart_h / (1.25 * top_value)
        truth_y = chart_y0 + chart_h - item[truth_key] * scale
        estimate_y = chart_y0 + chart_h - item[estimate_key] * scale
        svg.append(
            f'<line x1="{cx-11:.1f}" y1="{truth_y:.1f}" x2="{cx+11:.1f}" y2="{truth_y:.1f}" stroke="#f8fafc" stroke-width="3"/>'
        )
        if se_key:
            se_px = se * scale
            svg.append(
                f'<line x1="{cx:.1f}" y1="{estimate_y-se_px:.1f}" x2="{cx:.1f}" y2="{estimate_y+se_px:.1f}" stroke="#2dd4bf" stroke-width="2"/>'
            )
        svg.append(f'<circle cx="{cx:.1f}" cy="{estimate_y:.1f}" r="5" fill="#2dd4bf"/>')
        svg.append(
            f'<text x="{cx:.1f}" y="{chart_y0+chart_h+20}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui,sans-serif" font-size="11">{item[label_key]}</text>'
        )
        if footer_key:
            svg.append(
                f'<text x="{cx:.1f}" y="{chart_y0+chart_h+37}" text-anchor="middle" fill="#94a3b8" font-family="system-ui,sans-serif" font-size="9">{footer_label} {item[footer_key]:.1f}%</text>'
            )


bar_recovery_panel(
    815, 425, 350, 300, "Fixed-effect recovery", "Estimate ± SE; labels report RSE",
    fixed_effect_recovery, "parameter", "truth", "estimate", "standard_error",
    "relative_standard_error_percent", "RSE",
)
bar_recovery_panel(
    35, 745, 555, 260, "Residual-error recovery", "Estimate ± SE; labels report RSE",
    residual_recovery, "parameter", "truth", "estimate", "standard_error",
    "relative_standard_error_percent", "RSE",
)
bar_recovery_panel(
    610, 745, 555, 260, "Omega diagonal recovery",
    "Natural-scale IIV variance estimate ± delta-method SE; labels report RSE",
    omega_diagonal_recovery, "eta_i", "truth", "estimate", "standard_error",
    "relative_standard_error_percent", "RSE",
)

svg.append('</svg>')
assets = BASIC / "assets"
assets.mkdir(parents=True, exist_ok=True)
(assets / "simple-model-diagnostics.svg").write_bytes(("\n".join(svg) + "\n").encode())
